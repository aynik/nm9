/**
 * Backend selection, dynamic CUDA plugin loading, and GPU startup self-test.
 */
#include "backend/backend.h"

#include <filesystem>
#include <stdexcept>

#ifndef _WIN32
#include <dlfcn.h>
#endif

namespace nm {

std::unique_ptr<Backend> cpuBackend();

#ifdef __APPLE__
std::unique_ptr<Backend> metalBackend();
#elif defined(_WIN32)
std::unique_ptr<Backend> cudaBackend() {
  throw std::runtime_error("GPU inference unavailable in this Windows CPU build");
}
#else
std::unique_ptr<Backend> cudaBackend() {
  const auto pluginPath =
      std::filesystem::canonical("/proc/self/exe").parent_path() / "libnm9_cuda.so";
  static void *handle = dlopen(pluginPath.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle) {
    throw std::runtime_error("CUDA backend unavailable in " + pluginPath.string());
  }
  auto create = reinterpret_cast<Backend *(*)()>(dlsym(handle, "nm9_cuda_backend"));
  if (!create) {
    throw std::runtime_error("Invalid CUDA plugin");
  }
  return std::unique_ptr<Backend>(create());
}
#endif

std::unique_ptr<Backend> backend(Device choice) {
  if (choice != Device::CPU) {
    try {
#ifdef __APPLE__
      auto gpu = metalBackend();
#else
      auto gpu = cudaBackend();
#endif
      // Verify the GPU driver and GEMM library with a tiny 4x4 all-ones product.
      Tensor ones = gpu->alloc(4, 4);
      Tensor out = gpu->alloc(4, 4);
      Vec probe(16, 1.f);
      gpu->upload(ones, probe.data());
      gpu->matmul(ones, ones, out, 0);
      gpu->download(out, probe.data());
      if (probe[0] != 4.f) {
        throw std::runtime_error("GPU self-test failed");
      }
      return gpu;
    } catch (const std::exception &) {
      if (choice == Device::GPU) {
        throw;
      }
    }
  }
  return cpuBackend();
}

} // namespace nm
