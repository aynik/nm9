#include "model.h"
#include "kernels.h"
#include <cstdlib>
#include <thread>
#ifndef _WIN32
#include <unistd.h>
#endif
#include <cstring>
#include <filesystem>
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#include <dispatch/dispatch.h>
#elif !defined(_WIN32)
#include <dlfcn.h>
#include <sched.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
namespace nm {
namespace {
int cpuBudget() {
  int available = int(std::max(1u, std::thread::hardware_concurrency()));
#ifdef __linux__
  cpu_set_t affinity;
  if (sched_getaffinity(0, sizeof(affinity), &affinity) == 0)
    available = CPU_COUNT(&affinity);
#endif
  // Leave approximately one core in four for the rest of the machine.
  int n = std::max(1, available * 3 / 4);
#ifdef _OPENMP
  n = std::min(n, omp_get_max_threads());
#if _OPENMP >= 200805
  n = std::min(n, omp_get_thread_limit());
#endif
#endif
#ifdef __APPLE__
  const auto limit = std::getenv("VECLIB_MAXIMUM_THREADS");
#else
  const auto limit = std::getenv("OPENBLAS_NUM_THREADS");
#endif
  if (limit) {
    long requested = std::strtol(limit, nullptr, 10);
    if (requested > 0 && requested < n)
      n = int(requested);
  }
  return n;
}
} // namespace

struct Cpu : Backend {
  int threads = cpuBudget();
#if !defined(__APPLE__) && !defined(_WIN32)
  using Gemm = void (*)(int, int, int, int, int, int, float, const float *, int, const float *, int,
                        float, float *, int);
  Gemm mul = nullptr;
#endif
  Cpu() {
#ifdef __APPLE__
    setenv("VECLIB_MAXIMUM_THREADS", std::to_string(threads).c_str(), 1);
#elif defined(_WIN32)
#ifdef _OPENMP
    omp_set_num_threads(threads);
#else
    threads = 1;
#endif
#else
    setenv("OPENBLAS_NUM_THREADS", std::to_string(threads).c_str(), 1);
    static auto blas = dlopen("libopenblas.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (blas) {
      mul = reinterpret_cast<Gemm>(dlsym(blas, "cblas_sgemm"));
      if (auto setThreads =
              reinterpret_cast<void (*)(int)>(dlsym(blas, "openblas_set_num_threads")))
        setThreads(threads);
    }
#ifdef _OPENMP
    omp_set_num_threads(threads);
#else
    if (!mul)
      threads = 1;
    else if (auto getThreads = reinterpret_cast<int (*)()>(dlsym(blas, "openblas_get_num_threads")))
      threads = std::max(1, getThreads());
#endif
#endif
  }
  Device type() const override { return Device::CPU; }
  std::string name() const override { return "CPU-" + std::to_string(threads); }

  // Partition by complete rows so each job writes a disjoint contiguous range.
  template <class Fn> void rows(const Tensor &y, Fn fn) const {
    int jobs = std::min({threads, y.rows, y.count() / 32768});
    if (jobs <= 1) {
      fn(0, y.rows);
      return;
    }
    auto run = [&](int i) { fn(y.rows * i / jobs, y.rows * (i + 1) / jobs); };
#ifdef __APPLE__
    dispatch_apply_f(jobs, DISPATCH_APPLY_AUTO, &run,
                     [](void *p, size_t i) { (*static_cast<decltype(run) *>(p))(int(i)); });
#else
#pragma omp parallel for num_threads(jobs)
    for (int i = 0; i < jobs; ++i)
      run(i);
#endif
  }
  Tensor alloc(int n, int d) override {
    return {std::shared_ptr<void>(new float[n * d], [](void *p) { delete[] (float *)p; }), n, d};
  }
  void put(const Tensor &a, const float *data) override {
    std::memcpy(a.ptr(), data, a.count() * 4);
  }
  void get(const Tensor &a, float *data) override { std::memcpy(data, a.ptr(), a.count() * 4); }
  void mm(const Tensor &a, const Tensor &b, const Tensor &y, int offset) override {
    auto m = a.rows, n = b.rows, k = a.cols;
    auto x = (float *)a.ptr(), w = (float *)b.ptr(), out = (float *)y.ptr() + offset * n;
#ifdef __APPLE__
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, 1, x, k, w, k, 0, out, n);
#else
#ifndef _WIN32
    if (mul) {
      mul(101, 111, 112, m, n, k, 1, x, k, w, k, 0, out, n);
      return;
    }
#endif
// Dependency-free fallback. Transpose panels for contiguous vector loads.
#pragma omp parallel for
    for (int j = 0; j < n; j += 64) {
      int span = std::min(64, n - j);
      for (int l = 0; l < k; l += 128) {
        float panel[128][64];
        int width = std::min(128, k - l);
        for (int z = 0; z < width; z++)
          for (int h = 0; h < span; h++)
            panel[z][h] = w[(j + h) * k + l + z];
        for (int i = 0; i < m; i++) {
          auto row = out + i * n + j;
          if (!l)
            std::fill_n(row, span, 0);
          for (int z = 0; z < width; z++) {
            float v = x[i * k + l + z];
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
            for (int h = 0; h < span; h++)
              row[h] += v * panel[z][h];
          }
        }
      }
    }
#endif
  }
  void apply(int op, const Tensor &y, const Tensor &a, const Tensor &b, const Tensor &c, int p,
             int q, int r, int s) override {
    auto x = (float *)a.ptr(), out = (float *)y.ptr(), v = (float *)b.ptr(), w = (float *)c.ptr();
    if (op == Patch) {
      int taps = y.cols / p;
      rows(y, [&](int begin, int end) {
        for (int i = begin; i < end; i++)
          for (int t = 0; t < taps; t++) {
            int j = i * r + s + t * q;
            float *dst = out + i * y.cols + t * p;
            if (j >= 0 && j < a.rows)
              std::memcpy(dst, x + j * p, p * 4);
            else
              std::fill_n(dst, p, 0);
          }
      });
      return;
    }
#ifdef __APPLE__
    if (op == Snake) {
      rows(y, [&](int begin, int end) {
        int first = begin * y.cols, last = end * y.cols, size = last - first;
        for (int i = first; i < last; i += y.cols)
          vDSP_vmul(x + i, 1, v, 1, out + i, 1, y.cols);
        vvsinf(out + first, out + first, &size);
        vDSP_vsq(out + first, 1, out + first, 1, size);
        for (int i = first; i < last; i += y.cols)
          vDSP_vma(out + i, 1, w, 1, x + i, 1, out + i, 1, y.cols);
      });
      return;
    }
#endif
    OpArgs t{op, a.count(), y.cols, p, q, r, s};
    rows(y, [&](int begin, int end) {
      for (int i = begin * y.cols; i < end * y.cols; ++i)
        out[i] = element(i, t, x, v, w);
    });
  }
};
#ifdef __APPLE__
std::unique_ptr<Backend> metal_backend();
#elif defined(_WIN32)
std::unique_ptr<Backend> cuda_backend() {
  throw std::runtime_error("GPU inference unavailable in this Windows CPU build");
}
#else
std::unique_ptr<Backend> cuda_backend() {
  auto path = std::filesystem::canonical("/proc/self/exe").parent_path() / "libnm9_cuda.so";
  static void *handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (!handle)
    throw std::runtime_error("CUDA backend unavailable in " + path.string());
  auto create = reinterpret_cast<Backend *(*)()>(dlsym(handle, "nm9_cuda_backend"));
  if (!create)
    throw std::runtime_error("Invalid CUDA plugin");
  return std::unique_ptr<Backend>(create());
}
#endif
std::unique_ptr<Backend> backend(Device choice) {
  if (choice != Device::CPU) {
    try {
#ifdef __APPLE__
      auto b = metal_backend();
#else
      auto b = cuda_backend();
#endif
      auto a = b->alloc(4, 4), y = b->alloc(4, 4);
      Vec data(16, 1);
      b->put(a, data.data());
      b->mm(a, a, y, 0);
      b->get(y, data.data());
      if (data[0] != 4)
        throw std::runtime_error("GPU self-test failed");
      return b;
    } catch (const std::exception &) {
      if (choice == Device::GPU)
        throw;
    }
  }
  return std::make_unique<Cpu>();
}
} // namespace nm
