#include "model.h"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "kernels.h"
#include <map>
namespace nm {
static void check(cudaError_t e) {
  if (e != cudaSuccess)
    throw GpuError(cudaGetErrorString(e));
}
static void check(cublasStatus_t e) {
  if (e != CUBLAS_STATUS_SUCCESS)
    throw GpuError("cuBLAS operation failed: " + std::to_string(int(e)));
}
__global__ void point(int size, float *y, const float *a, const float *b, const float *c,
                      OpArgs t) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    y[i] = element(i, t, a, b, c);
}
struct Cuda : Backend {
  cublasHandle_t handle{};
  std::string label;
  std::multimap<int, void *> pool;
  Cuda() {
    int count = 0;
    check(cudaGetDeviceCount(&count));
    int chosen = -1;
    size_t best = 0;
    for (int i = 0; i < count; i++) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, i) != cudaSuccess ||
          prop.computeMode == cudaComputeModeProhibited)
        continue;
      if (cudaSetDevice(i) != cudaSuccess)
        continue;
      size_t free, total;
      if (cudaMemGetInfo(&free, &total) == cudaSuccess && free > best) {
        chosen = i;
        best = free;
        label = prop.name;
      }
    }
    if (chosen < 0)
      throw GpuError("No CUDA device");
    check(cudaSetDevice(chosen));
    check(cublasCreate(&handle));
  }
  ~Cuda() override {
    for (auto [_, p] : pool)
      cudaFree(p);
    cublasDestroy(handle);
  }
  Device type() const override { return Device::GPU; }
  std::string name() const override { return "CUDA / " + label; }
  Tensor alloc(int n, int d) override {
    int count = n * d;
    void *p = nullptr;
    auto it = pool.lower_bound(count);
    if (it != pool.end() && it->first <= count * 2) {
      p = it->second;
      count = it->first;
      pool.erase(it);
    } else
      check(cudaMalloc(&p, size_t(count) * 4));
    return {std::shared_ptr<void>(p, [this, count](void *a) { pool.emplace(count, a); }), n, d};
  }
  void put(const Tensor &a, const float *x) override {
    check(cudaMemcpy(a.ptr(), x, a.count() * 4, cudaMemcpyHostToDevice));
  }
  void get(const Tensor &a, float *x) override {
    check(cudaMemcpy(x, a.ptr(), a.count() * 4, cudaMemcpyDeviceToHost));
  }
  void mm(const Tensor &x, const Tensor &w, const Tensor &y, int offset) override {
    float one = 1, zero = 0;
    check(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, x.rows, x.cols, &one, w.ptr(),
                       CUDA_R_32F, x.cols, x.ptr(), CUDA_R_32F, x.cols, &zero,
                       (float *)y.ptr() + offset * y.cols, CUDA_R_32F, y.cols, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT));
  }
  void apply(int op, const Tensor &y, const Tensor &a, const Tensor &b, const Tensor &c, int p,
             int q, int r, int s) override {
    OpArgs args{op, a.count(), y.cols, p, q, r, s};
    point<<<(y.count() + 255) / 256, 256>>>(y.count(), (float *)y.ptr(), (float *)a.ptr(),
                                            (float *)b.ptr(), (float *)c.ptr(), args);
    check(cudaGetLastError());
  }
};
extern "C" Backend *nm9_cuda_backend() { return new Cuda(); }
} // namespace nm
