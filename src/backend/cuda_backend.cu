/**
 * CUDA / cuBLAS inference backend plugin for NM9 (libnm9_cuda.so).
 *
 * Uses specialized 2D and float4 CUDA kernels mirroring metal_kernels.metal,
 * fused biasSnake, shared bilinear lookup interpolation, and a lifetime-safe
 * size_t buffer pool.
 */
#include "backend/backend.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <map>
#include <mutex>
#include <string>

namespace nm {
namespace {

constexpr size_t kGpuPatchBudgetFloats = 16 * 1024 * 1024; // 64 MB for large cuBLAS GEMMs.

void checkCuda(cudaError_t err) {
  if (err != cudaSuccess) {
    throw GpuError(cudaGetErrorString(err));
  }
}

void checkCublas(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw GpuError("cuBLAS operation failed: " + std::to_string(int(status)));
  }
}

inline dim3 grid2D(int width, int height) {
  return dim3((width + 31) / 32, (height + 7) / 8);
}

inline int grid1D(int count) { return (count + 255) / 256; }

__global__ void extractPatchesF4(float4 *out, const float4 *input, int inRows, int inCols4,
                                 int outRows, int outCols4, int dilation, int stride,
                                 int firstPaddedRow) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= outCols4 || row >= outRows) return;
  const int tap = col / inCols4;
  const int col4 = col - tap * inCols4;
  const int inRow = row * stride + firstPaddedRow + tap * dilation;
  out[size_t(row) * outCols4 + col] =
      (inRow >= 0 && inRow < inRows) ? input[size_t(inRow) * inCols4 + col4] : make_float4(0, 0, 0, 0);
}

__global__ void extractPatchesScalar(float *out, const float *input, int inRows, int inCols,
                                     int outRows, int outCols, int dilation, int stride,
                                     int firstPaddedRow) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= outCols || row >= outRows) return;
  const int tap = col / inCols;
  const int inCol = col - tap * inCols;
  const int inRow = row * stride + firstPaddedRow + tap * dilation;
  out[size_t(row) * outCols + col] =
      (inRow >= 0 && inRow < inRows) ? input[size_t(inRow) * inCols + inCol] : 0.f;
}

__global__ void overlapAddBiasF4(float4 *out, const float4 *input, const float4 *bias, int inRows,
                                 int outRows, int cols4, int stride) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= cols4 || row >= outRows) return;
  const int shifted = row + stride / 2;
  const int frame = shifted / stride;
  const int phase = shifted - frame * stride;
  const int inRow = 2 * frame * stride + phase;
  float4 sum = bias[col];
  if (inRow < inRows) {
    const float4 a = input[size_t(inRow) * cols4 + col];
    sum.x += a.x; sum.y += a.y; sum.z += a.z; sum.w += a.w;
  }
  if (inRow >= stride) {
    const float4 b = input[size_t(inRow - stride) * cols4 + col];
    sum.x += b.x; sum.y += b.y; sum.z += b.z; sum.w += b.w;
  }
  out[size_t(row) * cols4 + col] = sum;
}

__global__ void snakeF4(float4 *out, const float4 *input, const float4 *alpha, const float4 *beta,
                        int rows, int cols4) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= cols4 || row >= rows) return;
  const size_t idx = size_t(row) * cols4 + col;
  const float4 x = input[idx];
  const float4 a = alpha[col];
  const float4 b = beta[col];
  const float vx = sinf(x.x * a.x), vy = sinf(x.y * a.y);
  const float vz = sinf(x.z * a.z), vw = sinf(x.w * a.w);
  out[idx] = make_float4(x.x + vx * vx * b.x, x.y + vy * vy * b.y,
                         x.z + vz * vz * b.z, x.w + vw * vw * b.w);
}

__global__ void biasSnakeF4(float4 *out, const float4 *input, const float4 *bias,
                            const float4 *alpha, const float4 *beta, int rows, int cols4) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= cols4 || row >= rows) return;
  const size_t idx = size_t(row) * cols4 + col;
  const float4 x = input[idx];
  const float4 bi = bias[col];
  const float4 a = alpha[col];
  const float4 b = beta[col];
  const float sx = x.x + bi.x, sy = x.y + bi.y, sz = x.z + bi.z, sw = x.w + bi.w;
  const float vx = sinf(sx * a.x), vy = sinf(sy * a.y);
  const float vz = sinf(sz * a.z), vw = sinf(sw * a.w);
  out[idx] = make_float4(sx + vx * vx * b.x, sy + vy * vy * b.y,
                         sz + vz * vz * b.z, sw + vw * vw * b.w);
}

__global__ void addF4(float4 *out, const float4 *lhs, const float4 *rhs, int count4) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count4) return;
  const float4 a = lhs[i], b = rhs[i];
  out[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

__global__ void addBiasF4(float4 *out, const float4 *input, const float4 *bias, int rows,
                          int cols4) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= cols4 || row >= rows) return;
  const size_t idx = size_t(row) * cols4 + col;
  const float4 x = input[idx], b = bias[col];
  out[idx] = make_float4(x.x + b.x, x.y + b.y, x.z + b.z, x.w + b.w);
}

__global__ void addBiasResidualF4(float4 *out, const float4 *input, const float4 *bias,
                                  const float4 *skip, int rows, int cols4) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= cols4 || row >= rows) return;
  const size_t idx = size_t(row) * cols4 + col;
  const float4 x = input[idx], b = bias[col], s = skip[idx];
  out[idx] = make_float4(x.x + b.x + s.x, x.y + b.y + s.y,
                         x.z + b.z + s.z, x.w + b.w + s.w);
}

__global__ void subtractBiasF4(float4 *out, const float4 *input, const float4 *bias, int rows,
                               int cols4) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= cols4 || row >= rows) return;
  const size_t idx = size_t(row) * cols4 + col;
  const float4 x = input[idx], b = bias[col];
  out[idx] = make_float4(x.x - b.x, x.y - b.y, x.z - b.z, x.w - b.w);
}

__global__ void lookupEncoderPairsKernel(float2 *out, const float2 *coords, const float *table,
                                         int rows) {
  const int pair = blockIdx.x * blockDim.x + threadIdx.x;
  const int row = blockIdx.y * blockDim.y + threadIdx.y;
  if (pair >= 64 || row >= rows) return;
  const size_t idx = size_t(row) * 64 + pair;
  const float2 c = coords[idx];
  const float x = fminf(fmaxf(c.x * 20.f + 48.f, 0.f), 96.f);
  const float y = fminf(fmaxf(c.y * 20.f + 48.f, 0.f), 96.f);
  int r = int(x), col = int(y);
  if (r == 96) --r;
  if (col == 96) --col;
  const float a = x - float(r), b = y - float(col);
  const float w00 = (1.f - a) * (1.f - b), w01 = (1.f - a) * b;
  const float w10 = a * (1.f - b), w11 = a * b;
  const float2 *grid = reinterpret_cast<const float2 *>(table + size_t(pair) * 97 * 97 * 2);
  const int j = r * 97 + col, k = j + 97;
  const float2 g00 = grid[j], g01 = grid[j + 1], g10 = grid[k], g11 = grid[k + 1];
  out[idx] = make_float2(w00 * g00.x + w01 * g01.x + w10 * g10.x + w11 * g11.x,
                         w00 * g00.y + w01 * g01.y + w10 * g10.y + w11 * g11.y);
}

__global__ void synthesizeWaveformKernel(float4 *out, const float2 *coords, const float *table,
                                         const float4 *base, int rows) {
  const int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows) return;
  float4 sum = base[row];
  const float2 *qRow = coords + size_t(row) * 32;
  for (int head = 0; head < 32; ++head) {
    const float2 c = qRow[head];
    const float x = fminf(fmaxf(c.x * 0.5f + 12.f, 0.f), 24.f);
    const float y = fminf(fmaxf(c.y * 0.5f + 12.f, 0.f), 24.f);
    int r = int(x), col = int(y);
    if (r == 24) --r;
    if (col == 24) --col;
    const float a = x - float(r), b = y - float(col);
    const float w00 = (1.f - a) * (1.f - b), w01 = (1.f - a) * b;
    const float w10 = a * (1.f - b), w11 = a * b;
    const float4 *grid = reinterpret_cast<const float4 *>(table + size_t(head) * 25 * 25 * 4);
    const int j = r * 25 + col, k = j + 25;
    const float4 g00 = grid[j], g01 = grid[j + 1], g10 = grid[k], g11 = grid[k + 1];
    sum.x += w00 * g00.x + w01 * g01.x + w10 * g10.x + w11 * g11.x;
    sum.y += w00 * g00.y + w01 * g01.y + w10 * g10.y + w11 * g11.y;
    sum.z += w00 * g00.z + w01 * g01.z + w10 * g10.z + w11 * g11.z;
    sum.w += w00 * g00.w + w01 * g01.w + w10 * g10.w + w11 * g11.w;
  }
  out[row] = sum;
}

__global__ void computeFrontEdgesKernel(float *out, const float *pcm, const float *weight,
                                        const float *bias, int pcmCount) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int side = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= 2816 || side >= 2) return;
  const int idx = side * 2816 + col;
  float sum = bias[idx];
  const float *src = pcm + size_t(side) * (pcmCount - 176);
  const float *wCol = weight + size_t(side * 176) * 2816 + col;
  for (int k = 0; k < 176; ++k) {
    sum += src[k] * wCol[size_t(k) * 2816];
  }
  out[idx] = sum;
}

__global__ void gatherBackEdgeInputKernel(float *out, const float *features, const float *waveform,
                                          int featCount, int waveCount) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  const int side = blockIdx.y * blockDim.y + threadIdx.y;
  if (k >= 1280 || side >= 2) return;
  const int idx = side * 1280 + k;
  if (k < 1024) {
    out[idx] = side ? features[featCount - 128 - (k / 128) * 128 + (k & 127)] : features[k];
  } else {
    const int wk = k - 1024;
    out[idx] = side ? waveform[waveCount - 2 - (wk / 2) * 2 + (wk & 1)] : waveform[wk];
  }
}

__global__ void computeBackEdgesKernel(float *out, const float *edgeInput, const float *weight,
                                       const float *bias) {
  const int col = blockIdx.x * blockDim.x + threadIdx.x;
  const int side = blockIdx.y * blockDim.y + threadIdx.y;
  if (col >= 192 || side >= 2) return;
  const int idx = side * 192 + col;
  float sum = bias[idx];
  const float *src = edgeInput + side * 1280;
  const float *wCol = weight + size_t(side * 1280) * 192 + col;
  for (int k = 0; k < 1280; ++k) {
    sum += src[k] * wCol[size_t(k) * 192];
  }
  out[idx] = sum;
}

__global__ void applyEdgeCorrectionsKernel(float *out, const float *input, const float *edges,
                                           int total, int edgeElements, int reverseTailPairs) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  if (i < edgeElements) {
    out[i] = input[i] + edges[i];
    return;
  }
  if (i < total - edgeElements) {
    out[i] = input[i];
    return;
  }
  const int idx = i - total + edgeElements;
  const int edgeIdx =
      edgeElements + (reverseTailPairs ? edgeElements - 2 - (idx / 2) * 2 + (idx & 1) : idx);
  out[i] = input[i] + edges[edgeIdx];
}

struct CudaBufferPool {
  std::mutex mutex;
  std::multimap<size_t, void *> freeBuffers;

  ~CudaBufferPool() {
    for (auto &[_, ptr] : freeBuffers) {
      cudaFree(ptr);
    }
  }

  std::pair<void *, size_t> acquire(size_t count) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = freeBuffers.lower_bound(count);
    if (it != freeBuffers.end() && it->first <= count * 2) {
      void *ptr = it->second;
      const size_t cap = it->first;
      freeBuffers.erase(it);
      return {ptr, cap};
    }
    void *ptr = nullptr;
    checkCuda(cudaMalloc(&ptr, count * sizeof(float)));
    return {ptr, count};
  }

  void release(size_t capacity, void *ptr) {
    std::lock_guard<std::mutex> lock(mutex);
    freeBuffers.emplace(capacity, ptr);
  }
};

class CudaBackend final : public Backend {
  cublasHandle_t handle_{};
  std::string label_;
  std::shared_ptr<CudaBufferPool> pool_ = std::make_shared<CudaBufferPool>();

public:
  CudaBackend() {
    int deviceCount = 0;
    checkCuda(cudaGetDeviceCount(&deviceCount));
    int chosen = -1;
    size_t bestFree = 0;
    for (int i = 0; i < deviceCount; ++i) {
      cudaDeviceProp prop{};
      if (cudaGetDeviceProperties(&prop, i) != cudaSuccess ||
          prop.computeMode == cudaComputeModeProhibited) {
        continue;
      }
      if (cudaSetDevice(i) != cudaSuccess) {
        continue;
      }
      size_t freeBytes = 0;
      size_t totalBytes = 0;
      if (cudaMemGetInfo(&freeBytes, &totalBytes) == cudaSuccess && freeBytes > bestFree) {
        chosen = i;
        bestFree = freeBytes;
        label_ = prop.name;
      }
    }
    if (chosen < 0) {
      throw GpuError("No CUDA device");
    }
    checkCuda(cudaSetDevice(chosen));
    checkCublas(cublasCreate(&handle_));
  }

  ~CudaBackend() override { cublasDestroy(handle_); }

  Device type() const override { return Device::GPU; }
  std::string name() const override { return "CUDA / " + label_; }
  size_t preferredPatchFloats() const override { return kGpuPatchBudgetFloats; }

  Tensor alloc(int rows, int cols) override {
    const size_t count = size_t(rows) * size_t(cols);
    const std::pair<void *, size_t> acquired = pool_->acquire(count);
    void *ptr = acquired.first;
    const size_t capacity = acquired.second;
    auto poolRef = pool_;
    return {std::shared_ptr<void>(ptr,
                                  [poolRef, capacity](void *raw) { poolRef->release(capacity, raw); }),
            rows, cols};
  }

  void upload(const Tensor &dst, const float *src) override {
    checkCuda(cudaMemcpy(dst.ptr(), src, size_t(dst.count()) * sizeof(float),
                         cudaMemcpyHostToDevice));
  }

  void download(const Tensor &src, float *dst) override {
    checkCuda(cudaMemcpy(dst, src.ptr(), size_t(src.count()) * sizeof(float),
                         cudaMemcpyDeviceToHost));
  }

  void matmul(const Tensor &input, const Tensor &weight, const Tensor &output,
              int rowOffset) override {
    const float one = 1.f;
    const float zero = 0.f;
    checkCublas(cublasGemmEx(
        handle_, CUBLAS_OP_T, CUBLAS_OP_N, weight.rows, input.rows, input.cols, &one, weight.ptr(),
        CUDA_R_32F, input.cols, input.ptr(), CUDA_R_32F, input.cols, &zero,
        static_cast<float *>(output.ptr()) + size_t(rowOffset) * output.cols, CUDA_R_32F,
        output.cols, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  }

  void extractPatches(const Tensor &input, const Tensor &output, int dilation, int stride,
                      int firstPaddedRow) override {
    const dim3 block(32, 8);
    if (input.cols % 4 == 0 && output.cols % 4 == 0) {
      extractPatchesF4<<<grid2D(output.cols / 4, output.rows), block>>>(
          static_cast<float4 *>(output.ptr()), static_cast<const float4 *>(input.ptr()), input.rows,
          input.cols / 4, output.rows, output.cols / 4, dilation, stride, firstPaddedRow);
    } else {
      extractPatchesScalar<<<grid2D(output.cols, output.rows), block>>>(
          static_cast<float *>(output.ptr()), static_cast<const float *>(input.ptr()), input.rows,
          input.cols, output.rows, output.cols, dilation, stride, firstPaddedRow);
    }
    checkCuda(cudaGetLastError());
  }

  void overlapAddBias(const Tensor &input, const Tensor &bias, const Tensor &output,
                      int stride) override {
    const int cols4 = output.cols / 4;
    // Transposed Conv1d output packs 2*stride output rows into each input row.
    const int inRows = input.count() / output.cols;
    overlapAddBiasF4<<<grid2D(cols4, output.rows), dim3(32, 8)>>>(
        static_cast<float4 *>(output.ptr()), static_cast<const float4 *>(input.ptr()),
        static_cast<const float4 *>(bias.ptr()), inRows, output.rows, cols4, stride);
    checkCuda(cudaGetLastError());
  }

  void snake(const Tensor &input, const Tensor &alpha, const Tensor &beta,
             const Tensor &output) override {
    const int cols4 = output.cols / 4;
    snakeF4<<<grid2D(cols4, output.rows), dim3(32, 8)>>>(
        static_cast<float4 *>(output.ptr()), static_cast<const float4 *>(input.ptr()),
        static_cast<const float4 *>(alpha.ptr()), static_cast<const float4 *>(beta.ptr()),
        output.rows, cols4);
    checkCuda(cudaGetLastError());
  }

  void biasSnake(const Tensor &input, const Tensor &bias, const Tensor &alpha, const Tensor &beta,
                 const Tensor &output) override {
    const int cols4 = output.cols / 4;
    biasSnakeF4<<<grid2D(cols4, output.rows), dim3(32, 8)>>>(
        static_cast<float4 *>(output.ptr()), static_cast<const float4 *>(input.ptr()),
        static_cast<const float4 *>(bias.ptr()), static_cast<const float4 *>(alpha.ptr()),
        static_cast<const float4 *>(beta.ptr()), output.rows, cols4);
    checkCuda(cudaGetLastError());
  }

  void add(const Tensor &lhs, const Tensor &rhs, const Tensor &output) override {
    const int count4 = output.count() / 4;
    addF4<<<grid1D(count4), 256>>>(static_cast<float4 *>(output.ptr()),
                                   static_cast<const float4 *>(lhs.ptr()),
                                   static_cast<const float4 *>(rhs.ptr()), count4);
    checkCuda(cudaGetLastError());
  }

  void addBias(const Tensor &input, const Tensor &bias, const Tensor &output) override {
    const int cols4 = output.cols / 4;
    addBiasF4<<<grid2D(cols4, output.rows), dim3(32, 8)>>>(
        static_cast<float4 *>(output.ptr()), static_cast<const float4 *>(input.ptr()),
        static_cast<const float4 *>(bias.ptr()), output.rows, cols4);
    checkCuda(cudaGetLastError());
  }

  void addBiasResidual(const Tensor &input, const Tensor &bias, const Tensor &skip,
                       const Tensor &output) override {
    const int cols4 = output.cols / 4;
    addBiasResidualF4<<<grid2D(cols4, output.rows), dim3(32, 8)>>>(
        static_cast<float4 *>(output.ptr()), static_cast<const float4 *>(input.ptr()),
        static_cast<const float4 *>(bias.ptr()), static_cast<const float4 *>(skip.ptr()),
        output.rows, cols4);
    checkCuda(cudaGetLastError());
  }

  void subtractBias(const Tensor &input, const Tensor &bias, const Tensor &output) override {
    const int cols4 = output.cols / 4;
    subtractBiasF4<<<grid2D(cols4, output.rows), dim3(32, 8)>>>(
        static_cast<float4 *>(output.ptr()), static_cast<const float4 *>(input.ptr()),
        static_cast<const float4 *>(bias.ptr()), output.rows, cols4);
    checkCuda(cudaGetLastError());
  }

  void lookupEncoderPairs(const Tensor &coords, const Tensor &table,
                          const Tensor &output) override {
    lookupEncoderPairsKernel<<<grid2D(64, output.rows), dim3(32, 8)>>>(
        static_cast<float2 *>(output.ptr()), static_cast<const float2 *>(coords.ptr()),
        static_cast<const float *>(table.ptr()), output.rows);
    checkCuda(cudaGetLastError());
  }

  void synthesizeWaveform(const Tensor &coords, const Tensor &table, const Tensor &base,
                          const Tensor &output) override {
    synthesizeWaveformKernel<<<grid1D(output.rows), 256>>>(
        static_cast<float4 *>(output.ptr()), static_cast<const float2 *>(coords.ptr()),
        static_cast<const float *>(table.ptr()), static_cast<const float4 *>(base.ptr()),
        output.rows);
    checkCuda(cudaGetLastError());
  }

  void computeFrontEdges(const Tensor &pcm, const Tensor &weight, const Tensor &bias,
                         const Tensor &output) override {
    computeFrontEdgesKernel<<<grid2D(2816, 2), dim3(32, 2)>>>(
        static_cast<float *>(output.ptr()), static_cast<const float *>(pcm.ptr()),
        static_cast<const float *>(weight.ptr()), static_cast<const float *>(bias.ptr()),
        pcm.count());
    checkCuda(cudaGetLastError());
  }

  void gatherBackEdgeInput(const Tensor &features, const Tensor &waveform,
                           const Tensor &output) override {
    gatherBackEdgeInputKernel<<<grid2D(1280, 2), dim3(32, 2)>>>(
        static_cast<float *>(output.ptr()), static_cast<const float *>(features.ptr()),
        static_cast<const float *>(waveform.ptr()), features.count(), waveform.count());
    checkCuda(cudaGetLastError());
  }

  void computeBackEdges(const Tensor &edgeInput, const Tensor &weight, const Tensor &bias,
                        const Tensor &output) override {
    computeBackEdgesKernel<<<grid2D(192, 2), dim3(32, 2)>>>(
        static_cast<float *>(output.ptr()), static_cast<const float *>(edgeInput.ptr()),
        static_cast<const float *>(weight.ptr()), static_cast<const float *>(bias.ptr()));
    checkCuda(cudaGetLastError());
  }

  void applyEdgeCorrections(const Tensor &input, const Tensor &edges, const Tensor &output,
                            int edgeElements, bool reverseTailPairs) override {
    const int total = input.count();
    applyEdgeCorrectionsKernel<<<grid1D(total), 256>>>(
        static_cast<float *>(output.ptr()), static_cast<const float *>(input.ptr()),
        static_cast<const float *>(edges.ptr()), total, edgeElements, reverseTailPairs ? 1 : 0);
    checkCuda(cudaGetLastError());
  }
};

} // namespace

extern "C" Backend *nm9_cuda_backend() { return new CudaBackend(); }

} // namespace nm
