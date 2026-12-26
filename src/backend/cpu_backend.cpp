/**
 * Pooled CPU inference backend for NM9.
 *
 * Optimizations over the original scalar switch loop:
 *  - Lifetime-safe buffer pooling removes repeated OS mmap/page-fault churn.
 *  - L2/L3-friendly im2col chunk size (2M floats = 8 MB).
 *  - Dedicated zero-modulo row kernels with Accelerate vDSP (macOS) or OpenMP
 *    SIMD loops (Linux/Windows), including fused biasSnake.
 *  - Shared coordinate interpolation across stereo pairs (encoder) and all
 *    four output channels (decoder).
 */
#include "backend/backend.h"

#include "core/constants.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>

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

constexpr size_t kCpuPatchBudgetFloats = 2 * 1024 * 1024; // 8 MB stays L3-resident.
constexpr int kMinParallelElements = 32768;

int computeCpuBudget() {
  int available = int(std::max(1u, std::thread::hardware_concurrency()));
#ifdef __linux__
  cpu_set_t affinity;
  if (sched_getaffinity(0, sizeof(affinity), &affinity) == 0) {
    available = CPU_COUNT(&affinity);
  }
#endif
  // Leave roughly one quarter of logical cores free for OS and FFmpeg pipes.
  int threads = std::max(1, available * 3 / 4);
#ifdef _OPENMP
  threads = std::min(threads, omp_get_max_threads());
#if _OPENMP >= 200805
  threads = std::min(threads, omp_get_thread_limit());
#endif
#endif
#ifdef __APPLE__
  const char *limit = std::getenv("VECLIB_MAXIMUM_THREADS");
#else
  const char *limit = std::getenv("OPENBLAS_NUM_THREADS");
#endif
  if (limit) {
    const long requested = std::strtol(limit, nullptr, 10);
    if (requested > 0 && requested < threads) {
      threads = int(requested);
    }
  }
  return threads;
}

struct CpuBufferPool {
  std::mutex mutex;
  std::multimap<size_t, float *> freeBuffers;

  ~CpuBufferPool() {
    for (auto &[_, ptr] : freeBuffers) {
      delete[] ptr;
    }
  }

  float *acquire(size_t floatCount) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = freeBuffers.lower_bound(floatCount);
    if (it != freeBuffers.end() && it->first <= floatCount * 2) {
      float *ptr = it->second;
      freeBuffers.erase(it);
      return ptr;
    }
    return new float[floatCount];
  }

  void release(size_t floatCount, float *ptr) {
    std::lock_guard<std::mutex> lock(mutex);
    freeBuffers.emplace(floatCount, ptr);
  }
};

// Compute clamped bilinear lookup coordinates and weights once per query pair.
struct BilinearCoords {
  int offset00 = 0;
  int offset10 = 0;
  float w00 = 0.f;
  float w01 = 0.f;
  float w10 = 0.f;
  float w11 = 0.f;
};

inline BilinearCoords makeBilinear(int gridSize, int channelStride, float rawX, float rawY) {
  const float maxCoord = float(gridSize - 1);
  const float x = std::fmin(std::fmax(rawX, 0.f), maxCoord);
  const float y = std::fmin(std::fmax(rawY, 0.f), maxCoord);
  int r = int(x);
  int c = int(y);
  if (r == gridSize - 1) {
    --r;
  }
  if (c == gridSize - 1) {
    --c;
  }
  const float a = x - float(r);
  const float b = y - float(c);
  const int base = (r * gridSize + c) * channelStride;
  return {base,          base + gridSize * channelStride,
          (1.f - a) * (1.f - b), (1.f - a) * b,
          a * (1.f - b), a * b};
}

class CpuBackend final : public Backend {
  int threads_ = computeCpuBudget();
  std::shared_ptr<CpuBufferPool> pool_ = std::make_shared<CpuBufferPool>();

#if !defined(__APPLE__) && !defined(_WIN32)
  using SgemmFn = void (*)(int, int, int, int, int, int, float, const float *, int, const float *,
                           int, float, float *, int);
  SgemmFn sgemm_ = nullptr;
#endif

  // Partition work by complete rows so each thread writes a disjoint range.
  template <class Fn> void parallelRows(int rowCount, int colCount, Fn fn) const {
    const int total = rowCount * colCount;
    const int jobs = std::min({threads_, rowCount, total / kMinParallelElements});
    if (jobs <= 1) {
      fn(0, rowCount);
      return;
    }
    auto runJob = [&](int jobIdx) {
      const int begin = rowCount * jobIdx / jobs;
      const int end = rowCount * (jobIdx + 1) / jobs;
      fn(begin, end);
    };
#ifdef __APPLE__
    dispatch_apply_f(size_t(jobs), DISPATCH_APPLY_AUTO, &runJob,
                     [](void *ctx, size_t idx) { (*static_cast<decltype(runJob) *>(ctx))(int(idx)); });
#else
#pragma omp parallel for num_threads(jobs)
    for (int i = 0; i < jobs; ++i) {
      runJob(i);
    }
#endif
  }

public:
  CpuBackend() {
#ifdef __APPLE__
    setenv("VECLIB_MAXIMUM_THREADS", std::to_string(threads_).c_str(), 1);
#elif defined(_WIN32)
#ifdef _OPENMP
    omp_set_num_threads(threads_);
#else
    threads_ = 1;
#endif
#else
    setenv("OPENBLAS_NUM_THREADS", std::to_string(threads_).c_str(), 1);
    static void *blasHandle = dlopen("libopenblas.so.0", RTLD_LAZY | RTLD_LOCAL);
    if (blasHandle) {
      sgemm_ = reinterpret_cast<SgemmFn>(dlsym(blasHandle, "cblas_sgemm"));
      if (auto setThreads =
              reinterpret_cast<void (*)(int)>(dlsym(blasHandle, "openblas_set_num_threads"))) {
        setThreads(threads_);
      }
    }
#ifdef _OPENMP
    omp_set_num_threads(threads_);
#else
    if (!sgemm_) {
      threads_ = 1;
    } else if (auto getThreads =
                   reinterpret_cast<int (*)()>(dlsym(blasHandle, "openblas_get_num_threads"))) {
      threads_ = std::max(1, getThreads());
    }
#endif
#endif
  }

  Device type() const override { return Device::CPU; }
  std::string name() const override { return "CPU-" + std::to_string(threads_); }
  size_t preferredPatchFloats() const override { return kCpuPatchBudgetFloats; }

  Tensor alloc(int rows, int cols) override {
    const size_t count = size_t(rows) * size_t(cols);
    float *raw = pool_->acquire(count);
    auto poolRef = pool_;
    return {std::shared_ptr<void>(raw, [poolRef, count](void *ptr) {
              poolRef->release(count, static_cast<float *>(ptr));
            }),
            rows, cols};
  }

  void upload(const Tensor &dst, const float *src) override {
    std::memcpy(dst.ptr(), src, size_t(dst.count()) * sizeof(float));
  }

  void download(const Tensor &src, float *dst) override {
    std::memcpy(dst, src.ptr(), size_t(src.count()) * sizeof(float));
  }

  void matmul(const Tensor &input, const Tensor &weight, const Tensor &output,
              int rowOffset) override {
    const int m = input.rows;
    const int n = weight.rows;
    const int k = input.cols;
    const auto *x = static_cast<const float *>(input.ptr());
    const auto *w = static_cast<const float *>(weight.ptr());
    auto *out = static_cast<float *>(output.ptr()) + size_t(rowOffset) * size_t(n);
#ifdef __APPLE__
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, 1.f, x, k, w, k, 0.f, out, n);
#else
#ifndef _WIN32
    if (sgemm_) {
      // CblasRowMajor=101, CblasNoTrans=111, CblasTrans=112.
      sgemm_(101, 111, 112, m, n, k, 1.f, x, k, w, k, 0.f, out, n);
      return;
    }
#endif
    // Dependency-free tiled GEMM fallback with panel transpose for contiguous loads.
#pragma omp parallel for
    for (int j = 0; j < n; j += 64) {
      const int span = std::min(64, n - j);
      for (int l = 0; l < k; l += 128) {
        float panel[128][64];
        const int width = std::min(128, k - l);
        for (int z = 0; z < width; ++z) {
          for (int h = 0; h < span; ++h) {
            panel[z][h] = w[(j + h) * k + l + z];
          }
        }
        for (int i = 0; i < m; ++i) {
          float *row = out + i * n + j;
          if (!l) {
            std::fill_n(row, span, 0.f);
          }
          for (int z = 0; z < width; ++z) {
            const float v = x[i * k + l + z];
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
            for (int h = 0; h < span; ++h) {
              row[h] += v * panel[z][h];
            }
          }
        }
      }
    }
#endif
  }

  void extractPatches(const Tensor &input, const Tensor &output, int dilation, int stride,
                      int firstPaddedRow) override {
    const int inCols = input.cols;
    const int taps = output.cols / inCols;
    const auto *src = static_cast<const float *>(input.ptr());
    auto *dst = static_cast<float *>(output.ptr());
    parallelRows(output.rows, output.cols, [&](int begin, int end) {
      for (int row = begin; row < end; ++row) {
        float *outRow = dst + size_t(row) * output.cols;
        const int base = row * stride + firstPaddedRow;
        for (int tap = 0; tap < taps; ++tap) {
          const int inRow = base + tap * dilation;
          float *slot = outRow + size_t(tap) * inCols;
          if (inRow >= 0 && inRow < input.rows) {
            std::memcpy(slot, src + size_t(inRow) * inCols, size_t(inCols) * sizeof(float));
          } else {
            std::fill_n(slot, inCols, 0.f);
          }
        }
      }
    });
  }

  void overlapAddBias(const Tensor &input, const Tensor &bias, const Tensor &output,
                      int stride) override {
    const int cols = output.cols;
    // Transposed Conv1d output packs 2*stride output rows into each input row.
    const int inRows = input.count() / cols;
    const int halfStride = stride / 2;
    const auto *src = static_cast<const float *>(input.ptr());
    const auto *b = static_cast<const float *>(bias.ptr());
    auto *dst = static_cast<float *>(output.ptr());
    parallelRows(output.rows, cols, [&](int begin, int end) {
      for (int row = begin; row < end; ++row) {
        const int shifted = row + halfStride;
        const int frame = shifted / stride;
        const int phase = shifted % stride;
        const int inRow = 2 * frame * stride + phase;
        const float *a0 = (inRow < inRows) ? src + size_t(inRow) * cols : nullptr;
        const float *a1 = (inRow >= stride) ? src + size_t(inRow - stride) * cols : nullptr;
        float *outRow = dst + size_t(row) * cols;
#ifdef __APPLE__
        if (a0 && a1) {
          vDSP_vadd(a0, 1, a1, 1, outRow, 1, vDSP_Length(cols));
          vDSP_vadd(outRow, 1, b, 1, outRow, 1, vDSP_Length(cols));
        } else if (a0) {
          vDSP_vadd(a0, 1, b, 1, outRow, 1, vDSP_Length(cols));
        } else if (a1) {
          vDSP_vadd(a1, 1, b, 1, outRow, 1, vDSP_Length(cols));
        } else {
          std::memcpy(outRow, b, size_t(cols) * sizeof(float));
        }
#else
        for (int c = 0; c < cols; ++c) {
          outRow[c] = (a0 ? a0[c] : 0.f) + (a1 ? a1[c] : 0.f) + b[c];
        }
#endif
      }
    });
  }

  void snake(const Tensor &input, const Tensor &alpha, const Tensor &beta,
             const Tensor &output) override {
    const int cols = output.cols;
    const auto *x = static_cast<const float *>(input.ptr());
    const auto *a = static_cast<const float *>(alpha.ptr());
    const auto *b = static_cast<const float *>(beta.ptr());
    auto *dst = static_cast<float *>(output.ptr());
    parallelRows(output.rows, cols, [&](int begin, int end) {
#ifdef __APPLE__
      const size_t first = size_t(begin) * cols;
      const int total = (end - begin) * cols;
      for (int row = begin; row < end; ++row) {
        const size_t off = size_t(row) * cols;
        vDSP_vmul(x + off, 1, a, 1, dst + off, 1, vDSP_Length(cols));
      }
      vvsinf(dst + first, dst + first, &total);
      vDSP_vsq(dst + first, 1, dst + first, 1, vDSP_Length(total));
      for (int row = begin; row < end; ++row) {
        const size_t off = size_t(row) * cols;
        vDSP_vma(dst + off, 1, b, 1, x + off, 1, dst + off, 1, vDSP_Length(cols));
      }
#else
      for (int row = begin; row < end; ++row) {
        const float *inRow = x + size_t(row) * cols;
        float *outRow = dst + size_t(row) * cols;
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
        for (int c = 0; c < cols; ++c) {
          const float v = std::sin(inRow[c] * a[c]);
          outRow[c] = inRow[c] + v * v * b[c];
        }
      }
#endif
    });
  }

  void biasSnake(const Tensor &input, const Tensor &bias, const Tensor &alpha, const Tensor &beta,
                 const Tensor &output) override {
    const int cols = output.cols;
    const auto *x = static_cast<const float *>(input.ptr());
    const auto *biasPtr = static_cast<const float *>(bias.ptr());
    const auto *a = static_cast<const float *>(alpha.ptr());
    const auto *b = static_cast<const float *>(beta.ptr());
    auto *dst = static_cast<float *>(output.ptr());
    parallelRows(output.rows, cols, [&](int begin, int end) {
#ifdef __APPLE__
      Vec shifted(static_cast<size_t>(cols));
      Vec wave(static_cast<size_t>(cols));
      for (int row = begin; row < end; ++row) {
        const size_t off = size_t(row) * cols;
        vDSP_vadd(x + off, 1, biasPtr, 1, shifted.data(), 1, vDSP_Length(cols));
        vDSP_vmul(shifted.data(), 1, a, 1, wave.data(), 1, vDSP_Length(cols));
        vvsinf(wave.data(), wave.data(), &cols);
        vDSP_vsq(wave.data(), 1, wave.data(), 1, vDSP_Length(cols));
        vDSP_vma(wave.data(), 1, b, 1, shifted.data(), 1, dst + off, 1, vDSP_Length(cols));
      }
#else
      for (int row = begin; row < end; ++row) {
        const float *inRow = x + size_t(row) * cols;
        float *outRow = dst + size_t(row) * cols;
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
        for (int c = 0; c < cols; ++c) {
          const float s = inRow[c] + biasPtr[c];
          const float v = std::sin(s * a[c]);
          outRow[c] = s + v * v * b[c];
        }
      }
#endif
    });
  }

  void add(const Tensor &lhs, const Tensor &rhs, const Tensor &output) override {
    const int cols = output.cols;
    const auto *a = static_cast<const float *>(lhs.ptr());
    const auto *b = static_cast<const float *>(rhs.ptr());
    auto *dst = static_cast<float *>(output.ptr());
    parallelRows(output.rows, cols, [&](int begin, int end) {
      const size_t first = size_t(begin) * cols;
      const size_t count = size_t(end - begin) * cols;
#ifdef __APPLE__
      vDSP_vadd(a + first, 1, b + first, 1, dst + first, 1, vDSP_Length(count));
#else
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
      for (size_t i = first; i < first + count; ++i) {
        dst[i] = a[i] + b[i];
      }
#endif
    });
  }

  void addBias(const Tensor &input, const Tensor &bias, const Tensor &output) override {
    const int cols = output.cols;
    const auto *x = static_cast<const float *>(input.ptr());
    const auto *b = static_cast<const float *>(bias.ptr());
    auto *dst = static_cast<float *>(output.ptr());
    parallelRows(output.rows, cols, [&](int begin, int end) {
      for (int row = begin; row < end; ++row) {
        const size_t off = size_t(row) * cols;
#ifdef __APPLE__
        vDSP_vadd(x + off, 1, b, 1, dst + off, 1, vDSP_Length(cols));
#else
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
        for (int c = 0; c < cols; ++c) {
          dst[off + c] = x[off + c] + b[c];
        }
#endif
      }
    });
  }

  void addBiasResidual(const Tensor &input, const Tensor &bias, const Tensor &skip,
                       const Tensor &output) override {
    const int cols = output.cols;
    const auto *x = static_cast<const float *>(input.ptr());
    const auto *b = static_cast<const float *>(bias.ptr());
    const auto *s = static_cast<const float *>(skip.ptr());
    auto *dst = static_cast<float *>(output.ptr());
    parallelRows(output.rows, cols, [&](int begin, int end) {
      for (int row = begin; row < end; ++row) {
        const size_t off = size_t(row) * cols;
#ifdef __APPLE__
        vDSP_vadd(x + off, 1, b, 1, dst + off, 1, vDSP_Length(cols));
        vDSP_vadd(dst + off, 1, s + off, 1, dst + off, 1, vDSP_Length(cols));
#else
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
        for (int c = 0; c < cols; ++c) {
          dst[off + c] = x[off + c] + b[c] + s[off + c];
        }
#endif
      }
    });
  }

  void subtractBias(const Tensor &input, const Tensor &bias, const Tensor &output) override {
    const int cols = output.cols;
    const auto *x = static_cast<const float *>(input.ptr());
    const auto *b = static_cast<const float *>(bias.ptr());
    auto *dst = static_cast<float *>(output.ptr());
    parallelRows(output.rows, cols, [&](int begin, int end) {
      for (int row = begin; row < end; ++row) {
        const size_t off = size_t(row) * cols;
#ifdef __APPLE__
        // Note: vDSP_vsub computes C = A - B with subtrahend B passed first.
        vDSP_vsub(b, 1, x + off, 1, dst + off, 1, vDSP_Length(cols));
#else
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
        for (int c = 0; c < cols; ++c) {
          dst[off + c] = x[off + c] - b[c];
        }
#endif
      }
    });
  }

  void lookupEncoderPairs(const Tensor &coords, const Tensor &table,
                          const Tensor &output) override {
    constexpr int kPairStride = kEncoderLookupGridSize * kEncoderLookupGridSize * 2;
    const auto *q = static_cast<const float *>(coords.ptr());
    const auto *bank = static_cast<const float *>(table.ptr());
    auto *dst = static_cast<float *>(output.ptr());
    parallelRows(output.rows, output.cols, [&](int begin, int end) {
      for (int row = begin; row < end; ++row) {
        const float *qRow = q + size_t(row) * kEncoderFeatureDim;
        float *outRow = dst + size_t(row) * kEncoderFeatureDim;
        for (int pair = 0; pair < kEncoderLookupPairs; ++pair) {
          const BilinearCoords bc =
              makeBilinear(kEncoderLookupGridSize, 2, qRow[2 * pair] * 20.f + 48.f,
                           qRow[2 * pair + 1] * 20.f + 48.f);
          const float *grid = bank + size_t(pair) * kPairStride;
          const float *g00 = grid + bc.offset00;
          const float *g10 = grid + bc.offset10;
          outRow[2 * pair] =
              bc.w00 * g00[0] + bc.w01 * g00[2] + bc.w10 * g10[0] + bc.w11 * g10[2];
          outRow[2 * pair + 1] =
              bc.w00 * g00[1] + bc.w01 * g00[3] + bc.w10 * g10[1] + bc.w11 * g10[3];
        }
      }
    });
  }

  void synthesizeWaveform(const Tensor &coords, const Tensor &table, const Tensor &base,
                          const Tensor &output) override {
    constexpr int kHeadStride = kDecoderLookupGridSize * kDecoderLookupGridSize * 4;
    const auto *q = static_cast<const float *>(coords.ptr());
    const auto *bank = static_cast<const float *>(table.ptr());
    const auto *b = static_cast<const float *>(base.ptr());
    auto *dst = static_cast<float *>(output.ptr());
    parallelRows(output.rows, 4, [&](int begin, int end) {
      for (int row = begin; row < end; ++row) {
        const float *qRow = q + size_t(row) * kLatentChannels;
        const float *bRow = b + size_t(row) * 4;
        float s0 = bRow[0];
        float s1 = bRow[1];
        float s2 = bRow[2];
        float s3 = bRow[3];
        for (int head = 0; head < kDecoderLookupHeads; ++head) {
          const BilinearCoords bc =
              makeBilinear(kDecoderLookupGridSize, 4, qRow[2 * head] * 0.5f + 12.f,
                           qRow[2 * head + 1] * 0.5f + 12.f);
          const float *grid = bank + size_t(head) * kHeadStride;
          const float *g00 = grid + bc.offset00;
          const float *g10 = grid + bc.offset10;
          s0 += bc.w00 * g00[0] + bc.w01 * g00[4] + bc.w10 * g10[0] + bc.w11 * g10[4];
          s1 += bc.w00 * g00[1] + bc.w01 * g00[5] + bc.w10 * g10[1] + bc.w11 * g10[5];
          s2 += bc.w00 * g00[2] + bc.w01 * g00[6] + bc.w10 * g10[2] + bc.w11 * g10[6];
          s3 += bc.w00 * g00[3] + bc.w01 * g00[7] + bc.w10 * g10[3] + bc.w11 * g10[7];
        }
        float *outRow = dst + size_t(row) * 4;
        outRow[0] = s0;
        outRow[1] = s1;
        outRow[2] = s2;
        outRow[3] = s3;
      }
    });
  }

  void computeFrontEdges(const Tensor &pcm, const Tensor &weight, const Tensor &bias,
                         const Tensor &output) override {
    const int pcmCount = pcm.count();
    const auto *x = static_cast<const float *>(pcm.ptr());
    const auto *w = static_cast<const float *>(weight.ptr());
    const auto *b = static_cast<const float *>(bias.ptr());
    auto *dst = static_cast<float *>(output.ptr());
    for (int side = 0; side < 2; ++side) {
      const float *src = x + size_t(side) * (pcmCount - kEncoderEdgeInputFloats);
      float *out = dst + size_t(side) * kEncoderEdgeOutputFloats;
      std::memcpy(out, b + size_t(side) * kEncoderEdgeOutputFloats,
                  kEncoderEdgeOutputFloats * sizeof(float));
      for (int k = 0; k < kEncoderEdgeInputFloats; ++k) {
        const float coeff = src[k];
        const float *wRow =
            w + size_t(side * kEncoderEdgeInputFloats + k) * kEncoderEdgeOutputFloats;
        for (int c = 0; c < kEncoderEdgeOutputFloats; ++c) {
          out[c] += coeff * wRow[c];
        }
      }
    }
  }

  void gatherBackEdgeInput(const Tensor &features, const Tensor &waveform,
                           const Tensor &output) override {
    const int featCount = features.count();
    const int waveCount = waveform.count();
    const auto *h = static_cast<const float *>(features.ptr());
    const auto *y = static_cast<const float *>(waveform.ptr());
    auto *dst = static_cast<float *>(output.ptr());
    for (int side = 0; side < 2; ++side) {
      float *out = dst + size_t(side) * kDecoderBackEdgeInputFloats;
      for (int k = 0; k < 1024; ++k) {
        out[k] = side ? h[featCount - 128 - (k / 128) * 128 + (k % 128)] : h[k];
      }
      for (int k = 0; k < 256; ++k) {
        out[1024 + k] = side ? y[waveCount - 2 - (k / 2) * 2 + (k % 2)] : y[k];
      }
    }
  }

  void computeBackEdges(const Tensor &edgeInput, const Tensor &weight, const Tensor &bias,
                        const Tensor &output) override {
    const auto *x = static_cast<const float *>(edgeInput.ptr());
    const auto *w = static_cast<const float *>(weight.ptr());
    const auto *b = static_cast<const float *>(bias.ptr());
    auto *dst = static_cast<float *>(output.ptr());
    for (int side = 0; side < 2; ++side) {
      const float *src = x + size_t(side) * kDecoderBackEdgeInputFloats;
      float *out = dst + size_t(side) * kDecoderBackEdgeOutputFloats;
      std::memcpy(out, b + size_t(side) * kDecoderBackEdgeOutputFloats,
                  kDecoderBackEdgeOutputFloats * sizeof(float));
      for (int k = 0; k < kDecoderBackEdgeInputFloats; ++k) {
        const float coeff = src[k];
        const float *wRow =
            w + size_t(side * kDecoderBackEdgeInputFloats + k) * kDecoderBackEdgeOutputFloats;
        for (int c = 0; c < kDecoderBackEdgeOutputFloats; ++c) {
          out[c] += coeff * wRow[c];
        }
      }
    }
  }

  void applyEdgeCorrections(const Tensor &input, const Tensor &edges, const Tensor &output,
                            int edgeElements, bool reverseTailPairs) override {
    const int total = input.count();
    const auto *x = static_cast<const float *>(input.ptr());
    const auto *e = static_cast<const float *>(edges.ptr());
    auto *dst = static_cast<float *>(output.ptr());
    if (total > 2 * edgeElements) {
      std::memcpy(dst + edgeElements, x + edgeElements,
                  size_t(total - 2 * edgeElements) * sizeof(float));
    }
    for (int i = 0; i < std::min(edgeElements, total); ++i) {
      dst[i] = x[i] + e[i];
    }
    for (int i = std::max(edgeElements, total - edgeElements); i < total; ++i) {
      const int idx = i - total + edgeElements;
      const int edgeIdx =
          edgeElements + (reverseTailPairs ? edgeElements - 2 - (idx / 2) * 2 + (idx % 2) : idx);
      dst[i] = x[i] + e[edgeIdx];
    }
  }
};

} // namespace

std::unique_ptr<Backend> cpuBackend() { return std::make_unique<CpuBackend>(); }

} // namespace nm
