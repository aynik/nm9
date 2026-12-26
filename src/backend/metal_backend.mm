/**
 * Apple Metal / MPS inference backend for NM9.
 *
 * Optimizations over the original single-pipeline Metal backend:
 *  - Dedicated 2D and float4 compute pipelines matching metal_kernels.metal.
 *  - Batched MTLComputeCommandEncoder across consecutive compute ops.
 *  - Cached MPSMatrixMultiplication objects keyed by (rows, cols, inner).
 *  - Lifetime-safe MTLBuffer pooling via std::shared_ptr<MetalBufferPool>.
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "backend/backend.h"
#include "metal_source.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>

namespace nm {
namespace {

constexpr size_t kGpuPatchBudgetFloats = 16 * 1024 * 1024; // 64 MB for large MPS GEMMs.

using Buffer = id<MTLBuffer>;
using GemmKey = std::tuple<int, int, int>;

struct PatchParams {
  int inRows, inCols4, outRows, outCols4, dilation, stride, firstPaddedRow;
};
struct PatchScalarParams {
  int inRows, inCols, outRows, outCols, dilation, stride, firstPaddedRow;
};
struct OverlapParams {
  int inRows, outRows, cols4, stride;
};
struct Elem2DParams {
  int rows, cols4;
};
struct Elem1DParams {
  int count4;
};
struct EdgeParams {
  int total, edgeElements, reverseTailPairs;
};
struct FrontEdgeParams {
  int pcmCount;
};
struct BackInputParams {
  int featCount, waveCount;
};

static Buffer metalBuf(const Tensor &t) { return (__bridge Buffer)t.ptr(); }

struct MetalBufferPool {
  std::mutex mutex;
  std::multimap<size_t, Buffer> freeBuffers;

  Buffer acquire(id<MTLDevice> device, size_t bytes) {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = freeBuffers.lower_bound(bytes);
    if (it != freeBuffers.end() && it->first <= bytes * 2) {
      Buffer reused = it->second;
      freeBuffers.erase(it);
      return reused;
    }
    return [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  }

  void release(Buffer buffer) {
    std::lock_guard<std::mutex> lock(mutex);
    freeBuffers.emplace(buffer.length, buffer);
  }
};

class MetalBackend final : public Backend {
  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  id<MTLCommandBuffer> command_ = nil;
  id<MTLComputeCommandEncoder> computeEncoder_ = nil;
  std::shared_ptr<MetalBufferPool> pool_ = std::make_shared<MetalBufferPool>();
  std::map<GemmKey, MPSMatrixMultiplication *> gemmCache_;

  id<MTLComputePipelineState> pExtractF4_ = nil;
  id<MTLComputePipelineState> pExtractScalar_ = nil;
  id<MTLComputePipelineState> pOverlapF4_ = nil;
  id<MTLComputePipelineState> pSnakeF4_ = nil;
  id<MTLComputePipelineState> pBiasSnakeF4_ = nil;
  id<MTLComputePipelineState> pAddF4_ = nil;
  id<MTLComputePipelineState> pAddBiasF4_ = nil;
  id<MTLComputePipelineState> pAddBiasResidualF4_ = nil;
  id<MTLComputePipelineState> pSubBiasF4_ = nil;
  id<MTLComputePipelineState> pLookupPairs_ = nil;
  id<MTLComputePipelineState> pSynthWave_ = nil;
  id<MTLComputePipelineState> pFrontEdges_ = nil;
  id<MTLComputePipelineState> pBackInput_ = nil;
  id<MTLComputePipelineState> pBackEdges_ = nil;
  id<MTLComputePipelineState> pApplyEdges_ = nil;

  id<MTLComputePipelineState> loadPipeline(id<MTLLibrary> lib, NSString *fnName) {
    NSError *error = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:fnName];
    if (!fn) {
      throw GpuError(std::string("Missing Metal kernel ") + fnName.UTF8String);
    }
    id<MTLComputePipelineState> state = [device_ newComputePipelineStateWithFunction:fn error:&error];
    if (!state) {
      throw GpuError(error ? error.localizedDescription.UTF8String : "Metal pipeline failed");
    }
    return state;
  }

  id<MTLCommandBuffer> currentCommand() {
    if (!command_) {
      command_ = [queue_ commandBuffer];
      if (!command_) {
        throw GpuError("Metal queue unavailable");
      }
    }
    return command_;
  }

  id<MTLComputeCommandEncoder> currentComputeEncoder() {
    if (!computeEncoder_) {
      computeEncoder_ = [currentCommand() computeCommandEncoder];
    }
    return computeEncoder_;
  }

  void endComputeEncoder() {
    if (computeEncoder_) {
      [computeEncoder_ endEncoding];
      computeEncoder_ = nil;
    }
  }

  MPSMatrix *wrapMatrix(const Tensor &t, int rows, int firstRow = 0) {
    MPSMatrixDescriptor *desc =
        [MPSMatrixDescriptor matrixDescriptorWithRows:NSUInteger(rows)
                                              columns:NSUInteger(t.cols)
                                             rowBytes:NSUInteger(t.cols) * sizeof(float)
                                             dataType:MPSDataTypeFloat32];
    const NSUInteger byteOffset = NSUInteger(firstRow) * NSUInteger(t.cols) * sizeof(float);
    return [[MPSMatrix alloc] initWithBuffer:metalBuf(t) offset:byteOffset descriptor:desc];
  }

  MPSMatrixMultiplication *cachedGemm(int rows, int cols, int inner) {
    const GemmKey key{rows, cols, inner};
    auto it = gemmCache_.find(key);
    if (it != gemmCache_.end()) {
      return it->second;
    }
    MPSMatrixMultiplication *op =
        [[MPSMatrixMultiplication alloc] initWithDevice:device_
                                          transposeLeft:NO
                                         transposeRight:YES
                                             resultRows:NSUInteger(rows)
                                          resultColumns:NSUInteger(cols)
                                        interiorColumns:NSUInteger(inner)
                                                  alpha:1.0
                                                   beta:0.0];
    gemmCache_.emplace(key, op);
    return op;
  }

  static void dispatch2D(id<MTLComputeCommandEncoder> enc, int width, int height) {
    const NSUInteger tgW = NSUInteger(std::min(width, 32));
    const NSUInteger tgH = NSUInteger(std::min(height, 256 / int(std::max<NSUInteger>(1, tgW))));
    [enc dispatchThreads:MTLSizeMake(NSUInteger(width), NSUInteger(height), 1)
        threadsPerThreadgroup:MTLSizeMake(tgW, std::max<NSUInteger>(1, tgH), 1)];
  }

  static void dispatch1D(id<MTLComputeCommandEncoder> enc, int count) {
    const NSUInteger tg = NSUInteger(std::min(256, std::max(1, count)));
    [enc dispatchThreads:MTLSizeMake(NSUInteger(count), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
  }

public:
  MetalBackend() {
    @autoreleasepool {
      for (id<MTLDevice> candidate in MTLCopyAllDevices()) {
        if (MPSSupportsMTLDevice(candidate)) {
          device_ = candidate;
          break;
        }
      }
      if (!device_ || !MPSSupportsMTLDevice(device_)) {
        throw GpuError("No suitable Metal device");
      }
      queue_ = [device_ newCommandQueue];
      if (!queue_) {
        throw GpuError("Cannot create Metal command queue");
      }
      NSError *error = nil;
      NSString *src = [NSString stringWithUTF8String:kMetalShaderSource];
      id<MTLLibrary> lib = [device_ newLibraryWithSource:src options:nil error:&error];
      if (!lib) {
        throw GpuError(error ? error.localizedDescription.UTF8String : "Metal compile failed");
      }
      pExtractF4_ = loadPipeline(lib, @"extract_patches_f4");
      pExtractScalar_ = loadPipeline(lib, @"extract_patches_scalar");
      pOverlapF4_ = loadPipeline(lib, @"overlap_add_bias_f4");
      pSnakeF4_ = loadPipeline(lib, @"snake_f4");
      pBiasSnakeF4_ = loadPipeline(lib, @"bias_snake_f4");
      pAddF4_ = loadPipeline(lib, @"add_f4");
      pAddBiasF4_ = loadPipeline(lib, @"add_bias_f4");
      pAddBiasResidualF4_ = loadPipeline(lib, @"add_bias_residual_f4");
      pSubBiasF4_ = loadPipeline(lib, @"subtract_bias_f4");
      pLookupPairs_ = loadPipeline(lib, @"lookup_encoder_pairs");
      pSynthWave_ = loadPipeline(lib, @"synthesize_waveform");
      pFrontEdges_ = loadPipeline(lib, @"compute_front_edges");
      pBackInput_ = loadPipeline(lib, @"gather_back_edge_input");
      pBackEdges_ = loadPipeline(lib, @"compute_back_edges");
      pApplyEdges_ = loadPipeline(lib, @"apply_edge_corrections");
    }
  }

  ~MetalBackend() override { endComputeEncoder(); }

  Device type() const override { return Device::GPU; }
  std::string name() const override { return std::string("Metal / ") + device_.name.UTF8String; }
  size_t preferredPatchFloats() const override { return kGpuPatchBudgetFloats; }

  Tensor alloc(int rows, int cols) override {
    const size_t bytes = size_t(rows) * size_t(cols) * sizeof(float);
    Buffer buffer = pool_->acquire(device_, bytes);
    if (!buffer) {
      throw GpuError("Metal out of memory");
    }
    auto poolRef = pool_;
    return {std::shared_ptr<void>((__bridge_retained void *)buffer,
                                  [poolRef](void *raw) {
                                    Buffer b = (__bridge_transfer Buffer)raw;
                                    poolRef->release(b);
                                  }),
            rows, cols};
  }

  void upload(const Tensor &dst, const float *src) override {
    std::memcpy(metalBuf(dst).contents, src, size_t(dst.count()) * sizeof(float));
  }

  void download(const Tensor &src, float *dst) override {
    @autoreleasepool {
      endComputeEncoder();
      if (command_) {
        [command_ commit];
        [command_ waitUntilCompleted];
        if (command_.error) {
          throw GpuError(command_.error.localizedDescription.UTF8String);
        }
        command_ = nil;
      }
      std::memcpy(dst, metalBuf(src).contents, size_t(src.count()) * sizeof(float));
    }
  }

  void matmul(const Tensor &input, const Tensor &weight, const Tensor &output,
              int rowOffset) override {
    @autoreleasepool {
      endComputeEncoder();
      // On M1 Pro the full 512 -> 2048 upsampling projection can yield a
      // 1024 x 1024 region of NaNs from finite inputs in MPS. Limit rows per
      // dispatch; each dot product still spans all 512 input channels.
      const int chunk = (input.cols == 512 && weight.rows == 2048) ? 512 : input.rows;
      for (int row = 0; row < input.rows; row += chunk) {
        const int rows = std::min(input.rows - row, chunk);
        MPSMatrixMultiplication *op = cachedGemm(rows, weight.rows, input.cols);
        [op encodeToCommandBuffer:currentCommand()
                       leftMatrix:wrapMatrix(input, rows, row)
                      rightMatrix:wrapMatrix(weight, weight.rows)
                     resultMatrix:wrapMatrix(output, rows, rowOffset + row)];
      }
    }
  }

  void extractPatches(const Tensor &input, const Tensor &output, int dilation, int stride,
                      int firstPaddedRow) override {
    @autoreleasepool {
      auto enc = currentComputeEncoder();
      if (input.cols % 4 == 0 && output.cols % 4 == 0) {
        PatchParams params{input.rows, input.cols / 4, output.rows, output.cols / 4,
                           dilation,   stride,         firstPaddedRow};
        [enc setComputePipelineState:pExtractF4_];
        [enc setBuffer:metalBuf(output) offset:0 atIndex:0];
        [enc setBuffer:metalBuf(input) offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
        dispatch2D(enc, params.outCols4, params.outRows);
      } else {
        PatchScalarParams params{input.rows, input.cols, output.rows, output.cols,
                                 dilation,   stride,     firstPaddedRow};
        [enc setComputePipelineState:pExtractScalar_];
        [enc setBuffer:metalBuf(output) offset:0 atIndex:0];
        [enc setBuffer:metalBuf(input) offset:0 atIndex:1];
        [enc setBytes:&params length:sizeof(params) atIndex:2];
        dispatch2D(enc, params.outCols, params.outRows);
      }
    }
  }

  void overlapAddBias(const Tensor &input, const Tensor &bias, const Tensor &output,
                      int stride) override {
    @autoreleasepool {
      // Transposed Conv1d output packs 2*stride output rows into each input row.
      OverlapParams params{input.count() / output.cols, output.rows, output.cols / 4, stride};
      auto enc = currentComputeEncoder();
      [enc setComputePipelineState:pOverlapF4_];
      [enc setBuffer:metalBuf(output) offset:0 atIndex:0];
      [enc setBuffer:metalBuf(input) offset:0 atIndex:1];
      [enc setBuffer:metalBuf(bias) offset:0 atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      dispatch2D(enc, params.cols4, params.outRows);
    }
  }

  void snake(const Tensor &input, const Tensor &alpha, const Tensor &beta,
             const Tensor &output) override {
    @autoreleasepool {
      Elem2DParams params{output.rows, output.cols / 4};
      auto enc = currentComputeEncoder();
      [enc setComputePipelineState:pSnakeF4_];
      [enc setBuffer:metalBuf(output) offset:0 atIndex:0];
      [enc setBuffer:metalBuf(input) offset:0 atIndex:1];
      [enc setBuffer:metalBuf(alpha) offset:0 atIndex:2];
      [enc setBuffer:metalBuf(beta) offset:0 atIndex:3];
      [enc setBytes:&params length:sizeof(params) atIndex:4];
      dispatch2D(enc, params.cols4, params.rows);
    }
  }

  void biasSnake(const Tensor &input, const Tensor &bias, const Tensor &alpha, const Tensor &beta,
                 const Tensor &output) override {
    @autoreleasepool {
      Elem2DParams params{output.rows, output.cols / 4};
      auto enc = currentComputeEncoder();
      [enc setComputePipelineState:pBiasSnakeF4_];
      [enc setBuffer:metalBuf(output) offset:0 atIndex:0];
      [enc setBuffer:metalBuf(input) offset:0 atIndex:1];
      [enc setBuffer:metalBuf(bias) offset:0 atIndex:2];
      [enc setBuffer:metalBuf(alpha) offset:0 atIndex:3];
      [enc setBuffer:metalBuf(beta) offset:0 atIndex:4];
      [enc setBytes:&params length:sizeof(params) atIndex:5];
      dispatch2D(enc, params.cols4, params.rows);
    }
  }

  void add(const Tensor &lhs, const Tensor &rhs, const Tensor &output) override {
    @autoreleasepool {
      Elem1DParams params{output.count() / 4};
      auto enc = currentComputeEncoder();
      [enc setComputePipelineState:pAddF4_];
      [enc setBuffer:metalBuf(output) offset:0 atIndex:0];
      [enc setBuffer:metalBuf(lhs) offset:0 atIndex:1];
      [enc setBuffer:metalBuf(rhs) offset:0 atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      dispatch1D(enc, params.count4);
    }
  }

  void addBias(const Tensor &input, const Tensor &bias, const Tensor &output) override {
    @autoreleasepool {
      Elem2DParams params{output.rows, output.cols / 4};
      auto enc = currentComputeEncoder();
      [enc setComputePipelineState:pAddBiasF4_];
      [enc setBuffer:metalBuf(output) offset:0 atIndex:0];
      [enc setBuffer:metalBuf(input) offset:0 atIndex:1];
      [enc setBuffer:metalBuf(bias) offset:0 atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      dispatch2D(enc, params.cols4, params.rows);
    }
  }

  void addBiasResidual(const Tensor &input, const Tensor &bias, const Tensor &skip,
                       const Tensor &output) override {
    @autoreleasepool {
      Elem2DParams params{output.rows, output.cols / 4};
      auto enc = currentComputeEncoder();
      [enc setComputePipelineState:pAddBiasResidualF4_];
      [enc setBuffer:metalBuf(output) offset:0 atIndex:0];
      [enc setBuffer:metalBuf(input) offset:0 atIndex:1];
      [enc setBuffer:metalBuf(bias) offset:0 atIndex:2];
      [enc setBuffer:metalBuf(skip) offset:0 atIndex:3];
      [enc setBytes:&params length:sizeof(params) atIndex:4];
      dispatch2D(enc, params.cols4, params.rows);
    }
  }

  void subtractBias(const Tensor &input, const Tensor &bias, const Tensor &output) override {
    @autoreleasepool {
      Elem2DParams params{output.rows, output.cols / 4};
      auto enc = currentComputeEncoder();
      [enc setComputePipelineState:pSubBiasF4_];
      [enc setBuffer:metalBuf(output) offset:0 atIndex:0];
      [enc setBuffer:metalBuf(input) offset:0 atIndex:1];
      [enc setBuffer:metalBuf(bias) offset:0 atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      dispatch2D(enc, params.cols4, params.rows);
    }
  }

  void lookupEncoderPairs(const Tensor &coords, const Tensor &table,
                          const Tensor &output) override {
    @autoreleasepool {
      const int rows = output.rows;
      auto enc = currentComputeEncoder();
      [enc setComputePipelineState:pLookupPairs_];
      [enc setBuffer:metalBuf(output) offset:0 atIndex:0];
      [enc setBuffer:metalBuf(coords) offset:0 atIndex:1];
      [enc setBuffer:metalBuf(table) offset:0 atIndex:2];
      [enc setBytes:&rows length:sizeof(rows) atIndex:3];
      dispatch2D(enc, 64, rows);
    }
  }

  void synthesizeWaveform(const Tensor &coords, const Tensor &table, const Tensor &base,
                          const Tensor &output) override {
    @autoreleasepool {
      const int rows = output.rows;
      auto enc = currentComputeEncoder();
      [enc setComputePipelineState:pSynthWave_];
      [enc setBuffer:metalBuf(output) offset:0 atIndex:0];
      [enc setBuffer:metalBuf(coords) offset:0 atIndex:1];
      [enc setBuffer:metalBuf(table) offset:0 atIndex:2];
      [enc setBuffer:metalBuf(base) offset:0 atIndex:3];
      [enc setBytes:&rows length:sizeof(rows) atIndex:4];
      dispatch1D(enc, rows);
    }
  }

  void computeFrontEdges(const Tensor &pcm, const Tensor &weight, const Tensor &bias,
                         const Tensor &output) override {
    @autoreleasepool {
      FrontEdgeParams params{pcm.count()};
      auto enc = currentComputeEncoder();
      [enc setComputePipelineState:pFrontEdges_];
      [enc setBuffer:metalBuf(output) offset:0 atIndex:0];
      [enc setBuffer:metalBuf(pcm) offset:0 atIndex:1];
      [enc setBuffer:metalBuf(weight) offset:0 atIndex:2];
      [enc setBuffer:metalBuf(bias) offset:0 atIndex:3];
      [enc setBytes:&params length:sizeof(params) atIndex:4];
      dispatch2D(enc, 2816, 2);
    }
  }

  void gatherBackEdgeInput(const Tensor &features, const Tensor &waveform,
                           const Tensor &output) override {
    @autoreleasepool {
      BackInputParams params{features.count(), waveform.count()};
      auto enc = currentComputeEncoder();
      [enc setComputePipelineState:pBackInput_];
      [enc setBuffer:metalBuf(output) offset:0 atIndex:0];
      [enc setBuffer:metalBuf(features) offset:0 atIndex:1];
      [enc setBuffer:metalBuf(waveform) offset:0 atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      dispatch2D(enc, 1280, 2);
    }
  }

  void computeBackEdges(const Tensor &edgeInput, const Tensor &weight, const Tensor &bias,
                        const Tensor &output) override {
    @autoreleasepool {
      auto enc = currentComputeEncoder();
      [enc setComputePipelineState:pBackEdges_];
      [enc setBuffer:metalBuf(output) offset:0 atIndex:0];
      [enc setBuffer:metalBuf(edgeInput) offset:0 atIndex:1];
      [enc setBuffer:metalBuf(weight) offset:0 atIndex:2];
      [enc setBuffer:metalBuf(bias) offset:0 atIndex:3];
      dispatch2D(enc, 192, 2);
    }
  }

  void applyEdgeCorrections(const Tensor &input, const Tensor &edges, const Tensor &output,
                            int edgeElements, bool reverseTailPairs) override {
    @autoreleasepool {
      EdgeParams params{input.count(), edgeElements, reverseTailPairs ? 1 : 0};
      auto enc = currentComputeEncoder();
      [enc setComputePipelineState:pApplyEdges_];
      [enc setBuffer:metalBuf(output) offset:0 atIndex:0];
      [enc setBuffer:metalBuf(input) offset:0 atIndex:1];
      [enc setBuffer:metalBuf(edges) offset:0 atIndex:2];
      [enc setBytes:&params length:sizeof(params) atIndex:3];
      dispatch1D(enc, params.total);
    }
  }
};

} // namespace

std::unique_ptr<Backend> metalBackend() { return std::make_unique<MetalBackend>(); }

} // namespace nm
