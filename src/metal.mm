#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include "model.h"
#include "kernels.h"
#include "metal_source.h"
#include <map>
namespace nm {
using Buffer = id<MTLBuffer>;
static Buffer buf(const Tensor &t) { return (__bridge Buffer)t.ptr(); }
struct Metal : Backend {
  id<MTLDevice> device;
  id<MTLCommandQueue> queue;
  id<MTLComputePipelineState> pipeline;
  id<MTLCommandBuffer> command;
  // Single ordered command queue. Reuse scratch only after the last encoded user.
  std::multimap<size_t, Buffer> pool;
  Metal() {
    @autoreleasepool {
      for (id<MTLDevice> candidate in MTLCopyAllDevices())
        if (MPSSupportsMTLDevice(candidate)) {
          device = candidate;
          break;
        }
      if (!device || !MPSSupportsMTLDevice(device))
        throw GpuError("No suitable Metal device");
      queue = [device newCommandQueue];
      NSError *e = nil;
      auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                      options:nil
                                        error:&e];
      if (!lib)
        throw GpuError(e.localizedDescription.UTF8String);
      pipeline = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"point"]
                                                       error:&e];
      if (!pipeline || !queue)
        throw GpuError("Cannot start Metal pipeline");
    }
  }
  Device type() const override { return Device::GPU; }
  std::string name() const override { return std::string("Metal / ") + device.name.UTF8String; }
  Tensor alloc(int n, int d) override {
    size_t size = size_t(n) * d * 4;
    auto it = pool.lower_bound(size);
    Buffer b;
    if (it != pool.end() && it->first <= size * 2) {
      b = it->second;
      pool.erase(it);
    } else
      b = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    if (!b)
      throw GpuError("Metal out of memory");
    return {
        std::shared_ptr<void>((__bridge void *)b, [this, b](void *) { pool.emplace(b.length, b); }),
        n, d};
  }
  void put(const Tensor &t, const float *data) override {
    memcpy(buf(t).contents, data, t.count() * 4);
  }
  void get(const Tensor &t, float *data) override {
    @autoreleasepool {
      [command commit];
      [command waitUntilCompleted];
      if (command.error)
        throw GpuError(command.error.localizedDescription.UTF8String);
      command = nil;
      memcpy(data, buf(t).contents, t.count() * 4);
    }
  }
  id<MTLCommandBuffer> start() {
    if (!command)
      command = [queue commandBuffer];
    if (!command)
      throw GpuError("Metal queue unavailable");
    return command;
  }
  MPSMatrix *matrix(const Tensor &a, int rows, int first = 0) {
    auto desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                      columns:a.cols
                                                     rowBytes:4 * a.cols
                                                     dataType:MPSDataTypeFloat32];
    return [[MPSMatrix alloc] initWithBuffer:buf(a) offset:first * a.cols * 4 descriptor:desc];
  }
  void mm(const Tensor &x, const Tensor &w, const Tensor &y, int offset) override {
    @autoreleasepool {
      // On M1 Pro the full 512 -> 2048 upsampling projection can yield a
      // 1024 x 1024 region of NaNs from finite inputs in MPS. Limit rows
      // per dispatch. Each dot product still spans all 512 input channels.
      int chunk = (x.cols == 512 && w.rows == 2048) ? 512 : x.rows;
      for (int i = 0; i < x.rows; i += chunk) {
        int rows = std::min(x.rows - i, chunk);
        auto op = [[MPSMatrixMultiplication alloc] initWithDevice:device
                                                    transposeLeft:NO
                                                   transposeRight:YES
                                                       resultRows:rows
                                                    resultColumns:w.rows
                                                  interiorColumns:x.cols
                                                            alpha:1
                                                             beta:0];
        [op encodeToCommandBuffer:start()
                       leftMatrix:matrix(x, rows, i)
                      rightMatrix:matrix(w, w.rows)
                     resultMatrix:matrix(y, rows, offset + i)];
      }
    }
  }
  void apply(int op, const Tensor &y, const Tensor &a, const Tensor &b, const Tensor &c, int p,
             int q, int r, int s) override {
    @autoreleasepool {
      auto e = [start() computeCommandEncoder];
      [e setComputePipelineState:pipeline];
      [e setBuffer:buf(y) offset:0 atIndex:0];
      [e setBuffer:buf(a) offset:0 atIndex:1];
      [e setBuffer:(b.ptr() ? buf(b) : buf(a)) offset:0 atIndex:2];
      [e setBuffer:(c.ptr() ? buf(c) : buf(a)) offset:0 atIndex:3];
      OpArgs args{op, a.count(), y.cols, p, q, r, s};
      [e setBytes:&args length:sizeof(args) atIndex:4];
      [e dispatchThreads:MTLSizeMake(y.count(), 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e endEncoding];
    }
  }
};
std::unique_ptr<Backend> metal_backend() { return std::make_unique<Metal>(); }
} // namespace nm
