/**
 * Hardware-agnostic compute backend interface for NM9 inference.
 *
 * Each primitive corresponds to one concrete layer operation so backends can
 * dispatch specialized row-wise, SIMD, Metal, or CUDA kernels without runtime
 * opcode switches.
 */
#pragma once

#include "core/types.h"

#include <cstddef>
#include <memory>
#include <string>

namespace nm {

struct Backend {
  virtual ~Backend() = default;

  virtual Device type() const = 0;
  virtual std::string name() const = 0;

  // Target workspace size (in floats) for im2col convolution patch chunks.
  // CPU prefers L2/L3-resident chunks; GPUs prefer larger GEMMs.
  virtual size_t preferredPatchFloats() const = 0;

  virtual Tensor alloc(int rows, int cols) = 0;
  virtual void upload(const Tensor &dst, const float *src) = 0;
  virtual void download(const Tensor &src, float *dst) = 0;

  // Row-major matrix multiply: output[rowOffset : rowOffset + x.rows, :] = x * w^T.
  virtual void matmul(const Tensor &input, const Tensor &weight, const Tensor &output,
                      int rowOffset) = 0;

  // Im2col patch extraction with zero padding for Conv1d.
  virtual void extractPatches(const Tensor &input, const Tensor &output, int dilation, int stride,
                              int firstPaddedRow) = 0;

  // Transposed Conv1d overlap-add + bias across adjacent frames.
  virtual void overlapAddBias(const Tensor &input, const Tensor &bias, const Tensor &output,
                              int stride) = 0;

  // Periodic activation: y = x + sin(x * alpha)^2 * beta.
  virtual void snake(const Tensor &input, const Tensor &alpha, const Tensor &beta,
                     const Tensor &output) = 0;

  // Fused bias + Snake activation: s = x + bias; y = s + sin(s * alpha)^2 * beta.
  virtual void biasSnake(const Tensor &input, const Tensor &bias, const Tensor &alpha,
                         const Tensor &beta, const Tensor &output) = 0;

  // Elementwise and broadcast row-wise tensor ops.
  virtual void add(const Tensor &lhs, const Tensor &rhs, const Tensor &output) = 0;
  virtual void addBias(const Tensor &input, const Tensor &bias, const Tensor &output) = 0;
  virtual void addBiasResidual(const Tensor &input, const Tensor &bias, const Tensor &skip,
                               const Tensor &output) = 0;
  virtual void subtractBias(const Tensor &input, const Tensor &bias, const Tensor &output) = 0;

  // Bilinear lookup-table interpolation for encoder and decoder front/back stages.
  virtual void lookupEncoderPairs(const Tensor &coords, const Tensor &table,
                                  const Tensor &output) = 0;
  virtual void synthesizeWaveform(const Tensor &coords, const Tensor &table, const Tensor &base,
                                  const Tensor &output) = 0;

  // Recording-boundary correction projections.
  virtual void computeFrontEdges(const Tensor &pcm, const Tensor &weight, const Tensor &bias,
                                 const Tensor &output) = 0;
  virtual void gatherBackEdgeInput(const Tensor &features, const Tensor &waveform,
                                   const Tensor &output) = 0;
  virtual void computeBackEdges(const Tensor &edgeInput, const Tensor &weight, const Tensor &bias,
                                const Tensor &output) = 0;
  virtual void applyEdgeCorrections(const Tensor &input, const Tensor &edges, const Tensor &output,
                                    int edgeElements, bool reverseTailPairs) = 0;
};

// Construct the requested backend, running a quick matmul self-test for GPUs.
std::unique_ptr<Backend> backend(Device choice);

} // namespace nm
