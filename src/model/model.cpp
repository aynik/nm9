/**
 * NM9 encoder (analysis) and decoder (synthesis) neural network graphs.
 *
 * Uses shared frontend im2col patch extraction and fused bias+Snake activations
 * to eliminate redundant intermediate buffers and memory passes while staying
 * FP32-exact across CPU, Metal, and CUDA backends.
 */
#include "model/model.h"

#include "core/constants.h"
#include "model/weights.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace nm {

Model::Model(Backend &device, const std::string &checkpointPath, bool isEncoder)
    : dev(device), encoder(isEncoder) {
  Weights host = readWeights(checkpointPath, isEncoder);
  prepareWeights(host, isEncoder);
  for (auto &[name, values] : host) {
    Tensor gpuWeight = dev.alloc(1, int(values.size()));
    dev.upload(gpuWeight, values.data());
    weights.emplace(name, std::move(gpuWeight));
    Vec().swap(values);
  }
}

Tensor Model::weightMatrix(const std::string &name, int cols) const {
  Tensor t = weights.at(name);
  if (t.cols % cols != 0) {
    throw std::runtime_error("Invalid tensor " + name);
  }
  t.rows = t.cols / cols;
  t.cols = cols;
  return t;
}

Tensor Model::runLinear(const Tensor &input, const std::string &key, int taps, int dilation,
                        int stride, int padding) {
  const Tensor weight = weightMatrix(key, input.cols * taps);
  const int outRows = (input.rows + 2 * padding - dilation * (taps - 1) - 1) / stride + 1;
  Tensor output = dev.alloc(outRows, weight.rows);

  if (taps == 1) {
    dev.matmul(input, weight, output, 0);
    return output;
  }

  // Bound im2col workspace so early 24 kHz activations stay cache/VRAM-friendly.
  const int budget = int(dev.preferredPatchFloats());
  const int chunk = std::max(256, (budget / weight.cols / 256) * 256);
  for (int row = 0; row < outRows; row += chunk) {
    const int chunkRows = std::min(outRows - row, chunk);
    Tensor patches = dev.alloc(chunkRows, weight.cols);
    dev.extractPatches(input, patches, dilation, stride, row * stride - padding);
    dev.matmul(patches, weight, output, row);
  }
  return output;
}

std::pair<Tensor, Tensor> Model::runSharedLinearPair(const Tensor &input, const std::string &keyA,
                                                     const std::string &keyB, int taps,
                                                     int padding) {
  const int patchWidth = input.cols * taps;
  const Tensor weightA = weightMatrix(keyA, patchWidth);
  const Tensor weightB = weightMatrix(keyB, patchWidth);
  const int outRows = input.rows + 2 * padding - taps + 1;
  Tensor outA = dev.alloc(outRows, weightA.rows);
  Tensor outB = dev.alloc(outRows, weightB.rows);

  // Extract the large 45-tap PCM patch matrix once and reuse it for both GEMMs.
  const int budget = int(dev.preferredPatchFloats());
  const int chunk = std::max(256, (budget / patchWidth / 256) * 256);
  for (int row = 0; row < outRows; row += chunk) {
    const int chunkRows = std::min(outRows - row, chunk);
    Tensor patches = dev.alloc(chunkRows, patchWidth);
    dev.extractPatches(input, patches, 1, 1, row - padding);
    dev.matmul(patches, weightA, outA, row);
    dev.matmul(patches, weightB, outB, row);
  }
  return {outA, outB};
}

Tensor Model::runSnake(const Tensor &input, const std::string &prefix) {
  Tensor output = dev.alloc(input.rows, input.cols);
  dev.snake(input, weightMatrix(prefix + ".alpha", input.cols),
            weightMatrix(prefix + ".beta", input.cols), output);
  return output;
}

Tensor Model::runBiasSnake(const Tensor &input, const std::string &biasKey,
                           const std::string &snakePrefix) {
  Tensor output = dev.alloc(input.rows, input.cols);
  dev.biasSnake(input, weightMatrix(biasKey, input.cols),
                weightMatrix(snakePrefix + ".alpha", input.cols),
                weightMatrix(snakePrefix + ".beta", input.cols), output);
  return output;
}

Tensor Model::runResidualStack(Tensor x, const std::string &blockPrefix) {
  int dilation = 1;
  for (int unit = 1; unit <= 3; ++unit, dilation *= 3) {
    const std::string prefix = blockPrefix + ".res_unit" + std::to_string(unit);
    Tensor conv1 =
        runLinear(runSnake(x, prefix + ".snake1"), prefix + ".conv1.weight", 7, dilation, 1,
                  3 * dilation);
    Tensor act2 = runBiasSnake(conv1, prefix + ".conv1.bias", prefix + ".snake2");
    Tensor conv2 = runLinear(act2, prefix + ".conv2.weight");
    Tensor next = dev.alloc(x.rows, x.cols);
    dev.addBiasResidual(conv2, weightMatrix(prefix + ".conv2.bias", x.cols), x, next);
    x = std::move(next);
  }
  return x;
}

Tensor Model::encodeAnalysis(const Tensor &pcm) {
  const int rows = pcm.rows;

  // High-rate lookup + linear skip frontend sharing one 45-tap PCM im2col pass.
  Tensor features;
  {
    auto [keyProj, directProj] = runSharedLinearPair(pcm, "key", "direct", kEncoderLookupTaps, 22);

    Tensor lookup1 = dev.alloc(rows, kEncoderFeatureDim);
    dev.lookupEncoderPairs(keyProj, weightMatrix("lookup/bank", 2), lookup1);

    Tensor mixProj = runLinear(lookup1, "mix");
    Tensor query2 = dev.alloc(rows, kEncoderFeatureDim);
    dev.add(keyProj, mixProj, query2);

    Tensor lookup2 = dev.alloc(rows, kEncoderFeatureDim);
    dev.lookupEncoderPairs(query2, weightMatrix("lookup/second", 2), lookup2);

    Tensor combinedLookup = dev.alloc(rows, kEncoderFeatureDim);
    dev.add(lookup1, lookup2, combinedLookup);

    Tensor projected = runLinear(combinedLookup, "out");
    Tensor body = dev.alloc(rows, kEncoderFeatureDim);
    dev.addBiasResidual(projected, weightMatrix("lookup/bias", kEncoderFeatureDim), directProj,
                        body);

    Tensor edgeDelta = dev.alloc(2, kEncoderEdgeOutputFloats);
    dev.computeFrontEdges(pcm, weightMatrix("edges/weight", kEncoderEdgeOutputFloats),
                          weightMatrix("edges/bias", kEncoderEdgeOutputFloats), edgeDelta);

    features = dev.alloc(rows, kEncoderFeatureDim);
    dev.applyEdgeCorrections(body, edgeDelta, features, kEncoderEdgeOutputFloats, false);
  }

  // Four strided convolutional downsampling stages (24 kHz -> 25 Hz).
  for (size_t i = 0; i < kEncoderStrides.size(); ++i) {
    const int stride = kEncoderStrides[i];
    const std::string blockPrefix = "model/blocks." + std::to_string(i + 1);
    features = runResidualStack(std::move(features), blockPrefix);
    Tensor conv = runLinear(runSnake(features, blockPrefix + ".snake1"),
                            blockPrefix + ".conv1.weight", 2 * stride, 1, stride, stride / 2);
    Tensor next = dev.alloc(conv.rows, conv.cols);
    dev.addBias(conv, weightMatrix(blockPrefix + ".conv1.bias", conv.cols), next);
    features = std::move(next);
  }

  Tensor projected = runLinear(runSnake(features, "model/snake1"), "model/conv2.weight", 3, 1, 1, 1);
  Tensor latents = dev.alloc(projected.rows, kLatentChannels);
  dev.addBias(projected, weightMatrix("model/conv2.bias", kLatentChannels), latents);
  return latents;
}

Tensor Model::decodeSynthesis(const Tensor &z) {
  Tensor conv1 = runLinear(z, "model/conv1.weight", 7, 1, 1, 3);
  Tensor x = runBiasSnake(conv1, "model/conv1.bias", "model/blocks.0.snake1");

  // Four transposed-convolution upsampling stages (25 Hz -> 24 kHz).
  for (size_t i = 0; i < kDecoderStrides.size(); ++i) {
    const int stride = kDecoderStrides[i];
    const std::string blockPrefix = "model/blocks." + std::to_string(i);
    // Block 0 already ran snake1 fused with model/conv1.bias above.
    Tensor act = (i == 0) ? x : runSnake(x, blockPrefix + ".snake1");
    Tensor transposed = runLinear(act, blockPrefix + ".conv_t1.weight");
    const int outDim = x.cols / 2;
    Tensor upsampled = dev.alloc(x.rows * stride, outDim);
    dev.overlapAddBias(transposed, weightMatrix(blockPrefix + ".conv_t1.bias", outDim), upsampled,
                       stride);
    x = runResidualStack(std::move(upsampled), blockPrefix);
  }

  // High-rate linear prediction + 32-head lookup synthesis + boundary corrections.
  Tensor h = runSnake(x, "model/blocks.4.snake1");
  Tensor centered = dev.alloc(h.rows, kDecoderFeatureDim);
  dev.subtractBias(h, weightMatrix("anchor/mu", kDecoderFeatureDim), centered);

  Tensor baseConv = runLinear(centered, "base", 7, 1, 1, 3);
  Tensor base = dev.alloc(h.rows, 4);
  dev.addBias(baseConv, weightMatrix("anchor/bias", 4), base);

  Tensor queryProj = runLinear(runLinear(centered, "proj"), "lookup/time", 7, 1, 1, 3);
  Tensor coords = dev.alloc(h.rows, kLatentChannels);
  dev.addBias(queryProj, weightMatrix("lookup/offset", kLatentChannels), coords);

  Tensor waveform = dev.alloc(h.rows, 4);
  dev.synthesizeWaveform(coords, weightMatrix("bank", 4), base, waveform);

  Tensor backInput = dev.alloc(2, kDecoderBackEdgeInputFloats);
  dev.gatherBackEdgeInput(h, waveform, backInput);

  Tensor backDelta = dev.alloc(2, kDecoderBackEdgeOutputFloats);
  dev.computeBackEdges(backInput, weightMatrix("edges/weight", kDecoderBackEdgeOutputFloats),
                       weightMatrix("edges/bias", kDecoderBackEdgeOutputFloats), backDelta);

  Tensor output = dev.alloc(waveform.rows, 4);
  dev.applyEdgeCorrections(waveform, backDelta, output, kDecoderBackEdgeOutputFloats, true);
  return output;
}

Vec Model::run(const float *input, int frames) {
  if (frames < 1 || frames > kMaxTileFrames) {
    throw std::runtime_error("Invalid tile length");
  }
  Tensor inTensor = encoder ? dev.alloc(frames * kPairsPerFrame, 4)
                            : dev.alloc(frames, kLatentChannels);
  dev.upload(inTensor, input);

  Tensor outTensor = encoder ? encodeAnalysis(inTensor) : decodeSynthesis(inTensor);
  const int expectedCount = frames * (encoder ? kLatentChannels : kFloatsPerFrame);
  if (outTensor.count() != expectedCount) {
    throw std::runtime_error("Inconsistent network output");
  }

  Vec result(static_cast<size_t>(outTensor.count()));
  dev.download(outTensor, result.data());
  for (float v : result) {
    if (!std::isfinite(v)) {
      if (dev.type() == Device::GPU) {
        throw GpuError("Nonfinite GPU inference result");
      }
      throw std::runtime_error("Nonfinite CPU inference result");
    }
  }
  return result;
}

} // namespace nm
