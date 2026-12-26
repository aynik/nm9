/**
 * NM9 tiled neural encoder and decoder graph wrapper.
 */
#pragma once

#include "backend/backend.h"
#include "core/types.h"

#include <string>
#include <unordered_map>

namespace nm {

struct Model {
  Backend &dev;
  bool encoder;

  Model(Backend &device, const std::string &checkpointPath, bool isEncoder);

  // Run the encoder or decoder on a tile of [1, kMaxTileFrames] frames.
  Vec run(const float *input, int frames);

private:
  std::unordered_map<std::string, Tensor> weights;

  Tensor weightMatrix(const std::string &name, int cols) const;
  Tensor runLinear(const Tensor &input, const std::string &key, int taps = 1, int dilation = 1,
                   int stride = 1, int padding = 0);
  // Extract im2col patches once and project through two weight matrices sharing the input.
  std::pair<Tensor, Tensor> runSharedLinearPair(const Tensor &input, const std::string &keyA,
                                                const std::string &keyB, int taps, int padding);
  Tensor runSnake(const Tensor &input, const std::string &prefix);
  Tensor runBiasSnake(const Tensor &input, const std::string &biasKey,
                      const std::string &snakePrefix);
  Tensor runResidualStack(Tensor input, const std::string &blockPrefix);
  Tensor encodeAnalysis(const Tensor &pcm);
  Tensor decodeSynthesis(const Tensor &latents);
};

} // namespace nm
