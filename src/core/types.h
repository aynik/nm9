/**
 * Core value types, exceptions, and track container metadata for NM9.
 */
#pragma once

#include "core/constants.h"

#include <cstdint>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace nm {

using Vec = std::vector<float>;
using Bytes = std::vector<uint8_t>;
using Tags = std::map<std::string, std::string>;
using Weights = std::unordered_map<std::string, Vec>;

struct InvalidModel : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct GpuError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

enum class Device { Auto, CPU, GPU };

// Row-major 2D tensor whose backing buffer is owned by the creating Backend.
struct Tensor {
  std::shared_ptr<void> storage;
  int rows = 0;
  int cols = 0;

  int count() const { return rows * cols; }
  void *ptr() const { return storage.get(); }
};

struct Track {
  uint64_t samples = 0;
  int bps = kDefaultBitrateBps;
  Tags tags;
  Bytes cover;
  std::string mime;
  std::vector<Bytes> packets;
};

// Return the sample-padded latent frame count rounded up to a multiple of 8 frames.
inline int paddedFrames(uint64_t sampleCount) {
  if (!sampleCount || sampleCount > kMaxSamples) {
    throw std::runtime_error("Expected 0 to 24 hours of nonempty audio");
  }
  return int((sampleCount + kMinBudgetSamples - 1) / kMinBudgetSamples) * kFramesPerDctBlock;
}

inline int padded(uint64_t sampleCount) { return paddedFrames(sampleCount); }

} // namespace nm
