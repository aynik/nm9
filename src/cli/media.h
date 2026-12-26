/**
 * FFprobe/FFmpeg media inspection, tag normalization, and artwork extraction.
 */
#pragma once

#include "core/types.h"

#include <string>

namespace nm {

struct SourceMedia {
  Track track;
  int channels = 0;
  int sampleRate = 0;
  double duration = 0.0;
};

SourceMedia probeMedia(const std::string &path);

} // namespace nm
