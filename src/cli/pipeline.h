/**
 * High-level streaming CLI pipelines for encode, decode, and --info.
 */
#pragma once

#include "cli/options.h"
#include "cli/progress.h"

namespace nm {

struct Backend;

Track loadTrack(const fs::path &path);
void showTrackInfo(const Track &track, size_t fileBytes);
void encodeFile(const Options &options, Backend &device, TempFile &dest);
void decodeFile(const Options &options, Backend &device, TempFile &dest);

} // namespace nm
