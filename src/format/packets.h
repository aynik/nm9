/**
 * NM9 profile 1 packetization (DCT-8 / direct quantization + 14-bit rANS).
 */
#pragma once

#include "core/types.h"

namespace nm {

// Compress continuous [frames, 64] latents into bitrate-bounded packets on track.
void pack(Track &track, const Vec &latents);

// Validate CRCs, rANS-decode, and inverse-DCT track packets back to [frames, 64].
Vec unpack(const Track &track);

} // namespace nm
