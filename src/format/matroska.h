/**
 * Matroska container muxer and demuxer for NM9 profile 1 (A_NM9_1).
 */
#pragma once

#include "core/types.h"

namespace nm {

// Serialize track packets, metadata tags, and optional cover art into Matroska bytes.
Bytes mux(const Track &track);

// Parse a single-track A_NM9_1 Matroska file into Track metadata and packet payloads.
Track demux(const Bytes &file);

} // namespace nm
