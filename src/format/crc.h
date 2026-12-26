/**
 * IEEE CRC-32 shared by NM9 packet payloads and Matroska CodecPrivate.
 */
#pragma once

#include <cstddef>
#include <cstdint>

namespace nm {

uint32_t crc(const uint8_t *data, size_t length);

} // namespace nm
