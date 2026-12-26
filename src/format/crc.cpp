/**
 * IEEE CRC-32 implementation with compile-time lookup table.
 */
#include "format/crc.h"

#include "core/constants.h"

#include <array>

namespace nm {

uint32_t crc(const uint8_t *data, size_t length) {
  static constexpr auto kTable = [] {
    std::array<uint32_t, 256> entries{};
    for (uint32_t i = 0; i < entries.size(); ++i) {
      uint32_t value = i;
      for (int bit = 0; bit < 8; ++bit) {
        value = (value >> 1) ^ ((value & 1u) ? kCrc32Poly : 0u);
      }
      entries[i] = value;
    }
    return entries;
  }();

  uint32_t state = 0xffffffffu;
  for (size_t i = 0; i < length; ++i) {
    state = (state >> 8) ^ kTable[(state ^ data[i]) & 0xffu];
  }
  return ~state;
}

} // namespace nm
