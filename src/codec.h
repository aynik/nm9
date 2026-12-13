#pragma once
#include "model.h"
#include <map>
namespace nm {
using Bytes = std::vector<uint8_t>;
using Tags = std::map<std::string, std::string>;
constexpr int Rate = 48000, Hop = 1920, Group = 40, Tile = 160, Context = 9;
struct Track {
  uint64_t samples = 0;
  int bps = 6000;
  Tags tags;
  Bytes cover;
  std::string mime;
  std::vector<Bytes> packets;
};
uint32_t crc(const uint8_t *, size_t);
void pack(Track &, const Vec &);
Vec unpack(const Track &);
Bytes mux(const Track &);
Track demux(const Bytes &);
inline int padded(uint64_t n) {
  if (!n || n > uint64_t(Rate) * 3600 * 24)
    throw std::runtime_error("Expected 0 to 24 hours of nonempty audio");
  return int((n + 8 * Hop - 1) / (8 * Hop)) * 8;
}
} // namespace nm
