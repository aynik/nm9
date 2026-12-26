#include "core/types.h"
#include "format/crc.h"
#include "format/matroska.h"
#include "format/packets.h"
#include <algorithm>
#include <iostream>
#include <random>
#include <cmath>
using namespace nm;
void require(bool v) {
  if (!v)
    throw std::runtime_error("NM9 format invariant failed");
}
void check_codec_id(Bytes file) {
  const Bytes id{0x86, 0x87, 'A', '_', 'N', 'M', '9', '_', '1'};
  auto pos = std::search(file.begin(), file.end(), id.begin(), id.end());
  require(pos != file.end());
  for (auto suffix : {"_2", "\0\0"}) {
    // A zero-padded EBML string represents the old unversioned ID.
    std::copy_n(suffix, 2, pos + 7);
    bool rejected = false;
    try {
      demux(file);
    } catch (const std::runtime_error &) {
      rejected = true;
    }
    require(rejected);
  }
}
int main() {
  require(crc(reinterpret_cast<const uint8_t *>("123456789"), 9) == 0xcbf43926u);
  std::mt19937 gen(341);
  std::normal_distribution<float> r;
  for (int n : {1, 20 * 1920 + 100, 76000, 77777, 307200, 1224451}) {
    Track t;
    t.samples = n;
    t.cover = {1, 2, 3, 4};
    t.mime = "image/jpeg";
    t.tags = {{"TITLE", "Été"}, {"ARTIST", "音楽"}};
    Vec x(padded(n) * 64);
    for (auto &a : x)
      a = r(gen);
    for (int b : {4550, 6000, 7500}) {
      t.bps = b;
      pack(t, x);
      auto file = mux(t);
      check_codec_id(file);
      auto a = demux(file);
      require(a.tags == t.tags && a.samples == t.samples && a.bps == b && a.cover == t.cover &&
              a.packets == t.packets);
      auto y = unpack(a);
      require(x.size() == y.size());
      for (float v : y)
        require(std::isfinite(v));
      a.packets.front().back() ^= 1;
      bool failed = false;
      try {
        unpack(a);
      } catch (const std::exception &) {
        failed = true;
      }
      require(failed);
      file.pop_back();
      failed = false;
      try {
        demux(file);
      } catch (const std::exception &) {
        failed = true;
      }
      require(failed);
    }
  }
}
