#include "codec.h"
#include <iostream>
#include <random>
#include <cmath>
using namespace nm;
void require(bool v) {
  if (!v)
    throw std::runtime_error("NM9 format invariant failed");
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
