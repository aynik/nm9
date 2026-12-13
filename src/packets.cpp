#include "codec.h"
#include <cmath>
#include <numeric>
#include <array>
namespace nm {
// IEEE CRC-32, shared by the packet payload and Matroska CodecPrivate.
uint32_t crc(const uint8_t *data, size_t n) {
  static constexpr auto table = [] {
    std::array<uint32_t, 256> entries{};
    for (uint32_t i = 0; i < entries.size(); ++i) {
      uint32_t v = i;
      for (int j = 0; j < 8; ++j)
        v = (v >> 1) ^ ((v & 1) ? 0xedb88320u : 0);
      entries[i] = v;
    }
    return entries;
  }();
  uint32_t value = 0xffffffffu;
  for (size_t i = 0; i < n; ++i)
    value = (value >> 8) ^ table[(value ^ data[i]) & 255];
  return ~value;
}
namespace {
void put(Bytes &dst, uint32_t x, int n) {
  for (int i = 0; i < n; i++)
    dst.push_back(uint8_t(x >> (8 * i)));
}
uint32_t read(const uint8_t *p, int n) {
  uint32_t x = 0;
  for (int i = 0; i < n; i++)
    x |= uint32_t(p[i]) << (8 * i);
  return x;
}
struct Tables {
  float scale[128];
  uint16_t cdf[128][128];
  double dct[8][8];
  Tables() {
    for (int i = 0; i < 128; i++) {
      double sigma = .08 * std::pow(18 / .08, i / 127.);
      scale[i] = float(sigma);
      double pmf[127], total = 0;
      for (int j = 0; j < 127; j++) {
        double f = 1 / (sigma * std::sqrt(2.));
        pmf[j] = std::max(1e-9, .5 * (std::erf((j - 62.5) * f) - std::erf((j - 63.5) * f)));
        total += pmf[j];
      }
      auto c = cdf[i];
      c[0] = 0;
      for (int j = 0; j < 127; j++)
        c[j + 1] = c[j] + std::max(1, int(std::floor(pmf[j] / total * (16384 - 127))));
      int add = 16384 - c[127];
      for (int j = 64; j < 128; j++)
        c[j] += add;
    }
    for (int i = 0; i < 8; i++)
      for (int j = 0; j < 8; j++)
        dct[i][j] = std::cos(std::acos(-1.) * (j + .5) * i / 8) * (i ? .5 : std::sqrt(.125));
  }
};
const Tables tables;
using Block = std::array<double, Group * 64>;
Block transform(const Block &x, int n, bool inverse) {
  Block y{};
  for (int t = 0; t < n; t += 8)
    for (int i = 0; i < 8; i++)
      for (int j = 0; j < 8; j++) {
        double coef = inverse ? tables.dct[j][i] : tables.dct[i][j];
        for (int k = 0; k < 64; k++)
          y[(t + i) * 64 + k] += coef * x[(t + j) * 64 + k];
      }
  return y;
}
Bytes trial(const Block &x, int frames, int mode, int step, int limit) {
  uint8_t symbols[Group * 64], idx[8]{};
  int squares[8]{};
  int n = frames * 64;
  for (int i = 0; i < n; i++) {
    double q = std::nearbyint(x[i] * 10000 / step);
    if (!(q >= -63 && q <= 63))
      return {};
    symbols[i] = uint8_t(q + 63);
    squares[i / 64 % mode] += int(q * q);
  }
  for (int j = 0; j < mode; j++) {
    double rms = std::sqrt(squares[j] * double(mode) / n);
    auto near = [&](float a, float b) { return std::abs(a - rms) < std::abs(b - rms); };
    idx[j] = uint8_t(std::min_element(tables.scale, tables.scale + 128, near) - tables.scale);
  }
  uint32_t state = 65536;
  uint16_t words[Group * 64];
  int count = 0;
  for (int i = n - 1; i >= 0; i--) {
    auto c = tables.cdf[idx[i / 64 % mode]];
    unsigned sym = symbols[i], start = c[sym], freq = c[sym + 1] - start;
    if (uint64_t(state) >= uint64_t(freq) << 18) {
      words[count++] = uint16_t(state);
      if (7 + mode + 2 * count > limit)
        return {};
      state >>= 16;
    }
    state = ((state / freq) << 14) + state % freq + start;
  }
  if (7 + mode + 2 * count > limit)
    return {};
  Bytes out;
  out.reserve(7 + mode + 2 * count);
  put(out, step, 2);
  put(out, mode, 1);
  put(out, state, 4);
  for (int i = 0; i < mode; i++)
    out.push_back(idx[i]);
  while (count)
    put(out, words[--count], 2);
  return out;
}
Bytes packet(const float *z, int n, int limit) {
  Block x{};
  std::copy_n(z, n * 64, x.begin());
  Bytes best;
  for (int mode : {1, 8}) {
    if (mode == 8)
      x = transform(x, n, false);
    int lo = 0, hi = 65535;
    Bytes candidate;
    while (hi - lo > 1) {
      int step = (lo + hi) / 2;
      auto a = trial(x, n, mode, step, limit);
      if (!a.empty()) {
        hi = step;
        candidate = std::move(a);
      } else
        lo = step;
    }
    if (!candidate.empty() && (best.empty() || hi < int(read(best.data(), 2)) ||
                               (hi == int(read(best.data(), 2)) && candidate < best)))
      best = std::move(candidate);
  }
  if (best.empty())
    throw std::runtime_error("Audio cannot fit the packet bitrate");
  Bytes out;
  put(out, crc(best.data(), best.size()), 4);
  out.insert(out.end(), best.begin(), best.end());
  return out;
}
void decode(const Bytes &raw, int n, float *dst) {
  auto fail = []() { throw std::runtime_error("Invalid NM9 packet"); };
  if (raw.size() < 12 || raw.size() > 8192 ||
      crc(raw.data() + 4, raw.size() - 4) != read(raw.data(), 4))
    fail();
  int step = read(raw.data() + 4, 2), mode = raw[6];
  if (!step || (mode != 1 && mode != 8) || raw.size() < size_t(11 + mode) ||
      (raw.size() - 11 - mode) % 2)
    fail();
  uint32_t state = read(raw.data() + 7, 4);
  auto idx = raw.data() + 11;
  auto p = idx + mode, end = raw.data() + raw.size();
  for (int j = 0; j < mode; j++)
    if (idx[j] >= 128)
      fail();
  Block x{};
  for (int i = 0; i < n * 64; i++) {
    auto c = tables.cdf[idx[i / 64 % mode]];
    int slot = state & 16383, sym = int(std::upper_bound(c, c + 128, slot) - c) - 1;
    state = (state >> 14) * (c[sym + 1] - c[sym]) + slot - c[sym];
    if (state < 65536) {
      if (p == end)
        fail();
      state = (state << 16) | read(p, 2);
      p += 2;
    }
    x[i] = (sym - 63) * (step / 10000.);
  }
  if (state != 65536 || p != end)
    fail();
  if (mode == 8)
    x = transform(x, n, true);
  std::transform(x.begin(), x.begin() + n * 64, dst, [](double v) { return float(v); });
}
} // namespace
void pack(Track &t, const Vec &z) {
  const int frames = padded(t.samples);
  if (z.size() != size_t(frames) * 64 || t.bps < 4000 || t.bps > 8000)
    throw std::runtime_error("Invalid packet input");
  t.packets.clear();
  int count = (frames + Group - 1) / Group;
  // Retain the reference LB01 budget per group. Allow one minimum
  // 320 ms group for files shorter than that.
  int64_t budget = std::max<uint64_t>(t.samples, 8 * Hop) * t.bps / (Rate * 8) - 8 - 6 * count;
  for (int i = 0; i < frames; i += Group) {
    int n = std::min(Group, frames - i);
    t.packets.push_back(packet(z.data() + i * 64, n, int(budget * n / frames)));
  }
}
Vec unpack(const Track &t) {
  int frames = padded(t.samples);
  if (t.packets.size() != size_t((frames + Group - 1) / Group))
    throw std::runtime_error("Packet count mismatch");
  Vec z(size_t(frames) * 64);
  for (int i = 0; i < frames; i += Group)
    decode(t.packets[i / Group], std::min(Group, frames - i), z.data() + i * 64);
  return z;
}
} // namespace nm
