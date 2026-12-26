/**
 * NM9 profile 1 latent packet encoder and decoder.
 *
 * Groups up to 40 latent frames, tries direct coding (mode 1) and an
 * orthonormal 8-frame DCT (mode 8), binary-searches the finest quantization
 * step that fits the byte budget, and entropy-codes symbols with 14-bit rANS.
 *
 * Uses a tightened lower bound derived from the group's peak magnitude and
 * packs independent groups in parallel when at least 4 groups are present.
 */
#include "format/packets.h"

#include "core/constants.h"
#include "format/crc.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace nm {
namespace {

using Block = std::array<double, kFramesPerPacket * kLatentChannels>;

void writeLittleEndian(Bytes &dst, uint32_t value, int byteCount) {
  for (int i = 0; i < byteCount; ++i) {
    dst.push_back(uint8_t(value >> (8 * i)));
  }
}

uint32_t readLittleEndian(const uint8_t *src, int byteCount) {
  uint32_t value = 0;
  for (int i = 0; i < byteCount; ++i) {
    value |= uint32_t(src[i]) << (8 * i);
  }
  return value;
}

struct CodingTables {
  std::array<float, kNumScaleIndices> scale{};
  std::array<std::array<uint16_t, kNumScaleIndices>, kNumScaleIndices> cdf{};
  std::array<std::array<double, kFramesPerDctBlock>, kFramesPerDctBlock> dct{};

  CodingTables() {
    const double invSqrt2 = 1.0 / std::sqrt(2.0);
    for (int i = 0; i < kNumScaleIndices; ++i) {
      const double sigma = 0.08 * std::pow(18.0 / 0.08, i / double(kNumScaleIndices - 1));
      scale[i] = float(sigma);
      std::array<double, kNumQuantSymbols> pmf{};
      double total = 0.0;
      const double factor = invSqrt2 / sigma;
      for (int s = 0; s < kNumQuantSymbols; ++s) {
        const double low = (s - 62.5) * factor;
        const double high = (s - 63.5) * factor;
        pmf[s] = std::max(1e-9, 0.5 * (std::erf(low) - std::erf(high)));
        total += pmf[s];
      }
      auto &table = cdf[i];
      table[0] = 0;
      const int distributable = int(kRansProbScale) - kNumQuantSymbols;
      for (int s = 0; s < kNumQuantSymbols; ++s) {
        table[s + 1] =
            uint16_t(table[s] + std::max(1, int(std::floor(pmf[s] / total * distributable))));
      }
      const int remainder = int(kRansProbScale) - table[kNumQuantSymbols];
      for (int s = 64; s < kNumScaleIndices; ++s) {
        table[s] = uint16_t(table[s] + remainder);
      }
    }

    const double pi = std::acos(-1.0);
    const double dcScale = std::sqrt(1.0 / kFramesPerDctBlock);
    for (int i = 0; i < kFramesPerDctBlock; ++i) {
      const double norm = i ? 0.5 : dcScale;
      for (int j = 0; j < kFramesPerDctBlock; ++j) {
        dct[i][j] = std::cos(pi * (j + 0.5) * i / kFramesPerDctBlock) * norm;
      }
    }
  }
};

const CodingTables kTables;

Block applyDct8(const Block &input, int frames, bool inverse) {
  Block output{};
  for (int t = 0; t < frames; t += kFramesPerDctBlock) {
    for (int i = 0; i < kFramesPerDctBlock; ++i) {
      for (int j = 0; j < kFramesPerDctBlock; ++j) {
        const double coeff = inverse ? kTables.dct[j][i] : kTables.dct[i][j];
        for (int c = 0; c < kLatentChannels; ++c) {
          output[(t + i) * kLatentChannels + c] += coeff * input[(t + j) * kLatentChannels + c];
        }
      }
    }
  }
  return output;
}

Bytes tryEncodePacket(const Block &x, int frames, int mode, int step, int byteLimit) {
  std::array<uint8_t, kFramesPerPacket * kLatentChannels> symbols{};
  std::array<uint8_t, kFramesPerDctBlock> scaleIndices{};
  std::array<int, kFramesPerDctBlock> squareSums{};
  const int count = frames * kLatentChannels;
  const double invStep = double(kQuantStepScale) / double(step);

  for (int i = 0; i < count; ++i) {
    const double q = std::nearbyint(x[i] * invStep);
    if (!(q >= -kMaxQuantSymbol && q <= kMaxQuantSymbol)) {
      return {};
    }
    symbols[i] = uint8_t(q + kMaxQuantSymbol);
    squareSums[(i / kLatentChannels) % mode] += int(q * q);
  }

  for (int pos = 0; pos < mode; ++pos) {
    const double rms = std::sqrt(squareSums[pos] * double(mode) / double(count));
    auto closer = [&](float a, float b) { return std::abs(a - rms) < std::abs(b - rms); };
    scaleIndices[pos] =
        uint8_t(std::min_element(kTables.scale.begin(), kTables.scale.end(), closer) -
                kTables.scale.begin());
  }

  uint32_t state = kRansNormLower;
  std::array<uint16_t, kFramesPerPacket * kLatentChannels> words{};
  int wordCount = 0;
  for (int i = count - 1; i >= 0; --i) {
    const auto &table = kTables.cdf[scaleIndices[(i / kLatentChannels) % mode]];
    const unsigned sym = symbols[i];
    const unsigned start = table[sym];
    const unsigned freq = table[sym + 1] - start;
    if (uint64_t(state) >= uint64_t(freq) << 18) {
      words[wordCount++] = uint16_t(state);
      if (kPacketHeaderBytes + mode + 2 * wordCount > byteLimit) {
        return {};
      }
      state >>= 16;
    }
    state = ((state / freq) << kRansProbBits) + (state % freq) + start;
  }
  if (kPacketHeaderBytes + mode + 2 * wordCount > byteLimit) {
    return {};
  }

  Bytes out;
  out.reserve(size_t(kPacketHeaderBytes + mode + 2 * wordCount));
  writeLittleEndian(out, uint32_t(step), 2);
  writeLittleEndian(out, uint32_t(mode), 1);
  writeLittleEndian(out, state, 4);
  for (int pos = 0; pos < mode; ++pos) {
    out.push_back(scaleIndices[pos]);
  }
  while (wordCount > 0) {
    writeLittleEndian(out, words[--wordCount], 2);
  }
  return out;
}

Bytes encodePacket(const float *latents, int frames, int byteLimit) {
  Block values{};
  std::copy_n(latents, size_t(frames) * kLatentChannels, values.begin());
  Bytes best;

  for (int mode : {1, kFramesPerDctBlock}) {
    if (mode == kFramesPerDctBlock) {
      values = applyDct8(values, frames, false);
    }
    // Tighter safe lower bound: any step <= maxAbs * 10000 / 63.5 overflows [-63, 63].
    double maxAbs = 0.0;
    for (int i = 0; i < frames * kLatentChannels; ++i) {
      maxAbs = std::max(maxAbs, std::abs(values[i]));
    }
    int lo = std::max(0, int(std::floor(maxAbs * kQuantStepScale / 63.5)) - 1);
    lo = std::min(lo, 65534);
    int hi = 65535;
    Bytes candidate;
    while (hi - lo > 1) {
      const int mid = (lo + hi) / 2;
      Bytes trial = tryEncodePacket(values, frames, mode, mid, byteLimit);
      if (!trial.empty()) {
        hi = mid;
        candidate = std::move(trial);
      } else {
        lo = mid;
      }
    }
    if (!candidate.empty() &&
        (best.empty() || hi < int(readLittleEndian(best.data(), 2)) ||
         (hi == int(readLittleEndian(best.data(), 2)) && candidate < best))) {
      best = std::move(candidate);
    }
  }

  if (best.empty()) {
    throw std::runtime_error("Audio cannot fit the packet bitrate");
  }
  Bytes packet;
  packet.reserve(kCrcBytes + best.size());
  writeLittleEndian(packet, crc(best.data(), best.size()), kCrcBytes);
  packet.insert(packet.end(), best.begin(), best.end());
  return packet;
}

void decodePacket(const Bytes &raw, int frames, float *dst) {
  auto fail = []() { throw std::runtime_error("Invalid NM9 packet"); };
  if (raw.size() < size_t(kMinPacketBytes) || raw.size() > size_t(kMaxPacketBytes) ||
      crc(raw.data() + kCrcBytes, raw.size() - kCrcBytes) != readLittleEndian(raw.data(), 4)) {
    fail();
  }

  const int step = int(readLittleEndian(raw.data() + 4, 2));
  const int mode = raw[6];
  if (!step || (mode != 1 && mode != kFramesPerDctBlock) ||
      raw.size() < size_t(kCrcBytes + kPacketHeaderBytes + mode) ||
      (raw.size() - (kCrcBytes + kPacketHeaderBytes + mode)) % 2 != 0) {
    fail();
  }

  uint32_t state = readLittleEndian(raw.data() + 7, 4);
  const uint8_t *scaleIndices = raw.data() + 11;
  const uint8_t *cursor = scaleIndices + mode;
  const uint8_t *end = raw.data() + raw.size();
  for (int pos = 0; pos < mode; ++pos) {
    if (scaleIndices[pos] >= kNumScaleIndices) {
      fail();
    }
  }

  Block decoded{};
  const double stepScale = double(step) / double(kQuantStepScale);
  const int count = frames * kLatentChannels;
  for (int i = 0; i < count; ++i) {
    const auto &table = kTables.cdf[scaleIndices[(i / kLatentChannels) % mode]];
    const uint32_t slot = state & (kRansProbScale - 1);
    const int sym = int(std::upper_bound(table.begin(), table.end(), slot) - table.begin()) - 1;
    state = (state >> kRansProbBits) * (table[sym + 1] - table[sym]) + slot - table[sym];
    if (state < kRansNormLower) {
      if (cursor == end) {
        fail();
      }
      state = (state << 16) | readLittleEndian(cursor, 2);
      cursor += 2;
    }
    decoded[i] = (sym - kMaxQuantSymbol) * stepScale;
  }
  if (state != kRansNormLower || cursor != end) {
    fail();
  }
  if (mode == kFramesPerDctBlock) {
    decoded = applyDct8(decoded, frames, true);
  }
  std::transform(decoded.begin(), decoded.begin() + count, dst,
                 [](double value) { return float(value); });
}

} // namespace

void pack(Track &track, const Vec &latents) {
  const int frames = paddedFrames(track.samples);
  if (latents.size() != size_t(frames) * kLatentChannels || track.bps < kMinBitrateBps ||
      track.bps > kMaxBitrateBps) {
    throw std::runtime_error("Invalid packet input");
  }

  const int groupCount = (frames + kFramesPerPacket - 1) / kFramesPerPacket;
  track.packets.assign(size_t(groupCount), {});
  // Preserve the reference LB01 group budget (minimum 320 ms for short clips).
  const int64_t totalBudget =
      int64_t(std::max<uint64_t>(track.samples, kMinBudgetSamples) * uint64_t(track.bps) /
              (uint64_t(kSampleRate) * 8)) -
      8 - 6 * groupCount;

  auto encodeGroup = [&](int groupIndex) {
    const int frameOffset = groupIndex * kFramesPerPacket;
    const int groupFrames = std::min(kFramesPerPacket, frames - frameOffset);
    const int groupLimit = int(totalBudget * groupFrames / frames);
    track.packets[size_t(groupIndex)] =
        encodePacket(latents.data() + size_t(frameOffset) * kLatentChannels, groupFrames,
                     groupLimit);
  };

  if (groupCount < 4) {
    for (int g = 0; g < groupCount; ++g) {
      encodeGroup(g);
    }
    return;
  }

  const int workers =
      std::min({groupCount, 8, int(std::max(1u, std::thread::hardware_concurrency()))});
  std::atomic<int> nextGroup{0};
  std::mutex errorMutex;
  std::exception_ptr firstError;
  std::vector<std::thread> threads;
  threads.reserve(size_t(workers));
  for (int w = 0; w < workers; ++w) {
    threads.emplace_back([&]() {
      try {
        for (;;) {
          const int g = nextGroup.fetch_add(1, std::memory_order_relaxed);
          if (g >= groupCount) {
            break;
          }
          encodeGroup(g);
        }
      } catch (...) {
        std::lock_guard<std::mutex> lock(errorMutex);
        if (!firstError) {
          firstError = std::current_exception();
        }
      }
    });
  }
  for (auto &thread : threads) {
    thread.join();
  }
  if (firstError) {
    std::rethrow_exception(firstError);
  }
}

Vec unpack(const Track &track) {
  const int frames = paddedFrames(track.samples);
  const size_t expectedPackets = size_t((frames + kFramesPerPacket - 1) / kFramesPerPacket);
  if (track.packets.size() != expectedPackets) {
    throw std::runtime_error("Packet count mismatch");
  }
  Vec latents(size_t(frames) * kLatentChannels);
  for (int frame = 0; frame < frames; frame += kFramesPerPacket) {
    const int groupFrames = std::min(kFramesPerPacket, frames - frame);
    decodePacket(track.packets[size_t(frame / kFramesPerPacket)], groupFrames,
                 latents.data() + size_t(frame) * kLatentChannels);
  }
  return latents;
}

} // namespace nm
