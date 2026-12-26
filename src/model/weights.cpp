/**
 * SafeTensors checkpoint verification, parallel rANS/norm/raw unpacking,
 * and load-time weight folding for NM9 v2 (profile 1).
 */
#include "model/weights.h"

#include "core/constants.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <thread>

#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#elif defined(_WIN32)
#include <windows.h>
#include <bcrypt.h>
#else
#include <openssl/sha.h>
#endif

namespace nm {
namespace {

using Byte = uint8_t;
using Json = nlohmann::json;

uint16_t readU16(const Byte *p) { return uint16_t(p[0] + (p[1] << 8)); }

uint32_t readU32(const Byte *p) { return uint32_t(readU16(p)) + (uint32_t(readU16(p + 2)) << 16); }

float bitsToFloat(uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

float decodeFp16(int bits) {
  int exponent = (bits >> 10) & 31;
  int mantissa = bits & 1023;
  float magnitude = exponent ? bitsToFloat(((exponent + 112) << 23) | (mantissa << 13))
                             : float(mantissa) * (1.f / 16777216.f);
  return (bits & 32768) ? -magnitude : magnitude;
}

float roundToFp16(float value) {
#if defined(__aarch64__) || defined(__FLT16_MANT_DIG__)
  return float(static_cast<_Float16>(value));
#else
  int exponent;
  (void)std::frexp(value, &exponent);
  float step = std::ldexp(1.f, std::max(-24, exponent - 11));
  return std::nearbyint(value / step) * step;
#endif
}

std::string computeSha256Hex(const std::vector<Byte> &file) {
  Byte digest[32];
#ifdef __APPLE__
  CC_SHA256(file.data(), static_cast<CC_LONG>(file.size()), digest);
#elif defined(_WIN32)
  if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, const_cast<PUCHAR>(file.data()),
                 static_cast<ULONG>(file.size()), digest, sizeof(digest)) != 0) {
    throw std::runtime_error("Cannot verify model SHA-256");
  }
#else
  SHA256(file.data(), file.size(), digest);
#endif
  char hex[65];
  for (size_t i = 0; i < sizeof(digest); ++i) {
    std::snprintf(hex + 2 * i, 3, "%02x", digest[i]);
  }
  return std::string(hex, 64);
}

// Fixed-model 14-bit rANS decode. Invert the CDF once per tensor for O(1) lookup.
template <class WriteFn>
void expandRans(uint32_t state, const Byte *cdfBytes, const Byte *words, const Byte *end,
                int symbols, int count, WriteFn write) {
  struct Cell {
    uint16_t symbol;
    uint16_t start;
    uint16_t freq;
  };
  std::array<Cell, kRansProbScale> table;
  for (int i = 0; i < symbols; ++i) {
    int start = readU16(cdfBytes + 2 * i);
    int stop = readU16(cdfBytes + 2 * i + 2);
    std::fill(table.begin() + start, table.begin() + stop,
              Cell{uint16_t(i), uint16_t(start), uint16_t(stop - start)});
  }

  const Byte *cursor = words;
  for (int i = 0; i < count; ++i) {
    uint32_t slot = state & (kRansProbScale - 1);
    const Cell cell = table[slot];
    write(i, int(cell.symbol));
    state = cell.freq * (state >> kRansProbBits) + slot - cell.start;
    if (state < kRansNormLower) {
      if (end - cursor < 2) {
        throw std::runtime_error("Truncated weights");
      }
      state = (state << 16) | readU16(cursor);
      cursor += 2;
    }
  }
  if (state != kRansNormLower || cursor != end) {
    throw std::runtime_error("Corrupt weights");
  }
}

struct Archive {
  const Byte *data = nullptr;
  Json index;

  const Byte *tensorBytes(const std::string &key) const {
    return data + index.at(key).at("data_offsets").at(0).get<size_t>();
  }

  Vec unpackTensor(const std::string &name, const Json &info, bool packed) const {
    const auto shape = info.at("shape").get<std::vector<int>>();
    int count = 1;
    for (int dim : shape) {
      count *= dim;
    }
    Vec values(count);

    if (!packed) {
      const Byte *src = tensorBytes(name);
      if (info.at("dtype") == "F16") {
        for (float &v : values) {
          v = decodeFp16(readU16(src));
          src += 2;
        }
      } else {
        std::memcpy(values.data(), src, sizeof(float) * size_t(count));
      }
      return values;
    }

    const bool half = info.at("dtype") == "float16";
    const Byte *cdf = tensorBytes(name + ".cdf");
    const int symbols = index.at(name + ".cdf").at("shape").at(0).get<int>() - 1;
    const Byte *words = tensorBytes(name + ".words");
    const Byte *end = words + 2 * index.at(name + ".words").at("shape").at(0).get<int>();
    const uint32_t state = readU32(tensorBytes(name + ".state"));

    if (info.at("encoding") == "group") {
      const int group = info.at("group").get<int>();
      Vec scales(count / group);
      const Byte *scaleBytes = tensorBytes(name + ".scale");
      for (float &scale : scales) {
        scale = decodeFp16(readU16(scaleBytes));
        scaleBytes += 2;
      }
      expandRans(state, cdf, words, end, symbols, count, [&](int i, int code) {
        float val = (code - symbols / 2) * scales[i / group];
        values[i] = half ? roundToFp16(val) : val;
      });
      return values;
    }

    // Normalized BF16 representation: sign+mantissa bytes, rANS exponents, row gains.
    const int rows = shape.front();
    const int width = count / rows;
    const Byte *signFraction = tensorBytes(name + ".sign_fraction");
    const Byte *gainBytes = tensorBytes(name + ".gain_bf16_bits");
    expandRans(state, cdf, words, end, 256, count, [&](int i, int exponent) {
      uint32_t packedLo = signFraction[i];
      values[i] = bitsToFloat(((packedLo & 128u) << 24) | (uint32_t(exponent) << 23) |
                              ((packedLo & 127u) << 16));
    });
    for (int r = 0; r < rows; ++r) {
      float *row = values.data() + r * width;
      double sumSq = 0.0;
      for (int c = 0; c < width; ++c) {
        sumSq += double(row[c]) * double(row[c]);
      }
      const float gain = float(bitsToFloat(uint32_t(readU16(gainBytes + 2 * r)) << 16) /
                               std::sqrt(sumSq));
      for (int c = 0; c < width; ++c) {
        row[c] = roundToFp16(row[c] * gain);
      }
    }
    return values;
  }
};

Vec transpose(const Vec &x, int cols) {
  const int rows = int(x.size()) / cols;
  Vec y(x.size());
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) {
      y[c * rows + r] = x[r * cols + c];
    }
  }
  return y;
}

// Small matrix product evaluated once at load time (row-major [m, k] * [k, n]).
Vec matmulHost(const Vec &a, const Vec &b, int k) {
  const int m = int(a.size()) / k;
  const int n = int(b.size()) / k;
  Vec c(size_t(m) * size_t(n));
  for (int i = 0; i < m; ++i) {
    for (int l = 0; l < k; ++l) {
      const float aVal = a[i * k + l];
      for (int j = 0; j < n; ++j) {
        c[i * n + j] += aVal * b[l * n + j];
      }
    }
  }
  return c;
}

} // namespace

Weights readWeights(const std::string &path, bool encoder) {
  std::ifstream input(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
  if (!input) {
    throw std::runtime_error("Cannot open model " + path);
  }
  const std::streamoff size = input.tellg();
  if (size != std::streamoff(kModelBytes)) {
    throw InvalidModel("Expected an NM9 v2 SafeTensors model");
  }

  std::vector<Byte> file(static_cast<size_t>(size));
  input.seekg(0);
  if (!input.read(reinterpret_cast<char *>(file.data()), std::streamsize(file.size()))) {
    throw std::runtime_error("Cannot read model");
  }

  // Verify the pinned SHA-256 before parsing JSON headers or layout metadata.
  if (computeSha256Hex(file) != kModelSha256) {
    throw InvalidModel("Wrong model SHA-256 for profile 1");
  }

  const Byte *headerStart = file.data() + 8;
  const Byte *dataStart = headerStart + readU32(file.data());
  Archive archive{dataStart, Json::parse(headerStart, dataStart)};
  const Json layout =
      Json::parse(archive.index.at("__metadata__").at("layout").get<std::string>());

  struct Task {
    std::string key;
    const Json *info;
    bool packed;
    size_t count;
    Vec values;
  };
  std::vector<Task> tasks;
  const char sidePrefix = encoder ? 'E' : 'D';
  auto addTask = [&](const std::string &key, const Json &info, bool packed) {
    if (key.empty() || key[0] != sidePrefix) {
      return;
    }
    size_t count = 1;
    for (const auto &dim : info.at("shape")) {
      count *= dim.get<size_t>();
    }
    tasks.push_back({key, &info, packed, count, {}});
  };

  for (auto &[key, info] : layout.items()) {
    addTask(key, info, true);
  }
  for (auto &[key, info] : archive.index.items()) {
    if (key == "__metadata__" || (info.at("dtype") != "F16" && info.at("dtype") != "F32")) {
      continue;
    }
    const size_t dot = key.rfind('.');
    if (dot != std::string::npos && key.substr(dot + 1) == "scale" &&
        layout.contains(key.substr(0, dot))) {
      continue;
    }
    addTask(key, info, false);
  }

  // Largest tensors first minimizes parallel tail latency.
  std::sort(tasks.begin(), tasks.end(),
            [](const Task &a, const Task &b) { return a.count > b.count; });

  std::atomic<size_t> next{0};
  auto worker = [&]() {
    for (size_t i = next++; i < tasks.size(); i = next++) {
      Task &task = tasks[i];
      task.values = archive.unpackTensor(task.key, *task.info, task.packed);
    }
  };

  const unsigned threadCount = std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
  std::vector<std::future<void>> pending;
  for (unsigned i = 1; i < threadCount; ++i) {
    pending.push_back(std::async(std::launch::async, worker));
  }
  worker();
  for (auto &job : pending) {
    job.get();
  }

  Weights weights;
  for (Task &task : tasks) {
    std::string name = task.key.substr(2);
    name.at(name.find('.')) = '/';
    weights.emplace(std::move(name), std::move(task.values));
  }
  return weights;
}

void prepareWeights(Weights &w, bool encoder) {
  auto get = [&](const std::string &name) -> Vec & { return w.at(name); };

  if (encoder) {
    const Vec &white = get("anchor/white");
    const Vec &scale = get("anchor/scale");
    Vec base = matmulHost(white, get("lookup/skip"), kEncoderInputWidth);
    Vec &out = get("lookup/out");
    Vec &bias = get("lookup/bias");
    const Vec &anchorBase = get("anchor/base");
    const Vec &anchorDc = get("anchor/dc");

    for (size_t i = 0; i < base.size(); ++i) {
      base[i] = anchorBase[i] + base[i] * scale[i % kEncoderFeatureDim];
    }
    for (size_t i = 0; i < out.size(); ++i) {
      out[i] *= scale[i % kEncoderFeatureDim];
    }
    for (int i = 0; i < kEncoderFeatureDim; ++i) {
      bias[i] = anchorDc[i] + bias[i] * scale[i];
    }

    w["direct"] = transpose(base, kEncoderFeatureDim);
    w["key"] = transpose(matmulHost(white, get("lookup/proj"), kEncoderInputWidth),
                         kEncoderFeatureDim);
    w["mix"] = transpose(get("lookup/mix"), kEncoderFeatureDim);
    w["out"] = transpose(out, kEncoderFeatureDim);

    // Only the first 64 latent mean channels are used; drop the discarded variance half.
    get("model/conv2.weight").resize(kLatentChannels * 3 * kDecoderBaseDim);
    get("model/conv2.bias").resize(kLatentChannels);

    // Free consumed source tensors before uploading to device memory.
    for (const char *dead : {"anchor/white", "anchor/scale", "anchor/base", "anchor/dc",
                             "lookup/skip", "lookup/out", "lookup/proj", "lookup/mix"}) {
      w.erase(dead);
    }
  } else {
    const Vec &white = get("anchor/white");
    w["base"] = matmulHost(get("anchor/weight"), white, kDecoderFeatureDim);
    w["proj"] = transpose(matmulHost(white, get("lookup/proj"), kDecoderFeatureDim),
                          kLatentChannels);
    w["bank"] = matmulHost(get("lookup/bank"), get("anchor/out"), 4);

    // Reorder ConvTranspose1d kernels from [out, tap, in] to [tap, out, in] for GEMM.
    for (size_t i = 0; i < kDecoderStrides.size(); ++i) {
      Vec &kernel = get("model/blocks." + std::to_string(i) + ".conv_t1.weight");
      const int outChannels = 1024 >> i;
      const int taps = kDecoderConvT1Taps[i];
      const int inChannels = 2 * outChannels;
      Vec reordered(kernel.size());
      for (int c = 0; c < outChannels; ++c) {
        for (int t = 0; t < taps; ++t) {
          std::copy_n(&kernel[(c * taps + t) * inChannels], inChannels,
                      &reordered[(t * outChannels + c) * inChannels]);
        }
      }
      kernel.swap(reordered);
    }

    for (const char *dead : {"anchor/white", "anchor/weight", "anchor/out", "lookup/proj",
                             "lookup/bank"}) {
      w.erase(dead);
    }
  }

  // Precompute exp(alpha) and 1 / (exp(beta) + eps) for Snake activations.
  for (auto &[name, values] : w) {
    const bool isBeta = name.find(".beta") != std::string::npos;
    if (!isBeta && name.find(".alpha") == std::string::npos) {
      continue;
    }
    for (float &v : values) {
      v = std::clamp(std::exp(v), 1e-3f, 1e3f);
      if (isBeta) {
        v = 1.f / (v + 1e-9f);
      }
    }
  }
}

} // namespace nm
