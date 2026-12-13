#include "model.h"
#include <nlohmann/json.hpp>
#include <cmath>
#include <fstream>
#include <filesystem>
#include <cstring>
#include <array>
#include <cstdio>
#include <atomic>
#include <thread>
#include <future>
#ifdef __APPLE__
#include <CommonCrypto/CommonDigest.h>
#elif defined(_WIN32)
#include <windows.h>
#include <bcrypt.h>
#else
#include <openssl/sha.h>
#endif
namespace nm {
using Byte = uint8_t;
using Json = nlohmann::json;
namespace {
uint16_t u16(const Byte *p) { return p[0] + (p[1] << 8); }
uint32_t u32(const Byte *p) { return u16(p) + (uint32_t(u16(p + 2)) << 16); }
float number(uint32_t bits) {
  float result;
  std::memcpy(&result, &bits, 4);
  return result;
}
float fp16(int bits) {
  int e = (bits >> 10) & 31, m = bits & 1023;
  float x = e ? number(((e + 112) << 23) | (m << 13)) : float(m) * (1.f / 16777216);
  return bits & 32768 ? -x : x;
}
float rounded(float f) {
#if defined(__aarch64__) || defined(__FLT16_MANT_DIG__)
  return float((_Float16)f);
#else
  int e;
  (void)std::frexp(f, &e);
  float step = std::ldexp(1.f, std::max(-24, e - 11));
  return std::nearbyint(f / step) * step;
#endif
}
// Fixed-model rANS. Invert the CDF once per tensor instead of searching it per weight.
template <class Write>
void expand(uint32_t state, const Byte *p, const Byte *words, const Byte *end, int symbols,
            int count, Write write) {
  struct Cell {
    uint16_t symbol, start, freq;
  };
  std::array<Cell, 16384> table;
  for (int i = 0; i < symbols; i++) {
    int a = u16(p + 2 * i), b = u16(p + 2 * i + 2);
    std::fill(table.begin() + a, table.begin() + b,
              Cell{uint16_t(i), uint16_t(a), uint16_t(b - a)});
  }
  p = words;
  for (int i = 0; i < count; i++) {
    uint32_t slot = state & 16383;
    auto v = table[slot];
    write(i, int(v.symbol));
    state = v.freq * (state >> 14) + slot - v.start;
    if (state < 65536) {
      if (end - p < 2)
        throw std::runtime_error("Truncated weights");
      state = (state << 16) | u16(p);
      p += 2;
    }
  }
  if (state != 65536 || p != end)
    throw std::runtime_error("Corrupt weights");
}
struct Archive {
  const Byte *data;
  Json index;
  const Byte *bytes(const std::string &k) const {
    return data + index.at(k).at("data_offsets").at(0).get<size_t>();
  }
  Vec unpack(const std::string &name, const Json &info, bool packed) const {
    auto shape = info.at("shape").get<std::vector<int>>();
    int n = 1;
    for (int d : shape)
      n *= d;
    Vec w(n);
    if (!packed) {
      auto p = bytes(name);
      if (info.at("dtype") == "F16") {
        for (float &f : w) {
          f = fp16(u16(p));
          p += 2;
        }
      } else
        std::memcpy(w.data(), p, 4 * n);
      return w;
    }
    const bool half = info.at("dtype") == "float16";
    auto cdf = bytes(name + ".cdf");
    int symbols = index.at(name + ".cdf").at("shape").at(0).get<int>() - 1;
    const Byte *words = bytes(name + ".words");
    auto end = words + 2 * index.at(name + ".words").at("shape").at(0).get<int>();
    uint32_t state = u32(bytes(name + ".state"));
    if (info.at("encoding") == "group") {
      int group = info.at("group").get<int>();
      Vec scale(n / group);
      auto p = bytes(name + ".scale");
      for (float &s : scale) {
        s = fp16(u16(p));
        p += 2;
      }
      expand(state, cdf, words, end, symbols, n, [&](int i, int code) {
        float f = (code - symbols / 2) * scale[i / group];
        w[i] = half ? rounded(f) : f;
      });
    } else {
      int rows = shape.front(), width = n / rows;
      auto lo = bytes(name + ".sign_fraction");
      auto p = bytes(name + ".gain_bf16_bits");
      expand(state, cdf, words, end, 256, n, [&](int i, int e) {
        uint32_t b = lo[i];
        w[i] = number(((b & 128) << 24) | (uint32_t(e) << 23) | ((b & 127) << 16));
      });
      for (int j = 0; j < rows; j++) {
        auto a = w.data() + j * width;
        double sum = 0;
        for (int i = 0; i < width; i++)
          sum += a[i] * a[i];
        float k = number(uint32_t(u16(p + 2 * j)) << 16) / std::sqrt(sum);
        for (int i = 0; i < width; i++)
          a[i] = rounded(a[i] * k);
      }
    }
    return w;
  }
};
} // namespace
Weights read_weights(const std::string &path, bool encoder) {
  std::ifstream in(std::filesystem::u8path(path), std::ios::binary | std::ios::ate);
  if (!in)
    throw std::runtime_error("Cannot open model " + path);
  const bool expanded = in.tellg() == 350313672;
  if (!expanded && in.tellg() != std::streamoff(PackedModelBytes))
    throw InvalidModel("Expected an NM9 v1 SafeTensors model");
  std::vector<Byte> file(size_t(in.tellg()));
  in.seekg(0);
  if (!in.read((char *)file.data(), file.size()))
    throw std::runtime_error("Cannot read model");
  Byte hash[32];
#ifdef __APPLE__
  CC_SHA256(file.data(), static_cast<CC_LONG>(file.size()), hash);
#elif defined(_WIN32)
  if (BCryptHash(BCRYPT_SHA256_ALG_HANDLE, nullptr, 0, file.data(), static_cast<ULONG>(file.size()),
                 hash, 32) != 0)
    throw std::runtime_error("Cannot verify model SHA-256");
#else
  SHA256(file.data(), file.size(), hash);
#endif
  char hex[65];
  for (int i = 0; i < 32; i++)
    std::snprintf(hex + 2 * i, 3, "%02x", hash[i]);
  const char *digest = expanded
                           ? "dbfe833d472e1a45464c3b465fb107781846232373ddee09418c93afe684a1ac"
                           : "11fd4712ac2f33e7d46e01ee34de396ecff9882e94cc0f4dfd9864b31341b1d0";
  if (std::string(hex) != digest)
    throw InvalidModel("Wrong model SHA-256 for profile 1");
  // Only parse the pinned layout after verifying the full file, including sizes.
  auto start = file.data() + 8;
  auto data = start + u32(file.data());
  Archive archive{data, Json::parse(start, data)};
  const auto layout =
      expanded ? Json::object()
               : Json::parse(archive.index.at("__metadata__").at("layout").get<std::string>());
  // Independent tensors can be unpacked concurrently. Start the largest first.
  struct Task {
    std::string key;
    const Json *info;
    bool packed;
    size_t count;
    Vec values;
  };
  std::vector<Task> tasks;
  auto add = [&](const std::string &k, const Json &info, bool packed) {
    if (k[0] != (encoder ? 'E' : 'D'))
      return;
    size_t n = 1;
    for (auto &dim : info.at("shape"))
      n *= dim.get<size_t>();
    tasks.push_back({k, &info, packed, n, {}});
  };
  for (auto &[key, info] : layout.items())
    add(key, info, true);
  for (auto &[key, info] : archive.index.items()) {
    if (key == "__metadata__" || (info.at("dtype") != "F16" && info.at("dtype") != "F32"))
      continue;
    auto dot = key.rfind('.');
    if (key.substr(dot + 1) == "scale" && layout.contains(key.substr(0, dot)))
      continue;
    add(key, info, false);
  }
  std::sort(tasks.begin(), tasks.end(),
            [](const Task &a, const Task &b) { return a.count > b.count; });
  std::atomic<size_t> next{0};
  auto worker = [&]() {
    for (size_t i = next++; i < tasks.size(); i = next++) {
      auto &task = tasks[i];
      auto &name = task.key;
      auto &info = *task.info;
      task.values = archive.unpack(name, info, task.packed);
      // The plain checkpoint uses standard Conv1d / ConvTranspose1d kernel axes.
      if (expanded && name.compare(2, 6, "model.") == 0 && info.at("shape").size() == 3) {
        auto dims = info.at("shape").get<std::array<int, 3>>();
        bool trans = name.find(".conv_t1.weight") != std::string::npos;
        if (dims[2] == 1 && !trans)
          continue;
        Vec dst(task.count);
        for (int a = 0; a < dims[0]; a++)
          for (int b = 0; b < dims[1]; b++)
            for (int k = 0; k < dims[2]; k++) {
              int pos = trans ? (b * dims[2] + k) * dims[0] + a : (a * dims[2] + k) * dims[1] + b;
              dst[pos] = task.values[(a * dims[1] + b) * dims[2] + k];
            }
        task.values.swap(dst);
      }
    }
  };
  std::vector<std::future<void>> pending;
  auto threads = std::min(4u, std::thread::hardware_concurrency());
  for (unsigned i = 1; i < threads; i++)
    pending.push_back(std::async(std::launch::async, worker));
  worker();
  for (auto &job : pending)
    job.get();
  Weights weights;
  for (auto &task : tasks) {
    std::string name = task.key.substr(2);
    name.at(name.find('.')) = '/';
    weights.emplace(name, std::move(task.values));
  }
  return weights;
}
} // namespace nm
