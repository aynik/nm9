#include "codec.h"
#include <cstring>
#include <limits>
#include <array>
namespace nm {
namespace {
constexpr char CodecID[] = "A_NM9_1";
constexpr uint32_t SEG = 0x18538067, INFO = 0x1549A966, TRACKS = 0x1654AE6B, TAGS = 0x1254C367,
                   ATTACH = 0x1941A469, CLUSTER = 0x1F43B675, CUES = 0x1C53BB6B;
void append(Bytes &dst, const Bytes &src) { dst.insert(dst.end(), src.begin(), src.end()); }
Bytes join(std::initializer_list<Bytes> parts) {
  Bytes dst;
  for (auto &part : parts)
    append(dst, part);
  return dst;
}
Bytes number(uint64_t v, int bytes = 0) {
  if (!bytes) {
    bytes = 1;
    while (bytes < 8 && (v >> (8 * bytes)))
      bytes++;
  }
  Bytes out(bytes);
  for (int i = bytes - 1; i >= 0; i--) {
    out[i] = uint8_t(v);
    v >>= 8;
  }
  return out;
}
Bytes element(uint32_t id, const Bytes &payload) {
  int len = 1;
  while (payload.size() >= (uint64_t(1) << (7 * len)) - 1)
    ++len;
  return join({number(id), number((uint64_t(1) << (7 * len)) | payload.size(), len), payload});
}
Bytes str(uint32_t id, const std::string &value) {
  return element(id, Bytes(value.begin(), value.end()));
}
Bytes ui(uint32_t id, uint64_t value, int size = 0) { return element(id, number(value, size)); }
Bytes fp(uint32_t id, double value) {
  uint64_t bits;
  std::memcpy(&bits, &value, 8);
  return ui(id, bits, 8);
}
Bytes head(const std::vector<std::pair<uint32_t, size_t>> &list) {
  Bytes entries;
  for (auto &[id, offset] : list)
    append(entries, element(0x4DBB, join({element(0x53AB, number(id)), ui(0x53AC, offset, 8)})));
  return element(0x114D9B74, entries);
}
uint64_t value(const uint8_t *p, int n) {
  uint64_t a = 0;
  while (n-- > 0)
    a = (a << 8) | *p++;
  return a;
}
struct View {
  const uint8_t *p, *end;
  size_t size() const { return size_t(end - p); }
  uint64_t integer() const {
    if (size() > 8)
      throw std::runtime_error("Oversized EBML integer");
    return value(p, int(size()));
  }
  std::string text() const {
    auto e = end;
    while (e > p && !e[-1])
      --e;
    if (e - p > 1024 * 1024 || std::find(p, e, 0) != e)
      throw std::runtime_error("Invalid Matroska text");
    return std::string((const char *)p, e - p);
  }
  uint64_t vint(bool id) {
    if (p >= end || !*p)
      throw std::runtime_error("Malformed EBML integer");
    int n = 1;
    while (!(*p & (128 >> (n - 1))))
      ++n;
    if ((id && n > 4) || end - p < n)
      throw std::runtime_error("Invalid EBML width");
    uint64_t x = value(p, n);
    p += n;
    return id ? x : x ^ ((uint64_t)1 << (7 * n));
  }
  template <class Fn> void each(Fn fn) const {
    View rem = *this;
    while (rem.p < end) {
      auto id = uint32_t(rem.vint(true));
      uint64_t n = rem.vint(false);
      if (n > rem.size())
        throw std::runtime_error("Truncated Matroska element");
      fn(id, View{rem.p, rem.p + n});
      rem.p += n;
    }
  }
};
void parse_tags(View tags, Track &t) {
  tags.each([&](uint32_t id, View tag) {
    if (id != 0x7373)
      return;
    tag.each([&](uint32_t kind, View item) {
      if (kind != 0x67C8)
        return;
      std::string k, v;
      item.each([&](uint32_t key, View x) {
        if (key == 0x45A3)
          k = x.text();
        if (key == 0x4487)
          v = x.text();
      });
      if (!k.empty() && !v.empty())
        t.tags[k] = v;
    });
  });
}
void parse_cover(View attachments, Track &t) {
  attachments.each([&](uint32_t id, View file) {
    if (id != 0x61A7 || !t.cover.empty())
      return;
    std::string mime;
    View bytes{file.p, file.p};
    file.each([&](uint32_t key, View v) {
      if (key == 0x4660)
        mime = v.text();
      if (key == 0x465C)
        bytes = v;
    });
    if ((mime == "image/jpeg" || mime == "image/png" || mime == "image/webp") && bytes.size() &&
        bytes.size() <= 32 * 1024 * 1024) {
      t.mime = mime;
      t.cover.assign(bytes.p, bytes.end);
    }
  });
}
void parse_tracks(View tracks, Track &t) {
  tracks.each([&](uint32_t id, View track) {
    if (id != 0xAE)
      return;
    if (t.samples)
      throw std::runtime_error("Expected a single NM9 track");
    std::string codec;
    uint64_t type = 0, number = 0;
    track.each([&](uint32_t key, View x) {
      if (key == 0x86)
        codec = x.text();
      if (key == 0x83)
        type = x.integer();
      if (key == 0xD7)
        number = x.integer();
      if (key == 0x63A2) {
        if (x.size() != 20 || std::memcmp(x.p, "NM9\1", 4) || value(x.p + 16, 4) != crc(x.p, 16))
          throw std::runtime_error("Expected NM9 profile 1");
        t.bps = int(value(x.p + 4, 4));
        t.samples = value(x.p + 8, 8);
        padded(t.samples);
      }
    });
    if (codec != CodecID || number != 1 || type != 2 || !t.samples || t.bps < 4000 || t.bps > 8000)
      throw std::runtime_error(std::string("Expected an ") + CodecID + " audio track");
  });
}
} // namespace
Bytes mux(const Track &t) {
  auto ebml = element(0x1A45DFA3, join({ui(0x4286, 1), ui(0x42F7, 1), ui(0x42F2, 4), ui(0x42F3, 8),
                                        str(0x4282, "matroska"), ui(0x4287, 4), ui(0x4285, 2)}));
  Bytes info = join(
      {ui(0x2AD7B1, 1000000), fp(0x4489, t.samples / 48.), str(0x4D80, "nm9"), str(0x5741, "nm9")});
  if (t.tags.count("TITLE"))
    append(info, str(0x7BA9, t.tags.at("TITLE")));
  auto priv = join({number(0x4E4D3901), number(t.bps, 4), number(t.samples, 8)});
  append(priv, number(crc(priv.data(), priv.size()), 4));
  auto audio = element(0xE1, join({fp(0xB5, Rate), ui(0x9F, 2)}));
  auto track = element(
      0xAE, join({ui(0xD7, 1), ui(0x73C5, 1), ui(0x83, 2), ui(0x9C, 0), str(0x22B59C, "und"),
                  str(0x86, CodecID), element(0x63A2, priv), ui(0x56BB, 360000000), audio}));
  std::vector<std::pair<uint32_t, Bytes>> parts{{INFO, element(INFO, info)},
                                                {TRACKS, element(TRACKS, track)}};
  Bytes tags = element(0x63C0, ui(0x68CA, 50));
  for (auto &[k, v] : t.tags)
    if (k != "TITLE")
      append(tags, element(0x67C8, join({str(0x45A3, k), str(0x4487, v)})));
  parts.emplace_back(TAGS, element(TAGS, element(0x7373, tags)));
  if (!t.cover.empty()) {
    std::string ext = t.mime == "image/png" ? "png" : t.mime == "image/webp" ? "webp" : "jpg";
    auto image = join({str(0x466E, "cover." + ext), str(0x4660, t.mime), ui(0x46AE, 2),
                       element(0x465C, t.cover)});
    parts.emplace_back(ATTACH, element(ATTACH, element(0x61A7, image)));
  }
  // Fixed-width seek offsets let us place the index before the media.
  std::vector<std::pair<uint32_t, size_t>> index;
  for (auto &item : parts)
    index.emplace_back(item.first, 0);
  index.emplace_back(CUES, 0);
  size_t offset = head(index).size();
  for (size_t j = 0; j < parts.size(); j++) {
    index[j].second = offset;
    offset += parts[j].second.size();
  }
  Bytes media, cues;
  for (size_t i = 0; i < t.packets.size(); i += 10) {
    auto stamp = ui(0xB3, 1600 * i);
    auto pos = element(0xB7, join({ui(0xF7, 1), ui(0xF1, offset + media.size())}));
    append(cues, element(0xBB, join({stamp, pos})));
    Bytes cluster = ui(0xE7, 1600 * i);
    for (size_t j = i; j < std::min(i + 10, t.packets.size()); j++) {
      auto header = join({number(0x81), number(1600 * (j - i), 2), number(0)});
      auto block = element(0xA1, join({header, t.packets[j]}));
      auto duration = std::min<uint64_t>(Group * Hop, t.samples - j * Group * Hop);
      append(cluster, element(0xA0, join({block, ui(0x9B, (duration + 47) / 48)})));
    }
    append(media, element(CLUSTER, cluster));
  }
  index.back().second = offset + media.size();
  auto segment = head(index);
  for (auto &item : parts)
    append(segment, item.second);
  append(segment, media);
  append(segment, element(CUES, cues));
  return join({ebml, element(SEG, segment)});
}
Track demux(const Bytes &file) {
  if (file.size() < 40)
    throw std::runtime_error("Truncated file");
  Track t;
  bool matroska = false, segment = false;
  auto add = [&](View v) {
    if (v.size() < 5 || v.size() > 8196 || v.p[0] != 0x81 || (v.p[3] & 6) ||
        t.packets.size() >= 54000)
      throw std::runtime_error("Invalid NM9 block");
    t.packets.emplace_back(v.p + 4, v.end);
  };
  View{file.data(), file.data() + file.size()}.each([&](uint32_t id, View body) {
    if (id == 0x1A45DFA3)
      body.each([&](uint32_t k, View x) {
        if (k == 0x4282)
          matroska = x.text() == "matroska";
      });
    if (id != SEG)
      return;
    if (segment)
      throw std::runtime_error("Multiple segments");
    segment = true;
    body.each([&](uint32_t key, View v) {
      if (key == INFO)
        v.each([&](uint32_t k, View x) {
          if (k == 0x7BA9)
            t.tags["TITLE"] = x.text();
        });
      if (key == TRACKS)
        parse_tracks(v, t);
      if (key == TAGS)
        parse_tags(v, t);
      if (key == ATTACH)
        parse_cover(v, t);
      if (key == CLUSTER)
        v.each([&](uint32_t k, View item) {
          if (k == 0xA3)
            add(item);
          if (k == 0xA0)
            item.each([&](uint32_t b, View block) {
              if (b == 0xA1)
                add(block);
            });
        });
    });
  });
  if (!matroska || !segment || !t.samples ||
      t.packets.size() != size_t((padded(t.samples) + Group - 1) / Group))
    throw std::runtime_error("Invalid NM9 Matroska file");
  return t;
}
} // namespace nm
