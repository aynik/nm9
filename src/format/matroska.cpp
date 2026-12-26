/**
 * Minimal EBML / Matroska reader and writer for single-track A_NM9_1 files.
 */
#include "format/matroska.h"

#include "core/constants.h"
#include "format/crc.h"

#include <algorithm>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nm {
namespace {

void append(Bytes &dst, const Bytes &src) { dst.insert(dst.end(), src.begin(), src.end()); }

Bytes join(std::initializer_list<Bytes> parts) {
  Bytes dst;
  for (const auto &part : parts) {
    append(dst, part);
  }
  return dst;
}

Bytes encodeBigEndian(uint64_t value, int byteCount = 0) {
  if (!byteCount) {
    byteCount = 1;
    while (byteCount < 8 && (value >> (8 * byteCount))) {
      ++byteCount;
    }
  }
  Bytes out(static_cast<size_t>(byteCount));
  for (int i = byteCount - 1; i >= 0; --i) {
    out[size_t(i)] = uint8_t(value);
    value >>= 8;
  }
  return out;
}

Bytes makeElement(uint32_t id, const Bytes &payload) {
  int width = 1;
  while (payload.size() >= (uint64_t(1) << (7 * width)) - 1) {
    ++width;
  }
  return join({encodeBigEndian(id),
               encodeBigEndian((uint64_t(1) << (7 * width)) | payload.size(), width), payload});
}

Bytes makeStringElement(uint32_t id, const std::string &value) {
  return makeElement(id, Bytes(value.begin(), value.end()));
}

Bytes makeUintElement(uint32_t id, uint64_t value, int width = 0) {
  return makeElement(id, encodeBigEndian(value, width));
}

Bytes makeFloatElement(uint32_t id, double value) {
  uint64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return makeUintElement(id, bits, 8);
}

Bytes makeSeekHead(const std::vector<std::pair<uint32_t, size_t>> &entries) {
  Bytes payload;
  for (const auto &[id, offset] : entries) {
    append(payload, makeElement(ebml::kSeek, join({makeElement(ebml::kSeekId, encodeBigEndian(id)),
                                                   makeUintElement(ebml::kSeekPosition, offset,
                                                                   8)})));
  }
  return makeElement(ebml::kSeekHead, payload);
}

uint64_t readBigEndian(const uint8_t *src, int byteCount) {
  uint64_t value = 0;
  while (byteCount-- > 0) {
    value = (value << 8) | *src++;
  }
  return value;
}

struct EbmlView {
  const uint8_t *p = nullptr;
  const uint8_t *end = nullptr;

  size_t size() const { return size_t(end - p); }

  uint64_t readUint() const {
    if (size() > 8) {
      throw std::runtime_error("Oversized EBML integer");
    }
    return readBigEndian(p, int(size()));
  }

  std::string readText() const {
    const uint8_t *trimEnd = end;
    while (trimEnd > p && !trimEnd[-1]) {
      --trimEnd;
    }
    if (trimEnd - p > 1024 * 1024 || std::find(p, trimEnd, 0) != trimEnd) {
      throw std::runtime_error("Invalid Matroska text");
    }
    return std::string(reinterpret_cast<const char *>(p), size_t(trimEnd - p));
  }

  uint64_t readVint(bool isId) {
    if (p >= end || !*p) {
      throw std::runtime_error("Malformed EBML integer");
    }
    int width = 1;
    while (!(*p & (128 >> (width - 1)))) {
      ++width;
    }
    if ((isId && width > 4) || end - p < width) {
      throw std::runtime_error("Invalid EBML width");
    }
    const uint64_t raw = readBigEndian(p, width);
    p += width;
    return isId ? raw : raw ^ (uint64_t(1) << (7 * width));
  }

  template <class Fn> void forEach(Fn fn) const {
    EbmlView cursor = *this;
    while (cursor.p < end) {
      const auto id = uint32_t(cursor.readVint(true));
      const uint64_t length = cursor.readVint(false);
      if (length > cursor.size()) {
        throw std::runtime_error("Truncated Matroska element");
      }
      fn(id, EbmlView{cursor.p, cursor.p + length});
      cursor.p += length;
    }
  }
};

void parseTags(EbmlView tags, Track &track) {
  tags.forEach([&](uint32_t id, EbmlView tag) {
    if (id != ebml::kTag) {
      return;
    }
    tag.forEach([&](uint32_t kind, EbmlView item) {
      if (kind != ebml::kSimpleTag) {
        return;
      }
      std::string key;
      std::string value;
      item.forEach([&](uint32_t field, EbmlView view) {
        if (field == ebml::kTagName) {
          key = view.readText();
        } else if (field == ebml::kTagString) {
          value = view.readText();
        }
      });
      if (!key.empty() && !value.empty()) {
        track.tags[key] = value;
      }
    });
  });
}

void parseCover(EbmlView attachments, Track &track) {
  attachments.forEach([&](uint32_t id, EbmlView file) {
    if (id != ebml::kAttachedFile || !track.cover.empty()) {
      return;
    }
    std::string mime;
    EbmlView data{file.p, file.p};
    file.forEach([&](uint32_t field, EbmlView view) {
      if (field == ebml::kFileMimeType) {
        mime = view.readText();
      } else if (field == ebml::kFileData) {
        data = view;
      }
    });
    const bool supportedMime =
        mime == "image/jpeg" || mime == "image/png" || mime == "image/webp";
    if (supportedMime && data.size() > 0 && data.size() <= kMaxCoverBytes) {
      track.mime = mime;
      track.cover.assign(data.p, data.end);
    }
  });
}

void parseTracks(EbmlView tracks, Track &track) {
  tracks.forEach([&](uint32_t id, EbmlView entry) {
    if (id != ebml::kTrackEntry) {
      return;
    }
    if (track.samples) {
      throw std::runtime_error("Expected a single NM9 track");
    }
    std::string codec;
    uint64_t type = 0;
    uint64_t number = 0;
    entry.forEach([&](uint32_t field, EbmlView view) {
      if (field == ebml::kCodecIdElem) {
        codec = view.readText();
      } else if (field == ebml::kTrackType) {
        type = view.readUint();
      } else if (field == ebml::kTrackNumber) {
        number = view.readUint();
      } else if (field == ebml::kCodecPrivate) {
        if (view.size() != kCodecPrivateBytes || std::memcmp(view.p, "NM9\1", 4) != 0 ||
            readBigEndian(view.p + 16, 4) != crc(view.p, 16)) {
          throw std::runtime_error("Expected NM9 profile 1");
        }
        track.bps = int(readBigEndian(view.p + 4, 4));
        track.samples = readBigEndian(view.p + 8, 8);
        paddedFrames(track.samples);
      }
    });
    if (codec != kCodecId || number != kAudioTrackNumber || type != kAudioTrackType ||
        !track.samples || track.bps < kMinBitrateBps || track.bps > kMaxBitrateBps) {
      throw std::runtime_error(std::string("Expected an ") + kCodecId + " audio track");
    }
  });
}

} // namespace

Bytes mux(const Track &track) {
  const Bytes header = makeElement(
      ebml::kHeader, join({makeUintElement(ebml::kVersion, 1),
                           makeUintElement(ebml::kReadVersion, 1),
                           makeUintElement(ebml::kMaxIdLength, 4),
                           makeUintElement(ebml::kMaxSizeLength, 8),
                           makeStringElement(ebml::kDocType, "matroska"),
                           makeUintElement(ebml::kDocTypeVersion, 4),
                           makeUintElement(ebml::kDocTypeReadVersion, 2)}));

  Bytes info = join({makeUintElement(ebml::kTimestampScale, 1000000),
                     makeFloatElement(ebml::kDuration, track.samples / 48.0),
                     makeStringElement(ebml::kMuxingApp, "nm9"),
                     makeStringElement(ebml::kWritingApp, "nm9")});
  if (track.tags.count("TITLE")) {
    append(info, makeStringElement(ebml::kTitle, track.tags.at("TITLE")));
  }

  Bytes codecPrivate = join({encodeBigEndian(kCodecPrivateMagic),
                             encodeBigEndian(uint64_t(track.bps), 4),
                             encodeBigEndian(track.samples, 8)});
  append(codecPrivate, encodeBigEndian(crc(codecPrivate.data(), codecPrivate.size()), 4));

  const Bytes audio = makeElement(ebml::kAudio, join({makeFloatElement(ebml::kSamplingFrequency,
                                                                       kSampleRate),
                                                      makeUintElement(ebml::kChannels, kChannels)}));
  const Bytes trackEntry = makeElement(
      ebml::kTrackEntry, join({makeUintElement(ebml::kTrackNumber, kAudioTrackNumber),
                               makeUintElement(ebml::kTrackUid, 1),
                               makeUintElement(ebml::kTrackType, kAudioTrackType),
                               makeUintElement(ebml::kFlagLacing, 0),
                               makeStringElement(ebml::kLanguage, "und"),
                               makeStringElement(ebml::kCodecIdElem, kCodecId),
                               makeElement(ebml::kCodecPrivate, codecPrivate),
                               makeUintElement(ebml::kSeekPreRoll, kSeekPreRollNs), audio}));

  std::vector<std::pair<uint32_t, Bytes>> sections{
      {ebml::kInfo, makeElement(ebml::kInfo, info)},
      {ebml::kTracks, makeElement(ebml::kTracks, trackEntry)}};

  Bytes tagPayload = makeElement(ebml::kTargets, makeUintElement(ebml::kTargetTypeValue, 50));
  for (const auto &[key, value] : track.tags) {
    if (key != "TITLE") {
      append(tagPayload,
             makeElement(ebml::kSimpleTag, join({makeStringElement(ebml::kTagName, key),
                                                 makeStringElement(ebml::kTagString, value)})));
    }
  }
  sections.emplace_back(ebml::kTags, makeElement(ebml::kTags, makeElement(ebml::kTag, tagPayload)));

  if (!track.cover.empty()) {
    const std::string ext =
        track.mime == "image/png" ? "png" : track.mime == "image/webp" ? "webp" : "jpg";
    const Bytes image = join({makeStringElement(ebml::kFileName, "cover." + ext),
                              makeStringElement(ebml::kFileMimeType, track.mime),
                              makeUintElement(ebml::kFileUid, 2),
                              makeElement(ebml::kFileData, track.cover)});
    sections.emplace_back(
        ebml::kAttachments, makeElement(ebml::kAttachments, makeElement(ebml::kAttachedFile, image)));
  }

  // Fixed-width seek positions let us emit SeekHead before Clusters and Cues.
  std::vector<std::pair<uint32_t, size_t>> seekEntries;
  for (const auto &[id, _] : sections) {
    seekEntries.emplace_back(id, 0);
  }
  seekEntries.emplace_back(ebml::kCues, 0);
  size_t offset = makeSeekHead(seekEntries).size();
  for (size_t i = 0; i < sections.size(); ++i) {
    seekEntries[i].second = offset;
    offset += sections[i].second.size();
  }

  Bytes media;
  Bytes cues;
  for (size_t i = 0; i < track.packets.size(); i += kPacketsPerCluster) {
    const uint64_t timestampMs = kPacketDurationMs * i;
    const Bytes cuePos = makeElement(
        ebml::kCueTrackPositions,
        join({makeUintElement(ebml::kCueTrack, kAudioTrackNumber),
              makeUintElement(ebml::kCueClusterPosition, offset + media.size())}));
    append(cues, makeElement(ebml::kCuePoint,
                             join({makeUintElement(ebml::kCueTime, timestampMs), cuePos})));

    Bytes cluster = makeUintElement(ebml::kClusterTimestamp, timestampMs);
    const size_t clusterEnd = std::min(i + kPacketsPerCluster, track.packets.size());
    for (size_t j = i; j < clusterEnd; ++j) {
      const Bytes blockHeader = join({encodeBigEndian(0x81),
                                      encodeBigEndian(kPacketDurationMs * (j - i), 2),
                                      encodeBigEndian(0)});
      const Bytes block = makeElement(ebml::kBlock, join({blockHeader, track.packets[j]}));
      const uint64_t samples =
          std::min<uint64_t>(uint64_t(kFramesPerPacket) * kSamplesPerFrame,
                             track.samples - j * uint64_t(kFramesPerPacket) * kSamplesPerFrame);
      append(cluster, makeElement(ebml::kBlockGroup,
                                  join({block, makeUintElement(ebml::kBlockDuration,
                                                               (samples + 47) / 48)})));
    }
    append(media, makeElement(ebml::kCluster, cluster));
  }

  seekEntries.back().second = offset + media.size();
  Bytes segment = makeSeekHead(seekEntries);
  for (const auto &[_, body] : sections) {
    append(segment, body);
  }
  append(segment, media);
  append(segment, makeElement(ebml::kCues, cues));
  return join({header, makeElement(ebml::kSegment, segment)});
}

Track demux(const Bytes &file) {
  if (file.size() < 40) {
    throw std::runtime_error("Truncated file");
  }
  Track track;
  bool isMatroska = false;
  bool sawSegment = false;

  auto pushBlock = [&](EbmlView block) {
    if (block.size() < 5 || block.size() > size_t(kMaxPacketBytes) + 4 || block.p[0] != 0x81 ||
        (block.p[3] & 6) || track.packets.size() >= size_t(kMaxPacketsPerFile)) {
      throw std::runtime_error("Invalid NM9 block");
    }
    track.packets.emplace_back(block.p + 4, block.end);
  };

  EbmlView{file.data(), file.data() + file.size()}.forEach([&](uint32_t id, EbmlView body) {
    if (id == ebml::kHeader) {
      body.forEach([&](uint32_t field, EbmlView view) {
        if (field == ebml::kDocType) {
          isMatroska = view.readText() == "matroska";
        }
      });
      return;
    }
    if (id != ebml::kSegment) {
      return;
    }
    if (sawSegment) {
      throw std::runtime_error("Multiple segments");
    }
    sawSegment = true;
    body.forEach([&](uint32_t section, EbmlView view) {
      if (section == ebml::kInfo) {
        view.forEach([&](uint32_t field, EbmlView x) {
          if (field == ebml::kTitle) {
            track.tags["TITLE"] = x.readText();
          }
        });
      } else if (section == ebml::kTracks) {
        parseTracks(view, track);
      } else if (section == ebml::kTags) {
        parseTags(view, track);
      } else if (section == ebml::kAttachments) {
        parseCover(view, track);
      } else if (section == ebml::kCluster) {
        view.forEach([&](uint32_t itemId, EbmlView item) {
          if (itemId == ebml::kSimpleBlock) {
            pushBlock(item);
          } else if (itemId == ebml::kBlockGroup) {
            item.forEach([&](uint32_t bId, EbmlView block) {
              if (bId == ebml::kBlock) {
                pushBlock(block);
              }
            });
          }
        });
      }
    });
  });

  if (!isMatroska || !sawSegment || !track.samples ||
      track.packets.size() !=
          size_t((paddedFrames(track.samples) + kFramesPerPacket - 1) / kFramesPerPacket)) {
    throw std::runtime_error("Invalid NM9 Matroska file");
  }
  return track;
}

} // namespace nm
