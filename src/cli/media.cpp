/**
 * External FFprobe/FFmpeg helpers for probing audio, tags, and cover artwork.
 */
#include "cli/media.h"

#include "cli/progress.h"
#include "core/constants.h"
#include "platform/process.h"
#include <nlohmann/json.hpp>

#include <array>
#include <cmath>

namespace nm {
namespace {

using Json = nlohmann::json;

Bytes captureOutput(Args args, size_t maxBytes) {
  Pipe pipe(std::move(args));
  Bytes data;
  std::array<uint8_t, 65536> buffer{};
  while (const size_t n = pipe.receive(buffer.data(), buffer.size())) {
    if (data.size() + n > maxBytes) {
      fail("Excessive metadata size");
    }
    data.insert(data.end(), buffer.data(), buffer.data() + n);
  }
  pipe.finish();
  return data;
}

void importTags(Tags &tags, const Json &object) {
  if (!object.contains("tags")) {
    return;
  }
  for (const auto &[rawKey, rawVal] : object["tags"].items()) {
    std::string key = rawKey;
    const std::string value = rawVal.get<std::string>();
    for (char &c : key) {
      if (c == ' ' || c == '-') {
        c = '_';
      }
      if (c >= 'a' && c <= 'z') {
        c = char(c - 32);
      }
    }
    if (key == "ENCODER" || key == "DURATION" || key == "VENDOR_ID" || key == "MAJOR_BRAND" ||
        key == "MINOR_VERSION" || key == "COMPATIBLE_BRANDS" || key == "HANDLER_NAME" ||
        key == "LANGUAGE" || key == "BPS" || key == "NUMBER_OF_BYTES" ||
        key == "NUMBER_OF_FRAMES" || key.empty() || value.empty()) {
      continue;
    }
    if (key.size() > 128 || value.size() > 65536 ||
        key.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.") != std::string::npos) {
      continue;
    }
    if (key == "TRACKNUMBER") {
      key = "TRACK";
    } else if (key == "ALBUMARTIST") {
      key = "ALBUM_ARTIST";
    }
    tags[key] = value;
  }
}

} // namespace

SourceMedia probeMedia(const std::string &path) {
  const Bytes jsonBytes = captureOutput(
      {"ffprobe", "-v", "quiet", "-show_entries",
       "format=duration:format_tags:stream=index,codec_type,codec_name,sample_rate,"
       "channels,duration:stream_disposition=attached_pic:stream_tags",
       "-of", "json", path},
      4 * 1024 * 1024);
  const Json doc = Json::parse(jsonBytes);

  SourceMedia info;
  Track &track = info.track;
  int coverStreamIndex = -1;
  for (const auto &stream : doc["streams"]) {
    const std::string kind = stream.value("codec_type", "");
    if (kind == "audio" && !info.sampleRate) {
      info.sampleRate = std::stoi(stream.at("sample_rate").get<std::string>());
      info.channels = stream.at("channels").get<int>();
      importTags(track.tags, stream);
    } else if (kind == "video" && coverStreamIndex < 0 && stream.contains("disposition") &&
               stream.at("disposition").value("attached_pic", 0)) {
      const std::string codec = stream.value("codec_name", "");
      if (codec == "mjpeg" || codec == "png" || codec == "webp") {
        track.mime = (codec == "mjpeg") ? "image/jpeg" : "image/" + codec;
        coverStreamIndex = stream.at("index").get<int>();
      }
    }
  }
  if (!info.sampleRate) {
    fail("No audio track");
  }

  const auto &format = doc["format"];
  importTags(track.tags, format);
  if (format.contains("duration")) {
    info.duration = std::stod(format["duration"].get<std::string>());
  }
  if (!std::isfinite(info.duration) || info.duration < 0.0 || info.duration > kMaxDurationSeconds) {
    fail("Invalid input duration");
  }

  if (coverStreamIndex >= 0) {
    track.cover = captureOutput({"ffmpeg", "-nostdin", "-v", "quiet", "-i", path, "-map",
                                 "0:" + std::to_string(coverStreamIndex), "-frames:v", "1", "-c:v",
                                 "copy", "-f", "image2pipe", "pipe:1"},
                                kMaxCoverBytes);
  }
  return info;
}

} // namespace nm
