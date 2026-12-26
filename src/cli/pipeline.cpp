/**
 * Tiled streaming encode, decode, and inspection pipelines for the NM9 CLI.
 */
#include "cli/pipeline.h"

#include "backend/backend.h"
#include "cli/media.h"
#include "cli/model_cache.h"
#include "core/constants.h"
#include "format/matroska.h"
#include "format/packets.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>

namespace nm {

Track loadTrack(const fs::path &path) {
  const auto length = fs::file_size(path);
  if (length > kMaxInputFileBytes) {
    fail("Input exceeds the NM9 file limit");
  }
  Bytes bytes(static_cast<size_t>(length));
  if (!std::ifstream(path, std::ios::binary).read(reinterpret_cast<char *>(bytes.data()),
                                                  std::streamsize(length))) {
    fail("Cannot read input");
  }
  return demux(bytes);
}

void showTrackInfo(const Track &track, size_t fileBytes) {
  size_t codedBytes = 0;
  for (const auto &packet : track.packets) {
    codedBytes += packet.size();
  }
  auto toKbps = [&](size_t bytes) {
    return formatFixed(8.0 * double(bytes) * kSampleRate / double(track.samples) / 1000.0, 3);
  };
  std::cout << "NM9 / Matroska · 48000 Hz stereo · "
            << formatTimecode(double(track.samples) / kSampleRate) << " · " << track.samples
            << " samples\n"
            << toKbps(codedBytes) << " kbps audio · " << toKbps(fileBytes) << " kbps total · "
            << track.bps << " bits/s target\n";
  for (const auto &[key, value] : track.tags) {
    std::cout << printable(key) << " = " << printable(value) << "\n";
  }
  if (!track.cover.empty()) {
    std::cout << "Cover · " << track.mime << " · " << track.cover.size() << " bytes\n";
  }
}

void encodeFile(const Options &o, Backend &device, TempFile &dest) {
  const std::string inPath = fs::absolute(o.input).u8string();
  SourceMedia source = probeMedia(inPath);
  Model net = loadModel(o, device);
  Track &track = source.track;
  track.bps = o.bps;

  if (!o.quiet) {
    std::cout << printable(o.input.u8string()) << " (" << source.sampleRate << "Hz "
              << source.channels << "ch " << formatTimecode(source.duration) << ") → "
              << printable(o.output.u8string()) << " (" << formatCodecLabel(device, track.bps)
              << ")\n"
              << std::flush;
  }

  Pipe input({"ffmpeg", "-nostdin", "-v", "quiet", "-xerror", "-i", inPath, "-map", "0:a:0", "-ar",
              "48000", "-ac", "2", "-f", "f32le", "pipe:1"});
  Progress bar("Encoding", int(std::ceil(source.duration * 25.0)), o.quiet);

  Vec pcmBuffer;
  Vec latents;
  int firstFrame = 0;
  int doneFrames = 0;
  int totalFrames = 0;
  bool eof = false;

  while (!eof || doneFrames < totalFrames) {
    if (!eof) {
      const size_t start = pcmBuffer.size();
      pcmBuffer.resize(size_t(doneFrames + kTileFrames + kContextFrames - firstFrame) *
                       kFloatsPerFrame);
      const size_t requestedBytes = (pcmBuffer.size() - start) * sizeof(float);
      const size_t received = input.receive(pcmBuffer.data() + start, requestedBytes);
      if (received % 8 != 0) {
        fail("Truncated stereo sample");
      }
      track.samples += received / 8;
      totalFrames = paddedFrames(track.samples);
      if (received < requestedBytes) {
        eof = true;
        input.finish();
        pcmBuffer.resize(size_t(totalFrames - firstFrame) * kFloatsPerFrame);
        if (doneFrames >= totalFrames) {
          break;
        }
      }
    }

    const int lastFrame = std::min(doneFrames + kTileFrames, totalFrames);
    const int windowEnd = std::min(lastFrame + kContextFrames, totalFrames);
    const Vec tileOut = net.run(pcmBuffer.data(), windowEnd - firstFrame);
    checkInterrupted();

    latents.insert(latents.end(),
                   tileOut.begin() + ptrdiff_t(doneFrames - firstFrame) * kLatentChannels,
                   tileOut.begin() + ptrdiff_t(lastFrame - firstFrame) * kLatentChannels);
    doneFrames = lastFrame;
    if (doneFrames >= totalFrames && eof) {
      break;
    }

    const int nextFirst = std::max(0, doneFrames - kContextFrames);
    pcmBuffer.erase(pcmBuffer.begin(),
                    pcmBuffer.begin() + ptrdiff_t(nextFirst - firstFrame) * kFloatsPerFrame);
    firstFrame = nextFirst;
    bar.show(doneFrames);
  }

  checkInterrupted();
  pack(track, latents);
  dest.save(mux(track));
  bar.show(totalFrames, true);
}

void decodeFile(const Options &o, Backend &device, TempFile &dest) {
  Track track = loadTrack(o.input);
  const Vec latents = unpack(track);
  const int totalFrames = int(latents.size() / kLatentChannels);

  std::string ext = o.output.extension().u8string();
  for (char &c : ext) {
    c = char(std::tolower(static_cast<unsigned char>(c)));
  }
  const bool writeFlac = (ext == ".flac");
  if (!writeFlac && ext != ".wav") {
    fail("Decode to .wav or .flac");
  }

  Model net = loadModel(o, device);
  Args args{"ffmpeg", "-y",    "-v",  "quiet", "-nostdin", "-f",    "f32le",
            "-ar",    "48000", "-ac", "2",     "-i",       "pipe:0"};

  std::unique_ptr<TempFile> coverFile;
  if (writeFlac && !track.cover.empty()) {
    coverFile = std::make_unique<TempFile>(o.output);
    coverFile->save(track.cover);
    args.insert(args.end(), {"-i", coverFile->file.u8string(), "-map", "0:a:0", "-map", "1:v:0",
                             "-c:v", "copy", "-disposition:v:0", "attached_pic"});
  }
  for (const auto &[rawKey, value] : track.tags) {
    if (rawKey.size() > 128 || value.size() > 65536 ||
        rawKey.find_first_not_of(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_. -") !=
            std::string::npos) {
      continue;
    }
    std::string lowerKey = rawKey;
    for (char &c : lowerKey) {
      c = char(std::tolower(static_cast<unsigned char>(c)));
    }
    args.insert(args.end(), {"-metadata", lowerKey + "=" + value});
  }
  if (writeFlac) {
    args.insert(args.end(), {"-c:a", "flac", "-sample_fmt", "s32", "-f", "flac"});
  } else {
    args.insert(args.end(), {"-c:a", "pcm_f32le", "-rf64", "auto", "-f", "wav"});
  }
  args.push_back(dest.file.u8string());

  if (!o.quiet) {
    std::cout << printable(o.input.u8string()) << " (" << formatCodecLabel(device, track.bps)
              << " 2ch " << formatTimecode(double(track.samples) / kSampleRate) << ") → "
              << printable(o.output.u8string())
              << (writeFlac ? " (FLAC 48000Hz)" : " (WAV 48000Hz)") << "\n"
              << std::flush;
  }

  Pipe output(args, true);
  Progress bar("Decoding", totalFrames, o.quiet);
  for (int start = 0; start < totalFrames; start += kTileFrames) {
    const int begin = std::max(start - kContextFrames, 0);
    const int last = std::min(totalFrames, start + kTileFrames);
    const int end = std::min(totalFrames, last + kContextFrames);
    const Vec audio = net.run(latents.data() + size_t(begin) * kLatentChannels, end - begin);
    const uint64_t emitSamples =
        std::min<uint64_t>(track.samples, uint64_t(last) * kSamplesPerFrame) -
        uint64_t(start) * kSamplesPerFrame;
    output.send(audio.data() + size_t(start - begin) * kFloatsPerFrame, emitSamples * 8);
    if (last < totalFrames) {
      bar.show(last);
    }
  }
  output.finish();
  bar.show(totalFrames, true);
}

} // namespace nm
