#include "codec.h"
#include <nlohmann/json.hpp>
#include "nm9_process.h"
#include <cstdlib>
#include <array>
#include <iostream>
#include <iomanip>
#include <fstream>
#include <filesystem>
#include <chrono>
#include <cstring>
#include <cerrno>
#include <sstream>
#include <cmath>
namespace fs = std::filesystem;
namespace {
using namespace nm;
using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;
struct Options {
  enum Mode { None, Encode, Decode, Info } mode = None;
  Device device = Device::Auto;
  bool quiet = false, force = false, managed = false;
  int bps = 6000;
  fs::path input, output, model;
};
[[noreturn]] void fail(std::string s) { throw std::runtime_error(s); }
std::string printable(std::string s) {
  for (char &c : s)
    if (uint8_t(c) < 32 || c == 127)
      c = ' ';
  return s;
}
std::string fmt(double x, int digits) {
  std::ostringstream s;
  s << std::fixed << std::setprecision(digits) << x;
  return s.str();
}
std::string timecode(double t) {
  int s = int(std::clamp(t, 0., 9999999.));
  std::ostringstream out;
  out << std::setfill('0') << std::setw(2) << s / 60 << ':' << std::setw(2) << s % 60;
  return out.str();
}
class Progress {
  std::string title;
  Clock::time_point start = Clock::now(), prev{};
  int total;
  bool enabled;

public:
  Progress(std::string what, int n, bool quiet)
      : title(what), total(n), enabled(!quiet && terminal()) {
    show(0);
  }
  void show(int frames, bool final = false) {
    checkInterrupted();
    if (!enabled)
      return;
    auto now = Clock::now();
    if (!final && now - prev < std::chrono::milliseconds(100))
      return;
    prev = now;
    double elapsed = std::chrono::duration<double>(now - start).count();
    if (final)
      total = frames;
    double fraction = total ? std::min(final ? 1. : .9999, double(frames) / total) : 0;
    std::cerr << "\r\033[2K" << title << " |";
    for (int i = 0; i < 24; i++)
      std::cerr << (i < int(fraction * 24) ? "█" : "░");
    std::cerr << "| " << int(100 * fraction) << "% | " << frames << "/"
              << (total ? std::to_string(total) : "?") << " frames | " << timecode(elapsed) << "/"
              << (fraction ? timecode(elapsed * (1 / fraction - 1)) : "--:--")
              << " | RT: " << fmt(frames * .04 / std::max(.00001, elapsed), 1) << "x";
    if (final) {
      std::cerr << "\n";
      enabled = false;
    }
  }
  ~Progress() {
    if (enabled)
      std::cerr << "\n";
  }
};
Bytes capture(Args args, size_t limit) {
  Pipe pipe(std::move(args));
  Bytes data;
  std::array<uint8_t, 65536> temp;
  while (auto n = pipe.receive(temp.data(), temp.size())) {
    if (data.size() + n > limit)
      fail("Excessive metadata size");
    data.insert(data.end(), temp.data(), temp.data() + n);
  }
  pipe.finish();
  return data;
}
struct Temp {
  fs::path file;
  explicit Temp(const fs::path &target) : file(temporaryFile(target)) {}
  ~Temp() {
    std::error_code ignored;
    fs::remove(file, ignored);
  }
  void save(const Bytes &data) {
    std::ofstream out(file, std::ios::binary);
    out.write((const char *)data.data(), data.size());
    out.close();
    if (!out)
      fail("Output write failed");
  }
  void publish(const Options &o) {
    if (o.force)
      fs::rename(file, o.output);
    else
      fs::create_hard_link(file, o.output);
  }
};
// The model is shared by every preset and both codec directions.
constexpr char ModelName[] = "nm9-v1.safetensors";
constexpr char ModelUrl[] = "https://huggingface.co/maybepablo/nm9/resolve/"
                            "9f079aa6fcde4c0d97a4e3406005a4c8aa75f2dd/nm9-v1.safetensors";

void resolveModel(Options &o) {
  if (!o.model.empty())
    return;
  if (auto env = getenv("NM9_MODEL"); env && *env) {
    o.model = fs::u8path(env);
    return;
  }
  // Keep existing offline bundles usable without copying their weights.
  o.model = fs::path("models") / ModelName;
  if (fs::is_regular_file(o.model))
    return;
  o.model = executable().parent_path().parent_path() / o.model;
  if (fs::is_regular_file(o.model))
    return;
  o.model = cacheDirectory() / ModelName;
  o.managed = true;
}

Model loadModel(const Options &o, Backend &device) {
  auto load = [&](const fs::path &path) {
    return Model(device, path.u8string(), o.mode == Options::Encode);
  };
  if (!o.managed)
    return load(o.model);

  const auto dir = o.model.parent_path();
  fs::create_directories(dir);
  // Serialize first use across processes. Cached runs don't need a lock.
  std::unique_ptr<CacheLock> lock;
  for (;;) {
    if (fs::is_regular_file(o.model)) {
      try {
        return load(o.model);
      } catch (const InvalidModel &) {
        // Replace corrupt managed files only after a new download verifies.
      }
    }
    if (lock)
      break;
    lock = std::make_unique<CacheLock>(dir);
    // A concurrent invocation may already have populated the cache.
  }

  Temp tmp(o.model);
  if (!o.quiet)
    std::cerr << "Downloading NM9 model (101 MB) from Hugging Face…\n";
  Args args{"curl",
            "-q",
            "--fail",
            "--location",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "15",
            "--speed-limit",
            "1024",
            "--speed-time",
            "60",
            "--max-filesize",
            std::to_string(PackedModelBytes),
            "--show-error",
            !o.quiet && terminal() ? "--progress-bar" : "--silent",
            "--output",
            tmp.file.u8string(),
            ModelUrl};
  Pipe(std::move(args)).finish("Model download failed. Check your connection or use --model PATH");
  if (fs::file_size(tmp.file) != PackedModelBytes)
    fail("Incomplete NM9 model download");
  // The loader checks the pinned SHA-256 before parsing or publishing any data.
  auto model = load(tmp.file);
  fs::rename(tmp.file, o.model);
  return model;
}

struct Source {
  Track track;
  int channels = 0, rate = 0;
  double duration = 0;
};
void importTags(Tags &tags, const Json &object) {
  if (!object.contains("tags"))
    return;
  for (auto &[key, value] : object["tags"].items()) {
    std::string k = key, v = value.get<std::string>();
    for (char &c : k) {
      if (c == ' ' || c == '-')
        c = '_';
      if (c >= 'a' && c <= 'z')
        c -= 32;
    }
    if (k == "ENCODER" || k == "DURATION" || k == "VENDOR_ID" || k == "MAJOR_BRAND" ||
        k == "MINOR_VERSION" || k == "COMPATIBLE_BRANDS" || k == "HANDLER_NAME" ||
        k == "LANGUAGE" || k == "BPS" || k == "NUMBER_OF_BYTES" || k == "NUMBER_OF_FRAMES" ||
        k.empty() || v.empty())
      continue;
    if (k.size() > 128 || v.size() > 65536 ||
        k.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.") != std::string::npos)
      continue;
    if (k == "TRACKNUMBER")
      k = "TRACK";
    if (k == "ALBUMARTIST")
      k = "ALBUM_ARTIST";
    tags[k] = v;
  }
}
Source probe(const std::string &path) {
  auto data = capture({"ffprobe", "-v", "quiet", "-show_entries",
                       "format=duration:format_tags:stream=index,codec_type,codec_name,sample_rate,"
                       "channels,duration:stream_disposition=attached_pic:stream_tags",
                       "-of", "json", path},
                      4 * 1024 * 1024);
  auto result = Json::parse(data);
  Source info;
  auto &t = info.track;
  int pic = -1;
  for (auto &s : result["streams"]) {
    auto kind = s.value("codec_type", "");
    if (kind == "audio" && !info.rate) {
      info.rate = std::stoi(s.at("sample_rate").get<std::string>());
      info.channels = s.at("channels");
      importTags(t.tags, s);
    }
    if (kind == "video" && pic < 0 && s.contains("disposition") &&
        s.at("disposition").value("attached_pic", 0)) {
      auto type = s.value("codec_name", "");
      if (type == "mjpeg" || type == "png" || type == "webp") {
        t.mime = type == "mjpeg" ? "image/jpeg" : "image/" + type;
        pic = s.at("index");
      }
    }
  }
  if (!info.rate)
    fail("No audio track");
  auto &f = result["format"];
  importTags(t.tags, f);
  if (f.contains("duration"))
    info.duration = std::stod(f["duration"].get<std::string>());
  if (!std::isfinite(info.duration) || info.duration < 0 || info.duration > 86400)
    fail("Invalid input duration");
  if (pic >= 0)
    t.cover = capture({"ffmpeg", "-nostdin", "-v", "quiet", "-i", path, "-map",
                       "0:" + std::to_string(pic), "-frames:v", "1", "-c:v", "copy", "-f",
                       "image2pipe", "pipe:1"},
                      32 * 1024 * 1024);
  return info;
}
void showInfo(const Track &t, size_t bytes) {
  size_t coded = 0;
  for (const auto &b : t.packets)
    coded += b.size();
  auto kb = [&](size_t count) { return fmt(8. * count * Rate / t.samples / 1000, 3); };
  std::cout << "NM9 / Matroska · 48000 Hz stereo · " << timecode(t.samples / double(Rate)) << " · "
            << t.samples << " samples\n"
            << kb(coded) << " kbps audio · " << kb(bytes) << " kbps total · " << t.bps
            << " bits/s target\n";
  for (auto &[k, v] : t.tags)
    std::cout << printable(k) << " = " << printable(v) << "\n";
  if (!t.cover.empty())
    std::cout << "Cover · " << t.mime << " · " << t.cover.size() << " bytes\n";
}
void encode(const Options &o, Backend &device, Temp &dest) {
  auto in = fs::absolute(o.input).u8string();
  Source src = probe(in);
  auto net = loadModel(o, device);
  auto &t = src.track;
  t.bps = o.bps;
  if (!o.quiet) {
    auto label = device.name();
    label = label.substr(0, label.find(" / "));
    std::cout << printable(o.input.u8string()) << " (" << src.rate << "Hz " << src.channels << "ch "
              << timecode(src.duration) << ") → " << printable(o.output.u8string()) << " (" << label
              << " NM9 " << fmt(o.bps / 1000., 2) << "kbps)\n"
              << std::flush;
  }
  Pipe input({"ffmpeg", "-nostdin", "-v", "quiet", "-xerror", "-i", in, "-map", "0:a:0", "-ar",
              "48000", "-ac", "2", "-f", "f32le", "pipe:1"});
  Progress bar("Encoding", int(std::ceil(src.duration * 25)), o.quiet);
  Vec buffer, latents;
  int first = 0, done = 0, frames = 0;
  bool eof = false;
  while (!eof || done < frames) {
    if (!eof) {
      size_t start = buffer.size();
      buffer.resize(size_t(done + Tile + Context - first) * Hop * 2);
      size_t requested = (buffer.size() - start) * sizeof(float);
      auto n = input.receive(buffer.data() + start, requested);
      if (n % 8)
        fail("Truncated stereo sample");
      t.samples += n / 8;
      frames = padded(t.samples);
      if (n < requested) {
        eof = true;
        input.finish();
        buffer.resize(size_t(frames - first) * Hop * 2);
        if (done >= frames)
          break;
      }
    }
    int last = std::min(done + Tile, frames);
    int high = std::min(last + Context, frames);
    auto out = net.run(buffer.data(), high - first);
    checkInterrupted();
    latents.insert(latents.end(), out.begin() + (done - first) * 64,
                   out.begin() + (last - first) * 64);
    done = last;
    if (done >= frames && eof)
      break;
    int next = std::max(0, done - Context);
    buffer.erase(buffer.begin(), buffer.begin() + size_t(next - first) * Hop * 2);
    first = next;
    bar.show(done);
  }
  checkInterrupted();
  pack(t, latents);
  auto file = mux(t);
  dest.save(file);
  bar.show(frames, true);
}
Track loadTrack(const fs::path &path) {
  auto len = fs::file_size(path);
  if (len > 256 * 1024 * 1024)
    fail("Input exceeds the NM9 file limit");
  Bytes bytes(len);
  if (!std::ifstream(path, std::ios::binary).read((char *)bytes.data(), len))
    fail("Cannot read input");
  return demux(bytes);
}
void decode(const Options &o, Backend &device, Temp &dest) {
  auto t = loadTrack(o.input);
  auto z = unpack(t);
  int frames = int(z.size() / 64);
  auto ext = o.output.extension().u8string();
  for (auto &c : ext)
    c = char(std::tolower((unsigned char)c));
  bool flac = ext == ".flac";
  if (!flac && ext != ".wav")
    fail("Decode to .wav or .flac");
  auto net = loadModel(o, device);
  Args args{"ffmpeg", "-y",    "-v",  "quiet", "-nostdin", "-f",    "f32le",
            "-ar",    "48000", "-ac", "2",     "-i",       "pipe:0"};
  std::unique_ptr<Temp> cover;
  if (flac && !t.cover.empty()) {
    cover = std::make_unique<Temp>(o.output);
    cover->save(t.cover);
    args.insert(args.end(), {"-i", cover->file.u8string(), "-map", "0:a:0", "-map", "1:v:0", "-c:v",
                             "copy", "-disposition:v:0", "attached_pic"});
  }
  for (auto &[key, v] : t.tags) {
    if (key.size() > 128 || v.size() > 65536 ||
        key.find_first_not_of(
            "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_. -") !=
            std::string::npos)
      continue;
    std::string k = key;
    for (auto &c : k)
      c = char(std::tolower((unsigned char)c));
    args.insert(args.end(), {"-metadata", k + "=" + v});
  }
  if (flac)
    args.insert(args.end(), {"-c:a", "flac", "-sample_fmt", "s32", "-f", "flac"});
  else
    args.insert(args.end(), {"-c:a", "pcm_f32le", "-rf64", "auto", "-f", "wav"});
  args.push_back(dest.file.u8string());
  if (!o.quiet)
    std::cout << printable(o.input.u8string()) << " (NM9 " << fmt(t.bps / 1000., 2) << "kbps 2ch "
              << timecode(t.samples / double(Rate)) << ") → " << printable(o.output.u8string())
              << (flac ? " (FLAC 48000Hz)" : " (WAV 48000Hz)") << "\n"
              << std::flush;
  Pipe output(args, true);
  Progress bar("Decoding", frames, o.quiet);
  for (int j = 0; j < frames; j += Tile) {
    int begin = std::max(j - Context, 0), last = std::min(frames, j + Tile),
        end = std::min(frames, last + Context);
    auto y = net.run(z.data() + size_t(begin) * 64, end - begin);
    auto count = std::min<uint64_t>(t.samples, uint64_t(last) * Hop) - uint64_t(j) * Hop;
    output.send(y.data() + size_t(j - begin) * Hop * 2, count * 8);
    if (last < frames)
      bar.show(last);
  }
  output.finish();
  bar.show(frames, true);
}
void usage() {
  std::cout << R"(Usage: nm9 [options] <input> <output>
       nm9 --info <input.mka>

  -e, --encode         Encode audio to NM9 in Matroska
  -d, --decode         Decode to float WAV or 24-bit FLAC
  -i, --info           Verify packets and print metadata
      --quality LEVEL  low (4.55), mid (6.00), high (7.50 kbps)
      --bps RATE       Target 4000 to 8000 audio bits/s (default 6000)
      --model PATH     Use local weights (also settable via NM9_MODEL)
      --gpu            Require Metal or CUDA
      --cpu            Require CPU inference
  -f, --force          Replace an existing output on success
  -q, --quiet          Suppress output except errors
  -V, --version        Show version
  -h, --help           Show this help

The first encode or decode uses curl to download and cache the 101 MB model.
)";
}
Options parse(const Args &argv) {
  int argc = int(argv.size());
  Options o;
  Args names;
  bool positional = false, rate = false;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto arg = [&]() {
      if (++i == argc)
        fail("Missing argument for " + a);
      return std::string(argv[i]);
    };
    auto mode = [&](Options::Mode m) {
      if (o.mode != Options::None)
        fail("Choose one operation");
      o.mode = m;
    };
    if (positional || a.empty() || a.front() != '-')
      names.push_back(a);
    else if (a == "--")
      positional = true;
    else if (a == "-e" || a == "--encode")
      mode(Options::Encode);
    else if (a == "-d" || a == "--decode")
      mode(Options::Decode);
    else if (a == "-i" || a == "--info")
      mode(Options::Info);
    else if (a == "-V" || a == "--version") {
      std::cout << "nm9 " NM9_VERSION "\n";
      std::exit(0);
    } else if (a == "-h" || a == "--help") {
      usage();
      std::exit(0);
    } else if (a == "-q" || a == "--quiet")
      o.quiet = true;
    else if (a == "-f" || a == "--force")
      o.force = true;
    else if (a == "--model") {
      o.model = fs::u8path(arg());
      if (o.model.empty())
        fail("Expected a local model path");
    } else if (a == "--cpu" || a == "--gpu") {
      if (o.device != Device::Auto)
        fail("Choose one of --cpu or --gpu");
      o.device = a == "--cpu" ? Device::CPU : Device::GPU;
    } else if (a == "--bps" || a == "--quality") {
      if (rate)
        fail("Choose --quality or --bps");
      rate = true;
      auto v = arg();
      if (a == "--bps") {
        if (v.size() != 4 || v.find_first_not_of("0123456789") != std::string::npos)
          fail("Expected 4000 to 8000 bits/s");
        o.bps = std::stoi(v);
        if (o.bps < 4000 || o.bps > 8000)
          fail("Expected 4000 to 8000 bits/s");
      } else if (v == "low")
        o.bps = 4550;
      else if (v == "mid")
        o.bps = 6000;
      else if (v == "high")
        o.bps = 7500;
      else
        fail("Expected low, mid or high");
    } else
      fail("Unknown option " + a);
  }
  if (o.mode == Options::None || names.size() != (o.mode == Options::Info ? 1 : 2))
    fail("Use nm9 --help for usage");
  if (rate && o.mode != Options::Encode)
    fail("Bitrate applies only to encoding");
  o.input = fs::u8path(names.front());
  if (!fs::is_regular_file(o.input))
    fail("Input is not a regular file");
  if (o.mode == Options::Info) {
    if (o.device != Device::Auto || !o.model.empty())
      fail("--info does not use an inference device or model");
    return o;
  }
  o.output = fs::u8path(names[1]);
  if (fs::exists(o.output)) {
    if (fs::equivalent(o.output, o.input))
      fail("Input and output are the same file");
    if (!o.force)
      fail("Output exists. Use --force to replace it");
  }
  resolveModel(o);
  if (fs::weakly_canonical(fs::absolute(o.output)) == fs::weakly_canonical(fs::absolute(o.model)) ||
      (fs::exists(o.output) && fs::exists(o.model) && fs::equivalent(o.output, o.model)))
    fail("Refusing to overwrite the model");
  return o;
}
} // namespace
int nm::run(const Args &argv) {
  try {
    if (argv.size() == 1) {
      usage();
      return 0;
    }
    auto o = parse(argv);
    if (o.mode == Options::Info) {
      auto track = loadTrack(o.input);
      unpack(track);
      if (!o.quiet)
        showInfo(track, fs::file_size(o.input));
      return 0;
    }
    auto device = backend(o.device);
    auto run = [&]() {
      Temp file(o.output);
      if (!o.quiet && o.mode == Options::Decode)
        std::cout << "NM9 · " << device->name() << "\n" << std::flush;
      if (o.mode == Options::Encode)
        encode(o, *device, file);
      else
        decode(o, *device, file);
      checkInterrupted();
      file.publish(o);
    };
    try {
      run();
    } catch (const GpuError &e) {
      if (o.device != Device::Auto)
        throw;
      if (!o.quiet)
        std::cerr << "GPU failed (" << printable(e.what()) << "). Retrying on CPU.\n";
      device = backend(Device::CPU);
      run();
    }
    return 0;
  } catch (const std::exception &e) {
    if (interrupted)
      return 128 + interrupted;
    std::cerr << "nm9: " << printable(e.what()) << "\n";
    return 1;
  }
}
