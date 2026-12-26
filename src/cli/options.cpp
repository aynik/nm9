/**
 * CLI argument parsing, validation, and usage text.
 */
#include "cli/options.h"

#include "cli/model_cache.h"
#include "cli/progress.h"

#include <cstdlib>
#include <iostream>

namespace nm {

void printUsage() {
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

The first encode or decode uses curl to download and cache the 120 MB model.
)";
}

Options parseOptions(const Args &argv) {
  const int argc = int(argv.size());
  Options o;
  Args positionalArgs;
  bool onlyPositional = false;
  bool sawBitrate = false;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[size_t(i)];
    auto nextValue = [&]() -> std::string {
      if (++i == argc) {
        fail("Missing argument for " + a);
      }
      return argv[size_t(i)];
    };
    auto setMode = [&](Options::Mode mode) {
      if (o.mode != Options::None) {
        fail("Choose one operation");
      }
      o.mode = mode;
    };

    if (onlyPositional || a.empty() || a.front() != '-') {
      positionalArgs.push_back(a);
    } else if (a == "--") {
      onlyPositional = true;
    } else if (a == "-e" || a == "--encode") {
      setMode(Options::Encode);
    } else if (a == "-d" || a == "--decode") {
      setMode(Options::Decode);
    } else if (a == "-i" || a == "--info") {
      setMode(Options::Info);
    } else if (a == "-V" || a == "--version") {
      std::cout << "nm9 " NM9_VERSION "\n";
      std::exit(0);
    } else if (a == "-h" || a == "--help") {
      printUsage();
      std::exit(0);
    } else if (a == "-q" || a == "--quiet") {
      o.quiet = true;
    } else if (a == "-f" || a == "--force") {
      o.force = true;
    } else if (a == "--model") {
      o.model = fs::u8path(nextValue());
      if (o.model.empty()) {
        fail("Expected a local model path");
      }
    } else if (a == "--cpu" || a == "--gpu") {
      if (o.device != Device::Auto) {
        fail("Choose one of --cpu or --gpu");
      }
      o.device = (a == "--cpu") ? Device::CPU : Device::GPU;
    } else if (a == "--bps" || a == "--quality") {
      if (sawBitrate) {
        fail("Choose --quality or --bps");
      }
      sawBitrate = true;
      const std::string value = nextValue();
      if (a == "--bps") {
        if (value.size() != 4 || value.find_first_not_of("0123456789") != std::string::npos) {
          fail("Expected 4000 to 8000 bits/s");
        }
        o.bps = std::stoi(value);
        if (o.bps < kMinBitrateBps || o.bps > kMaxBitrateBps) {
          fail("Expected 4000 to 8000 bits/s");
        }
      } else if (value == "low") {
        o.bps = kLowBitrateBps;
      } else if (value == "mid") {
        o.bps = kMidBitrateBps;
      } else if (value == "high") {
        o.bps = kHighBitrateBps;
      } else {
        fail("Expected low, mid or high");
      }
    } else {
      fail("Unknown option " + a);
    }
  }

  const size_t expectedCount = (o.mode == Options::Info) ? 1 : 2;
  if (o.mode == Options::None || positionalArgs.size() != expectedCount) {
    fail("Use nm9 --help for usage");
  }
  if (sawBitrate && o.mode != Options::Encode) {
    fail("Bitrate applies only to encoding");
  }

  o.input = fs::u8path(positionalArgs.front());
  if (!fs::is_regular_file(o.input)) {
    fail("Input is not a regular file");
  }
  if (o.mode == Options::Info) {
    if (o.device != Device::Auto || !o.model.empty()) {
      fail("--info does not use an inference device or model");
    }
    return o;
  }

  o.output = fs::u8path(positionalArgs[1]);
  if (fs::exists(o.output)) {
    if (fs::equivalent(o.output, o.input)) {
      fail("Input and output are the same file");
    }
    if (!o.force) {
      fail("Output exists. Use --force to replace it");
    }
  }
  resolveModelPath(o);
  if (fs::weakly_canonical(fs::absolute(o.output)) == fs::weakly_canonical(fs::absolute(o.model)) ||
      (fs::exists(o.output) && fs::exists(o.model) && fs::equivalent(o.output, o.model))) {
    fail("Refusing to overwrite the model");
  }
  return o;
}

} // namespace nm
