/**
 * CLI option struct, argument parser, and usage banner for NM9.
 */
#pragma once

#include "core/constants.h"
#include "core/types.h"
#include "platform/process.h"

namespace nm {

struct Options {
  enum Mode { None, Encode, Decode, Info };

  Mode mode = None;
  Device device = Device::Auto;
  bool quiet = false;
  bool force = false;
  bool managed = false;
  int bps = kDefaultBitrateBps;
  fs::path input;
  fs::path output;
  fs::path model;
};

void printUsage();

// Parse argv and return validated Options (exits immediately on -h/-V).
Options parseOptions(const Args &argv);

} // namespace nm
