/**
 * NM9 CLI entry point with automatic GPU-to-CPU fallback.
 */
#include "backend/backend.h"
#include "cli/options.h"
#include "cli/pipeline.h"
#include "cli/progress.h"
#include "format/packets.h"
#include "platform/process.h"

#include <iostream>

namespace nm {

int run(const Args &argv) {
  try {
    if (argv.size() == 1) {
      printUsage();
      return 0;
    }
    const Options o = parseOptions(argv);
    if (o.mode == Options::Info) {
      const Track track = loadTrack(o.input);
      unpack(track);
      if (!o.quiet) {
        showTrackInfo(track, size_t(fs::file_size(o.input)));
      }
      return 0;
    }

    auto device = backend(o.device);
    auto execute = [&]() {
      TempFile file(o.output);
      if (o.mode == Options::Encode) {
        encodeFile(o, *device, file);
      } else {
        decodeFile(o, *device, file);
      }
      checkInterrupted();
      file.publish(o.output, o.force);
    };

    try {
      execute();
    } catch (const GpuError &err) {
      if (o.device != Device::Auto) {
        throw;
      }
      if (!o.quiet) {
        std::cerr << "GPU failed (" << printable(err.what()) << "). Retrying on CPU.\n";
      }
      device = backend(Device::CPU);
      execute();
    }
    return 0;
  } catch (const std::exception &err) {
    if (interrupted) {
      return 128 + interrupted;
    }
    std::cerr << "nm9: " << printable(err.what()) << "\n";
    return 1;
  }
}

} // namespace nm
