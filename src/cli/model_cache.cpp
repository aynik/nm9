/**
 * Resolve bundled/explicit/cached checkpoint paths and download nm9-v2 safely.
 */
#include "cli/model_cache.h"

#include "cli/progress.h"
#include "core/constants.h"

#include <cstdlib>
#include <iostream>
#include <memory>

namespace nm {

void resolveModelPath(Options &o) {
  if (!o.model.empty()) {
    return;
  }
  if (const char *env = std::getenv("NM9_MODEL"); env && *env) {
    o.model = fs::u8path(env);
    return;
  }
  // Keep offline bundles containing models/nm9-v2.safetensors usable without copying.
  o.model = fs::path("models") / kModelName;
  if (fs::is_regular_file(o.model)) {
    return;
  }
  o.model = executable().parent_path().parent_path() / o.model;
  if (fs::is_regular_file(o.model)) {
    return;
  }
  o.model = cacheDirectory() / kModelName;
  o.managed = true;
}

Model loadModel(const Options &o, Backend &device) {
  auto open = [&](const fs::path &path) {
    return Model(device, path.u8string(), o.mode == Options::Encode);
  };
  if (!o.managed) {
    return open(o.model);
  }

  const fs::path dir = o.model.parent_path();
  fs::create_directories(dir);
  // Serialize first download across processes; warm cache hits skip the lock.
  std::unique_ptr<CacheLock> lock;
  for (;;) {
    if (fs::is_regular_file(o.model)) {
      try {
        return open(o.model);
      } catch (const InvalidModel &) {
        // Replace a corrupt managed copy only after a fresh download verifies.
      }
    }
    if (lock) {
      break;
    }
    lock = std::make_unique<CacheLock>(dir);
  }

  TempFile tmp(o.model);
  if (!o.quiet) {
    std::cerr << "Downloading NM9 model (120 MB) from Hugging Face…\n";
  }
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
            std::to_string(kModelBytes),
            "--show-error",
            !o.quiet && terminal() ? "--progress-bar" : "--silent",
            "--output",
            tmp.file.u8string(),
            kModelUrl};
  Pipe(std::move(args)).finish("Model download failed. Check your connection or use --model PATH");
  if (fs::file_size(tmp.file) != kModelBytes) {
    fail("Incomplete NM9 model download");
  }
  // Verify SHA-256 and unpack before atomically publishing to the cache path.
  Model model = open(tmp.file);
  fs::rename(tmp.file, o.model);
  return model;
}

} // namespace nm
