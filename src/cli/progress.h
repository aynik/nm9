/**
 * Terminal progress bar, atomic temp file helper, and display formatting.
 */
#pragma once

#include "core/types.h"
#include "platform/process.h"

#include <chrono>
#include <string>

namespace nm {

struct Backend;

[[noreturn]] inline void fail(const std::string &message) { throw std::runtime_error(message); }

std::string printable(std::string text);
std::string formatFixed(double value, int digits);
std::string formatTimecode(double seconds);
std::string formatCodecLabel(const Backend &device, int bps);

struct TempFile {
  fs::path file;

  explicit TempFile(const fs::path &target);
  ~TempFile();

  void save(const Bytes &data) const;
  void publish(const fs::path &output, bool force) const;
};

class Progress {
  std::string title_;
  std::chrono::steady_clock::time_point start_ = std::chrono::steady_clock::now();
  std::chrono::steady_clock::time_point prev_{};
  int total_;
  bool enabled_;

public:
  Progress(std::string title, int totalFrames, bool quiet);
  ~Progress();

  void show(int frames, bool finalUpdate = false);
};

} // namespace nm
