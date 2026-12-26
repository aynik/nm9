/**
 * Terminal progress bar, atomic temporary file publishing, and formatting.
 */
#include "cli/progress.h"

#include "backend/backend.h"
#include "core/constants.h"

#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace nm {

std::string printable(std::string text) {
  for (char &c : text) {
    if (uint8_t(c) < 32 || c == 127) {
      c = ' ';
    }
  }
  return text;
}

std::string formatFixed(double value, int digits) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(digits) << value;
  return out.str();
}

std::string formatTimecode(double seconds) {
  const int whole = int(std::clamp(seconds, 0.0, 9999999.0));
  std::ostringstream out;
  out << std::setfill('0') << std::setw(2) << whole / 60 << ':' << std::setw(2) << whole % 60;
  return out.str();
}

std::string formatCodecLabel(const Backend &device, int bps) {
  const std::string devName = device.name();
  return devName.substr(0, devName.find(" / ")) + " NM9 " + formatFixed(bps / 1000.0, 2) + "kbps";
}

TempFile::TempFile(const fs::path &target) : file(temporaryFile(target)) {}

TempFile::~TempFile() {
  std::error_code ignored;
  fs::remove(file, ignored);
}

void TempFile::save(const Bytes &data) const {
  std::ofstream out(file, std::ios::binary);
  out.write(reinterpret_cast<const char *>(data.data()), std::streamsize(data.size()));
  out.close();
  if (!out) {
    fail("Output write failed");
  }
}

void TempFile::publish(const fs::path &output, bool force) const {
  if (force) {
    fs::rename(file, output);
  } else {
    fs::create_hard_link(file, output);
  }
}

Progress::Progress(std::string title, int totalFrames, bool quiet)
    : title_(std::move(title)), total_(totalFrames), enabled_(!quiet && terminal()) {
  show(0);
}

Progress::~Progress() {
  if (enabled_) {
    std::cerr << "\n";
  }
}

void Progress::show(int frames, bool finalUpdate) {
  checkInterrupted();
  if (!enabled_) {
    return;
  }
  const auto now = std::chrono::steady_clock::now();
  if (!finalUpdate && now - prev_ < std::chrono::milliseconds(100)) {
    return;
  }
  prev_ = now;
  const double elapsed = std::chrono::duration<double>(now - start_).count();
  if (finalUpdate) {
    total_ = frames;
  }
  const double fraction = total_ ? std::min(finalUpdate ? 1.0 : 0.9999, double(frames) / total_)
                                 : 0.0;
  std::cerr << "\r\033[2K" << title_ << " |";
  for (int i = 0; i < 24; ++i) {
    std::cerr << (i < int(fraction * 24) ? "█" : "░");
  }
  std::cerr << "| " << int(100 * fraction) << "% | " << frames << "/"
            << (total_ ? std::to_string(total_) : "?") << " frames | " << formatTimecode(elapsed)
            << "/" << (fraction ? formatTimecode(elapsed * (1.0 / fraction - 1.0)) : "--:--")
            << " | RT: " << formatFixed(frames * 0.04 / std::max(0.00001, elapsed), 1) << "x";
  if (finalUpdate) {
    std::cerr << "\n";
    enabled_ = false;
  }
}

} // namespace nm
