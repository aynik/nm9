#pragma once

#include <csignal>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace nm {
using Args = std::vector<std::string>;
namespace fs = std::filesystem;

inline volatile std::sig_atomic_t interrupted = 0;
inline void interrupt(int sig) { interrupted = sig; }
inline void checkInterrupted() {
  if (interrupted)
    throw std::runtime_error("Interrupted");
}

// File names and tags are passed as arguments, never through a shell.
class Pipe {
#ifdef _WIN32
  void *child = nullptr, *stream = nullptr;
#else
  int pid = -1, fd = -1;
#endif
  const char *failure;

public:
  explicit Pipe(Args args, bool toChild = false);
  Pipe(const Pipe &) = delete;
  ~Pipe();
  size_t receive(void *buf, size_t n);
  void send(const void *buf, size_t n);
  void finish(const char *error = nullptr);
};

inline const char *processError(const Args &args, bool toChild) {
  if (args.front() == "ffprobe")
    return "Cannot read input audio. Check the file and its format";
  return toChild ? "Cannot write decoded audio. Check the output path and free space"
                 : "Cannot read audio or artwork from the input file";
}

class CacheLock {
#ifdef _WIN32
  void *handle = nullptr;
#else
  int fd = -1;
#endif
public:
  explicit CacheLock(const fs::path &dir);
  CacheLock(const CacheLock &) = delete;
  ~CacheLock();
};

fs::path temporaryFile(const fs::path &target);
fs::path executable();
fs::path cacheDirectory();
bool terminal();
int run(const Args &args);
} // namespace nm
