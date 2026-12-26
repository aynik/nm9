/**
 * POSIX (macOS / Linux) process, file-lock, path helpers, and entry point.
 */
#include "platform/process.h"

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <spawn.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

extern char **environ;

namespace nm {

bool terminal() { return isatty(STDERR_FILENO); }

Pipe::Pipe(Args args, bool toChild) : failure_(processError(args, toChild)) {
  checkInterrupted();
  int ends[2];
  if (pipe(ends)) {
    throw std::runtime_error("Cannot create pipe");
  }
  const int childEnd = toChild ? 0 : 1;
  fd_ = ends[1 - childEnd];
  fcntl(fd_, F_SETFD, FD_CLOEXEC);

  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, ends[childEnd], childEnd);
  posix_spawn_file_actions_addclose(&actions, ends[childEnd]);
  if (args.front() != "curl") {
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
  }

  std::vector<char *> argv;
  argv.reserve(args.size() + 1);
  for (auto &arg : args) {
    argv.push_back(arg.data());
  }
  argv.push_back(nullptr);

  const int err = posix_spawnp(&pid_, argv.front(), &actions, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  close(ends[childEnd]);
  if (err) {
    close(fd_);
    fd_ = -1;
    pid_ = -1;
    throw std::runtime_error("Cannot run " + args.front() +
                             ". Check that it is installed and on PATH");
  }
}

Pipe::~Pipe() {
  if (fd_ != -1) {
    close(fd_);
  }
  if (pid_ > 0) {
    kill(pid_, SIGTERM);
    while (waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {
    }
  }
}

size_t Pipe::receive(void *buf, size_t n) {
  size_t done = 0;
  while (done < n) {
    checkInterrupted();
    const ssize_t k = read(fd_, static_cast<char *>(buf) + done, n - done);
    if (k < 0 && errno == EINTR) {
      continue;
    }
    if (k < 0) {
      throw std::runtime_error(failure_);
    }
    if (!k) {
      break;
    }
    done += size_t(k);
  }
  return done;
}

void Pipe::send(const void *buf, size_t n) {
  while (n > 0) {
    checkInterrupted();
    const ssize_t k = write(fd_, buf, n);
    if (k < 0 && errno == EINTR) {
      continue;
    }
    if (k <= 0) {
      throw std::runtime_error(failure_);
    }
    buf = static_cast<const char *>(buf) + k;
    n -= size_t(k);
  }
}

void Pipe::finish(const char *error) {
  close(fd_);
  fd_ = -1;
  int status = 0;
  pid_t rc;
  do {
    checkInterrupted();
    rc = waitpid(pid_, &status, 0);
  } while (rc < 0 && errno == EINTR);
  pid_ = -1;
  checkInterrupted();
  if (rc < 0 || !WIFEXITED(status) || WEXITSTATUS(status)) {
    throw std::runtime_error(error ? error : failure_);
  }
}

CacheLock::CacheLock(const fs::path &dir) {
  fd_ = open((dir / ".download.lock").c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0600);
  if (fd_ < 0 || flock(fd_, LOCK_EX)) {
    if (fd_ >= 0) {
      close(fd_);
    }
    throw std::runtime_error("Cannot lock model cache " + dir.string());
  }
}

CacheLock::~CacheLock() { close(fd_); }

fs::path temporaryFile(const fs::path &target) {
  std::string pattern = (target.parent_path() / ".nm9-XXXXXX").string();
  const int fd = mkstemp(pattern.data());
  if (fd < 0) {
    throw std::runtime_error("Cannot create temporary file for " + target.string() + ": " +
                             std::strerror(errno));
  }
  close(fd);
  return pattern;
}

fs::path cacheDirectory() {
  if (const char *xdg = std::getenv("XDG_CACHE_HOME"); xdg && fs::path(xdg).is_absolute()) {
    return fs::path(xdg) / "nm9";
  }
  const char *home = std::getenv("HOME");
  if (!home || !*home) {
    throw std::runtime_error("Cannot find the model cache. Set HOME, XDG_CACHE_HOME or --model");
  }
#ifdef __APPLE__
  return fs::path(home) / "Library" / "Caches" / "nm9";
#else
  return fs::path(home) / ".cache" / "nm9";
#endif
}

fs::path executable() {
#ifdef __APPLE__
  char path[4096];
  uint32_t size = sizeof(path);
  if (_NSGetExecutablePath(path, &size)) {
    throw std::runtime_error("Cannot locate NM9 executable");
  }
  return fs::canonical(path);
#else
  return fs::canonical("/proc/self/exe");
#endif
}

} // namespace nm

int main(int argc, char **argv) {
  struct sigaction action {};
  action.sa_handler = nm::interrupt;
  sigemptyset(&action.sa_mask);
  sigaction(SIGINT, &action, nullptr);
  sigaction(SIGTERM, &action, nullptr);
  signal(SIGPIPE, SIG_IGN);
  return nm::run(nm::Args(argv, argv + argc));
}
