#include "nm9_process.h"
#include <cerrno>
#include <cstring>
#include <cstdlib>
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

Pipe::Pipe(Args args, bool toChild) : failure(processError(args, toChild)) {
  checkInterrupted();
  int ends[2];
  if (pipe(ends))
    throw std::runtime_error("Cannot create pipe");
  int child = toChild ? 0 : 1;
  fd = ends[1 - child];
  fcntl(fd, F_SETFD, FD_CLOEXEC);
  posix_spawn_file_actions_t actions;
  posix_spawn_file_actions_init(&actions);
  posix_spawn_file_actions_adddup2(&actions, ends[child], child);
  posix_spawn_file_actions_addclose(&actions, ends[child]);
  if (args.front() != "curl")
    posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0);
  std::vector<char *> argv;
  for (auto &s : args)
    argv.push_back(s.data());
  argv.push_back(nullptr);
  int err = posix_spawnp(&pid, argv.front(), &actions, nullptr, argv.data(), environ);
  posix_spawn_file_actions_destroy(&actions);
  close(ends[child]);
  if (err) {
    close(fd);
    throw std::runtime_error("Cannot run " + args.front() +
                             ". Check that it is installed and on PATH");
  }
}
Pipe::~Pipe() {
  if (fd != -1)
    close(fd);
  if (pid > 0) {
    kill(pid, SIGTERM);
    while (waitpid(pid, nullptr, 0) < 0 && errno == EINTR) {
    }
  }
}
size_t Pipe::receive(void *buf, size_t n) {
  size_t done = 0;
  while (done < n) {
    checkInterrupted();
    auto k = read(fd, (char *)buf + done, n - done);
    if (k < 0 && errno == EINTR)
      continue;
    if (k < 0)
      throw std::runtime_error(failure);
    if (!k)
      break;
    done += k;
  }
  return done;
}
void Pipe::send(const void *buf, size_t n) {
  while (n) {
    checkInterrupted();
    auto k = write(fd, buf, n);
    if (k < 0 && errno == EINTR)
      continue;
    if (k <= 0)
      throw std::runtime_error(failure);
    buf = (const char *)buf + k;
    n -= k;
  }
}
void Pipe::finish(const char *error) {
  close(fd);
  fd = -1;
  int status = 0;
  pid_t r;
  do {
    checkInterrupted();
    r = waitpid(pid, &status, 0);
  } while (r < 0 && errno == EINTR);
  pid = -1;
  checkInterrupted();
  if (r < 0 || !WIFEXITED(status) || WEXITSTATUS(status))
    throw std::runtime_error(error ? error : failure);
}
CacheLock::CacheLock(const fs::path &dir) {
  fd = open((dir / ".download.lock").c_str(), O_CREAT | O_WRONLY | O_CLOEXEC, 0600);
  if (fd < 0 || flock(fd, LOCK_EX)) {
    if (fd >= 0)
      close(fd);
    throw std::runtime_error("Cannot lock model cache " + dir.string());
  }
}
CacheLock::~CacheLock() { close(fd); }

fs::path temporaryFile(const fs::path &target) {
  auto tmp = (target.parent_path() / ".nm9-XXXXXX").string();
  int fd = mkstemp(tmp.data());
  if (fd < 0)
    throw std::runtime_error("Cannot create temporary file for " + target.string() + ": " +
                             strerror(errno));
  close(fd);
  return tmp;
}
fs::path cacheDirectory() {
  if (const char *xdg = getenv("XDG_CACHE_HOME"); xdg && fs::path(xdg).is_absolute())
    return fs::path(xdg) / "nm9";
  auto home = getenv("HOME");
  if (!home || !*home)
    throw std::runtime_error("Cannot find the model cache. Set HOME, XDG_CACHE_HOME or --model");
#ifdef __APPLE__
  return fs::path(home) / "Library" / "Caches" / "nm9";
#else
  return fs::path(home) / ".cache" / "nm9";
#endif
}

fs::path executable() {
#ifdef __APPLE__
  char exe[4096];
  uint32_t n = sizeof(exe);
  if (_NSGetExecutablePath(exe, &n))
    throw std::runtime_error("Cannot locate NM9 executable");
  return fs::canonical(exe);
#else
  return fs::canonical("/proc/self/exe");
#endif
}
} // namespace nm
int main(int argc, char **argv) {
  struct sigaction action{};
  action.sa_handler = nm::interrupt;
  sigemptyset(&action.sa_mask);
  sigaction(SIGINT, &action, nullptr);
  sigaction(SIGTERM, &action, nullptr);
  signal(SIGPIPE, SIG_IGN);
  return nm::run(nm::Args(argv, argv + argc));
}
