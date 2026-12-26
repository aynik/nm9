/**
 * Windows process, file-lock, path helpers, and Unicode entry point.
 */
#include "platform/process.h"

#include <windows.h>

#include <cstdio>
#include <io.h>
#include <memory>
#include <system_error>

namespace nm {
namespace {

struct HandleCloser {
  void operator()(HANDLE h) const {
    if (h && h != INVALID_HANDLE_VALUE) {
      CloseHandle(h);
    }
  }
};
using UniqueHandle = std::unique_ptr<void, HandleCloser>;

[[noreturn]] void throwWinError(const std::string &what) {
  throw std::system_error(int(GetLastError()), std::system_category(), what);
}

// Quote for the Windows C runtime so paths and metadata survive parsing verbatim.
std::wstring quoteArg(const std::string &s) {
  const std::wstring arg = fs::u8path(s).wstring();
  std::wstring out = L"\"";
  size_t slashes = 0;
  for (wchar_t c : arg) {
    if (c == L'\\') {
      ++slashes;
      continue;
    }
    out.append(c == L'"' ? 2 * slashes + 1 : slashes, L'\\');
    out += c;
    slashes = 0;
  }
  out.append(2 * slashes, L'\\');
  return out + L'"';
}

} // namespace

bool terminal() { return _isatty(_fileno(stderr)); }

Pipe::Pipe(Args args, bool toChild) : failure_(processError(args, toChild)) {
  checkInterrupted();
  SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
  HANDLE readPipe = nullptr;
  HANDLE writePipe = nullptr;
  if (!CreatePipe(&readPipe, &writePipe, &sa, 0)) {
    throwWinError("Cannot create pipe");
  }
  UniqueHandle parent(toChild ? writePipe : readPipe);
  UniqueHandle childEnd(toChild ? readPipe : writePipe);
  if (!SetHandleInformation(parent.get(), HANDLE_FLAG_INHERIT, 0)) {
    throwWinError("Cannot configure pipe");
  }
  UniqueHandle nullDev(CreateFileW(L"NUL", GENERIC_READ | GENERIC_WRITE,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE, &sa, OPEN_EXISTING, 0,
                                   nullptr));
  if (nullDev.get() == INVALID_HANDLE_VALUE) {
    throwWinError("Cannot open NUL");
  }

  STARTUPINFOW si{};
  si.cb = sizeof(si);
  si.dwFlags = STARTF_USESTDHANDLES;
  si.hStdInput = toChild ? readPipe : nullDev.get();
  si.hStdOutput = toChild ? nullDev.get() : writePipe;
  si.hStdError = args.front() == "curl" ? GetStdHandle(STD_ERROR_HANDLE) : nullDev.get();

  std::wstring cmd;
  for (const auto &arg : args) {
    if (!cmd.empty()) {
      cmd += L' ';
    }
    cmd += quoteArg(arg);
  }
  PROCESS_INFORMATION pi{};
  if (!CreateProcessW(nullptr, cmd.data(), nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) {
    throwWinError("Cannot start " + args.front() + ". Check that it is installed and on PATH");
  }
  CloseHandle(pi.hThread);
  child_ = pi.hProcess;
  stream_ = parent.release();
}

Pipe::~Pipe() {
  if (stream_) {
    CloseHandle(stream_);
  }
  if (child_) {
    TerminateProcess(child_, 1);
    WaitForSingleObject(child_, INFINITE);
    CloseHandle(child_);
  }
}

size_t Pipe::receive(void *buf, size_t n) {
  size_t done = 0;
  while (done < n) {
    checkInterrupted();
    DWORD count = 0;
    if (!ReadFile(stream_, static_cast<char *>(buf) + done, DWORD(n - done), &count, nullptr)) {
      if (GetLastError() == ERROR_BROKEN_PIPE) {
        break;
      }
      throw std::runtime_error(failure_);
    }
    if (!count) {
      break;
    }
    done += count;
  }
  return done;
}

void Pipe::send(const void *buf, size_t n) {
  while (n > 0) {
    checkInterrupted();
    DWORD count = 0;
    if (!WriteFile(stream_, buf, DWORD(n), &count, nullptr) || !count) {
      throw std::runtime_error(failure_);
    }
    buf = static_cast<const char *>(buf) + count;
    n -= count;
  }
}

void Pipe::finish(const char *error) {
  CloseHandle(stream_);
  stream_ = nullptr;
  DWORD status;
  while ((status = WaitForSingleObject(child_, 100)) == WAIT_TIMEOUT) {
    checkInterrupted();
  }
  DWORD code = 1;
  if (status != WAIT_OBJECT_0 || !GetExitCodeProcess(child_, &code)) {
    throwWinError("Cannot wait for child process");
  }
  CloseHandle(child_);
  child_ = nullptr;
  checkInterrupted();
  if (code) {
    throw std::runtime_error(error ? error : failure_);
  }
}

CacheLock::CacheLock(const fs::path &dir) {
  UniqueHandle file(CreateFileW((dir / L".download.lock").c_str(), GENERIC_READ | GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                                FILE_ATTRIBUTE_NORMAL, nullptr));
  OVERLAPPED ov{};
  if (file.get() == INVALID_HANDLE_VALUE ||
      !LockFileEx(file.get(), LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &ov)) {
    throwWinError("Cannot lock model cache");
  }
  handle_ = file.release();
}

CacheLock::~CacheLock() { CloseHandle(handle_); }

fs::path temporaryFile(const fs::path &target) {
  wchar_t name[MAX_PATH];
  if (!GetTempFileNameW(fs::absolute(target).parent_path().c_str(), L"nm9", 0, name)) {
    throwWinError("Cannot create temporary file");
  }
  return name;
}

fs::path executable() {
  std::wstring path(32768, 0);
  const auto length = GetModuleFileNameW(nullptr, path.data(), DWORD(path.size()));
  if (!length || length == path.size()) {
    throwWinError("Cannot find executable");
  }
  path.resize(length);
  return path;
}

fs::path cacheDirectory() {
  if (auto path = _wgetenv(L"LOCALAPPDATA"); path && *path) {
    return fs::path(path) / "nm9" / "Cache";
  }
  throw std::runtime_error("Cannot find the cache. Set LOCALAPPDATA or use --model");
}

} // namespace nm

int wmain(int argc, wchar_t **argv) {
  std::signal(SIGINT, nm::interrupt);
  auto stderrHandle = GetStdHandle(STD_ERROR_HANDLE);
  DWORD mode;
  if (GetConsoleMode(stderrHandle, &mode)) {
    SetConsoleMode(stderrHandle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
  }
  SetConsoleOutputCP(CP_UTF8);
  nm::Args args;
  args.reserve(size_t(argc));
  for (int i = 0; i < argc; ++i) {
    args.push_back(std::filesystem::path(argv[i]).u8string());
  }
  return nm::run(args);
}
