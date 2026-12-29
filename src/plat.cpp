#include "plat.hpp"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <shellapi.h>

#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/mman.h>
#if defined(__APPLE__)
#include <climits>
#include <cstdlib>
#include <mach-o/dyld.h>
#endif
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace vic::plat {
namespace {

constexpr std::size_t kOutputCap = 4u << 20;

}  // namespace

#if defined(_WIN32)

bool map_read_only(int fd, std::size_t size, Mapping* out) {
    if (out == nullptr || fd < 0 || size == 0) return false;
    const intptr_t os = _get_osfhandle(fd);
    if (os == -1) return false;
    HANDLE section = CreateFileMappingA(reinterpret_cast<HANDLE>(os), nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (section == nullptr) return false;
    void* view = MapViewOfFile(section, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        CloseHandle(section);
        return false;
    }
    out->data = static_cast<const std::uint8_t*>(view);
    out->size = size;
    out->handle = section;
    return true;
}

void unmap(Mapping& mapping) {
    if (mapping.data != nullptr) UnmapViewOfFile(mapping.data);
    if (mapping.handle != nullptr) CloseHandle(static_cast<HANDLE>(mapping.handle));
    mapping = Mapping{};
}

int open_read(const char* path) { return ::_open(path, _O_RDONLY | _O_BINARY); }

void close_fd(int fd) {
    if (fd >= 0) ::_close(fd);
}

bool fd_size(int fd, std::uint64_t* size) {
    struct _stat64 st {};
    if (fd < 0 || _fstat64(fd, &st) != 0) return false;
    if (size != nullptr) *size = static_cast<std::uint64_t>(st.st_size);
    return true;
}

bool truncate_stream(std::FILE* file, std::uint64_t size) {
    return file != nullptr && ::_chsize_s(::_fileno(file), static_cast<__int64>(size)) == 0;
}

bool utc_time(std::time_t t, std::tm* out) { return out != nullptr && gmtime_s(out, &t) == 0; }

bool replace_file(const std::string& from, const std::string& to) {
    return MoveFileExA(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
}

void* open_library(const char* name) {
    if (name == nullptr) return nullptr;
    HMODULE lib = LoadLibraryA(name);
    if (lib == nullptr && std::strchr(name, '.') == nullptr) {
        const std::string with_suffix = std::string(name) + ".dll";
        lib = LoadLibraryA(with_suffix.c_str());
    }
    return lib;
}

void* library_symbol(void* lib, const char* name) {
    if (lib == nullptr || name == nullptr) return nullptr;
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
}

void close_library(void* lib) {
    if (lib != nullptr) FreeLibrary(static_cast<HMODULE>(lib));
}

std::string library_error() {
    const DWORD code = GetLastError();
    char buf[256];
    std::snprintf(buf, sizeof buf, "error %lu", static_cast<unsigned long>(code));
    return buf;
}

void set_env(const std::string& name, const std::string& value) { ::_putenv_s(name.c_str(), value.c_str()); }

void unset_env(const std::string& name) { ::_putenv_s(name.c_str(), ""); }

int effective_uid() { return 1; }

bool is_executable(const char* path) {
    if (path == nullptr) return false;
    const DWORD attrs = GetFileAttributesA(path);
    return attrs != INVALID_FILE_ATTRIBUTES && (attrs & FILE_ATTRIBUTE_DIRECTORY) == 0;
}

std::string executable_path() {
    char buffer[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, buffer, MAX_PATH);
    return n == 0 || n >= MAX_PATH ? std::string() : std::string(buffer, n);
}

std::vector<std::string> curl_candidates() {
    return {"curl.exe", "C:\\Windows\\System32\\curl.exe"};
}

namespace {

// cmd.exe splits on whitespace, so anything with a space has to be quoted.
std::string quote_arg(const std::string& arg) {
    if (arg.find_first_of(" \t\"") == std::string::npos) return arg;
    std::string out = "\"";
    for (const char c : arg) {
        if (c == '"') out += '\\';
        out += c;
    }
    out += '"';
    return out;
}

}  // namespace

ProcResult run_process(const std::vector<std::string>& argv, bool merge_stderr) {
    ProcResult result;
    if (argv.empty()) return result;
    std::string cmd;
    for (std::size_t i = 0; i < argv.size(); ++i) {
        if (i != 0) cmd += ' ';
        cmd += quote_arg(argv[i]);
    }
    // _popen has one stream, so stderr is folded into it when the caller wants
    // it and discarded otherwise.
    cmd += merge_stderr ? " 2>&1" : " 2>nul";
    FILE* pipe = _popen(cmd.c_str(), "rb");
    if (pipe == nullptr) return result;
    char buffer[8192];
    std::size_t n = 0;
    while ((n = std::fread(buffer, 1, sizeof buffer, pipe)) > 0) {
        if (result.out.size() < kOutputCap) result.out.append(buffer, n);
    }
    result.status = _pclose(pipe);
    return result;
}

ProcResult run_process_input(const std::vector<std::string>& argv, const std::string& input, bool merge_stderr,
                             int timeout_ms) {
    // _popen gives one pipe; stdin comes from a scratch file so the child sees
    // the same bytes the POSIX path writes. The timeout is not enforced here.
    (void)timeout_ms;
    ProcResult result;
    if (argv.empty()) return result;
    char temp_dir[MAX_PATH];
    char temp_file[MAX_PATH];
    if (GetTempPathA(MAX_PATH, temp_dir) == 0) return result;
    if (GetTempFileNameA(temp_dir, "vic", 0, temp_file) == 0) return result;
    {
        std::FILE* file = std::fopen(temp_file, "wb");
        if (file == nullptr) return result;
        std::fwrite(input.data(), 1, input.size(), file);
        std::fclose(file);
    }
    std::string cmd;
    for (std::size_t i = 0; i < argv.size(); ++i) {
        if (i != 0) cmd += ' ';
        cmd += quote_arg(argv[i]);
    }
    cmd += std::string(" < ") + quote_arg(temp_file);
    cmd += merge_stderr ? " 2>&1" : " 2>nul";
    std::FILE* pipe = _popen(cmd.c_str(), "rb");
    if (pipe != nullptr) {
        char buffer[8192];
        std::size_t n = 0;
        while ((n = std::fread(buffer, 1, sizeof buffer, pipe)) > 0) {
            if (result.out.size() < kOutputCap) result.out.append(buffer, n);
        }
        result.status = _pclose(pipe);
    }
    std::remove(temp_file);
    return result;
}

bool open_url(const std::string& url) {
    const HINSTANCE rc = ShellExecuteA(nullptr, "open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
    return reinterpret_cast<std::intptr_t>(rc) > 32;
}

#else  // POSIX

bool map_read_only(int fd, std::size_t size, Mapping* out) {
    if (out == nullptr || fd < 0 || size == 0) return false;
    void* view = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (view == MAP_FAILED) return false;
    out->data = static_cast<const std::uint8_t*>(view);
    out->size = size;
    out->handle = nullptr;
    return true;
}

void unmap(Mapping& mapping) {
    if (mapping.data != nullptr) munmap(const_cast<std::uint8_t*>(mapping.data), mapping.size);
    mapping = Mapping{};
}

int open_read(const char* path) { return ::open(path, O_RDONLY); }

void close_fd(int fd) {
    if (fd >= 0) ::close(fd);
}

bool fd_size(int fd, std::uint64_t* size) {
    struct stat st {};
    if (fd < 0 || fstat(fd, &st) != 0) return false;
    if (size != nullptr) *size = static_cast<std::uint64_t>(st.st_size);
    return true;
}

bool truncate_stream(std::FILE* file, std::uint64_t size) {
    return file != nullptr && ftruncate(fileno(file), static_cast<off_t>(size)) == 0;
}

bool utc_time(std::time_t t, std::tm* out) { return out != nullptr && gmtime_r(&t, out) != nullptr; }

bool replace_file(const std::string& from, const std::string& to) { return std::rename(from.c_str(), to.c_str()) == 0; }

void* open_library(const char* name) {
    if (name == nullptr) return nullptr;
    return dlopen(name, RTLD_NOW | RTLD_LOCAL);
}

void* library_symbol(void* lib, const char* name) {
    if (lib == nullptr || name == nullptr) return nullptr;
    return dlsym(lib, name);
}

void close_library(void* lib) {
    if (lib != nullptr) dlclose(lib);
}

std::string library_error() {
    const char* err = dlerror();
    return err == nullptr ? std::string() : std::string(err);
}

void set_env(const std::string& name, const std::string& value) { ::setenv(name.c_str(), value.c_str(), 1); }

void unset_env(const std::string& name) { ::unsetenv(name.c_str()); }

int effective_uid() { return static_cast<int>(::geteuid()); }

bool is_executable(const char* path) {
    return path != nullptr && ::access(path, X_OK) == 0;
}

std::string executable_path() {
#if defined(__linux__)
    char buffer[4096];
    const ssize_t n = ::readlink("/proc/self/exe", buffer, sizeof buffer - 1);
    if (n <= 0) return {};
    buffer[n] = '\0';
    return std::string(buffer);
#elif defined(__APPLE__)
    std::uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string path(size, '\0');
    if (_NSGetExecutablePath(&path[0], &size) != 0) return {};
    path.resize(std::strlen(path.c_str()));  // NOLINT
    char resolved[PATH_MAX];
    if (::realpath(path.c_str(), resolved) == nullptr) return path;
    return std::string(resolved);
#else
    return {};
#endif
}

std::vector<std::string> curl_candidates() {
    return {"/usr/local/bin/curl", "/opt/homebrew/bin/curl", "/usr/bin/curl", "/bin/curl", "curl"};
}

ProcResult run_process(const std::vector<std::string>& argv, bool merge_stderr) {
    ProcResult result;
    if (argv.empty()) return result;
    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (::pipe(out_pipe) != 0) return result;
    if (merge_stderr) {
        err_pipe[0] = out_pipe[0];
        err_pipe[1] = out_pipe[1];
    } else if (::pipe(err_pipe) != 0) {
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        return result;
    }
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        if (!merge_stderr) {
            ::close(err_pipe[0]);
            ::close(err_pipe[1]);
        }
        std::vector<char*> raw;
        raw.reserve(argv.size() + 1);
        for (const std::string& arg : argv) raw.push_back(const_cast<char*>(arg.c_str()));
        raw.push_back(nullptr);
        ::execvp(raw[0], raw.data());
        ::_exit(127);
    }
    if (pid < 0) {
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        if (!merge_stderr) {
            ::close(err_pipe[0]);
            ::close(err_pipe[1]);
        }
        return result;
    }
    ::close(out_pipe[1]);
    if (!merge_stderr) ::close(err_pipe[1]);
    char buffer[8192];
    for (;;) {
        const ssize_t n = ::read(out_pipe[0], buffer, sizeof buffer);
        if (n <= 0) break;
        if (result.out.size() < kOutputCap) result.out.append(buffer, static_cast<std::size_t>(n));
    }
    if (!merge_stderr) {
        for (;;) {
            const ssize_t n = ::read(err_pipe[0], buffer, sizeof buffer);
            if (n <= 0) break;
            if (result.err.size() < kOutputCap) result.err.append(buffer, static_cast<std::size_t>(n));
        }
    }
    ::close(out_pipe[0]);
    if (!merge_stderr) ::close(err_pipe[0]);
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    result.status = WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    return result;
}

ProcResult run_process_input(const std::vector<std::string>& argv, const std::string& input, bool merge_stderr,
                             int timeout_ms) {
    ProcResult result;
    if (argv.empty()) return result;
    int in_pipe[2] = {-1, -1};
    int out_pipe[2] = {-1, -1};
    int err_pipe[2] = {-1, -1};
    if (::pipe(in_pipe) != 0) return result;
    if (::pipe(out_pipe) != 0) {
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        return result;
    }
    if (merge_stderr) {
        err_pipe[0] = out_pipe[0];
        err_pipe[1] = out_pipe[1];
    } else if (::pipe(err_pipe) != 0) {
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        return result;
    }
    const pid_t pid = ::fork();
    if (pid == 0) {
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(in_pipe[0]);
        ::close(in_pipe[1]);
        ::close(out_pipe[0]);
        ::close(out_pipe[1]);
        if (!merge_stderr) {
            ::close(err_pipe[0]);
            ::close(err_pipe[1]);
        }
        std::vector<char*> raw;
        raw.reserve(argv.size() + 1);
        for (const std::string& arg : argv) raw.push_back(const_cast<char*>(arg.c_str()));
        raw.push_back(nullptr);
        ::execvp(raw[0], raw.data());
        ::_exit(127);
    }
    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    if (!merge_stderr) ::close(err_pipe[1]);
    if (pid < 0) {
        ::close(in_pipe[1]);
        ::close(out_pipe[0]);
        if (!merge_stderr) ::close(err_pipe[0]);
        return result;
    }
    // A child that exits early closes its end; writing must not kill us.
    void (*previous)(int) = ::signal(SIGPIPE, SIG_IGN);
    std::size_t written = 0;
    while (written < input.size()) {
        const ssize_t n = ::write(in_pipe[1], input.data() + written, input.size() - written);
        if (n <= 0) break;
        written += static_cast<std::size_t>(n);
    }
    ::close(in_pipe[1]);
    ::signal(SIGPIPE, previous);

    const auto started = std::chrono::steady_clock::now();
    char buffer[8192];
    bool out_open = true;
    bool err_open = !merge_stderr;
    while (out_open || err_open) {
        struct pollfd fds[2];
        int count = 0;
        int out_slot = -1;
        int err_slot = -1;
        if (out_open) {
            out_slot = count;
            fds[count].fd = out_pipe[0];
            fds[count].events = POLLIN;
            ++count;
        }
        if (err_open) {
            err_slot = count;
            fds[count].fd = err_pipe[0];
            fds[count].events = POLLIN;
            ++count;
        }
        const int ready = ::poll(fds, static_cast<nfds_t>(count), 200);
        if (ready < 0 && errno != EINTR) break;
        if (timeout_ms > 0) {
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - started).count();
            if (elapsed > timeout_ms) {
                ::kill(pid, SIGKILL);
                ::waitpid(pid, nullptr, 0);
                ::close(out_pipe[0]);
                if (!merge_stderr) ::close(err_pipe[0]);
                result.status = -1;
                result.err = "timed out after " + std::to_string(timeout_ms) + " ms";
                return result;
            }
        }
        if (out_slot >= 0 && (fds[out_slot].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
            const ssize_t n = ::read(out_pipe[0], buffer, sizeof buffer);
            if (n <= 0) out_open = false;
            else if (result.out.size() < kOutputCap) result.out.append(buffer, static_cast<std::size_t>(n));
        }
        if (err_slot >= 0 && (fds[err_slot].revents & (POLLIN | POLLHUP | POLLERR)) != 0) {
            const ssize_t n = ::read(err_pipe[0], buffer, sizeof buffer);
            if (n <= 0) err_open = false;
            else if (result.err.size() < kOutputCap) result.err.append(buffer, static_cast<std::size_t>(n));
        }
    }
    ::close(out_pipe[0]);
    if (!merge_stderr) ::close(err_pipe[0]);
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    result.status = WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    return result;
}

bool open_url(const std::string& url) {
    struct Opener {
        const char* path;
        const char* arg0;
        bool gio;
    };
#if defined(__APPLE__)
    const Opener openers[] = {{"/usr/bin/open", "open", false}};
#else
    const Opener openers[] = {{"/usr/bin/xdg-open", "xdg-open", false},
                              {"/usr/local/bin/xdg-open", "xdg-open", false},
                              {"/usr/bin/gio", "gio", true}};
#endif
    for (const Opener& opener : openers) {
        if (!is_executable(opener.path)) continue;
        const pid_t pid = ::fork();
        if (pid < 0) continue;
        if (pid == 0) {
            // Double fork: the grandchild outlives us without becoming a zombie.
            ::setsid();
            if (::fork() != 0) ::_exit(0);
            const int devnull = ::open("/dev/null", O_RDWR);
            if (devnull >= 0) {
                ::dup2(devnull, STDOUT_FILENO);
                ::dup2(devnull, STDERR_FILENO);
            }
            if (opener.gio) {
                ::execl(opener.path, opener.arg0, "open", url.c_str(), static_cast<char*>(nullptr));
            } else {
                ::execl(opener.path, opener.arg0, url.c_str(), static_cast<char*>(nullptr));
            }
            ::_exit(127);
        }
        int status = 0;
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
        return true;
    }
    return false;
}


#endif
}  // namespace vic::plat
