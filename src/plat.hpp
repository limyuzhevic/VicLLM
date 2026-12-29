// The handful of OS services the runtime needs, in one place.
//
// Linux and macOS get the POSIX calls; Windows gets the Win32 equivalents
// (MapViewOfFile, LoadLibrary, _popen). Nothing here pulls in a dependency -
// only what the operating system already ships.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <string>
#include <vector>

namespace vic::plat {

// ---------------------------------------------------------------- files

// Read-only memory mapping of an open file descriptor.
struct Mapping {
    const std::uint8_t* data = nullptr;
    std::size_t size = 0;
    void* handle = nullptr;  // Windows section handle; unused on POSIX
};

bool map_read_only(int fd, std::size_t size, Mapping* out);
void unmap(Mapping& mapping);

int open_read(const char* path);  // binary read handle, -1 on failure
void close_fd(int fd);
bool fd_size(int fd, std::uint64_t* size);
bool truncate_stream(std::FILE* file, std::uint64_t size);  // ftruncate / _chsize_s
bool utc_time(std::time_t t, std::tm* out);                  // gmtime_r / gmtime_s

// rename(2), but it also replaces an existing destination (POSIX rename does,
// Win32 MoveFile does not).
bool replace_file(const std::string& from, const std::string& to);

// ---------------------------------------------------------------- libraries

// dlopen / LoadLibrary. `name` is tried as given, then with the platform's
// suffix (.so / .dylib / .dll).
void* open_library(const char* name);
void* library_symbol(void* lib, const char* name);
void close_library(void* lib);
std::string library_error();

// ---------------------------------------------------------------- environment

void set_env(const std::string& name, const std::string& value);
void unset_env(const std::string& name);

// ---------------------------------------------------------------- process

int effective_uid();  // 1 on Windows: there is no root to be
// Absolute path of this process's own binary ("" when it cannot be resolved).
// The studio needs it to offer its own `vic mcp` server to a client.
std::string executable_path();
bool is_executable(const char* path);
std::vector<std::string> curl_candidates();

struct ProcResult {
    int status = -1;  // -1 when the program never started
    std::string out;
    std::string err;  // empty when `merge_stderr` was requested
};

// Runs `argv` to completion and captures its output. Output is capped at 4 MiB.
ProcResult run_process(const std::vector<std::string>& argv, bool merge_stderr);

// Runs `argv`, writes `input` to its stdin, closes it and captures the output.
// Used to talk to a line-oriented child process (an MCP server being probed).
// `timeout_ms` > 0 kills a child that has not finished by then; status is -1
// in that case and `err` says so.
ProcResult run_process_input(const std::vector<std::string>& argv, const std::string& input, bool merge_stderr,
                             int timeout_ms = 0);

// Hands `url` to the desktop's browser opener. No shell is involved, so the URL
// cannot inject a command, and the call does not wait for the browser.
bool open_url(const std::string& url);

}  // namespace vic::plat
