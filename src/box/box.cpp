#include "box/box.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <thread>

#include "json.hpp"
#include "plat.hpp"
#include "sha256.hpp"

#if defined(__linux__)
#include <fcntl.h>
#include <grp.h>
#include <net/if.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/mount.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#elif !defined(_WIN32)
// The engine needs Linux at run time, but the CLI still builds elsewhere and
// must report that: keep the POSIX calls it makes (kill(2)) declared.
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace vic::box {
namespace fs = std::filesystem;

namespace {

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

bool write_text(const std::string& path, const std::string& data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out << data;
    return static_cast<bool>(out);
}

std::string now_iso() {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    plat::utc_time(t, &tm);
    char buf[64];
    std::snprintf(buf, sizeof buf, "%04d-%02d-%02dT%02d:%02d:%02dZ", tm.tm_year + 1900, tm.tm_mon + 1,
                  tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
    return buf;
}

std::atomic<std::uint32_t> g_counter{0};

std::string new_id(const char* prefix) {
    const auto us = std::chrono::duration_cast<std::chrono::microseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    char buf[32];
    std::snprintf(buf, sizeof buf, "%s%08llx%04x", prefix, static_cast<unsigned long long>(us) & 0xffffffffull,
                  static_cast<unsigned>(g_counter++ & 0xffffu));
    return buf;
}

std::string home_dir_for(const char* leaf) {
    const char* home = std::getenv("HOME");
    if (home == nullptr || *home == '\0') home = "/root";
    return std::string(home) + "/.vic/" + leaf;
}

}  // namespace

std::string default_home() {
    const char* env = std::getenv("VIC_BOX_HOME");
    if (env != nullptr && *env != '\0') return env;
    return home_dir_for("box");
}

/* ------------------------------------------------------------------- store */

Store::Store(std::string home) : home_(home.empty() ? default_home() : std::move(home)) {}

bool Store::valid_name(const std::string& name) {
    if (name.empty() || name.size() > 64) return false;
    if (!std::islower(static_cast<unsigned char>(name[0])) && !std::isdigit(static_cast<unsigned char>(name[0]))) {
        return false;
    }
    return std::all_of(name.begin(), name.end(), [](char ch) {
        return std::islower(static_cast<unsigned char>(ch)) || std::isdigit(static_cast<unsigned char>(ch)) ||
               ch == '.' || ch == '_' || ch == '-';
    });
}

std::string Store::image_dir(const std::string& name) const { return home_ + "/images/" + name; }

std::string Store::rootfs_dir(const std::string& name) const { return image_dir(name) + "/rootfs"; }

bool Store::load(const std::string& name, ImageInfo* out, std::string* error) const {
    const std::string manifest = image_dir(name) + "/box.json";
    if (!valid_name(name)) {
        if (error != nullptr) *error = "invalid image name '" + name + "'";
        return false;
    }
    if (!fs::is_regular_file(manifest)) {
        if (error != nullptr) *error = "no such image: " + name;
        return false;
    }
    try {
        const json::Value doc = json::parse(read_text(manifest));
        if (out != nullptr) {
            *out = ImageInfo{};
            out->name = doc.find("name") != nullptr ? doc.find("name")->str_or(name) : name;
            out->created = doc.find("created") != nullptr ? doc.find("created")->str_or("") : "";
            out->digest = doc.find("digest") != nullptr ? doc.find("digest")->str_or("") : "";
            out->workdir = doc.find("workdir") != nullptr ? doc.find("workdir")->str_or("/") : "/";
            if (const json::Value* cmd = doc.find("cmd"); cmd != nullptr && cmd->is_array()) {
                for (const auto& item : cmd->array) out->cmd.push_back(item.str_or(""));
            }
            if (const json::Value* env = doc.find("env"); env != nullptr && env->is_array()) {
                for (const auto& item : env->array) out->env.push_back(item.str_or(""));
            }
            tree_stats(rootfs_dir(name), &out->bytes, &out->files);
        }
        if (!fs::is_directory(rootfs_dir(name))) {
            if (error != nullptr) *error = "image " + name + " has no rootfs";
            return false;
        }
        return true;
    } catch (const std::exception& e) {
        if (error != nullptr) *error = std::string("cannot read ") + manifest + ": " + e.what();
        return false;
    }
}

std::vector<ImageInfo> Store::images() const {
    std::vector<ImageInfo> out;
    std::error_code ec;
    const fs::path dir = fs::path(home_) / "images";
    if (!fs::is_directory(dir, ec)) return out;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_directory()) continue;
        const std::string name = entry.path().filename().string();
        if (!valid_name(name)) continue;
        ImageInfo info;
        if (load(name, &info, nullptr)) out.push_back(std::move(info));
    }
    std::sort(out.begin(), out.end(), [](const ImageInfo& a, const ImageInfo& b) { return a.name < b.name; });
    return out;
}

bool Store::save(const ImageInfo& info, const std::string& rootfs_from, std::string* error) const {
    if (!valid_name(info.name)) {
        if (error != nullptr) *error = "invalid image name '" + info.name + "'";
        return false;
    }
    if (!fs::is_directory(rootfs_from)) {
        if (error != nullptr) *error = "no such rootfs directory: " + rootfs_from;
        return false;
    }
    std::error_code ec;
    const std::string staging = home_ + "/images/.stage-" + new_id("t");
    fs::create_directories(staging + "/rootfs", ec);
    if (!copy_tree(rootfs_from, staging + "/rootfs", error)) {
        fs::remove_all(staging, ec);
        return false;
    }
    ImageInfo stored = info;
    stored.digest = tree_digest(staging + "/rootfs");
    stored.created = stored.created.empty() ? now_iso() : stored.created;
    tree_stats(staging + "/rootfs", &stored.bytes, &stored.files);

    json::Value doc = json::Value::object_of();
    doc.set("name", json::Value::string_of(stored.name));
    doc.set("created", json::Value::string_of(stored.created));
    doc.set("digest", json::Value::string_of(stored.digest));
    doc.set("workdir", json::Value::string_of(stored.workdir.empty() ? "/" : stored.workdir));
    json::Value cmd = json::Value::array_of();
    for (const auto& item : stored.cmd) cmd.array.push_back(json::Value::string_of(item));
    doc.set("cmd", std::move(cmd));
    json::Value env = json::Value::array_of();
    for (const auto& item : stored.env) env.array.push_back(json::Value::string_of(item));
    doc.set("env", std::move(env));
    if (!write_text(staging + "/box.json", json::dump(doc, 2) + "\n")) {
        if (error != nullptr) *error = "cannot write " + staging + "/box.json";
        fs::remove_all(staging, ec);
        return false;
    }
    const std::string target = image_dir(stored.name);
    fs::remove_all(target, ec);
    fs::create_directories(home_ + "/images", ec);
    if (!plat::replace_file(staging, target)) ec = std::make_error_code(std::errc::io_error);
    if (ec) {
        if (error != nullptr) *error = "cannot install image " + stored.name + ": " + ec.message();
        fs::remove_all(staging, ec);
        return false;
    }
    return true;
}

bool Store::remove(const std::string& name, std::string* error) const {
    if (!valid_name(name) || !fs::is_directory(image_dir(name))) {
        if (error != nullptr) *error = "no such image: " + name;
        return false;
    }
    std::error_code ec;
    fs::remove_all(image_dir(name), ec);
    if (ec) {
        if (error != nullptr) *error = "cannot remove " + name + ": " + ec.message();
        return false;
    }
    return true;
}

bool Store::resolve(const std::string& image, std::string* rootfs, ImageInfo* meta, std::string* error) const {
    if (image.empty()) {
        if (error != nullptr) *error = "no image given";
        return false;
    }
    if (fs::is_directory(image)) {  // a plain rootfs directory, used by the builder
        if (rootfs != nullptr) *rootfs = image;
        if (meta != nullptr) *meta = ImageInfo{};
        return true;
    }
    ImageInfo info;
    if (!load(image, &info, error)) return false;
    if (rootfs != nullptr) *rootfs = rootfs_dir(image);
    if (meta != nullptr) *meta = std::move(info);
    return true;
}

std::vector<ContainerInfo> Store::containers() const {
    std::vector<ContainerInfo> out;
    std::error_code ec;
    const fs::path dir = fs::path(home_) / "containers";
    if (!fs::is_directory(dir, ec)) return out;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (!entry.is_directory()) continue;
        const std::string state = (entry.path() / "state.json").string();
        if (!fs::is_regular_file(state)) continue;
        try {
            const json::Value doc = json::parse(read_text(state));
            ContainerInfo info;
            info.id = doc.find("id") != nullptr ? doc.find("id")->str_or("") : entry.path().filename().string();
            info.image = doc.find("image") != nullptr ? doc.find("image")->str_or("") : "";
            info.status = doc.find("status") != nullptr ? doc.find("status")->str_or("") : "";
            info.started = doc.find("started") != nullptr ? doc.find("started")->str_or("") : "";
            info.exit_code = static_cast<int>(doc.find("exit_code") != nullptr ? doc.find("exit_code")->int_or(0) : 0);
            info.pid = static_cast<int>(doc.find("pid") != nullptr ? doc.find("pid")->int_or(0) : 0);
            info.command = doc.find("command") != nullptr ? doc.find("command")->str_or("") : "";
#if !defined(_WIN32)
            if (info.status == "running" && info.pid > 0) {
                if (::kill(static_cast<pid_t>(info.pid), 0) != 0 && errno == ESRCH) info.status = "exited";
            }
#endif
            out.push_back(std::move(info));
        } catch (const std::exception&) {
            continue;
        }
    }
    std::sort(out.begin(), out.end(), [](const ContainerInfo& a, const ContainerInfo& b) { return a.started > b.started; });
    return out;
}

bool Store::remove_container(const std::string& id, std::string* error) const {
    if (id.empty() || id.find('/') != std::string::npos || id.find("..") != std::string::npos) {
        if (error != nullptr) *error = "invalid container id";
        return false;
    }
    const std::string dir = home_ + "/containers/" + id;
    if (!fs::is_directory(dir)) {
        if (error != nullptr) *error = "no such container: " + id;
        return false;
    }
    const std::string state = dir + "/state.json";
    if (fs::is_regular_file(state)) {
        try {
            const json::Value doc = json::parse(read_text(state));
            const int pid = static_cast<int>(doc.find("pid") != nullptr ? doc.find("pid")->int_or(0) : 0);
            const std::string status = doc.find("status") != nullptr ? doc.find("status")->str_or("") : "";
#if !defined(_WIN32)
            if (status == "running" && pid > 0 && ::kill(static_cast<pid_t>(pid), 0) == 0) {
                if (error != nullptr) *error = "container " + id + " is still running (kill " + std::to_string(pid) + ")";
                return false;
            }
#else
            (void)pid;
            (void)status;
#endif
        } catch (const std::exception&) {
        }
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    if (ec) {
        if (error != nullptr) *error = "cannot remove " + dir + ": " + ec.message();
        return false;
    }
    return true;
}

/* -------------------------------------------------------------- file trees */

namespace {

// Hosts that cannot create symlinks: Windows without developer mode or admin
// rights (MinGW's libstdc++ reports ENOSYS, MSVC's a privilege error), and
// filesystems such as FAT/exFAT. VIC_BOX_NO_SYMLINKS=1 forces the same path,
// which is how the fallback is tested on hosts that do have links.
bool symlinks_disabled() {
    const char* v = std::getenv("VIC_BOX_NO_SYMLINKS");
    return v != nullptr && *v != '\0' && std::strcmp(v, "0") != 0;
}

// Where a link inside the tree `root` points, resolved within that tree as a
// container would see it: an absolute target is relative to the tree root (a
// rootfs's /bin/sh is <root>/bin/sh), a relative one to the link's directory,
// and every link along the way - including directory links in the middle of a
// path, such as a merged-/usr bin -> usr/bin - is resolved the same way rather
// than by the host. Returns an empty path for a dangling link, a loop, or one
// that leads out of the tree, which is never followed.
fs::path resolve_in_tree(const fs::path& root, const fs::path& link) {
    const fs::path base = root.lexically_normal();
    auto inside = [&base](const fs::path& p) {
        const fs::path rel = p.lexically_relative(base);
        return !rel.empty() && *rel.begin() != "..";
    };
    std::error_code ec;
    const fs::path first = fs::read_symlink(link, ec);
    if (ec) return {};
    // pending: the path still to walk, relative to base.
    fs::path pending = (first.has_root_directory() || first.has_root_name()
                            ? base / first.relative_path()
                            : link.parent_path() / first)
                           .lexically_normal();
    for (int hop = 0; hop < 40; ++hop) {
        if (!inside(pending)) return {};
        const fs::path rel = pending.lexically_relative(base);
        fs::path walked = base;
        bool restarted = false;
        for (auto c = rel.begin(); c != rel.end(); ++c) {
            if (c->empty() || *c == ".") continue;
            const fs::path candidate = walked / *c;
            const auto st = fs::symlink_status(candidate, ec);
            if (ec || !fs::exists(st)) return {};
            if (fs::is_symlink(st)) {
                const fs::path target = fs::read_symlink(candidate, ec);
                if (ec) return {};
                fs::path rest;
                for (auto r = std::next(c); r != rel.end(); ++r) rest /= *r;
                fs::path next = target.has_root_directory() || target.has_root_name() ? base / target.relative_path()
                                                                                      : walked / target;
                if (!rest.empty()) next /= rest;
                pending = next.lexically_normal();
                restarted = true;
                break;
            }
            walked = candidate;
        }
        if (!restarted) return walked == base ? fs::path() : walked;
    }
    return {};  // a link loop
}

bool copy_tree_impl(const fs::path& root, const std::string& from, const std::string& to, int depth,
                    std::string* error);

// Stand-in for a link the host refused: a copy of what it points at inside the
// tree. Copy rather than hardlink, so a later write in one image can never show
// up in another. A dangling or escaping link has nothing safe to copy and is
// dropped, which is what an unprivileged Windows extraction does as well.
bool materialise_link(const fs::path& root, const fs::path& src, const fs::path& dst, int depth,
                      std::string* error) {
    const fs::path target = resolve_in_tree(root, src);
    if (target.empty()) return true;
    std::error_code ec;
    fs::remove(dst, ec);
    ec.clear();
    if (fs::is_directory(target, ec)) {
        if (depth > 16) return true;  // directory links nested this deep are a cycle
        return copy_tree_impl(root, target.string(), dst.string(), depth + 1, error);
    }
    fs::create_directories(dst.parent_path(), ec);
    ec.clear();
    fs::copy_file(target, dst, fs::copy_options::overwrite_existing, ec);
    if (!ec) {
        const auto perms = fs::status(target, ec).permissions();
        if (!ec) fs::permissions(dst, perms, fs::perm_options::replace, ec);
    }
    if (ec) {
        if (error != nullptr) *error = "cannot copy " + target.string() + " for link " + src.string() + ": " + ec.message();
        return false;
    }
    return true;
}

}  // namespace

bool copy_tree(const std::string& from, const std::string& to, std::string* error) {
    return copy_tree_impl(fs::path(from), from, to, 0, error);
}

namespace {

bool copy_tree_impl(const fs::path& root, const std::string& from, const std::string& to, int depth,
                    std::string* error) {
    std::error_code ec;
    fs::create_directories(to, ec);
    if (ec) {
        if (error != nullptr) *error = "cannot create " + to + ": " + ec.message();
        return false;
    }
    fs::recursive_directory_iterator it(from, fs::directory_options::skip_permission_denied, ec), end;
    if (ec) {
        if (error != nullptr) *error = "cannot read " + from + ": " + ec.message();
        return false;
    }
    for (; it != end; it.increment(ec)) {
        if (ec) break;
        const fs::path src = it->path();
        // Lexical on purpose: fs::relative resolves symlinks, so a link such as
        // bin/sh -> /bin/dash would be copied as ../../bin/dash, outside the tree.
        const std::string rel = src.lexically_relative(from).string();
        if (rel.empty() || rel[0] == '/') break;
        const fs::path dst = fs::path(to) / rel;
        std::error_code inner;
        if (it->is_symlink(inner)) {
            const fs::path target = fs::read_symlink(src, inner);
            if (!inner) {
                fs::remove(dst, inner);
                inner.clear();
                if (!symlinks_disabled()) fs::create_symlink(target, dst, inner);
                if (symlinks_disabled() || inner) {
                    inner.clear();
                    if (!materialise_link(root, src, dst, depth, error)) return false;
                }
            }
        } else if (it->is_directory(inner)) {
            fs::create_directories(dst, inner);
            const auto perms = fs::status(src, inner).permissions();
            if (!inner) fs::permissions(dst, perms, fs::perm_options::replace, inner);
        } else if (it->is_regular_file(inner)) {
            fs::create_directories(dst.parent_path(), inner);
            fs::copy_file(src, dst, fs::copy_options::overwrite_existing, inner);
            const auto perms = fs::status(src, inner).permissions();
            if (!inner) fs::permissions(dst, perms, fs::perm_options::replace, inner);
        }
        // Sockets, fifos and device nodes are skipped: the container gets its
        // /dev from bind mounts, and COPY never needs the rest.
        if (inner) {
            if (error != nullptr) *error = "cannot copy " + src.string() + ": " + inner.message();
            return false;
        }
    }
    return true;
}

}  // namespace

void tree_stats(const std::string& dir, std::size_t* bytes, std::size_t* files) {
    if (bytes != nullptr) *bytes = 0;
    if (files != nullptr) *files = 0;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return;
    for (const auto& entry : fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec)) {
        if (ec) break;
        std::error_code inner;
        if (entry.is_symlink(inner) || !entry.is_regular_file(inner)) continue;
        const auto size = entry.file_size(inner);
        if (inner) continue;
        if (bytes != nullptr) *bytes += static_cast<std::size_t>(size);
        if (files != nullptr) *files += 1;
    }
}

std::string tree_digest(const std::string& dir) {
    struct Entry {
        std::string path;
        std::string line;
    };
    std::vector<Entry> entries;
    std::error_code ec;
    if (!fs::is_directory(dir, ec)) return "";
    std::vector<char> buffer(64 * 1024);
    for (const auto& item : fs::recursive_directory_iterator(dir, fs::directory_options::skip_permission_denied, ec)) {
        if (ec) break;
        std::error_code inner;
        const std::string rel = item.path().lexically_relative(dir).generic_string();
        if (rel.empty() || rel[0] == '/') continue;
        if (item.is_symlink(inner)) {
            entries.push_back({rel, "l " + fs::read_symlink(item.path(), inner).generic_string()});
        } else if (item.is_regular_file(inner)) {
            std::ifstream in(item.path(), std::ios::binary);
            std::string content;
            while (in) {
                in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                content.append(buffer.data(), static_cast<std::size_t>(in.gcount()));
            }
            const auto mode = static_cast<unsigned>(fs::status(item.path(), inner).permissions());
            entries.push_back({rel, "f " + std::to_string(mode) + " " + std::to_string(content.size()) + " " +
                                        hex(sha256(content.data(), content.size()))});
        }
    }
    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) { return a.path < b.path; });
    std::string manifest;
    for (const auto& entry : entries) manifest += entry.path + "\0" + entry.line + "\n";
    return "sha256:" + hex(sha256(manifest.data(), manifest.size()));
}

/* ---------------------------------------------------------------- runtime */

namespace {

std::vector<std::string> merge_env(const std::vector<std::string>& base,
                                   const std::vector<std::string>& extra) {
    std::vector<std::string> out = base;
    for (const auto& item : extra) {
        const std::string key = item.substr(0, item.find('='));
        bool replaced = false;
        for (auto& existing : out) {
            if (existing.size() > key.size() && existing.compare(0, key.size(), key) == 0 &&
                existing[key.size()] == '=') {
                existing = item;
                replaced = true;
                break;
            }
        }
        if (!replaced) out.push_back(item);
    }
    return out;
}

}  // namespace

#if defined(__linux__)

namespace {

const char* const kDevices[] = {"null", "zero", "full", "random", "urandom", "tty"};

void mkdir_p(const std::string& path) {
    std::error_code ec;
    fs::create_directories(path, ec);
}

bool touch(const std::string& path) {
    const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY, 0644);
    if (fd < 0) return false;
    ::close(fd);
    return true;
}

std::string cgroup2_root() {
    std::ifstream in("/proc/self/mountinfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.find(" - cgroup2 ") == std::string::npos) continue;
        std::istringstream fields(line.substr(0, line.find(" - ")));
        std::vector<std::string> parts;
        std::string token;
        while (fields >> token) parts.push_back(token);
        if (parts.size() >= 5) return parts[4];
    }
    return {};
}

void write_cg(const std::string& dir, const char* file, const std::string& value, std::string* warn) {
    if (!write_text(dir + "/" + file, value)) {
        if (warn != nullptr) *warn += std::string(*warn == "" ? "" : ", ") + file + " not applied";
    }
}

// Creates <cgroup2>/vic-box/<id> with the requested limits. Limits are a
// best-effort safety net: a kernel or container without a writable cgroup v2
// hierarchy still runs the container, it just says so.
std::string cgroup_setup(const std::string& id, const Limits& limits, std::string* warn) {
    const std::string root = cgroup2_root();
    if (root.empty()) {
        *warn = "no cgroup v2 hierarchy, running without memory/cpu/pids limits";
        return {};
    }
    const std::string base = root + "/vic-box";
    std::error_code ec;
    fs::create_directories(base, ec);
    if (!fs::is_directory(base)) {
        *warn = "cannot create " + base + ", running without limits";
        return {};
    }
    // The controllers have to be delegated to vic-box before its children get
    // memory.max/cpu.max/pids.max at all.
    write_text(base + "/cgroup.subtree_control", "+memory +cpu +pids");
    // A run that was killed from outside leaves an empty cgroup behind; drop
    // those siblings so they do not accumulate.
    for (const auto& entry : fs::directory_iterator(base, ec)) {
        if (!entry.is_directory()) continue;
        const std::string stale = entry.path().string();
        const std::string procs = read_text(stale + "/cgroup.procs");
        if (procs.find_first_not_of(" \n") == std::string::npos) fs::remove(stale, ec);
    }
    const std::string dir = base + "/" + id;
    fs::create_directories(dir, ec);
    if (!fs::is_directory(dir)) {
        *warn = "cannot create " + dir + ", running without limits";
        return {};
    }
    write_cg(dir, "memory.max", std::to_string(limits.memory_bytes), warn);
    write_cg(dir, "memory.swap.max", "0", warn);
    const auto quota = static_cast<std::int64_t>(limits.cpus * 100000.0);
    write_cg(dir, "cpu.max", std::to_string(quota) + " 100000", warn);
    write_cg(dir, "pids.max", std::to_string(limits.pids), warn);
    return dir;
}

// Orphans survive PID 1 exiting, so the container is emptied through its
// cgroup: cgroup.kill sends SIGKILL to every process still attached.
void cgroup_kill(const std::string& dir) {
    if (dir.empty()) return;
    write_text(dir + "/cgroup.kill", "1");
}

void cgroup_remove(const std::string& dir) {
    if (dir.empty()) return;
    std::error_code ec;
    fs::remove(dir, ec);  // fails while a process is still attached; the next run ignores it
}

#if defined(__x86_64__)
constexpr std::uint32_t kSeccompArch = AUDIT_ARCH_X86_64;
#elif defined(__aarch64__)
constexpr std::uint32_t kSeccompArch = AUDIT_ARCH_AARCH64;
#endif

// Dangerous calls stay outside the container: mount and its new API, module
// loading, kexec/reboot, host identity, tracing another process, namespaces and
// keyrings of our own, and interfaces with a history of privilege bugs.
std::vector<int> denied_syscalls() {
#if !defined(__x86_64__)
    // The list below is x86_64's; other architectures get no filter rather than
    // a wrong one (install_seccomp reports that).
    return {};
#else
    std::vector<int> denied = {
        __NR_mount,        __NR_umount2,       __NR_pivot_root,     __NR_chroot,
        __NR_reboot,       __NR_kexec_load,    __NR_init_module,    __NR_finit_module,
        __NR_delete_module, __NR_swapon,       __NR_swapoff,        __NR_sethostname,
        __NR_setdomainname, __NR_acct,         __NR_settimeofday,   __NR_clock_settime,
        __NR_adjtimex,     __NR_bpf,           __NR_perf_event_open, __NR_ptrace,
        __NR_open_by_handle_at, __NR_name_to_handle_at, __NR_unshare, __NR_setns,
        __NR_add_key,      __NR_request_key,   __NR_keyctl,         __NR_userfaultfd,
        __NR_mknod,        __NR_mknodat,
    };
#ifdef __NR_kexec_file_load
    denied.push_back(__NR_kexec_file_load);
#endif
#ifdef __NR_process_vm_writev
    denied.push_back(__NR_process_vm_writev);
#endif
#ifdef __NR_io_uring_setup
    denied.push_back(__NR_io_uring_setup);
#endif
    // the new mount API, when the headers know it
#ifdef __NR_fsopen
    denied.push_back(__NR_fsopen);
    denied.push_back(__NR_fsconfig);
    denied.push_back(__NR_fsmount);
    denied.push_back(__NR_move_mount);
    denied.push_back(__NR_open_tree);
    denied.push_back(__NR_mount_setattr);
#endif
#ifdef __NR_fspick
    denied.push_back(__NR_fspick);
#endif
    return denied;
#endif  // __x86_64__
}

bool install_seccomp(std::string* error) {
#if !defined(__x86_64__)
    *error = "no seccomp syscall table for this architecture";
    return false;
#else
    std::vector<sock_filter> program;
    program.push_back(BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                               static_cast<std::uint32_t>(offsetof(seccomp_data, arch))));
    program.push_back(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, kSeccompArch, 1, 0));
    program.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (ENOSYS & SECCOMP_RET_DATA)));
    program.push_back(BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                               static_cast<std::uint32_t>(offsetof(seccomp_data, nr))));
    for (const int nr : denied_syscalls()) {
        program.push_back(BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, static_cast<std::uint32_t>(nr), 0, 1));
        program.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)));
    }
    program.push_back(BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW));
    sock_fprog filter{static_cast<unsigned short>(program.size()), program.data()};
    if (::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        *error = std::string("prctl(NO_NEW_PRIVS): ") + std::strerror(errno);
        return false;
    }
    if (::prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &filter) != 0) {
        *error = std::string("prctl(SET_SECCOMP): ") + std::strerror(errno);
        return false;
    }
    return true;
#endif
}

struct Plan {
    std::string rootfs;
    std::string rw;
    std::string merged;
    std::string cgroup;
    std::string workdir;
    std::string hostname;
    std::vector<std::string> cmd;
    std::vector<std::string> env;
    Limits limits;
    bool network = true;
    bool seccomp = true;
    bool writable_root = false;
    std::vector<std::pair<std::string, std::string>> mounts;
    int out_fd = -1;  // duplicated onto stdout and stderr when >= 0
};

[[noreturn]] void fail(int err_fd, const std::string& message) {
    const std::string text = message + "\n";
    const ssize_t ignored = ::write(err_fd, text.data(), text.size());
    (void)ignored;
    ::_exit(125);
}

void mount_checked(const char* source, const std::string& target, const char* type, unsigned long flags,
                   const char* data, int err_fd) {
    if (::mount(source, target.c_str(), type, flags, data) != 0) {
        fail(err_fd, std::string("mount ") + target + ": " + std::strerror(errno));
    }
}

void bind_file(const std::string& source, const std::string& target, int err_fd) {
    if (!fs::exists(source)) return;
    mkdir_p(fs::path(target).parent_path().string());
    if (!touch(target)) fail(err_fd, "cannot create " + target);
    if (::mount(source.c_str(), target.c_str(), nullptr, MS_BIND, nullptr) != 0) {
        fail(err_fd, "bind " + source + " -> " + target + ": " + std::strerror(errno));
    }
}

void bind_dir(const std::string& source, const std::string& target, int err_fd) {
    if (!fs::is_directory(source)) return;
    mkdir_p(target);
    if (::mount(source.c_str(), target.c_str(), nullptr, MS_BIND | MS_REC, nullptr) != 0) {
        fail(err_fd, "bind " + source + " -> " + target + ": " + std::strerror(errno));
    }
}

// Runs as PID 1 in the new namespaces. Every failure is reported through
// err_fd, which is close-on-exec: the parent reads EOF-with-no-message on a
// successful exec.
[[noreturn]] void enter_container(const Plan& plan, int err_fd) {
    if (::setsid() < 0) fail(err_fd, std::string("setsid: ") + std::strerror(errno));
    if (::sethostname(plan.hostname.c_str(), plan.hostname.size()) != 0) {
        fail(err_fd, std::string("sethostname: ") + std::strerror(errno));
    }

    mount_checked(nullptr, "/", nullptr, MS_REC | MS_PRIVATE, nullptr, err_fd);

    if (plan.writable_root) {
        mount_checked(plan.rootfs.c_str(), plan.merged, nullptr, MS_BIND | MS_REC, nullptr, err_fd);
    } else {
        const std::string rw_options = "size=" + std::to_string(plan.limits.writable_bytes) + ",mode=0755";
        mount_checked("tmpfs", plan.rw, "tmpfs", MS_NOSUID | MS_NODEV, rw_options.c_str(), err_fd);
        mkdir_p(plan.rw + "/up");
        mkdir_p(plan.rw + "/work");
        const std::string overlay_options = "lowerdir=" + plan.rootfs + ",upperdir=" + plan.rw + "/up,workdir=" +
                                            plan.rw + "/work";
        mount_checked("overlay", plan.merged, "overlay", 0, overlay_options.c_str(), err_fd);
    }

    mkdir_p(plan.merged + "/proc");
    mount_checked("proc", plan.merged + "/proc", "proc", MS_NOSUID | MS_NODEV | MS_NOEXEC, nullptr, err_fd);

    mkdir_p(plan.merged + "/dev");
    for (const char* device : kDevices) bind_file(std::string("/dev/") + device, plan.merged + "/dev/" + device, err_fd);
    bind_dir("/dev/pts", plan.merged + "/dev/pts", err_fd);
    mkdir_p(plan.merged + "/dev/shm");
    mount_checked("tmpfs", plan.merged + "/dev/shm", "tmpfs", MS_NOSUID | MS_NODEV, "size=67108864,mode=1777",
                  err_fd);

    // Caller-provided binds, e.g. the agent workspace. They land after the
    // overlay so they are the same files on every run.
    for (const auto& mount : plan.mounts) {
        const std::string target = plan.merged + mount.second;
        if (fs::is_directory(mount.first)) bind_dir(mount.first, target, err_fd);
        else bind_file(mount.first, target, err_fd);
    }

    if (plan.network) {  // a private network only has loopback, so these stay as the image left them
        bind_file("/etc/resolv.conf", plan.merged + "/etc/resolv.conf", err_fd);
        bind_file("/etc/hosts", plan.merged + "/etc/hosts", err_fd);
    }
    // Tools read the name from the file, not from the syscall.
    mkdir_p(plan.merged + "/etc");
    if (!plan.writable_root) write_text(plan.merged + "/etc/hostname", plan.hostname + "\n");

    if (!plan.cgroup.empty() && !write_text(plan.cgroup + "/cgroup.procs", "0")) {
        fail(err_fd, "cannot join cgroup " + plan.cgroup);
    }

    // pivot_root wants a mount point, and the old root to be a directory
    // underneath the new one.
    if (::mount(plan.merged.c_str(), plan.merged.c_str(), nullptr, MS_BIND | MS_REC, nullptr) != 0) {
        fail(err_fd, std::string("bind new root: ") + std::strerror(errno));
    }
    const std::string put_old = plan.merged + "/.old-root";
    mkdir_p(put_old);
    if (::syscall(SYS_pivot_root, plan.merged.c_str(), put_old.c_str()) != 0) {
        fail(err_fd, std::string("pivot_root: ") + std::strerror(errno));
    }
    if (::chdir("/") != 0) fail(err_fd, std::string("chdir /: ") + std::strerror(errno));
    ::umount2("/.old-root", MNT_DETACH);
    ::rmdir("/.old-root");

    rlimit core{0, 0};
    ::setrlimit(RLIMIT_CORE, &core);
    if (plan.limits.file_bytes > 0) {
        rlimit fsize{static_cast<rlim_t>(plan.limits.file_bytes), static_cast<rlim_t>(plan.limits.file_bytes)};
        ::setrlimit(RLIMIT_FSIZE, &fsize);
    }

    if (plan.seccomp) {
        std::string error;
        if (!install_seccomp(&error)) fail(err_fd, "seccomp: " + error);
    }

    if (plan.out_fd >= 0) {
        ::dup2(plan.out_fd, STDOUT_FILENO);
        ::dup2(plan.out_fd, STDERR_FILENO);
        ::close(plan.out_fd);
    }

    ::clearenv();
    for (const auto& item : plan.env) {
        const std::string key = item.substr(0, item.find('='));
        const std::string value = item.find('=') == std::string::npos ? "" : item.substr(item.find('=') + 1);
        ::setenv(key.c_str(), value.c_str(), 1);
    }
    if (!plan.workdir.empty() && ::chdir(plan.workdir.c_str()) != 0) {
        fail(err_fd, "cannot enter " + plan.workdir + ": " + std::strerror(errno));
    }

    std::vector<char*> argv;
    for (const auto& arg : plan.cmd) argv.push_back(const_cast<char*>(arg.c_str()));
    argv.push_back(nullptr);
    ::execvp(argv[0], argv.data());
    fail(err_fd, "cannot run " + plan.cmd.front() + ": " + std::strerror(errno));
}

int decode_status(int status) {
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return 128 + WTERMSIG(status);
    return 1;
}

std::string join(const std::vector<std::string>& items, const char* sep) {
    std::string out;
    for (std::size_t i = 0; i < items.size(); ++i) out += (i == 0 ? "" : sep) + items[i];
    return out;
}

void write_state(const std::string& dir, const std::string& id, const std::string& image, const std::string& status,
                 int pid, int exit_code, const std::vector<std::string>& cmd) {
    json::Value doc = json::Value::object_of();
    doc.set("id", json::Value::string_of(id));
    doc.set("image", json::Value::string_of(image));
    doc.set("status", json::Value::string_of(status));
    doc.set("pid", json::Value::number_of(pid));
    doc.set("exit_code", json::Value::number_of(exit_code));
    doc.set("started", json::Value::string_of(now_iso()));
    doc.set("command", json::Value::string_of(join(cmd, " ")));
    write_text(dir + "/state.json", json::dump(doc, 2) + "\n");
}

}  // namespace

#endif  // __linux__

Result run(const Spec& spec, const std::function<void(const char*, std::size_t)>& on_output, int timeout_ms) {
    Result result;
#if !defined(__linux__)
    (void)on_output;
    (void)timeout_ms;
    result.error = "vic box needs Linux (namespaces, cgroups, pivot_root)";
    return result;
#else
    if (::geteuid() != 0) {
        result.error = "vic box needs root: run it with sudo (a container runtime cannot work unprivileged here)";
        return result;
    }
    Store store;
    std::string rootfs;
    ImageInfo meta;
    std::string error;
    if (!store.resolve(spec.image, &rootfs, &meta, &error)) {
        result.error = error;
        return result;
    }
    std::vector<std::string> cmd = spec.cmd.empty() ? meta.cmd : spec.cmd;
    if (cmd.empty()) cmd = {"/bin/sh"};
    std::vector<std::string> env = merge_env(
        {"PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME=/root", "TERM=xterm",
         "HOSTNAME=" + spec.hostname},
        meta.env);
    env = merge_env(env, spec.env);

    const std::string id = new_id("b");
    const std::string dir = store.home() + "/containers/" + id;
    std::error_code ec;
    fs::create_directories(dir + "/rw", ec);
    fs::create_directories(dir + "/merged", ec);
    if (ec) {
        result.error = "cannot create " + dir + ": " + ec.message();
        return result;
    }
    result.id = id;

    for (const auto& mount : spec.mounts) {
        if (mount.second.empty() || mount.second.front() != '/') {
            result.error = "mount target must be an absolute path: " + mount.second;
            return result;
        }
        if (!fs::exists(mount.first)) {
            result.error = "mount source does not exist: " + mount.first;
            return result;
        }
    }

    std::string cg_warn;
    const std::string cgroup = cgroup_setup(id, spec.limits, &cg_warn);
    if (!cg_warn.empty()) std::cerr << "vic box: " << cg_warn << "\n";

    Plan plan;
    plan.rootfs = rootfs;
    plan.rw = dir + "/rw";
    plan.merged = dir + "/merged";
    plan.cgroup = cgroup;
    plan.workdir = spec.workdir.empty() ? meta.workdir : spec.workdir;
    plan.hostname = spec.hostname;
    plan.cmd = cmd;
    plan.env = env;
    plan.limits = spec.limits;
    plan.network = spec.network;
    plan.seccomp = spec.seccomp;
    plan.writable_root = spec.writable_root;
    plan.mounts = spec.mounts;

    int errpipe[2] = {-1, -1};
    int outpipe[2] = {-1, -1};
    int pidpipe[2] = {-1, -1};
    if (::pipe2(errpipe, O_CLOEXEC) != 0 || ::pipe2(pidpipe, 0) != 0 ||
        (on_output != nullptr && ::pipe2(outpipe, 0) != 0)) {
        result.error = std::string("pipe: ") + std::strerror(errno);
        return result;
    }
    plan.out_fd = on_output != nullptr ? outpipe[1] : -1;
    write_state(dir, id, spec.image, "created", 0, 0, cmd);

    const pid_t supervisor = ::fork();
    if (supervisor < 0) {
        result.error = std::string("fork: ") + std::strerror(errno);
        return result;
    }
    if (supervisor == 0) {  // supervisor: holds the namespaces, waits for PID 1
        ::close(errpipe[0]);
        ::close(pidpipe[0]);
        if (on_output != nullptr) ::close(outpipe[0]);
        unsigned long flags = CLONE_NEWNS | CLONE_NEWUTS | CLONE_NEWIPC | CLONE_NEWPID;
        if (!spec.network) flags |= CLONE_NEWNET;
        if (::unshare(flags) != 0) fail(errpipe[1], std::string("unshare: ") + std::strerror(errno));
        // Leftovers of the container are reparented to us, not to the host's init.
        ::prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0);
        const pid_t init = ::fork();
        if (init < 0) fail(errpipe[1], std::string("fork: ") + std::strerror(errno));
        if (init > 0) {
            const ssize_t ignored = ::write(pidpipe[1], &init, sizeof init);
            (void)ignored;
            ::close(pidpipe[1]);
            int status = 0;
            while (::waitpid(init, &status, 0) < 0 && errno == EINTR) {
            }
            cgroup_kill(plan.cgroup);
            // Reap every adopted orphan before leaving, otherwise a killed
            // leftover stays a zombie under the host's init forever. Only
            // ECHILD proves the namespace is empty.
            for (int i = 0; i < 200; ++i) {
                int ignored_status = 0;
                if (::waitpid(-1, &ignored_status, WNOHANG) < 0 && errno == ECHILD) break;
                ::usleep(10000);
            }
            ::_exit(decode_status(status));
        }
        ::close(pidpipe[1]);
        enter_container(plan, errpipe[1]);
    }

    ::close(errpipe[1]);
    ::close(pidpipe[1]);
    plan.out_fd = -1;
    pid_t init = 0;
    if (::read(pidpipe[0], &init, sizeof init) != static_cast<ssize_t>(sizeof init)) init = 0;
    ::close(pidpipe[0]);
    if (on_output != nullptr) ::close(outpipe[1]);
    write_state(dir, id, spec.image, "running", static_cast<int>(init), 0, cmd);

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 0);
    bool timed_out = false;
    auto expired = [&] {
        return timeout_ms > 0 && std::chrono::steady_clock::now() >= deadline;
    };

    if (on_output != nullptr) {
        bool open = true;
        while (open) {
            if (expired()) {
                timed_out = true;
                if (init > 0) ::kill(init, SIGKILL);
                cgroup_kill(cgroup);
            }
            fd_set set;
            FD_ZERO(&set);
            FD_SET(outpipe[0], &set);
            timeval slice{0, 100 * 1000};
            const int ready = ::select(outpipe[0] + 1, &set, nullptr, nullptr, &slice);
            if (ready < 0 && errno != EINTR) break;
            if (ready <= 0) continue;
            char buffer[8192];
            const ssize_t n = ::read(outpipe[0], buffer, sizeof buffer);
            if (n > 0) {
                on_output(buffer, static_cast<std::size_t>(n));
            } else if (n == 0 || (n < 0 && errno != EINTR)) {
                open = false;
            }
        }
        ::close(outpipe[0]);
    }

    int status = 0;
    auto grace_deadline = std::chrono::steady_clock::now();
    bool grace_started = false;
    bool grace_expired = false;
    for (;;) {
        const pid_t done = ::waitpid(supervisor, &status, WNOHANG);
        if (done == supervisor) break;
        if (done < 0 && errno != EINTR) break;
        if (expired() && !timed_out) {
            timed_out = true;
            if (init > 0) ::kill(init, SIGKILL);
            cgroup_kill(cgroup);
        }
        if (timed_out && !grace_started) {
            grace_started = true;
            grace_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        }
        if (grace_started && !grace_expired && std::chrono::steady_clock::now() >= grace_deadline) {
            grace_expired = true;  // the supervisor is stuck; take it down
            ::kill(supervisor, SIGKILL);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    std::string message;
    char buffer[512];
    for (;;) {
        const ssize_t n = ::read(errpipe[0], buffer, sizeof buffer);
        if (n > 0) message.append(buffer, static_cast<std::size_t>(n));
        else break;
    }
    ::close(errpipe[0]);

    if (!message.empty()) {
        result.error = message;
        if (!result.error.empty() && result.error.back() == '\n') result.error.pop_back();
        result.exit_code = -1;
    } else {
        result.exit_code = timed_out ? 124 : decode_status(status);
    }
    write_state(dir, id, spec.image, timed_out ? "killed" : "exited", static_cast<int>(init), result.exit_code, cmd);
    cgroup_kill(cgroup);
    cgroup_remove(cgroup);
    if (!spec.keep) {
        std::error_code ignore;
        fs::remove_all(dir, ignore);
    }
    return result;
#endif
}

/* ------------------------------------------------------------------ build */

namespace {

std::string trim(const std::string& s) {
    const auto begin = s.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return {};
    const auto end = s.find_last_not_of(" \t\r\n");
    return s.substr(begin, end - begin + 1);
}

bool starts_with(const std::string& s, const char* prefix) { return s.rfind(prefix, 0) == 0; }

}  // namespace

std::vector<std::string> split_words(const std::string& line) {
    std::vector<std::string> words;
    std::string current;
    bool in_word = false;
    char quote = 0;
    for (std::size_t i = 0; i < line.size(); ++i) {
        const char ch = line[i];
        if (quote != 0) {
            if (ch == '\\' && quote == '"' && i + 1 < line.size()) {
                current += line[++i];
            } else if (ch == quote) {
                quote = 0;
            } else {
                current += ch;
            }
            continue;
        }
        if (ch == '\'' || ch == '"') {
            quote = ch;
            in_word = true;
        } else if (ch == '\\' && i + 1 < line.size()) {
            current += line[++i];
            in_word = true;
        } else if (std::isspace(static_cast<unsigned char>(ch))) {
            if (in_word) {
                words.push_back(current);
                current.clear();
                in_word = false;
            }
        } else {
            current += ch;
            in_word = true;
        }
    }
    if (in_word) words.push_back(current);
    return words;
}

std::vector<Instruction> parse_containerfile(const std::string& text, std::string* error) {
    static const char* kKnown[] = {"FROM", "COPY", "RUN", "ENV", "WORKDIR", "CMD", "LABEL"};
    std::vector<Instruction> out;
    std::istringstream in(text);
    std::string line;
    std::string pending;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        const std::string trimmed = trim(line);
        if (pending.empty() && (trimmed.empty() || trimmed[0] == '#')) continue;
        // a trailing backslash continues the instruction on the next line
        if (!trimmed.empty() && trimmed.back() == '\\') {
            pending += trimmed.substr(0, trimmed.size() - 1) + " ";
            continue;
        }
        const std::string statement = trim(pending + trimmed);
        pending.clear();
        if (statement.empty()) continue;
        const std::size_t space = statement.find_first_of(" \t");
        Instruction instruction;
        instruction.op = statement.substr(0, space);
        std::transform(instruction.op.begin(), instruction.op.end(), instruction.op.begin(),
                       [](unsigned char ch) { return static_cast<char>(std::toupper(ch)); });
        instruction.args = space == std::string::npos ? "" : trim(statement.substr(space + 1));
        bool known = false;
        for (const char* op : kKnown) known = known || instruction.op == op;
        if (!known) {
            if (error != nullptr) *error = "unknown instruction: " + instruction.op;
            return {};
        }
        out.push_back(std::move(instruction));
    }
    if (!trim(pending).empty()) {
        if (error != nullptr) *error = "CONTAINERFILE ends with a line continuation";
        return {};
    }
    return out;
}

namespace {

std::vector<std::string> parse_cmd(const std::string& args) {
    const std::string text = trim(args);
    if (starts_with(text, "[")) {
        const json::Value doc = json::parse(text);
        std::vector<std::string> cmd;
        for (const auto& item : doc.array) cmd.push_back(item.str_or(""));
        return cmd;
    }
    return split_words(text);
}

bool copy_instruction(const std::string& rootfs, const std::string& context, const std::string& args,
                      std::string* error) {
    const std::vector<std::string> words = split_words(args);
    if (words.size() < 2) {
        *error = "COPY needs a source and a destination";
        return false;
    }
    const std::vector<std::string> sources(words.begin(), words.end() - 1);
    std::string dst = words.back();
    if (dst.empty() || dst.front() != '/') dst = "/" + dst;
    std::error_code ec;
    const std::string root_dst = rootfs + dst;
    // Like docker: a trailing slash, an existing directory or several sources
    // put the files under the destination directory, everything else names the
    // target file itself.
    const bool trailing_slash = dst.size() > 1 && dst.back() == '/';
    const bool into_dir = sources.size() > 1 || trailing_slash || fs::is_directory(root_dst, ec);
    if (into_dir) fs::create_directories(root_dst, ec);
    for (const auto& src : sources) {
        const fs::path from = fs::path(context) / src;
        if (!fs::exists(from, ec)) {
            *error = "COPY: no such file or directory: " + from.string();
            return false;
        }
        std::string final = root_dst;
        if (into_dir) {
            if (final.back() != '/') final += "/";
            final += from.filename().string();
        }
        fs::create_directories(fs::path(final).parent_path(), ec);
        if (fs::is_directory(from)) {
            fs::create_directories(final, ec);
            if (!copy_tree(from.string(), final, error)) return false;
            continue;
        }
        fs::copy_file(from, final, fs::copy_options::overwrite_existing, ec);
        if (ec) {
            *error = "COPY " + from.string() + ": " + ec.message();
            return false;
        }
        fs::permissions(final, fs::status(from, ec).permissions(), fs::perm_options::replace, ec);
    }
    return true;
}

}  // namespace

ImageInfo build(const Store& store, const BuildOptions& options,
                const std::function<void(const BuildStep&)>& on_step, std::string* error) {
    std::string local_error;
    std::string* err = error != nullptr ? error : &local_error;
    auto report = [&](const std::string& instruction, const std::string& detail) {
        if (on_step != nullptr) on_step(BuildStep{instruction, detail});
    };

    if (!Store::valid_name(options.tag)) {
        *err = "invalid image name '" + options.tag + "' (lowercase letters, digits, . _ -)";
        return {};
    }
    const std::string file = options.file.empty() ? options.context + "/CONTAINERFILE" : options.file;
    if (!fs::is_regular_file(file)) {
        *err = "cannot read " + file;
        return {};
    }
    std::vector<Instruction> steps = parse_containerfile(read_text(file), err);
    if (!err->empty()) return {};

    const std::string work = store.home() + "/build/" + new_id("k");
    std::error_code ec;
    fs::create_directories(work + "/rootfs", ec);
    if (ec) {
        *err = "cannot create " + work + ": " + ec.message();
        return {};
    }
    auto cleanup = [&] {
        std::error_code ignore;
        fs::remove_all(work, ignore);
    };

    ImageInfo image;
    image.name = options.tag;
    image.workdir = "/";
    bool have_from = false;
    for (const auto& step : steps) {
        if (step.op == "FROM") {
            if (have_from) {
                cleanup();
                *err = "FROM must appear exactly once";
                return {};
            }
            have_from = true;
            report(step.op, step.args);
            if (step.args == "scratch") {
                fs::create_directories(work + "/rootfs/tmp", ec);
                continue;
            }
            std::string base;
            ImageInfo meta;
            if (!store.resolve(step.args, &base, &meta, err)) {
                cleanup();
                return {};
            }
            if (!copy_tree(base, work + "/rootfs", err)) {
                cleanup();
                return {};
            }
            image.cmd = meta.cmd;
            image.env = meta.env;
            image.workdir = meta.workdir.empty() ? "/" : meta.workdir;
            continue;
        }
        if (!have_from) {
            cleanup();
            *err = "the first instruction must be FROM";
            return {};
        }
        if (step.op == "COPY") {
            report(step.op, step.args);
            if (!copy_instruction(work + "/rootfs", options.context, step.args, err)) {
                cleanup();
                return {};
            }
        } else if (step.op == "RUN") {
            report(step.op, step.args);
            if (step.args.empty()) {
                cleanup();
                *err = "RUN needs a command";
                return {};
            }
            Spec spec;
            spec.image = work + "/rootfs";
            spec.cmd = {"/bin/sh", "-c", step.args};
            spec.env = image.env;
            spec.workdir = image.workdir;
            spec.limits = options.limits;
            spec.hostname = "vic-build";
            spec.writable_root = true;
            const Result result = run(spec);
            if (!result.ok()) {
                cleanup();
                *err = "RUN " + step.args + ": " + result.error;
                return {};
            }
            if (result.exit_code != 0) {
                cleanup();
                *err = "RUN " + step.args + " exited with " + std::to_string(result.exit_code);
                return {};
            }
        } else if (step.op == "ENV") {
            report(step.op, step.args);
            std::vector<std::string> pairs = split_words(step.args);
            if (pairs.empty()) {
                cleanup();
                *err = "ENV needs KEY=VALUE";
                return {};
            }
            image.env = merge_env(image.env, pairs);
        } else if (step.op == "WORKDIR") {
            report(step.op, step.args);
            if (step.args.empty() || step.args.front() != '/') {
                cleanup();
                *err = "WORKDIR needs an absolute path";
                return {};
            }
            image.workdir = step.args;
            fs::create_directories(work + "/rootfs" + step.args, ec);
        } else if (step.op == "CMD") {
            report(step.op, step.args);
            try {
                image.cmd = parse_cmd(step.args);
            } catch (const std::exception& e) {
                cleanup();
                *err = std::string("CMD: ") + e.what();
                return {};
            }
        } else if (step.op == "LABEL") {
            report(step.op, step.args);
        }
    }
    if (!have_from) {
        cleanup();
        *err = "CONTAINERFILE has no FROM";
        return {};
    }
    image.created = now_iso();
    const bool saved = store.save(image, work + "/rootfs", err);
    cleanup();
    if (!saved) return {};
    ImageInfo stored;
    if (store.load(options.tag, &stored, nullptr)) return stored;
    return image;
}

}  // namespace vic::box


