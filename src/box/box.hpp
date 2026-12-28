// Vic Box: the container engine behind `vic box` and the studio sandbox.
//
// Linux namespaces (mount, pid, uts, ipc, optionally net), pivot_root into an
// image rootfs, a tmpfs-backed writable layer through overlayfs, cgroup v2
// limits and a seccomp blacklist. It is a container runtime: it needs root,
// like dockerd does, and it is not a sandbox for hostile code (see docs/BOX.md).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vic::box {

struct Limits {
    std::int64_t memory_bytes = 512ll << 20;    // cgroup memory.max
    double cpus = 1.0;                          // cgroup cpu.max quota
    int pids = 256;                             // cgroup pids.max
    std::int64_t writable_bytes = 256ll << 20;  // size of the writable layer
    std::int64_t file_bytes = 0;                // RLIMIT_FSIZE, 0 = unlimited
};

struct Spec {
    std::string image;             // image name, or a path to a rootfs directory
    std::vector<std::string> cmd;  // empty: the image CMD, then /bin/sh
    std::vector<std::string> env;  // KEY=VALUE, layered on the image env
    std::string workdir;           // empty: image WORKDIR, then /
    std::string hostname = "vic-box";
    Limits limits;
    bool network = true;       // false: private net namespace, loopback only
    bool seccomp = true;
    bool keep = false;         // keep the container directory after it exits
    // Host directory -> absolute path inside the container, bind-mounted after
    // the root is assembled. This is how an agent keeps its files across runs.
    std::vector<std::pair<std::string, std::string>> mounts;
    // The container writes straight into the image rootfs instead of a tmpfs
    // layer. Only the builder wants this: it commits each RUN step to the image.
    bool writable_root = false;
};

struct Result {
    int exit_code = -1;  // -1 when the container never started
    std::string id;      // container id, empty on a setup failure
    std::string error;   // setup failure, empty on success
    bool ok() const { return error.empty(); }
};

// Runs the container to completion. Without `on_output` the container inherits
// our stdio; with it, stdout and stderr are piped and handed over as they
// arrive. `timeout_ms` (0 = none) kills the container, PID namespace init
// included, and reports 124 like timeout(1).
Result run(const Spec& spec, const std::function<void(const char*, std::size_t)>& on_output = nullptr,
           int timeout_ms = 0);

// Images live under `<home>/images/<name>/{box.json,rootfs}`.
std::string default_home();  // $VIC_BOX_HOME, else ~/.vic/box

struct ImageInfo {
    std::string name;
    std::string created;
    std::string digest;
    std::vector<std::string> cmd;
    std::vector<std::string> env;
    std::string workdir = "/";
    std::size_t bytes = 0;  // total size of the rootfs
    std::size_t files = 0;  // regular files in the rootfs
};

struct ContainerInfo {
    std::string id;
    std::string image;
    std::string status;  // running | exited | killed
    std::string started;
    int exit_code = 0;
    int pid = 0;
    std::string command;  // space-joined argv
};

class Store {
 public:
    explicit Store(std::string home = "");

    const std::string& home() const { return home_; }
    std::string image_dir(const std::string& name) const;
    std::string rootfs_dir(const std::string& name) const;
    static bool valid_name(const std::string& name);

    // Reads box.json. Fails when the image is missing or its rootfs is gone.
    bool load(const std::string& name, ImageInfo* out, std::string* error) const;
    std::vector<ImageInfo> images() const;
    bool remove(const std::string& name, std::string* error) const;

    // Copies `rootfs_from` in and writes box.json; an existing image of the
    // same name is replaced.
    bool save(const ImageInfo& info, const std::string& rootfs_from, std::string* error) const;

    std::vector<ContainerInfo> containers() const;
    bool remove_container(const std::string& id, std::string* error) const;

    // Resolves a spec image: a name in the store, or an existing directory.
    bool resolve(const std::string& image, std::string* rootfs, ImageInfo* meta, std::string* error) const;

 private:
    std::string home_;
};

// Recursive copy that keeps symlinks and modes; used by `save` and COPY. Where
// the host cannot create a symlink (Windows without developer mode, FAT, or
// VIC_BOX_NO_SYMLINKS=1) the link is replaced by a copy of its in-tree target;
// dangling links and links that leave the tree are dropped, never followed.
bool copy_tree(const std::string& from, const std::string& to, std::string* error);
// Size and file count of a tree (skips faults instead of failing).
void tree_stats(const std::string& dir, std::size_t* bytes, std::size_t* files);
// Content digest of a rootfs: sha256 over the sorted (path, mode, size, digest).
std::string tree_digest(const std::string& dir);

// CONTAINERFILE (FROM, COPY, RUN, ENV, WORKDIR, CMD). Builds `tag` in the
// store and returns it; `context` is the directory COPY is relative to.
struct BuildOptions {
    std::string tag;
    std::string context = ".";
    std::string file;  // CONTAINERFILE path, empty = <context>/CONTAINERFILE
    Limits limits;     // limits for RUN steps
    bool verbose = true;
};

struct BuildStep {
    std::string instruction;
    std::string detail;
};

ImageInfo build(const Store& store, const BuildOptions& options,
                const std::function<void(const BuildStep&)>& on_step = nullptr, std::string* error = nullptr);

// One CONTAINERFILE line: `op` is upper-case, `args` the raw text after it.
struct Instruction {
    std::string op;
    std::string args;
};
std::vector<Instruction> parse_containerfile(const std::string& text, std::string* error);
std::vector<std::string> split_words(const std::string& line);  // quotes and backslashes

}  // namespace vic::box
