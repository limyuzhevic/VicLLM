// Vic-AX NPU backend interface.
//
// An NPU backend is a shared object that exports either
//
//     const vic_npu_backend_v2* vic_npu_query_v2(void);   // preferred
//     const vic_npu_backend*    vic_npu_query(void);      // ABI v1
//
// (see docs/AX_PHASE3.md). A v2 backend adds signed int8 weights and a
// capability mask; v1 plugins keep loading unchanged. Backends are discovered from
// $VIC_NPU_PLUGIN (one path) and ./vic-npu-*.so, then validated against the
// scalar kernels before anything is allowed to use them. Two CPU backends are
// built in so the loader, the ABI and the validation gate are testable without
// NPU hardware.
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include "ax/ax.hpp"
#include "plat.hpp"
#include "vic.hpp"

namespace vic::ax {
namespace {

// Must match the public ABI in docs/AX_PHASE3.md. v1 = q4/f32 only,
// v2 = q4/f32/int8 weights plus a capability mask.
constexpr int kNpuAbiVersion = 1;
constexpr int kNpuAbiVersionV2 = 2;

struct vic_npu_backend {
    int abi_version;
    const char* name;
    const char* vendor;
    const char* device;
    int (*gemm_q4)(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                   int in_dim, int tokens, int group, int ldy);
    int (*gemm_f32)(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy);
};

struct vic_npu_backend_v2 {
    int abi_version;
    std::uint32_t caps;
    const char* name;
    const char* vendor;
    const char* device;
    int (*gemm_q4)(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                   int in_dim, int tokens, int group, int ldy);
    int (*gemm_f32)(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy);
    int (*gemm_q8)(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                   int in_dim, int tokens, int group, int ldy);
};

using QueryFn = const vic_npu_backend* (*)();
using QueryFnV2 = const vic_npu_backend_v2* (*)();

struct Entry {
    NpuBackend backend;
    void* lib = nullptr;
};

std::vector<Entry>& entries() {
    static std::vector<Entry> list;
    return list;
}

bool& initialized() {
    static bool init = false;
    return init;
}

std::string& active_name() {
    static std::string name;
    return name;
}

std::mutex& mtx() {
    static std::mutex m;
    return m;
}

// --- built-in CPU backends -------------------------------------------------
// "cpu-reference": the scalar oracle. "cpu-vector": the selected SIMD tier.
// Both make the NPU path usable (and measurable) on machines without an NPU.

int ref_gemm_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                int in_dim, int tokens, int group, int ldy) {
    for (int t = 0; t < tokens; ++t) {
        scalar_kernels().gemv_q4_f32(q, scales, x + static_cast<std::size_t>(t) * in_dim,
                                     y + static_cast<std::size_t>(t) * ldy, out_dim, in_dim, group);
    }
    return 0;
}

int ref_gemm_f32(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) {
    scalar_kernels().gemm_f32(w, x, y, out_dim, in_dim, tokens, ldy);
    return 0;
}

int ref_gemm_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                int in_dim, int tokens, int group, int ldy) {
    for (int t = 0; t < tokens; ++t) {
        scalar_kernels().gemv_q8_f32(q, scales, x + static_cast<std::size_t>(t) * in_dim,
                                     y + static_cast<std::size_t>(t) * ldy, out_dim, in_dim, group);
    }
    return 0;
}

int vec_gemm_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                int in_dim, int tokens, int group, int ldy) {
    const Kernels& k = kernels();
    for (int t = 0; t < tokens; ++t) {
        k.gemv_q4_f32(q, scales, x + static_cast<std::size_t>(t) * in_dim,
                      y + static_cast<std::size_t>(t) * ldy, out_dim, in_dim, group);
    }
    return 0;
}

int vec_gemm_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                int in_dim, int tokens, int group, int ldy) {
    const Kernels& k = kernels();
    if (k.gemm_q8_int8 != nullptr && precision() == Precision::Int8 && group == 32) {
        k.gemm_q8_int8(q, scales, x, y, out_dim, in_dim, tokens, group, ldy);
        return 0;
    }
    for (int t = 0; t < tokens; ++t) {
        k.gemv_q8_f32(q, scales, x + static_cast<std::size_t>(t) * in_dim,
                      y + static_cast<std::size_t>(t) * ldy, out_dim, in_dim, group);
    }
    return 0;
}

int vec_gemm_f32(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) {
    const Kernels& k = kernels();
    if (tokens >= 4 && wide_enabled() && k.gemm_f32_blocked != nullptr) {
        k.gemm_f32_blocked(w, x, y, out_dim, in_dim, tokens, ldy);
        return 0;
    }
    k.gemm_f32(w, x, y, out_dim, in_dim, tokens, ldy);
    return 0;
}

// --- validation gate -------------------------------------------------------

bool compare(const std::vector<float>& got, const std::vector<float>& ref, float tol) {
    if (got.size() != ref.size()) return false;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!(std::fabs(got[i] - ref[i]) <= tol * (1.0f + std::fabs(ref[i])))) return false;
    }
    return true;
}

// Runs the backend on the same synthetic data the CPU kernels are checked with.
bool validate_backend(NpuBackend& b, std::string* reason) {
    if (b.gemm_q4 == nullptr || b.gemm_f32 == nullptr) {
        *reason = "backend does not implement both GEMM entry points";
        return false;
    }
    const int out_dim = 19, in_dim = 64, group = 32, groups = in_dim / group;
    std::vector<std::uint8_t> q4(static_cast<std::size_t>(out_dim) * in_dim / 2);
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(out_dim) * groups);
    std::vector<float> w(static_cast<std::size_t>(out_dim) * in_dim);
    std::uint32_t seed = 0x51ED270Bu;
    auto next = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return seed >> 8;
    };
    for (auto& v : q4) v = static_cast<std::uint8_t>(next());
    for (auto& v : scales) v = float_to_half(0.002f + 0.0002f * float(next() % 61));
    for (auto& v : w) v = float(static_cast<int>(next() % 2001) - 1000) / 1000.0f;

    for (int tokens : {1, 5}) {
        std::vector<float> x(static_cast<std::size_t>(tokens) * in_dim);
        for (auto& v : x) v = float(static_cast<int>(next() % 2001) - 1000) / 800.0f;
        std::vector<float> ref(static_cast<std::size_t>(tokens) * out_dim), got(ref.size());
        // Gold: exact double-precision dot of dequantised weights.
        for (int t = 0; t < tokens; ++t) {
            for (int o = 0; o < out_dim; ++o) {
                const std::uint8_t* qrow = q4.data() + static_cast<std::size_t>(o) * (in_dim / 2);
                const std::uint16_t* srow = scales.data() + static_cast<std::size_t>(o) * groups;
                double acc = 0.0;
                for (int g = 0; g < groups; ++g) {
                    const float s = half_to_float(srow[g]);
                    for (int j = 0; j < group; ++j) {
                        const std::uint8_t byte = qrow[g * (group / 2) + j / 2];
                        const int nib = (j % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
                        acc += double(s) * double(nib - 8) * double(x[static_cast<std::size_t>(t) * in_dim + g * group + j]);
                    }
                }
                ref[static_cast<std::size_t>(t) * out_dim + o] = static_cast<float>(acc);
            }
        }
        if (b.gemm_q4(q4.data(), scales.data(), x.data(), got.data(), out_dim, in_dim, tokens, group, out_dim) != 0) {
            *reason = "q4 backend gemm returned failure";
            return false;
        }
        if (!compare(got, ref, 2e-3f)) {
            *reason = "q4 backend gemm mismatch vs fp64 reference";
            return false;
        }
        scalar_kernels().gemm_f32(w.data(), x.data(), ref.data(), out_dim, in_dim, tokens, out_dim);
        if (b.gemm_f32(w.data(), x.data(), got.data(), out_dim, in_dim, tokens, out_dim) != 0) {
            *reason = "f32 backend gemm returned failure";
            return false;
        }
        if (!compare(got, ref, 1e-4f)) {
            *reason = "f32 backend gemm mismatch";
            return false;
        }
        if (b.gemm_q8 != nullptr) {
            // Same gate for int8 weights: exact double-precision reference of the
            // dequantised payload, so a backend cannot hide behind tolerance.
            std::vector<std::int8_t> q8(static_cast<std::size_t>(out_dim) * in_dim);
            for (auto& v : q8) v = static_cast<std::int8_t>(static_cast<int>(next() % 255) - 127);
            for (int t = 0; t < tokens; ++t) {
                for (int o = 0; o < out_dim; ++o) {
                    const std::int8_t* qrow = q8.data() + static_cast<std::size_t>(o) * in_dim;
                    const std::uint16_t* srow = scales.data() + static_cast<std::size_t>(o) * groups;
                    double acc = 0.0;
                    for (int g = 0; g < groups; ++g) {
                        const double sc = double(half_to_float(srow[g]));
                        for (int j = 0; j < group; ++j) {
                            acc += sc * double(qrow[g * group + j]) *
                                   double(x[static_cast<std::size_t>(t) * in_dim + g * group + j]);
                        }
                    }
                    ref[static_cast<std::size_t>(t) * out_dim + o] = static_cast<float>(acc);
                }
            }
            if (b.gemm_q8(q8.data(), scales.data(), x.data(), got.data(), out_dim, in_dim, tokens, group, out_dim) != 0) {
                *reason = "q8 backend gemm returned failure";
                return false;
            }
            // A W8A8 backend quantises the activations as well as the weights, so
            // ~1% error is expected; the q4 gate stays tight because it has no
            // activation quantisation step to pay for.
            if (!compare(got, ref, 2e-2f)) {
                *reason = "q8 backend gemm mismatch vs fp64 reference";
                return false;
            }
        }
    }
    return true;
}

// --- plugin discovery ------------------------------------------------------

void add_plugin(const std::string& path) {
    void* lib = plat::open_library(path.c_str());
    Entry e;
    e.lib = lib;
    e.backend.source = path;
    if (lib == nullptr) {
        e.backend.name = "plugin:" + path;
        e.backend.reason = "cannot load plugin: " + plat::library_error();
        entries().push_back(e);
        return;
    }
    // Prefer the v2 descriptor; fall back to v1 so old plugins keep working.
    auto query2 = reinterpret_cast<QueryFnV2>(plat::library_symbol(lib, "vic_npu_query_v2"));
    if (query2 != nullptr) {
        const vic_npu_backend_v2* abi = query2();
        if (abi == nullptr || abi->abi_version != kNpuAbiVersionV2) {
            e.backend.name = "plugin:" + path;
            e.backend.reason = "ABI version mismatch (expected " + std::to_string(kNpuAbiVersionV2) + ")";
            entries().push_back(e);
            return;
        }
        e.backend.name = abi->name != nullptr ? abi->name : ("plugin:" + path);
        e.backend.vendor = abi->vendor != nullptr ? abi->vendor : "unknown";
        e.backend.device = abi->device != nullptr ? abi->device : "unknown";
        e.backend.abi = kNpuAbiVersionV2;
        e.backend.caps = abi->caps;
        e.backend.available = true;
        e.backend.gemm_q4 = abi->gemm_q4;
        e.backend.gemm_f32 = abi->gemm_f32;
        e.backend.gemm_q8 = abi->gemm_q8;
        if ((abi->caps & NpuCapQ8Weights) != 0 && abi->gemm_q8 == nullptr) {
            e.backend.reason = "declares q8 weights but has no gemm_q8";
        }
        entries().push_back(e);
        return;
    }
    auto query = reinterpret_cast<QueryFn>(plat::library_symbol(lib, "vic_npu_query"));
    if (query == nullptr) {
        e.backend.name = "plugin:" + path;
        e.backend.reason = "no vic_npu_query_v2 or vic_npu_query symbol";
        entries().push_back(e);
        return;
    }
    const vic_npu_backend* abi = query();
    if (abi == nullptr || abi->abi_version != kNpuAbiVersion) {
        e.backend.name = "plugin:" + path;
        e.backend.reason = "ABI version mismatch (expected " + std::to_string(kNpuAbiVersion) + ")";
        entries().push_back(e);
        return;
    }
    e.backend.name = abi->name != nullptr ? abi->name : ("plugin:" + path);
    e.backend.vendor = abi->vendor != nullptr ? abi->vendor : "unknown";
    e.backend.device = abi->device != nullptr ? abi->device : "unknown";
    e.backend.abi = kNpuAbiVersion;
    e.backend.available = true;
    e.backend.gemm_q4 = abi->gemm_q4;
    e.backend.gemm_f32 = abi->gemm_f32;
    entries().push_back(e);
}

void scan_plugins() {
    if (const char* one = std::getenv("VIC_NPU_PLUGIN"); one != nullptr && *one != '\0') {
        add_plugin(one);
    }
    if (DIR* dir = opendir("."); dir != nullptr) {
        std::vector<std::string> found;
        while (dirent* ent = readdir(dir)) {
            const std::string name = ent->d_name;
            if (name.rfind("vic-npu-", 0) == 0 && name.size() > 3 && name.substr(name.size() - 3) == ".so") {
                found.push_back("./" + name);
            }
        }
        closedir(dir);
        for (const std::string& path : found) add_plugin(path);
    }
}

void init_backends() {
    std::lock_guard<std::mutex> lock(mtx());
    if (initialized()) return;
    initialized() = true;

    Entry ref;
    ref.backend.name = "cpu-reference";
    ref.backend.vendor = "vic";
    ref.backend.device = "scalar C++ (oracle)";
    ref.backend.abi = kNpuAbiVersionV2;
    ref.backend.caps = NpuCapInt8Activations | NpuCapQ8Weights;
    ref.backend.available = true;
    ref.backend.gemm_q4 = ref_gemm_q4;
    ref.backend.gemm_f32 = ref_gemm_f32;
    ref.backend.gemm_q8 = ref_gemm_q8;
    entries().push_back(ref);

    Entry vec;
    vec.backend.name = "cpu-vector";
    vec.backend.vendor = "vic";
    vec.backend.device = std::string("selected CPU tier: ") + kernels().name;
    vec.backend.abi = kNpuAbiVersionV2;
    vec.backend.caps = NpuCapInt8Activations | NpuCapQ8Weights;
    vec.backend.available = true;
    vec.backend.gemm_q4 = vec_gemm_q4;
    vec.backend.gemm_f32 = vec_gemm_f32;
    vec.backend.gemm_q8 = vec_gemm_q8;
    entries().push_back(vec);

    scan_plugins();

    for (Entry& e : entries()) {
        if (!e.backend.available) continue;
        if (!e.backend.reason.empty()) {
            e.backend.validated = false;
            e.backend.reason = "rejected: " + e.backend.reason;
            continue;
        }
        std::string reason;
        if (validate_backend(e.backend, &reason)) {
            e.backend.validated = true;
            e.backend.reason = "validated";
        } else {
            e.backend.validated = false;
            e.backend.reason = reason;
        }
    }
}

Entry* find(const std::string& name) {
    for (Entry& e : entries()) {
        if (e.backend.name == name) return &e;
    }
    return nullptr;
}

}  // namespace

const char* npu_caps_text(std::uint32_t caps) {
    if (caps == 0) return "-";
    static thread_local char buf[64];
    buf[0] = '\0';
    auto add = [&](const char* tag) {
        if (buf[0] != '\0') std::strncat(buf, ",", sizeof(buf) - std::strlen(buf) - 1);
        std::strncat(buf, tag, sizeof(buf) - std::strlen(buf) - 1);
    };
    if ((caps & NpuCapInt8Activations) != 0) add("int8-act");
    if ((caps & NpuCapQ8Weights) != 0) add("q8-weights");
    if ((caps & NpuCapAsyncQueue) != 0) add("async");
    return buf;
}

const std::vector<NpuBackend>& npu_backends() {
    init_backends();
    static std::vector<NpuBackend> copy;
    copy.clear();
    for (const Entry& e : entries()) copy.push_back(e.backend);
    return copy;
}

bool npu_select(const std::string& name) {
    init_backends();
    std::lock_guard<std::mutex> lock(mtx());
    if (name.empty() || name == "none" || name == "off") {
        active_name().clear();
        return true;
    }
    Entry* e = find(name);
    if (e == nullptr || !e->backend.validated) return false;
    active_name() = name;
    return true;
}

void npu_clear() {
    std::lock_guard<std::mutex> lock(mtx());
    active_name().clear();
}

const NpuBackend* npu_active() {
    init_backends();
    std::lock_guard<std::mutex> lock(mtx());
    if (active_name().empty()) return nullptr;
    Entry* e = find(active_name());
    return e != nullptr && e->backend.validated ? &e->backend : nullptr;
}

std::string npu_status() {
    const std::vector<NpuBackend>& list = npu_backends();
    std::ostringstream out;
    const NpuBackend* active = npu_active();
    out << (active != nullptr ? active->name : std::string("none"));
    out << " (";
    int validated = 0;
    for (const NpuBackend& b : list) validated += b.validated ? 1 : 0;
    out << validated << " validated of " << list.size() << " discovered)";
    return out.str();
}

bool npu_gemm_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                 int in_dim, int tokens, int group, int ldy) {
    const NpuBackend* b = npu_active();
    if (b == nullptr) return false;
    return b->gemm_q4(q, scales, x, y, out_dim, in_dim, tokens, group, ldy) == 0;
}

bool npu_gemm_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                 int in_dim, int tokens, int group, int ldy) {
    const NpuBackend* b = npu_active();
    if (b == nullptr || b->gemm_q8 == nullptr) return false;
    return b->gemm_q8(q, scales, x, y, out_dim, in_dim, tokens, group, ldy) == 0;
}

bool npu_gemm_f32(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) {
    const NpuBackend* b = npu_active();
    if (b == nullptr) return false;
    return b->gemm_f32(w, x, y, out_dim, in_dim, tokens, ldy) == 0;
}

}  // namespace vic::ax
