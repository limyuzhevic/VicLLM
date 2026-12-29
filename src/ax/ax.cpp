// Vic-AX scheduler: detect the CPU, validate candidate kernels, pick a tier.
#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <set>
#include <utility>
#include <sstream>
#include <thread>
#include <vector>

#include "ax/ax.hpp"
#include "vic.hpp"

namespace vic::ax {
namespace {

std::uint64_t g_rng = 0x9E3779B97F4A7C15ull;

float rand_float() {
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<float>((g_rng >> 33) & 0xFFFF) / 32768.0f - 1.0f;
}

std::string read_cpu_model() {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("model name", 0) == 0) {
            const std::size_t colon = line.find(':');
            if (colon != std::string::npos) {
                std::size_t start = colon + 1;
                while (start < line.size() && line[start] == ' ') ++start;
                return line.substr(start);
            }
        }
    }
    return "unknown";
}

// SMT siblings help memory-bound work but hurt these small GEMVs, so the
// default worker count is the number of physical cores (bounded by any cgroup
// CPU quota).
int physical_cores() {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    std::set<std::pair<int, int>> ids;
    int cores_per_socket = 0;
    while (std::getline(in, line)) {
        if (line.rfind("physical id", 0) == 0 || line.rfind("core id", 0) == 0) {
            static int phys = 0;
            const int value = std::atoi(line.c_str() + line.find(':') + 1);
            if (line.rfind("physical id", 0) == 0) phys = value;
            else ids.insert({phys, value});
        } else if (line.rfind("cpu cores", 0) == 0) {
            cores_per_socket = std::atoi(line.c_str() + line.find(':') + 1);
        }
    }
    if (!ids.empty()) return static_cast<int>(ids.size());
    if (cores_per_socket > 0) return cores_per_socket;
    return static_cast<int>(std::thread::hardware_concurrency());
}

int cgroup_cpu_limit() {
    std::ifstream v2("/sys/fs/cgroup/cpu.max");
    std::string quota, period;
    if (v2 >> quota >> period) {
        if (quota == "max") return 0;
        const long long q = std::atoll(quota.c_str());
        const long long p = std::atoll(period.c_str());
        if (q > 0 && p > 0) return static_cast<int>((q + p - 1) / p);
    }
    std::ifstream q("/sys/fs/cgroup/cpu/cpu.cfs_quota_us");
    std::ifstream pr("/sys/fs/cgroup/cpu/cpu.cfs_period_us");
    long long quota_us = 0, period_us = 0;
    if (q >> quota_us && pr >> period_us && quota_us > 0 && period_us > 0) {
        return static_cast<int>((quota_us + period_us - 1) / period_us);
    }
    return 0;
}

CpuFeatures detect_cpu() {
    CpuFeatures f;
    f.model = read_cpu_model();
    f.logical_cores = static_cast<int>(std::thread::hardware_concurrency());
    if (f.logical_cores <= 0) f.logical_cores = 1;
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    f.avx2 = __builtin_cpu_supports("avx2");
    f.fma = __builtin_cpu_supports("fma");
    f.avx512f = __builtin_cpu_supports("avx512f");
    f.avx512bw = __builtin_cpu_supports("avx512bw");
    f.avx512vl = __builtin_cpu_supports("avx512vl");
    f.avx512vnni = __builtin_cpu_supports("avx512vnni");
    f.avx512bf16 = __builtin_cpu_supports("avx512bf16");
#elif defined(__aarch64__) || defined(_M_ARM64)
    // NEON/ASIMD is mandatory on AArch64; the flag exists so `vic ax` can say so.
    f.neon = true;
#endif
    return f;
}

bool max_abs_ok(const std::vector<float>& a, const std::vector<float>& b, double tol) {
    if (a.size() != b.size()) return false;
    double scale = 1e-6;
    for (float v : b) scale = std::max(scale, double(std::fabs(v)));
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::fabs(double(a[i] - b[i])) > tol * scale) return false;
    }
    return true;
}

// Every candidate tier is checked against the scalar reference on synthetic
// data before it is trusted. A mis-detected CPU therefore falls back instead of
// returning wrong numbers.
bool validate(const Kernels& k, std::string* reason) {
    const int out_dim = 19;
    const int in_dim = 64;
    const int group = 32;
    const int groups = in_dim / group;

    std::vector<float> x(static_cast<std::size_t>(in_dim));
    for (auto& v : x) v = rand_float() * 2.0f;

    // f32 GEMV.
    {
        std::vector<float> w(static_cast<std::size_t>(out_dim) * in_dim);
        for (auto& v : w) v = rand_float();
        std::vector<float> ref(static_cast<std::size_t>(out_dim)), got(ref.size());
        scalar_kernels().gemv_f32(w.data(), x.data(), ref.data(), out_dim, in_dim);
        k.gemv_f32(w.data(), x.data(), got.data(), out_dim, in_dim);
        if (!max_abs_ok(got, ref, 1e-4)) {
            *reason = "f32 gemv mismatch";
            return false;
        }
    }

    // q4 payload: packed nibbles plus fp16 scales.
    std::vector<std::uint8_t> q4(static_cast<std::size_t>(out_dim) * (in_dim / 2));
    std::vector<std::uint16_t> q4_scales(static_cast<std::size_t>(out_dim) * groups);
    for (std::size_t i = 0; i < q4.size(); ++i) {
        const int lo = (rand_float() + 1.0f) * 7.5f;
        const int hi = (rand_float() + 1.0f) * 7.5f;
        q4[i] = static_cast<std::uint8_t>(((lo + 8) & 0x0F) | (((hi + 8) & 0x0F) << 4));
    }
    for (auto& s : q4_scales) s = float_to_half(0.005f + 0.02f * (rand_float() + 1.0f) * 0.5f);

    std::vector<float> q8_scales(static_cast<std::size_t>(out_dim) * groups);
    std::vector<std::int8_t> q8(static_cast<std::size_t>(out_dim) * in_dim);
    for (auto& v : q8) v = static_cast<std::int8_t>(std::lrint(rand_float() * 127.0f));
    for (std::size_t i = 0; i < q8_scales.size(); ++i) {
        q8_scales[i] = static_cast<float>(float_to_half(0.005f + 0.02f * (rand_float() + 1.0f) * 0.5f));
    }
    std::vector<std::uint16_t> q8s16(q8_scales.size());
    for (std::size_t i = 0; i < q8_scales.size(); ++i) q8s16[i] = float_to_half(q8_scales[i]);

    std::vector<float> ref(static_cast<std::size_t>(out_dim)), got(ref.size());
    scalar_kernels().gemv_q4_f32(q4.data(), q4_scales.data(), x.data(), ref.data(), out_dim, in_dim, group);
    k.gemv_q4_f32(q4.data(), q4_scales.data(), x.data(), got.data(), out_dim, in_dim, group);
    if (!max_abs_ok(got, ref, 2e-4)) {
        *reason = "q4 f32 gemv mismatch";
        return false;
    }
    scalar_kernels().gemv_q8_f32(q8.data(), q8s16.data(), x.data(), ref.data(), out_dim, in_dim, group);
    k.gemv_q8_f32(q8.data(), q8s16.data(), x.data(), got.data(), out_dim, in_dim, group);
    if (!max_abs_ok(got, ref, 2e-4)) {
        *reason = "q8 f32 gemv mismatch";
        return false;
    }

    if (k.gemv_q4_int8 != nullptr) {
        scalar_kernels().gemv_q4_int8(q4.data(), q4_scales.data(), x.data(), ref.data(), out_dim, in_dim, group);
        k.gemv_q4_int8(q4.data(), q4_scales.data(), x.data(), got.data(), out_dim, in_dim, group);
        if (!max_abs_ok(got, ref, 1e-4)) {
            *reason = "q4 int8 gemv mismatch";
            return false;
        }
    }
    if (k.gemv_q8_int8 != nullptr) {
        scalar_kernels().gemv_q8_int8(q8.data(), q8s16.data(), x.data(), ref.data(), out_dim, in_dim, group);
        k.gemv_q8_int8(q8.data(), q8s16.data(), x.data(), got.data(), out_dim, in_dim, group);
        if (!max_abs_ok(got, ref, 1e-4)) {
            *reason = "q8 int8 gemv mismatch";
            return false;
        }
    }

    // Batched prefill kernels: blocked f32 GEMM and the wide int8 GEMM. Token
    // counts 1 and 5 exercise the 4-token block and the scalar tail.
    {
        std::vector<float> wf(static_cast<std::size_t>(out_dim) * in_dim);
        for (auto& v : wf) v = rand_float();
        std::vector<float> xb(5 * static_cast<std::size_t>(in_dim));
        for (auto& v : xb) v = rand_float() * 2.0f;
        std::vector<float> yb(5 * static_cast<std::size_t>(out_dim)), yr(yb.size());

        scalar_kernels().gemm_f32(wf.data(), xb.data(), yr.data(), out_dim, in_dim, 5, out_dim);
        if (k.gemm_f32_blocked != nullptr) {
            k.gemm_f32_blocked(wf.data(), xb.data(), yb.data(), out_dim, in_dim, 5, out_dim);
            if (!max_abs_ok(yb, yr, 2e-4)) {
                *reason = "f32 blocked gemm mismatch";
                return false;
            }
        }
        if (k.gemm_q4_int8_wide != nullptr) {
            for (int tokens : {1, 5}) {
                scalar_kernels().gemm_q4_int8(q4.data(), q4_scales.data(), xb.data(), yr.data(), out_dim, in_dim,
                                              tokens, group, out_dim);
                k.gemm_q4_int8_wide(q4.data(), q4_scales.data(), xb.data(), yb.data(), out_dim, in_dim, tokens,
                                    group, out_dim);
                if (!max_abs_ok(yb, yr, 1e-4)) {
                    *reason = "q4 wide gemm mismatch";
                    return false;
                }
            }
        }
        if (k.gemm_q8_int8_wide != nullptr) {
            for (int tokens : {1, 5}) {
                scalar_kernels().gemm_q8_int8(q8.data(), q8s16.data(), xb.data(), yr.data(), out_dim, in_dim,
                                              tokens, group, out_dim);
                k.gemm_q8_int8_wide(q8.data(), q8s16.data(), xb.data(), yb.data(), out_dim, in_dim, tokens, group,
                                    out_dim);
                if (!max_abs_ok(yb, yr, 1e-4)) {
                    *reason = "q8 wide gemm mismatch";
                    return false;
                }
            }
        }
    }

    // Attention helpers: KV row dequantisation and the dot / scaled-add
    // primitives. Lengths 64/48/20/7 cover the 32-wide, 16-wide and scalar tails.
    {
        const int hd = 64, grp = 32, gs = hd / grp;
        std::vector<std::uint16_t> h16(static_cast<std::size_t>(hd));
        std::vector<std::int8_t> q8v(static_cast<std::size_t>(hd));
        std::vector<std::uint8_t> q4v(static_cast<std::size_t>(hd / 2));
        std::vector<std::uint16_t> sc(static_cast<std::size_t>(gs));
        for (auto& v : h16) v = float_to_half(rand_float());
        for (auto& v : q8v) v = static_cast<std::int8_t>(std::lrint(rand_float() * 110.0f));
        for (auto& v : q4v) v = static_cast<std::uint8_t>(rand_float() * 128.0f + 128.0f);
        for (auto& v : sc) v = float_to_half(0.002f + 0.003f * std::fabs(rand_float()));
        std::vector<float> ref(static_cast<std::size_t>(hd)), got(ref.size());

        if (k.dequant_f16 != nullptr) {
            scalar_kernels().dequant_f16(h16.data(), ref.data(), hd);
            k.dequant_f16(h16.data(), got.data(), hd);
            if (!max_abs_ok(got, ref, 1e-6)) {
                *reason = "kv f16 dequant mismatch";
                return false;
            }
        }
        if (k.dequant_q8 != nullptr) {
            scalar_kernels().dequant_q8(q8v.data(), sc.data(), ref.data(), hd, grp);
            k.dequant_q8(q8v.data(), sc.data(), got.data(), hd, grp);
            if (!max_abs_ok(got, ref, 1e-6)) {
                *reason = "kv q8 dequant mismatch";
                return false;
            }
        }
        if (k.dequant_q4 != nullptr) {
            scalar_kernels().dequant_q4(q4v.data(), sc.data(), ref.data(), hd, grp);
            k.dequant_q4(q4v.data(), sc.data(), got.data(), hd, grp);
            if (!max_abs_ok(got, ref, 1e-6)) {
                *reason = "kv q4 dequant mismatch";
                return false;
            }
        }

        std::vector<float> pa(static_cast<std::size_t>(hd)), pb(pa.size()), y0(pa.size()), yr(pa.size()),
            yg(pa.size());
        for (auto& v : pa) v = rand_float();
        for (auto& v : pb) v = rand_float();
        for (auto& v : y0) v = rand_float();
        for (int len : {64, 48, 20, 7}) {
            if (k.dot_f32 != nullptr) {
                const float r = scalar_kernels().dot_f32(pa.data(), pb.data(), len);
                const float g = k.dot_f32(pa.data(), pb.data(), len);
                if (std::fabs(double(r - g)) > 1e-4 * std::max(1.0, double(std::fabs(r)))) {
                    *reason = "attention dot mismatch";
                    return false;
                }
            }
            if (k.axpy_f32 != nullptr) {
                yr = y0;
                yg = y0;
                scalar_kernels().axpy_f32(yr.data(), pb.data(), 0.37f, len);
                k.axpy_f32(yg.data(), pb.data(), 0.37f, len);
                if (!max_abs_ok(yg, yr, 1e-6)) {
                    *reason = "attention axpy mismatch";
                    return false;
                }
            }
        }
    }

    if (k.rmsnorm != nullptr) {
        std::vector<float> weight(static_cast<std::size_t>(in_dim), 1.0f);
        std::vector<float> out_ref(static_cast<std::size_t>(in_dim)), out_got(out_ref.size());
        scalar_kernels().rmsnorm(x.data(), 1, in_dim, 1e-5f, weight.data(), out_ref.data());
        k.rmsnorm(x.data(), 1, in_dim, 1e-5f, weight.data(), out_got.data());
        if (!max_abs_ok(out_got, out_ref, 1e-5)) {
            *reason = "rmsnorm mismatch";
            return false;
        }
    }
    return true;
}

CpuFeatures g_cpu;
const Kernels* g_selected = nullptr;
Isa g_isa = Isa::Scalar;
Precision g_precision = Precision::Auto;
bool g_precision_forced = false;
bool g_validated[5] = {false, false, false, false, false};
std::string g_validation_reason[5];

const Kernels* tier(Isa isa) {
    switch (isa) {
        case Isa::Scalar: return &scalar_kernels();
        case Isa::Avx2: return &avx2_kernels();
        case Isa::Avx512: return &avx512_kernels();
        case Isa::Avx512Vnni: return &vnni_kernels();
        case Isa::Neon: return &neon_kernels();
    }
    return &scalar_kernels();
}

bool cpu_supports(Isa isa) {
    switch (isa) {
        case Isa::Scalar: return true;
        case Isa::Avx2: return g_cpu.avx2 && g_cpu.fma;
        case Isa::Avx512: return g_cpu.avx512f && g_cpu.avx512bw && g_cpu.avx512vl;
        case Isa::Avx512Vnni:
            return g_cpu.avx512f && g_cpu.avx512bw && g_cpu.avx512vl && g_cpu.avx512vnni;
        case Isa::Neon: return g_cpu.neon;
    }
    return false;
}

// The two functions below do the work of select_isa()/select_isa_by_name()
// without ensure_init(), so init_once() can honour VIC_AX: calling the public
// names from inside the std::call_once initialiser re-enters the same once_flag
// and deadlocks.
bool select_isa_impl(Isa isa) {
    if (!cpu_supports(isa)) return false;
    const Kernels* k = tier(isa);
    std::string reason;
    if (!validate(*k, &reason)) {
        g_validation_reason[static_cast<int>(isa)] = reason;
        return false;
    }
    g_selected = k;
    g_isa = isa;
    g_validated[static_cast<int>(isa)] = true;
    return true;
}

bool select_isa_by_name_impl(const std::string& name) {
    if (name == "auto") {
        for (Isa isa : {Isa::Avx512Vnni, Isa::Avx512, Isa::Avx2, Isa::Neon}) {
            if (cpu_supports(isa) && select_isa_impl(isa)) return true;
        }
        return select_isa_impl(Isa::Scalar);
    }
    if (name == "scalar") return select_isa_impl(Isa::Scalar);
    if (name == "avx2") return select_isa_impl(Isa::Avx2);
    if (name == "avx512") return select_isa_impl(Isa::Avx512);
    if (name == "vnni" || name == "avx512-vnni" || name == "int8") return select_isa_impl(Isa::Avx512Vnni);
    if (name == "neon" || name == "asimd") return select_isa_impl(Isa::Neon);
    return false;
}

void init_once() {
    g_cpu = detect_cpu();
    g_cpu.physical_cores = std::max(1, std::min(physical_cores(), g_cpu.logical_cores));
#ifdef _OPENMP
    if (const char* t = std::getenv("VIC_AX_THREADS"); t != nullptr && *t != '\0') {
        omp_set_num_threads(std::max(1, std::atoi(t)));
    } else if (std::getenv("OMP_NUM_THREADS") == nullptr) {
        int workers = g_cpu.physical_cores;
        const int quota = cgroup_cpu_limit();
        if (quota > 0) workers = std::min(workers, quota);
        omp_set_num_threads(std::max(1, workers));
    }
#endif
    if (const char* p = std::getenv("VIC_AX_PRECISION"); p != nullptr && *p != '\0') {
        g_precision_forced = true;
        if (std::strcmp(p, "int8") == 0) g_precision = Precision::Int8;
        else if (std::strcmp(p, "fp32") == 0) g_precision = Precision::Fp32;
        else g_precision = Precision::Auto;
    }
    if (const char* s = std::getenv("VIC_AX"); s != nullptr && *s != '\0') {
        select_isa_by_name_impl(s);
        return;
    }
    for (Isa isa : {Isa::Avx512Vnni, Isa::Avx512, Isa::Avx2, Isa::Neon, Isa::Scalar}) {
        if (!cpu_supports(isa)) continue;
        const Kernels* k = tier(isa);
        std::string reason;
        if (validate(*k, &reason)) {
            g_selected = k;
            g_isa = isa;
            g_validated[static_cast<int>(isa)] = true;
            return;
        }
        g_validation_reason[static_cast<int>(isa)] = reason;
    }
    g_selected = &scalar_kernels();
    g_isa = Isa::Scalar;
}

void ensure_init() {
    static std::once_flag once;
    std::call_once(once, init_once);
}

}  // namespace

const char* isa_name(Isa isa) {
    switch (isa) {
        case Isa::Scalar: return "scalar";
        case Isa::Avx2: return "avx2";
        case Isa::Avx512: return "avx512";
        case Isa::Avx512Vnni: return "avx512-vnni";
        case Isa::Neon: return "neon";
    }
    return "scalar";
}

const CpuFeatures& cpu() {
    ensure_init();
    return g_cpu;
}

const std::vector<const Kernels*>& all_kernels() {
#if defined(__x86_64__) || defined(_M_X64)
    static const std::vector<const Kernels*> list{&scalar_kernels(), &avx2_kernels(), &avx512_kernels(),
                                                  &vnni_kernels()};
#elif defined(__aarch64__) || defined(_M_ARM64)
    static const std::vector<const Kernels*> list{&scalar_kernels(), &neon_kernels()};
#else
    static const std::vector<const Kernels*> list{&scalar_kernels()};
#endif
    return list;
}

const Kernels& kernels() {
    ensure_init();
    return *g_selected;
}

Isa selected_isa() {
    ensure_init();
    return g_isa;
}

bool select_isa(Isa isa) {
    ensure_init();
    return select_isa_impl(isa);
}

bool select_isa_by_name(const std::string& name) {
    ensure_init();
    return select_isa_by_name_impl(name);
}

Precision precision() {
    ensure_init();
    if (g_precision_forced) return g_precision;
    if (g_precision != Precision::Auto) return g_precision;
    const Kernels& k = kernels();
    return (k.gemv_q4_int8 != nullptr) ? Precision::Int8 : Precision::Fp32;
}

bool set_precision_by_name(const std::string& name) {
    ensure_init();
    if (name == "auto") {
        g_precision = Precision::Auto;
        g_precision_forced = false;
        return true;
    }
    if (name == "int8") {
        g_precision = Precision::Int8;
        g_precision_forced = true;
        return true;
    }
    if (name == "fp32") {
        g_precision = Precision::Fp32;
        g_precision_forced = true;
        return true;
    }
    return false;
}

bool wide_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("VIC_AX_WIDE");
        return !(v != nullptr && (v[0] == '0' || v[0] == 'n' || v[0] == 'N'));
    }();
    return enabled;
}

bool f16_direct_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("VIC_AX_F16");
        return !(v != nullptr && (v[0] == '0' || v[0] == 'n' || v[0] == 'N'));
    }();
    return enabled;
}

int threads() {
    ensure_init();
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

void set_threads(int n) {
#ifdef _OPENMP
    omp_set_num_threads(std::max(1, n));
#else
    (void)n;
#endif
}

std::string build_info() {
    std::ostringstream out;
#ifdef __VERSION__
    out << __VERSION__;
#else
    out << "unknown compiler";
#endif
#ifdef __OPTIMIZE__
    out << ", optimized";
#else
    out << ", unoptimized";
#endif
#ifdef VIC_ARCH
    out << ", arch " << VIC_ARCH;
#else
    out << ", arch default";
#endif
    return out.str();
}

std::string summary() {
    ensure_init();
    std::ostringstream out;
    out << "cpu       : " << g_cpu.model << " (" << g_cpu.physical_cores << " cores / " << g_cpu.logical_cores
        << " threads)\n";
    out << "threads   : " << threads() << "\n";
    out << "features  :";
    if (g_cpu.avx2) out << " avx2";
    if (g_cpu.fma) out << " fma";
    if (g_cpu.avx512f) out << " avx512f";
    if (g_cpu.avx512bw) out << " avx512bw";
    if (g_cpu.avx512vl) out << " avx512vl";
    if (g_cpu.avx512vnni) out << " avx512vnni";
    if (g_cpu.avx512bf16) out << " avx512bf16";
    out << "\n";
    out << "selected  : " << isa_name(g_isa) << " (" << kernels().name << ")\n";
    out << "precision : " << (precision() == Precision::Int8 ? "int8 W8A8" : "fp32") << "\n";
    out << "build     : " << build_info() << "\n";
    out << "npu       : " << npu_status() << "\n";
    out << "gpu       : " << gpu_status().api << " - " << gpu_status().reason;
    if (!gpu_status().device.empty()) out << " (" << gpu_status().device << ")";
    if (gpu_status().prefill) out << ", gemv+gemm";
    out << "\n";
    for (const Kernels* k : all_kernels()) {
        const int idx = static_cast<int>(k->isa);
        const bool supported = cpu_supports(k->isa);
        out << "  " << (k->isa == g_isa ? "* " : "  ") << k->name << " : "
            << (supported ? (g_validated[idx] ? "available, validated" : "available")
                          : "not supported by this CPU");
        if (!g_validation_reason[idx].empty()) out << " (" << g_validation_reason[idx] << ")";
        out << "\n";
    }
    return out.str();
}

std::vector<BenchRow> microbench(int out_dim, int in_dim, int group, int reps) {
    ensure_init();
    std::vector<BenchRow> rows;
    const int groups = in_dim / group;
    std::vector<std::uint8_t> q4(static_cast<std::size_t>(out_dim) * in_dim / 2);
    std::vector<std::uint16_t> q4s(static_cast<std::size_t>(out_dim) * groups);
    std::vector<std::int8_t> q8(static_cast<std::size_t>(out_dim) * in_dim);
    std::vector<std::uint16_t> q8s(static_cast<std::size_t>(out_dim) * groups);
    for (auto& v : q4) v = static_cast<std::uint8_t>(g_rng >> 32);
    for (auto& v : q8) v = static_cast<std::int8_t>(g_rng >> 56);
    for (auto& v : q4s) v = float_to_half(0.004f + 0.0005f * static_cast<float>(g_rng >> 40) / 16777215.0f);
    for (auto& v : q8s) v = float_to_half(0.004f + 0.0005f * static_cast<float>(g_rng >> 40) / 16777216.0f);
    std::vector<float> x(static_cast<std::size_t>(in_dim)), y(static_cast<std::size_t>(out_dim));
    for (auto& v : x) v = rand_float();
    // One reference per kernel family: sharing a single buffer meant a row was
    // compared against whatever the previous row left behind, which flagged
    // correct tiers as MISMATCH.
    std::vector<float> ref_f32(static_cast<std::size_t>(out_dim));
    std::vector<float> ref_q8(ref_f32.size());
    std::vector<float> ref_q8_int8(ref_f32.size());
    std::vector<float> ref_q4(ref_f32.size());
    std::vector<float> ref_q4_int8(ref_f32.size());
    std::vector<float> ref_f16(ref_f32.size());
    std::vector<float> wf32(static_cast<std::size_t>(out_dim) * in_dim);
    for (auto& v : wf32) v = rand_float() * 0.05f;
    std::vector<std::uint16_t> w16(static_cast<std::size_t>(out_dim) * in_dim);
    for (auto& v : w16) v = float_to_half(rand_float() * 0.05f);

    scalar_kernels().gemv_f32(wf32.data(), x.data(), ref_f32.data(), out_dim, in_dim);
    scalar_kernels().gemv_q8_f32(q8.data(), q8s.data(), x.data(), ref_q8.data(), out_dim, in_dim, group);
    scalar_kernels().gemv_q8_int8(q8.data(), q8s.data(), x.data(), ref_q8_int8.data(), out_dim, in_dim, group);
    scalar_kernels().gemv_q4_f32(q4.data(), q4s.data(), x.data(), ref_q4.data(), out_dim, in_dim, group);
    scalar_kernels().gemv_q4_int8(q4.data(), q4s.data(), x.data(), ref_q4_int8.data(), out_dim, in_dim, group);
    scalar_kernels().gemv_f16(w16.data(), x.data(), ref_f16.data(), out_dim, in_dim);

    for (const Kernels* k : all_kernels()) {
        if (!cpu_supports(k->isa)) continue;
        const char* label = k->name;
        {
            std::string reason;
            if (!validate(*k, &reason)) continue;
        }
        auto time_it = [&](auto fn, std::vector<float>& out) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) fn(out);
            const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            return seconds;
        };
        {
            // The f32 GEMV is what a decode step issues for unquantised weights,
            // and what the BLAS offload is measured against.
            BenchRow rf;
            rf.name = std::string(label) + " f32/fp32";
            rf.gmacs = double(out_dim) * in_dim * reps / time_it([&](std::vector<float>& o) {
                k->gemv_f32(wf32.data(), x.data(), o.data(), out_dim, in_dim);
            }, y) / 1e9;
            double e = 0.0;
            for (int i = 0; i < out_dim; ++i) e = std::max(e, std::fabs(double(y[i] - ref_f32[i])));
            rf.max_error = e;
            rf.ok = e < 1e-6;
            rows.push_back(rf);

            BenchRow r8;
            r8.name = std::string(label) + " q8/fp32";
            r8.gmacs = double(out_dim) * in_dim * reps / time_it([&](std::vector<float>& o) {
                k->gemv_q8_f32(q8.data(), q8s.data(), x.data(), o.data(), out_dim, in_dim, group);
            }, y) / 1e9;
            e = 0.0;
            for (int i = 0; i < out_dim; ++i) e = std::max(e, std::fabs(double(y[i] - ref_q8[i])));
            r8.max_error = e;
            r8.ok = e < 1e-3;
            rows.push_back(r8);

            if (k->gemv_q8_int8 != nullptr) {
                BenchRow r8i;
                r8i.name = std::string(label) + " q8/int8";
                r8i.gmacs = double(out_dim) * in_dim * reps / time_it([&](std::vector<float>& o) {
                    k->gemv_q8_int8(q8.data(), q8s.data(), x.data(), o.data(), out_dim, in_dim, group);
                }, y) / 1e9;
                e = 0.0;
                for (int i = 0; i < out_dim; ++i) e = std::max(e, std::fabs(double(y[i] - ref_q8_int8[i])));
                r8i.max_error = e;
                r8i.ok = e < 1e-3;
                rows.push_back(r8i);
            }
        }

        BenchRow row;
        row.name = std::string(label) + " q4/fp32";
        row.gmacs = double(out_dim) * in_dim * reps / time_it([&](std::vector<float>& o) {
            k->gemv_q4_f32(q4.data(), q4s.data(), x.data(), o.data(), out_dim, in_dim, group);
        }, y) / 1e9;
        double err = 0.0;
        for (int i = 0; i < out_dim; ++i) err = std::max(err, std::fabs(double(y[i] - ref_q4[i])));
        row.max_error = err;
        row.ok = err < 1e-3;
        rows.push_back(row);

        if (k->gemv_f16 != nullptr) {
            BenchRow r16;
            r16.name = std::string(label) + " f16/fp32";
            r16.gmacs = double(out_dim) * in_dim * reps / time_it([&](std::vector<float>& o) {
                k->gemv_f16(w16.data(), x.data(), o.data(), out_dim, in_dim);
            }, y) / 1e9;
            err = 0.0;
            for (int i = 0; i < out_dim; ++i) err = std::max(err, std::fabs(double(y[i] - ref_f16[i])));
            r16.max_error = err;
            r16.ok = err < 1e-5;
            rows.push_back(r16);
        }

        if (k->gemv_q4_int8 != nullptr) {
            BenchRow r2;
            r2.name = std::string(label) + " q4/int8";
            r2.gmacs = double(out_dim) * in_dim * reps / time_it([&](std::vector<float>& o) {
                k->gemv_q4_int8(q4.data(), q4s.data(), x.data(), o.data(), out_dim, in_dim, group);
            }, y) / 1e9;
            err = 0.0;
            for (int i = 0; i < out_dim; ++i) err = std::max(err, std::fabs(double(y[i] - ref_q4_int8[i])));
            r2.max_error = err;
            r2.ok = err < 1e-3;
            rows.push_back(r2);
        }
    }

    // Prefill kernels: 8 prompt tokens at once. The plain path processes one
    // token per parallel sweep; the wide/blocked path reuses each weight load
    // for four tokens.
    {
        const int tokens = 8;
        std::vector<float> xb(static_cast<std::size_t>(tokens) * in_dim);
        for (auto& v : xb) v = rand_float();
        std::vector<float> yb(static_cast<std::size_t>(tokens) * out_dim), yr(yb.size());
        std::vector<float> wf(static_cast<std::size_t>(out_dim) * in_dim);
        for (auto& v : wf) v = rand_float();

        for (const Kernels* k : all_kernels()) {
            if (!cpu_supports(k->isa)) continue;
            std::string reason;
            if (!validate(*k, &reason)) continue;
            auto time_it = [&](auto fn) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) fn();
                return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            };
            const double macs = double(tokens) * out_dim * in_dim * reps / 1e9;

            if (k->gemm_q4_int8 != nullptr) {
                scalar_kernels().gemm_q4_int8(q4.data(), q4s.data(), xb.data(), yr.data(), out_dim, in_dim, tokens,
                                              group, out_dim);
                BenchRow row;
                row.name = std::string(k->name) + " q4 gemm t8";
                row.gmacs = macs / time_it([&] {
                    k->gemm_q4_int8(q4.data(), q4s.data(), xb.data(), yb.data(), out_dim, in_dim, tokens, group,
                                    out_dim);
                });
                double err = 0.0;
                for (std::size_t i = 0; i < yb.size(); ++i) err = std::max(err, std::fabs(double(yb[i] - yr[i])));
                row.max_error = err;
                row.ok = err < 1e-3;
                rows.push_back(row);
            }
            if (k->gemm_q4_int8_wide != nullptr) {
                scalar_kernels().gemm_q4_int8(q4.data(), q4s.data(), xb.data(), yr.data(), out_dim, in_dim, tokens,
                                              group, out_dim);
                BenchRow row;
                row.name = std::string(k->name) + " q4 gemm-wide t8";
                row.gmacs = macs / time_it([&] {
                    k->gemm_q4_int8_wide(q4.data(), q4s.data(), xb.data(), yb.data(), out_dim, in_dim, tokens, group,
                                         out_dim);
                });
                double err = 0.0;
                for (std::size_t i = 0; i < yb.size(); ++i) err = std::max(err, std::fabs(double(yb[i] - yr[i])));
                row.max_error = err;
                row.ok = err < 1e-3;
                rows.push_back(row);
            }
            if (k->gemm_q8_int8_wide != nullptr) {
                scalar_kernels().gemm_q8_int8(q8.data(), q8s.data(), xb.data(), yr.data(), out_dim, in_dim, tokens,
                                              group, out_dim);
                BenchRow row;
                row.name = std::string(k->name) + " q8 gemm-wide t8";
                row.gmacs = macs / time_it([&] {
                    k->gemm_q8_int8_wide(q8.data(), q8s.data(), xb.data(), yb.data(), out_dim, in_dim, tokens, group,
                                         out_dim);
                });
                double err = 0.0;
                for (std::size_t i = 0; i < yb.size(); ++i) err = std::max(err, std::fabs(double(yb[i] - yr[i])));
                row.max_error = err;
                row.ok = err < 1e-3;
                rows.push_back(row);
            }
            if (k->gemm_f16 != nullptr) {
                std::vector<std::uint16_t> w16(static_cast<std::size_t>(out_dim) * in_dim);
                for (std::size_t i = 0; i < w16.size(); ++i) w16[i] = float_to_half(wf[i] * 0.05f);
                scalar_kernels().gemm_f16(w16.data(), xb.data(), yr.data(), out_dim, in_dim, tokens, out_dim);
                BenchRow row;
                row.name = std::string(k->name) + " f16 gemm t8";
                row.gmacs = macs / time_it([&] {
                    k->gemm_f16(w16.data(), xb.data(), yb.data(), out_dim, in_dim, tokens, out_dim);
                });
                double err = 0.0;
                for (std::size_t i = 0; i < yb.size(); ++i) err = std::max(err, std::fabs(double(yb[i] - yr[i])));
                row.max_error = err;
                row.ok = err < 1e-5;
                rows.push_back(row);
            }
            if (k->gemm_f32_blocked != nullptr) {
                scalar_kernels().gemm_f32(wf.data(), xb.data(), yr.data(), out_dim, in_dim, tokens, out_dim);
                BenchRow row;
                row.name = std::string(k->name) + " f32 gemm-blocked t8";
                row.gmacs = macs / time_it([&] {
                    k->gemm_f32_blocked(wf.data(), xb.data(), yb.data(), out_dim, in_dim, tokens, out_dim);
                });
                double err = 0.0;
                for (std::size_t i = 0; i < yb.size(); ++i) err = std::max(err, std::fabs(double(yb[i] - yr[i])));
                row.max_error = err;
                row.ok = err < 1e-3;
                rows.push_back(row);
            }
        }
    }

    return rows;
}

}  // namespace vic::ax
