// Vic-AX: the VIC Acceleration Engine.
//
// Chooses, at startup, the fastest implementation this machine can run:
// scalar -> AVX2/FMA -> AVX-512 -> AVX-512 VNNI (int8 W8A8), plus an optional
// GPU backend. Every candidate is validated against the scalar reference before
// it is selected, so a mis-detected CPU can never produce wrong numbers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <vector>

namespace vic::ax {

enum class Isa { Scalar = 0, Avx2 = 1, Avx512 = 2, Avx512Vnni = 3, Neon = 4 };

enum class Precision { Auto = 0, Int8 = 1, Fp32 = 2 };

const char* isa_name(Isa isa);

struct CpuFeatures {
    std::string model;
    int logical_cores = 1;
    int physical_cores = 1;
    bool avx2 = false;
    bool fma = false;
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512vl = false;
    bool avx512vnni = false;
    bool avx512bf16 = false;
    bool neon = false;  // AArch64 ASIMD, always present there
};
const CpuFeatures& cpu();

struct Kernels {
    const char* name;
    Isa isa;
    bool has_int8;

    void (*gemv_f32)(const float* w, const float* x, float* y, int out_dim, int in_dim);
    void (*gemv_q4_f32)(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y,
                        int out_dim, int in_dim, int group);
    void (*gemv_q8_f32)(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y,
                        int out_dim, int in_dim, int group);
    void (*gemv_q4_int8)(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y,
                         int out_dim, int in_dim, int group);
    void (*gemv_q8_int8)(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y,
                         int out_dim, int in_dim, int group);
    void (*gemm_q4_int8)(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y,
                         int out_dim, int in_dim, int tokens, int group, int ldy);
    void (*gemm_q8_int8)(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y,
                         int out_dim, int in_dim, int tokens, int group, int ldy);
    void (*gemm_f32)(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy);
    void (*rmsnorm)(const float* x, int tokens, int dim, float eps, const float* weight, float* out);
    // Token-blocked f32 GEMM and wide (multi-group) int8 prefill kernels. Null
    // when a tier has no such implementation; callers fall back to the plain
    // gemm_q4_int8 / gemm_q8_int8 slots.
    void (*gemm_f32_blocked)(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy);
    void (*gemm_q4_int8_wide)(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y,
                              int out_dim, int in_dim, int tokens, int group, int ldy);
    void (*gemm_q8_int8_wide)(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y,
                              int out_dim, int in_dim, int tokens, int group, int ldy);
    // Attention helpers: single-row KV dequantisation and the dot / scaled-add
    // primitives the attention loop uses.
    float (*dot_f32)(const float* a, const float* b, int n);
    void (*axpy_f32)(float* y, const float* x, float a, int n);
    void (*dequant_f16)(const std::uint16_t* src, float* dst, int n);
    void (*dequant_q8)(const std::int8_t* q, const std::uint16_t* scales, float* dst, int head_dim, int group);
    void (*dequant_q4)(const std::uint8_t* q, const std::uint16_t* scales, float* dst, int head_dim, int group);
    // Half-precision weights consumed straight from the mapping: decode is
    // bandwidth bound, so converting inside the dot product beats a separate
    // f16 -> f32 pass over the whole tensor (and a 2x larger f32 cache).
    void (*gemv_f16)(const std::uint16_t* w, const float* x, float* y, int out_dim, int in_dim);
    void (*gemm_f16)(const std::uint16_t* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy);
};

// Individual tiers (all always compiled; only the ones the CPU supports are used).
const Kernels& scalar_kernels();
const Kernels& avx2_kernels();
const Kernels& avx512_kernels();
const Kernels& vnni_kernels();
const Kernels& neon_kernels();

const std::vector<const Kernels*>& all_kernels();
const Kernels& kernels();  // validated, selected tier
Isa selected_isa();
bool select_isa(Isa isa);              // validates, returns false and keeps current on mismatch
bool select_isa_by_name(const std::string& name);
Precision precision();                 // int8 only when the selected tier supports it
bool set_precision_by_name(const std::string& name);
bool wide_enabled();                  // VIC_AX_WIDE=0 disables wide/blocked prefill kernels
bool f16_direct_enabled();            // VIC_AX_F16=0 forces the f16 -> f32 cache path
int threads();
void set_threads(int n);
std::string summary();
std::string build_info();  // compiler, optimiser level, -march

// GPU backend: CUDA and ROCm (always built, libraries opened with dlopen),
// Metal on macOS, OpenCL with AX_GPU=1. Every provider is self-tested against
// the scalar kernels before use, so a broken driver or kernel build can only
// cost speed, never accuracy.
struct GpuStatus {
    bool compiled = false;   // a GPU provider is in this binary
    bool ready = false;      // single-token GEMV validated
    bool prefill = false;    // multi-token GEMM validated
    std::string api = "none";
    std::string device;
    std::string reason = "not built (make AX_GPU=1)";
};
const GpuStatus& gpu_status();

// Every provider this build knows about, whether the machine has it, and why it
// was not used. Filled during the one-time selection; `vic ax` prints it.
struct GpuProvider {
    std::string api;         // "cuda", "hip", "metal", "opencl"
    bool compiled = false;   // this binary can talk to the provider
    bool available = false;  // driver, device and kernels all came up
    bool active = false;     // the backend in use
    std::string device;
    std::string reason;      // why not, or how it measured
};
const std::vector<GpuProvider>& gpu_providers();
bool gpu_gemv_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                 int in_dim, int group);
bool gpu_gemv_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                 int in_dim, int group);
bool gpu_gemv_f32(const float* w, const float* x, float* y, int out_dim, int in_dim);
// Multi-token (prefill) GEMM: y[t * ldy + o], x[t * in_dim + k].
bool gpu_gemm_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                 int in_dim, int tokens, int group, int ldy);
bool gpu_gemm_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                 int in_dim, int tokens, int group, int ldy);
// GPU providers keep weights resident, keyed by host address. Call this before
// memory that may have been passed to a gpu_* entry point is freed, unmapped or
// overwritten, so a later allocation at the same address is never mistaken for
// the old weights. Cheap no-op when no GPU provider is active.
void gpu_forget(const void* begin, std::size_t bytes);

// Capability bits a backend may advertise (ABI v2). A backend that claims a
// capability must implement the matching entry point, and the entry point is
// validated before the backend can be selected.
enum NpuCaps : std::uint32_t {
    NpuCapInt8Activations = 1u << 0,
    NpuCapQ8Weights = 1u << 1,
    NpuCapAsyncQueue = 1u << 2,
};
const char* npu_caps_text(std::uint32_t caps);

// ---------------------------------------------------------------- NPU backend
// Extensible accelerator interface. A backend is a shared object exporting
// `vic_npu_query()` with the ABI below; the runtime never talks to NPU hardware
// directly. Two CPU backends are built in so the interface, the loader and the
// validation gate can be exercised without an NPU.
struct NpuBackend {
    std::string name;
    std::string vendor;
    std::string device;
    std::string source = "builtin";  // "builtin" or the plugin path
    int abi = 1;                     // ABI revision the backend was loaded through
    std::uint32_t caps = 0;          // capability bits the backend advertises
    bool available = false;
    bool validated = false;
    std::string reason;
    // C ABI, return 0 on success (non-zero makes the caller fall back to CPU).
    // `gemm_q4` multiplies dequantised 4-bit weights by FP32 activations; a
    // backend may quantise activations internally but must stay within the
    // validation tolerance of the double-precision reference.
    int (*gemm_q4)(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y,
                   int out_dim, int in_dim, int tokens, int group, int ldy) = nullptr;
    int (*gemm_f32)(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) = nullptr;
    // ABI v2: signed 8-bit weights. Null on a v1 backend, which simply means the
    // runtime keeps using the CPU kernels for q8 tensors.
    int (*gemm_q8)(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y,
                   int out_dim, int in_dim, int tokens, int group, int ldy) = nullptr;
};

const std::vector<NpuBackend>& npu_backends();
bool npu_select(const std::string& name);  // validates the backend before use
void npu_clear();
const NpuBackend* npu_active();
std::string npu_status();
bool npu_gemm_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                 int in_dim, int tokens, int group, int ldy);
bool npu_gemm_f32(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy);
bool npu_gemm_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                 int in_dim, int tokens, int group, int ldy);

struct BenchRow {
    std::string name;
    double gmacs = 0.0;
    double max_error = 0.0;
    bool ok = false;
};
std::vector<BenchRow> microbench(int out_dim = 1024, int in_dim = 1024, int group = 32, int reps = 5);

}  // namespace vic::ax
