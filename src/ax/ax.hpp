// Vic-AX: the VIC Acceleration Engine.
//
// Chooses, at startup, the fastest implementation this machine can run:
// scalar -> AVX2/FMA -> AVX-512 -> AVX-512 VNNI (int8 W8A8), plus an optional
// GPU backend. Every candidate is validated against the scalar reference before
// it is selected, so a mis-detected CPU can never produce wrong numbers.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vic::ax {

enum class Isa { Scalar = 0, Avx2 = 1, Avx512 = 2, Avx512Vnni = 3 };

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
};

// Individual tiers (all always compiled; only the ones the CPU supports are used).
const Kernels& scalar_kernels();
const Kernels& avx2_kernels();
const Kernels& avx512_kernels();
const Kernels& vnni_kernels();

const std::vector<const Kernels*>& all_kernels();
const Kernels& kernels();  // validated, selected tier
Isa selected_isa();
bool select_isa(Isa isa);              // validates, returns false and keeps current on mismatch
bool select_isa_by_name(const std::string& name);
Precision precision();                 // int8 only when the selected tier supports it
bool set_precision_by_name(const std::string& name);
bool wide_enabled();                  // VIC_AX_WIDE=0 disables wide/blocked prefill kernels
int threads();
void set_threads(int n);
std::string summary();
std::string build_info();  // compiler, optimiser level, -march

// GPU backend (OpenCL, built only with AX_GPU=1, self-tested before use).
struct GpuStatus {
    bool compiled = false;
    bool ready = false;
    std::string api = "none";
    std::string device;
    std::string reason = "not built (make AX_GPU=1)";
};
const GpuStatus& gpu_status();
bool gpu_gemv_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                 int in_dim, int group);
bool gpu_gemv_f32(const float* w, const float* x, float* y, int out_dim, int in_dim);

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
};

const std::vector<NpuBackend>& npu_backends();
bool npu_select(const std::string& name);  // validates the backend before use
void npu_clear();
const NpuBackend* npu_active();
std::string npu_status();
bool npu_gemm_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                 int in_dim, int tokens, int group, int ldy);
bool npu_gemm_f32(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy);

struct BenchRow {
    std::string name;
    double gmacs = 0.0;
    double max_error = 0.0;
    bool ok = false;
};
std::vector<BenchRow> microbench(int out_dim = 1024, int in_dim = 1024, int group = 32, int reps = 5);

}  // namespace vic::ax
