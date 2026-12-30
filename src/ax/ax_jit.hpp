// CUDA (NVIDIA, driver API + NVRTC) and ROCm (AMD, HIP + hipRTC) providers
// for the quantised matmul path.
//
// Both are reached with dlopen and every entry point is resolved by name, so
// the default build still links nothing but libdl and the binary runs on a
// machine with neither vendor installed. The kernel source is the shared
// `gpu_kernels.inc`; it is compiled at run time for the device that is
// actually present, which is also why the sources carry no vendor headers.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace vic::ax {

// Output rows one thread block covers in the JIT kernels. Must match VIC_WARPS
// in gpu_kernels.inc; the kernel emulation test asserts that it does.
constexpr unsigned kGpuWarpsPerBlock = 4;

// What is on the machine, without creating a context or compiling anything.
struct GpuProbe {
    bool library = false;  // the vendor libraries are present
    bool device = false;   // a device answered
    std::string name;      // "NVIDIA GeForce RTX 4090", "gfx1100"
    std::string version;   // driver / runtime version
    std::string reason;    // why not, when device is false
};

GpuProbe cuda_probe();
GpuProbe hip_probe();

// Creates the context and compiles the kernels. False means "use the CPU": the
// reason is written to *reason for `vic ax`.
bool cuda_init(std::string* device, std::string* reason);
bool hip_init(std::string* device, std::string* reason);

bool cuda_gemv_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                  int in_dim, int group);
bool cuda_gemv_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                  int in_dim, int group);
bool cuda_gemv_f32(const float* w, const float* x, float* y, int out_dim, int in_dim);
bool cuda_gemm_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                  int in_dim, int tokens, int group, int ldy);
bool cuda_gemm_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                  int in_dim, int tokens, int group, int ldy);
void cuda_forget(const void* begin, std::size_t bytes);

bool hip_gemv_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim, int in_dim,
                 int group);
bool hip_gemv_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim, int in_dim,
                 int group);
bool hip_gemv_f32(const float* w, const float* x, float* y, int out_dim, int in_dim);
bool hip_gemm_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim, int in_dim,
                 int tokens, int group, int ldy);
bool hip_gemm_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim, int in_dim,
                 int tokens, int group, int ldy);
void hip_forget(const void* begin, std::size_t bytes);

}  // namespace vic::ax
