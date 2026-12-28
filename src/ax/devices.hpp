// Device discovery and offload for the compute backends VicLLM can talk to.
//
// Nothing here is linked at build time: every vendor library is opened with
// dlopen and every entry point is resolved by name, so the binary keeps its
// "no third-party dependency" promise and simply reports what it finds. The
// accelerated path is only used after a self-test against the scalar kernels,
// and only for fp32 matrices (quantised weights stay on the CPU kernels, which
// is where they are cheapest to dequantise).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vic::ax {

enum class DeviceKind { Cpu, Cuda, Rocm, Metal, Vulkan, OpenCl, Hexagon, Sycl, Nnapi, Blas };

const char* device_kind_name(DeviceKind kind);

struct Device {
    DeviceKind kind = DeviceKind::Cpu;
    std::string name;            // "NVIDIA GeForce RTX 4090", "OpenBLAS", ...
    std::string vendor;          // "NVIDIA", "AMD", "Apple", "Qualcomm", ...
    std::string driver;          // "CUDA 12.4", "Metal", "OpenCL 3.0", ...
    std::uint64_t memory_bytes = 0;
    bool present = false;        // hardware/driver found
    bool compute = false;        // this binary can actually run its kernels
    std::string reason;          // why not, when present or compute is false
};

// Probes every backend once, on first use. Cheap: dlopen + a version query.
const std::vector<Device>& devices();
const Device* find_device(const std::string& name);

// Selects the device used by the fp32 offload path: "auto", "cpu", "cuda",
// "cuda:1", "blas", "openblas", "vulkan", "metal", "opencl", "hexagon", "sycl".
// Any accelerated choice is validated against the scalar kernels before use.
bool select_device(const std::string& name);
void clear_device();
const Device* active_device();
std::string device_status();

// Offload hooks. Return false to mean "not handled, use the CPU kernels".
bool device_gemv_f32(const float* w, const float* x, float* y, int out_dim, int in_dim);
bool device_gemm_f32(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy);

// Runs the active device's self-test directly; used by the test suite so the
// gate can be exercised without a GPU.
bool device_self_test();

}  // namespace vic::ax
