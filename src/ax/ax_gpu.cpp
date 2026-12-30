// Vic-AX GPU backend.
//
// Four providers, one interface:
//   * CUDA   - NVIDIA, driver API + NVRTC (ax_jit.cpp). Always built; the
//              libraries are opened with dlopen, so nothing is linked.
//   * ROCm   - AMD, HIP + hipRTC (ax_jit.cpp), same terms.
//   * Metal  - macOS builds (VIC_AX_METAL, implemented in ax_metal.mm). One
//              MTLBuffer per weight tensor, kept for the life of the process.
//   * OpenCL - `make AX_GPU=1` (VIC_AX_OPENCL). The driver is opened with
//              dlopen, so the default build keeps its no-dependency promise.
//
// Whichever provider is present runs a self-test against the scalar CPU kernels
// before the scheduler may use it: a broken driver, a failed kernel build or a
// wrong result can only cost speed, never accuracy.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "ax/ax.hpp"
#include "ax/gpu_cache.hpp"
#include "vic.hpp"

#if defined(VIC_AX_METAL)
#include "ax/ax_metal.hpp"
#endif

#if defined(VIC_AX_OPENCL)
#include <dlfcn.h>
#endif

#include "ax/ax_jit.hpp"

namespace vic::ax {
namespace {

GpuStatus g_status;

// Every provider fills this table; the entry points below go through it.
struct GpuBackend {
    const char* api;
    bool (*gemv_q4)(const std::uint8_t*, const std::uint16_t*, const float*, float*, int, int, int);
    bool (*gemv_q8)(const std::int8_t*, const std::uint16_t*, const float*, float*, int, int, int);
    bool (*gemv_f32)(const float*, const float*, float*, int, int);
    bool (*gemm_q4)(const std::uint8_t*, const std::uint16_t*, const float*, float*, int, int, int, int, int);
    bool (*gemm_q8)(const std::int8_t*, const std::uint16_t*, const float*, float*, int, int, int, int, int);
    void (*forget)(const void*, std::size_t);
};

GpuBackend g_backend = {};
bool g_backend_set = false;
std::vector<GpuProvider> g_providers;

#if defined(VIC_AX_METAL)

bool init_metal() {
    std::string device, reason;
    if (!metal::init(device, reason)) {
        g_status.api = "metal";
        g_status.reason = "metal: " + reason;
        return false;
    }
    g_backend = GpuBackend{"metal", metal::gemv_q4, metal::gemv_q8, metal::gemv_f32, metal::gemm_q4,
                            metal::gemm_q8, metal::forget};
    g_status.api = "metal";
    g_status.device = device;
    return true;
}

#endif  // VIC_AX_METAL

#if defined(VIC_AX_OPENCL)

// Minimal OpenCL 1.2 surface, resolved at runtime.
struct OpenClApi {
    void* lib = nullptr;
    int (*GetPlatformIDs)(unsigned, void**, unsigned*) = nullptr;
    int (*GetDeviceIDs)(void*, unsigned, unsigned, void**, unsigned*) = nullptr;
    // clCreateContext takes six arguments; dropping errcode_ret let the driver
    // write the error code through whatever was left in the sixth register.
    void* (*CreateContext)(const std::intptr_t*, unsigned, void**, void*, void*, int*) = nullptr;
    void* (*CreateCommandQueue)(void*, void*, unsigned long, int*) = nullptr;
    void* (*CreateProgramWithSource)(void*, unsigned, const char**, const std::size_t*, int*) = nullptr;
    int (*BuildProgram)(void*, unsigned, void**, const char*, void*, void*) = nullptr;
    int (*GetProgramBuildInfo)(void*, void*, unsigned, std::size_t, void*, std::size_t*) = nullptr;
    void* (*CreateKernel)(void*, const char*, int*) = nullptr;
    int (*SetKernelArg)(void*, unsigned, std::size_t, const void*) = nullptr;
    int (*EnqueueNDRangeKernel)(void*, void*, unsigned, const std::size_t*, const std::size_t*,
                                const std::size_t*, unsigned, void*, void*) = nullptr;
    void* (*CreateBuffer)(void*, unsigned long, std::size_t, void*, int*) = nullptr;
    int (*EnqueueWriteBuffer)(void*, void*, int, std::size_t, std::size_t, const void*, unsigned, void*, void*) = nullptr;
    int (*EnqueueReadBuffer)(void*, void*, int, std::size_t, std::size_t, void*, unsigned, void*, void*) = nullptr;
    int (*Finish)(void*) = nullptr;
    int (*ReleaseMemObject)(void*) = nullptr;
    int (*ReleaseKernel)(void*) = nullptr;
    int (*ReleaseProgram)(void*) = nullptr;
    int (*ReleaseCommandQueue)(void*) = nullptr;
    int (*ReleaseContext)(void*) = nullptr;
    int (*GetDeviceInfo)(void*, unsigned, std::size_t, void*, std::size_t*) = nullptr;
};

constexpr unsigned CL_DEVICE_TYPE_ALL = 0xFFFFFFFF;
constexpr unsigned CL_MEM_READ_ONLY = 1 << 2;
constexpr unsigned CL_MEM_WRITE_ONLY = 1 << 1;  // 1 << 3 is CL_MEM_USE_HOST_PTR
constexpr unsigned CL_TRUE = 1;
constexpr int CL_SUCCESS = 0;
constexpr unsigned CL_PROGRAM_BUILD_LOG = 0x1183;
constexpr unsigned CL_DEVICE_NAME = 0x102B;

const char* kSource = R"CLC(
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__kernel void gemv_q4(__global const uchar* q, __global const ushort* scales, __global const float* x,
                      __global float* y, const int in_dim, const int group) {
    const int o = get_global_id(0);
    const int groups = in_dim / group;
    const __global uchar* row = q + (size_t)o * (in_dim / 2);
    const __global ushort* srow = scales + (size_t)o * groups;
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const __global uchar* qb = row + g * (group / 2);
        const __global float* xb = x + g * group;
        float dot = 0.0f, sumx = 0.0f;
        for (int j = 0; j < group / 2; ++j) {
            const uchar byte = qb[j];
            dot += (float)(byte & 0x0F) * xb[2 * j];
            dot += (float)(byte >> 4) * xb[2 * j + 1];
        }
        for (int j = 0; j < group; ++j) sumx += xb[j];
        acc += vload_half(0, srow + g) * (dot - 8.0f * sumx);
    }
    y[o] = acc;
}

__kernel void gemv_q8(__global const char* q, __global const ushort* scales, __global const float* x,
                      __global float* y, const int in_dim, const int group) {
    const int o = get_global_id(0);
    const int groups = in_dim / group;
    const __global char* row = q + (size_t)o * in_dim;
    const __global ushort* srow = scales + (size_t)o * groups;
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const __global char* qb = row + g * group;
        const __global float* xb = x + g * group;
        float dot = 0.0f;
        for (int j = 0; j < group; ++j) dot += (float)qb[j] * xb[j];
        acc += vload_half(0, srow + g) * dot;
    }
    y[o] = acc;
}

__kernel void gemv_f32(__global const float* w, __global const float* x, __global float* y,
                       const int in_dim, const int out_dim) {
    const int o = get_global_id(0);
    const __global float* row = w + (size_t)o * in_dim;
    float acc = 0.0f;
    for (int k = 0; k < in_dim; ++k) acc += row[k] * x[k];
    y[o] = acc;
}

__kernel void gemm_q4(__global const uchar* q, __global const ushort* scales, __global const float* x,
                      __global float* y, const int in_dim, const int group, const int ldy) {
    const int o = get_global_id(0);
    const int t = get_global_id(1);
    const int groups = in_dim / group;
    const __global uchar* row = q + (size_t)o * (in_dim / 2);
    const __global ushort* srow = scales + (size_t)o * groups;
    const __global float* xt = x + (size_t)t * in_dim;
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const __global uchar* qb = row + g * (group / 2);
        const __global float* xb = xt + g * group;
        float dot = 0.0f, sumx = 0.0f;
        for (int j = 0; j < group / 2; ++j) {
            const uchar byte = qb[j];
            dot += (float)(byte & 0x0F) * xb[2 * j];
            dot += (float)(byte >> 4) * xb[2 * j + 1];
        }
        for (int j = 0; j < group; ++j) sumx += xb[j];
        acc += vload_half(0, srow + g) * (dot - 8.0f * sumx);
    }
    y[(size_t)t * ldy + o] = acc;
}

__kernel void gemm_q8(__global const char* q, __global const ushort* scales, __global const float* x,
                      __global float* y, const int in_dim, const int group, const int ldy) {
    const int o = get_global_id(0);
    const int t = get_global_id(1);
    const int groups = in_dim / group;
    const __global char* row = q + (size_t)o * in_dim;
    const __global ushort* srow = scales + (size_t)o * groups;
    const __global float* xt = x + (size_t)t * in_dim;
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const __global char* qb = row + g * group;
        const __global float* xb = xt + g * group;
        float dot = 0.0f;
        for (int j = 0; j < group; ++j) dot += (float)qb[j] * xb[j];
        acc += vload_half(0, srow + g) * dot;
    }
    y[(size_t)t * ldy + o] = acc;
}
)CLC";

struct OpenClState {
    OpenClApi api;
    void* platform = nullptr;
    void* device = nullptr;
    void* context = nullptr;
    void* queue = nullptr;
    void* program = nullptr;
    void* kernel_q4 = nullptr;
    void* kernel_q8 = nullptr;
    void* kernel_f32 = nullptr;
    void* kernel_gemm_q4 = nullptr;
    void* kernel_gemm_q8 = nullptr;
    struct Resident {
        void* buffer = nullptr;
        std::size_t bytes = 0;
        std::uint64_t fingerprint = 0;
    };
    std::unordered_map<const void*, Resident> buffers;
    std::size_t buffer_bytes = 0;
    std::mutex mu;
};

// Leaked on purpose, like the Metal state: forget() may run from a model's
// destructor during static destruction.
OpenClState& cl() {
    static OpenClState* s = new OpenClState;
    return *s;
}

template <typename T>
bool load_symbol(void* lib, const char* name, T& fn) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
    return fn != nullptr;
}

bool load_api(OpenClApi& api) {
    for (const char* name : {"libOpenCL.so.1", "libOpenCL.so"}) {
        api.lib = dlopen(name, RTLD_NOW | RTLD_LOCAL);
        if (api.lib != nullptr) break;
    }
    if (api.lib == nullptr) return false;
    return load_symbol(api.lib, "clGetPlatformIDs", api.GetPlatformIDs) &&
           load_symbol(api.lib, "clGetDeviceIDs", api.GetDeviceIDs) &&
           load_symbol(api.lib, "clCreateContext", api.CreateContext) &&
           load_symbol(api.lib, "clCreateCommandQueue", api.CreateCommandQueue) &&
           load_symbol(api.lib, "clCreateProgramWithSource", api.CreateProgramWithSource) &&
           load_symbol(api.lib, "clBuildProgram", api.BuildProgram) &&
           load_symbol(api.lib, "clGetProgramBuildInfo", api.GetProgramBuildInfo) &&
           load_symbol(api.lib, "clCreateKernel", api.CreateKernel) &&
           load_symbol(api.lib, "clSetKernelArg", api.SetKernelArg) &&
           load_symbol(api.lib, "clEnqueueNDRangeKernel", api.EnqueueNDRangeKernel) &&
           load_symbol(api.lib, "clCreateBuffer", api.CreateBuffer) &&
           load_symbol(api.lib, "clEnqueueWriteBuffer", api.EnqueueWriteBuffer) &&
           load_symbol(api.lib, "clEnqueueReadBuffer", api.EnqueueReadBuffer) &&
           load_symbol(api.lib, "clFinish", api.Finish) &&
           load_symbol(api.lib, "clReleaseMemObject", api.ReleaseMemObject) &&
           load_symbol(api.lib, "clReleaseKernel", api.ReleaseKernel) &&
           load_symbol(api.lib, "clReleaseProgram", api.ReleaseProgram) &&
           load_symbol(api.lib, "clReleaseCommandQueue", api.ReleaseCommandQueue) &&
           load_symbol(api.lib, "clReleaseContext", api.ReleaseContext) &&
           load_symbol(api.lib, "clGetDeviceInfo", api.GetDeviceInfo);
}

bool init_opencl() {
    OpenClState& s = cl();
    if (!load_api(s.api)) {
        g_status.reason = "OpenCL library not found";
        return false;
    }
    unsigned count = 0;
    if (s.api.GetPlatformIDs(1, &s.platform, &count) != CL_SUCCESS || count == 0) {
        g_status.reason = "no OpenCL platform";
        return false;
    }
    if (s.api.GetDeviceIDs(s.platform, CL_DEVICE_TYPE_ALL, 1, &s.device, &count) != CL_SUCCESS || count == 0) {
        g_status.reason = "no OpenCL device";
        return false;
    }
    char name[256] = {0};
    s.api.GetDeviceInfo(s.device, CL_DEVICE_NAME, sizeof(name), name, nullptr);
    int ctx_err = 0;
    s.context = s.api.CreateContext(nullptr, 1, &s.device, nullptr, nullptr, &ctx_err);
    if (s.context == nullptr || ctx_err != CL_SUCCESS) {
        g_status.reason = "context creation failed";
        return false;
    }
    s.queue = s.api.CreateCommandQueue(s.context, s.device, 0, nullptr);
    if (s.queue == nullptr) {
        g_status.reason = "queue creation failed";
        return false;
    }
    const char* src = kSource;
    s.program = s.api.CreateProgramWithSource(s.context, 1, &src, nullptr, nullptr);
    if (s.program == nullptr || s.api.BuildProgram(s.program, 1, &s.device, "", nullptr, nullptr) != CL_SUCCESS) {
        char log[1024] = {0};
        if (s.program != nullptr) {
            s.api.GetProgramBuildInfo(s.program, s.device, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, nullptr);
        }
        g_status.reason = std::string("kernel build failed: ") + log;
        return false;
    }
    s.kernel_q4 = s.api.CreateKernel(s.program, "gemv_q4", nullptr);
    s.kernel_q8 = s.api.CreateKernel(s.program, "gemv_q8", nullptr);
    s.kernel_f32 = s.api.CreateKernel(s.program, "gemv_f32", nullptr);
    s.kernel_gemm_q4 = s.api.CreateKernel(s.program, "gemm_q4", nullptr);
    s.kernel_gemm_q8 = s.api.CreateKernel(s.program, "gemm_q8", nullptr);
    if (s.kernel_q4 == nullptr || s.kernel_q8 == nullptr || s.kernel_f32 == nullptr ||
        s.kernel_gemm_q4 == nullptr || s.kernel_gemm_q8 == nullptr) {
        g_status.reason = "kernel creation failed";
        return false;
    }
    g_status.api = "opencl";
    g_status.device = name;
    return true;
}

void* device_buffer(OpenClState& s, const void* host, std::size_t bytes, unsigned flags) {
    // Same contract as the Metal cache: a reused host address with different
    // bytes behind it is stale and gets re-uploaded (see gpu_cache.hpp).
    const std::uint64_t fp = gpu_cache::fingerprint(host, bytes);
    auto it = s.buffers.find(host);
    if (it != s.buffers.end()) {
        if (it->second.bytes == bytes && it->second.fingerprint == fp) return it->second.buffer;
        s.api.ReleaseMemObject(it->second.buffer);
        s.buffer_bytes -= it->second.bytes;
        s.buffers.erase(it);
    }
    int err = 0;
    void* buf = s.api.CreateBuffer(s.context, flags, bytes, nullptr, &err);
    if (buf == nullptr || err != CL_SUCCESS) return nullptr;
    if (flags != CL_MEM_WRITE_ONLY) {
        if (s.api.EnqueueWriteBuffer(s.queue, buf, CL_TRUE, 0, bytes, host, 0, nullptr, nullptr) != CL_SUCCESS) {
            s.api.ReleaseMemObject(buf);
            return nullptr;
        }
    }
    s.buffers.emplace(host, OpenClState::Resident{buf, bytes, fp});
    s.buffer_bytes += bytes;
    return buf;
}

// Shared launch path for the quantised kernels: weights and scales stay resident
// on the device, activations and results stream per call.
bool opencl_quantised(void* kernel, const void* q, std::size_t q_bytes, const std::uint16_t* scales,
                      int out_dim, int in_dim, const float* x, float* y, int tokens, int group, int ldy) {
    OpenClState& s = cl();
    std::lock_guard<std::mutex> lock(s.mu);
    void* qbuf = device_buffer(s, q, q_bytes, CL_MEM_READ_ONLY);
    void* sbuf = device_buffer(s, scales, static_cast<std::size_t>(out_dim) * (in_dim / group) * 2, CL_MEM_READ_ONLY);
    if (qbuf == nullptr || sbuf == nullptr) return false;
    int err = 0;
    const std::size_t x_bytes = static_cast<std::size_t>(tokens) * in_dim * 4;
    const std::size_t y_bytes = static_cast<std::size_t>(tokens) * ldy * 4;
    void* xbuf = s.api.CreateBuffer(s.context, CL_MEM_READ_ONLY, x_bytes, nullptr, &err);
    void* ybuf = s.api.CreateBuffer(s.context, CL_MEM_WRITE_ONLY, y_bytes, nullptr, &err);
    if (xbuf == nullptr || ybuf == nullptr) {
        if (xbuf != nullptr) s.api.ReleaseMemObject(xbuf);
        if (ybuf != nullptr) s.api.ReleaseMemObject(ybuf);
        return false;
    }
    s.api.EnqueueWriteBuffer(s.queue, xbuf, CL_TRUE, 0, x_bytes, x, 0, nullptr, nullptr);
    s.api.SetKernelArg(kernel, 0, sizeof(void*), &qbuf);
    s.api.SetKernelArg(kernel, 1, sizeof(void*), &sbuf);
    s.api.SetKernelArg(kernel, 2, sizeof(void*), &xbuf);
    s.api.SetKernelArg(kernel, 3, sizeof(void*), &ybuf);
    s.api.SetKernelArg(kernel, 4, sizeof(int), &in_dim);
    s.api.SetKernelArg(kernel, 5, sizeof(int), &group);
    if (tokens > 1) s.api.SetKernelArg(kernel, 6, sizeof(int), &ldy);
    const std::size_t global[2] = {static_cast<std::size_t>(out_dim), static_cast<std::size_t>(tokens)};
    const int ok = s.api.EnqueueNDRangeKernel(s.queue, kernel, tokens > 1 ? 2u : 1u, nullptr, global, nullptr, 0,
                                              nullptr, nullptr);
    bool good = ok == CL_SUCCESS;
    if (good) {
        s.api.Finish(s.queue);
        good = s.api.EnqueueReadBuffer(s.queue, ybuf, CL_TRUE, 0, y_bytes, y, 0, nullptr, nullptr) == CL_SUCCESS;
    }
    s.api.ReleaseMemObject(xbuf);
    s.api.ReleaseMemObject(ybuf);
    return good;
}

bool opencl_gemv_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                    int in_dim, int group) {
    return opencl_quantised(cl().kernel_q4, q, static_cast<std::size_t>(out_dim) * (in_dim / 2), scales, out_dim,
                            in_dim, x, y, 1, group, out_dim);
}

bool opencl_gemv_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                    int in_dim, int group) {
    return opencl_quantised(cl().kernel_q8, q, static_cast<std::size_t>(out_dim) * in_dim, scales, out_dim, in_dim,
                            x, y, 1, group, out_dim);
}

bool opencl_gemm_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                    int in_dim, int tokens, int group, int ldy) {
    return opencl_quantised(cl().kernel_gemm_q4, q, static_cast<std::size_t>(out_dim) * (in_dim / 2), scales,
                            out_dim, in_dim, x, y, tokens, group, ldy);
}

bool opencl_gemm_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                    int in_dim, int tokens, int group, int ldy) {
    return opencl_quantised(cl().kernel_gemm_q8, q, static_cast<std::size_t>(out_dim) * in_dim, scales, out_dim,
                            in_dim, x, y, tokens, group, ldy);
}

bool opencl_gemv_f32(const float* w, const float* x, float* y, int out_dim, int in_dim) {
    OpenClState& s = cl();
    std::lock_guard<std::mutex> lock(s.mu);
    void* wbuf = device_buffer(s, w, static_cast<std::size_t>(out_dim) * in_dim * 4, CL_MEM_READ_ONLY);
    if (wbuf == nullptr) return false;
    int err = 0;
    void* xbuf = s.api.CreateBuffer(s.context, CL_MEM_READ_ONLY, static_cast<std::size_t>(in_dim) * 4, nullptr, &err);
    void* ybuf = s.api.CreateBuffer(s.context, CL_MEM_WRITE_ONLY, static_cast<std::size_t>(out_dim) * 4, nullptr, &err);
    if (xbuf == nullptr || ybuf == nullptr) {
        if (xbuf != nullptr) s.api.ReleaseMemObject(xbuf);
        if (ybuf != nullptr) s.api.ReleaseMemObject(ybuf);
        return false;
    }
    s.api.EnqueueWriteBuffer(s.queue, xbuf, CL_TRUE, 0, static_cast<std::size_t>(in_dim) * 4, x, 0, nullptr, nullptr);
    s.api.SetKernelArg(s.kernel_f32, 0, sizeof(void*), &wbuf);
    s.api.SetKernelArg(s.kernel_f32, 1, sizeof(void*), &xbuf);
    s.api.SetKernelArg(s.kernel_f32, 2, sizeof(void*), &ybuf);
    s.api.SetKernelArg(s.kernel_f32, 3, sizeof(int), &in_dim);
    s.api.SetKernelArg(s.kernel_f32, 4, sizeof(int), &out_dim);
    const std::size_t global = static_cast<std::size_t>(out_dim);
    const int ok = s.api.EnqueueNDRangeKernel(s.queue, s.kernel_f32, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
    bool good = ok == CL_SUCCESS;
    if (good) {
        s.api.Finish(s.queue);
        good = s.api.EnqueueReadBuffer(s.queue, ybuf, CL_TRUE, 0, static_cast<std::size_t>(out_dim) * 4, y, 0,
                                       nullptr, nullptr) == CL_SUCCESS;
    }
    s.api.ReleaseMemObject(xbuf);
    s.api.ReleaseMemObject(ybuf);
    return good;
}

void opencl_forget(const void* begin, std::size_t bytes) {
    OpenClState& s = cl();
    std::lock_guard<std::mutex> lock(s.mu);
    for (auto it = s.buffers.begin(); it != s.buffers.end();) {
        if (gpu_cache::overlaps(it->first, it->second.bytes, begin, bytes)) {
            s.api.ReleaseMemObject(it->second.buffer);
            s.buffer_bytes -= it->second.bytes;
            it = s.buffers.erase(it);
        } else {
            ++it;
        }
    }
}

#endif  // VIC_AX_OPENCL

// --------------------------------------------------------------- validation

bool near(float got, float want) {
    return std::fabs(got - want) <= 1e-4f * (1.0f + std::fabs(want));
}

// A tiny synthetic layer: every entry point runs once and is compared with the
// scalar kernels, which are the definition of correct here.
bool verify_backend(const GpuBackend& be) {
    const int out_dim = 8, in_dim = 64, group = 32, groups = in_dim / group, tokens = 3;
    std::vector<std::uint8_t> q4(static_cast<std::size_t>(out_dim) * in_dim / 2);
    std::vector<std::int8_t> q8(static_cast<std::size_t>(out_dim) * in_dim);
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(out_dim) * groups);
    std::vector<float> w(static_cast<std::size_t>(out_dim) * in_dim);
    std::vector<float> x(static_cast<std::size_t>(tokens) * in_dim);
    for (std::size_t i = 0; i < q4.size(); ++i) q4[i] = static_cast<std::uint8_t>((i * 37) & 0xFF);
    for (std::size_t i = 0; i < q8.size(); ++i) {
        q8[i] = static_cast<std::int8_t>((static_cast<int>(i * 53) % 255) - 127);
    }
    for (std::size_t i = 0; i < scales.size(); ++i) scales[i] = float_to_half(0.01f + 0.001f * float(i % 7));
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.01f * float(static_cast<int>(i % 23) - 11);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(static_cast<int>(i % 11) - 5);

    // The self-test's vectors are freed when it returns; evict what it uploaded
    // so their addresses cannot alias a model's weights later.
    struct Evict {
        const GpuBackend& be;
        std::vector<std::pair<const void*, std::size_t>> ranges;
        ~Evict() {
            if (be.forget == nullptr) return;
            for (const auto& r : ranges) be.forget(r.first, r.second);
        }
    } evict{be, {{q4.data(), q4.size()},
                 {q8.data(), q8.size()},
                 {scales.data(), scales.size() * sizeof(std::uint16_t)},
                 {w.data(), w.size() * sizeof(float)}}};

    const Kernels& ref = scalar_kernels();
    std::vector<float> want(static_cast<std::size_t>(tokens) * out_dim, 0.0f);
    std::vector<float> got(want.size(), 0.0f);

    if (!be.gemv_q4(q4.data(), scales.data(), x.data(), got.data(), out_dim, in_dim, group)) return false;
    ref.gemv_q4_f32(q4.data(), scales.data(), x.data(), want.data(), out_dim, in_dim, group);
    for (int i = 0; i < out_dim; ++i) {
        if (!near(got[i], want[i])) return false;
    }

    if (!be.gemv_q8(q8.data(), scales.data(), x.data(), got.data(), out_dim, in_dim, group)) return false;
    ref.gemv_q8_f32(q8.data(), scales.data(), x.data(), want.data(), out_dim, in_dim, group);
    for (int i = 0; i < out_dim; ++i) {
        if (!near(got[i], want[i])) return false;
    }

    if (!be.gemv_f32(w.data(), x.data(), got.data(), out_dim, in_dim)) return false;
    ref.gemv_f32(w.data(), x.data(), want.data(), out_dim, in_dim);
    for (int i = 0; i < out_dim; ++i) {
        if (!near(got[i], want[i])) return false;
    }

    // Prefill GEMM keeps fp32 activations, so the reference here dequantises the
    // weights in double precision instead of going through the W8A8 kernels.
    auto expect_gemm = [&](bool q4_weights) {
        for (int t = 0; t < tokens; ++t) {
            for (int o = 0; o < out_dim; ++o) {
                double acc = 0.0;
                for (int k = 0; k < in_dim; ++k) {
                    const int g = k / group;
                    double wv = 0.0;
                    if (q4_weights) {
                        const std::uint8_t byte = q4[static_cast<std::size_t>(o) * (in_dim / 2) + k / 2];
                        const int nib = (k % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
                        wv = double(nib - 8) * double(half_to_float(scales[static_cast<std::size_t>(o) * groups + g]));
                    } else {
                        wv = double(q8[static_cast<std::size_t>(o) * in_dim + k]) *
                             double(half_to_float(scales[static_cast<std::size_t>(o) * groups + g]));
                    }
                    acc += wv * double(x[static_cast<std::size_t>(t) * in_dim + k]);
                }
                want[static_cast<std::size_t>(t) * out_dim + o] = float(acc);
            }
        }
    };

    std::fill(got.begin(), got.end(), 0.0f);
    if (!be.gemm_q4(q4.data(), scales.data(), x.data(), got.data(), out_dim, in_dim, tokens, group, out_dim)) {
        return false;
    }
    expect_gemm(true);
    for (int i = 0; i < tokens * out_dim; ++i) {
        if (!near(got[i], want[i])) return false;
    }

    std::fill(got.begin(), got.end(), 0.0f);
    if (!be.gemm_q8(q8.data(), scales.data(), x.data(), got.data(), out_dim, in_dim, tokens, group, out_dim)) {
        return false;
    }
    expect_gemm(false);
    for (int i = 0; i < tokens * out_dim; ++i) {
        if (!near(got[i], want[i])) return false;
    }
    return true;
}

// A correct backend can still be the wrong choice: POCL and Intel's CPU OpenCL
// runtime pass the self-test and then run ten times slower than the AVX kernels
// they replace. Time one q8 GEMV on both and keep the backend only if it wins.
// VIC_AX_GPU=1 forces it on (driver bring-up), VIC_AX_GPU=0 turns it off.
// VIC_AX_GPU may also name a provider ("cuda", "hip", "metal", "opencl"), which
// pins it the same way VIC_AX= pins a CPU tier: the provider still has to pass
// its self-test, and the reason it did not is reported by `vic ax`.
const char* wanted_provider() {
    static const char* const name = []() -> const char* {
        const char* v = std::getenv("VIC_AX_GPU");
        if (v == nullptr) return nullptr;
        const std::string text(v);
        for (const char* known : {"cuda", "hip", "metal", "opencl"}) {
            if (text == known) return known;
        }
        return nullptr;
    }();
    return name;
}

bool provider_wanted(const char* name) {
    const char* wanted = wanted_provider();
    return wanted == nullptr || std::strcmp(wanted, name) == 0;
}

enum class Force { Auto, On, Off };

Force force_mode() {
    static const Force mode = [] {
        const char* v = std::getenv("VIC_AX_GPU");
        if (v == nullptr) return Force::Auto;
        if (v[0] == '0' || v[0] == 'n' || v[0] == 'N') return Force::Off;
        if (v[0] == '1' || v[0] == 'y' || v[0] == 'Y') return Force::On;
        // Naming a provider is an explicit choice, like VIC_AX_GPU=1: the
        // self-test still applies, the speed gate does not.
        if (wanted_provider() != nullptr) return Force::On;
        return Force::Auto;
    }();
    return mode;
}

struct Speed {
    double gpu_ms = 0.0;
    double cpu_ms = 0.0;
};

Speed compare_gemv(const GpuBackend& be) {
    const int out_dim = 512, in_dim = 2048, group = 32, groups = in_dim / group;
    std::vector<std::int8_t> q8(static_cast<std::size_t>(out_dim) * in_dim);
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(out_dim) * groups);
    std::vector<float> x(static_cast<std::size_t>(in_dim)), y(static_cast<std::size_t>(out_dim));
    for (std::size_t i = 0; i < q8.size(); ++i) {
        q8[i] = static_cast<std::int8_t>((static_cast<int>(i * 53) % 255) - 127);
    }
    for (std::size_t i = 0; i < scales.size(); ++i) scales[i] = float_to_half(0.004f + 0.0005f * float(i % 7));
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(static_cast<int>(i % 11) - 5) * 0.1f;

    // Run until the measurement is long enough to be stable: one GEMV is tens of
    // microseconds on the CPU, which is inside timer noise.
    auto time_it = [&](auto fn) {
        const auto t0 = std::chrono::steady_clock::now();
        int reps = 0;
        do {
            fn();
            ++reps;
        } while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < 20.0 &&
                 reps < 2000);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
    };

    Speed speed;
    // First call uploads the weights and builds the program; time the steady
    // state, which is what every later matmul sees.
    if (!be.gemv_q8(q8.data(), scales.data(), x.data(), y.data(), out_dim, in_dim, group)) return speed;
    speed.gpu_ms = time_it([&] {
        be.gemv_q8(q8.data(), scales.data(), x.data(), y.data(), out_dim, in_dim, group);
    });

    const Kernels& k = kernels();
    const auto cpu = [&] {
        if (k.gemv_q8_f32 != nullptr) {
            k.gemv_q8_f32(q8.data(), scales.data(), x.data(), y.data(), out_dim, in_dim, group);
        } else {
            scalar_kernels().gemv_q8_f32(q8.data(), scales.data(), x.data(), y.data(), out_dim, in_dim, group);
        }
    };
    cpu();
    speed.cpu_ms = time_it(cpu);

    if (be.forget != nullptr) {
        be.forget(q8.data(), q8.size());
        be.forget(scales.data(), scales.size() * sizeof(std::uint16_t));
    }
    return speed;
}

// Fills g_status and returns whether the backend may be used.
bool accept_backend(const GpuBackend& be) {
    const Force force = force_mode();
    if (force == Force::Off) {
        g_status.reason = "disabled by VIC_AX_GPU=0";
        return false;
    }
    if (!verify_backend(be)) {
        g_status.reason = "self-test failed (GPU output != CPU reference)";
        return false;
    }
    if (force == Force::On) {
        g_status.reason = "ready (forced by VIC_AX_GPU=1)";
        return true;
    }
    const Speed speed = compare_gemv(be);
    if (speed.gpu_ms <= 0.0 || speed.cpu_ms <= 0.0) {
        g_status.reason = "ready (speed not measured)";
        return true;
    }
    const double ratio = speed.cpu_ms / speed.gpu_ms;
    char text[160];
    std::snprintf(text, sizeof(text), "%.2fx the cpu gemv (%.3f ms vs %.3f ms)", ratio, speed.gpu_ms,
                  speed.cpu_ms);
    if (ratio < 1.1) {
        g_status.reason = std::string("slower than the cpu kernels: ") + text +
                          "; not used (VIC_AX_GPU=1 forces it)";
        return false;
    }
    g_status.reason = std::string("ready, ") + text;
    return true;
}

void init() {
    if (g_status.compiled) return;
    g_status.compiled = true;

    // What each provider said, for `vic ax`. A provider that is not tried (or
    // not built) still gets a row: silence about a vendor reads as "broken".
    const auto record = [](const char* api, bool compiled, bool available, const std::string& device,
                           const std::string& reason) {
        GpuProvider p;
        p.api = api;
        p.compiled = compiled;
        p.available = available;
        p.device = device;
        p.reason = reason;
        g_providers.push_back(p);
    };
    const auto note = [](std::string& notes, const std::string& text) {
        if (!notes.empty()) notes += "; ";
        notes += text;
    };

#if defined(VIC_AX_METAL)
    constexpr bool kMetalBuilt = true;
#else
    constexpr bool kMetalBuilt = false;
#endif
#if defined(VIC_AX_OPENCL)
    constexpr bool kOpenClBuilt = true;
#else
    constexpr bool kOpenClBuilt = false;
#endif

    std::string notes;
    if (force_mode() == Force::Off) {
        record("cuda", true, false, "", "disabled by VIC_AX_GPU=0");
        record("hip", true, false, "", "disabled by VIC_AX_GPU=0");
        record("metal", kMetalBuilt, false, "", "disabled by VIC_AX_GPU=0");
        record("opencl", kOpenClBuilt, false, "", "disabled by VIC_AX_GPU=0");
        g_status.reason = "disabled by VIC_AX_GPU=0";
        return;
    }
    const auto adopt = [&](const char* api, const GpuBackend& be, const std::string& device, bool* available,
                           std::string* why) {
        g_status.api = api;
        g_status.device = device;
        *available = true;
        if (!accept_backend(be)) {
            *why = g_status.reason;
            note(notes, std::string(api) + ": " + *why);
            g_status.api = "none";
            g_status.device.clear();
            return false;
        }
        g_backend = be;
        g_backend_set = true;
        g_status.ready = true;
        g_status.prefill = true;
        return true;
    };

    std::string cuda_device, hip_device, metal_device, opencl_device;
    bool cuda_available = false, hip_available = false;
    [[maybe_unused]] bool metal_available = false, opencl_available = false;
    std::string cuda_why, hip_why, metal_why, opencl_why;

    if (provider_wanted("cuda")) {
        std::string device, reason;
        if (cuda_init(&device, &reason)) {
            if (adopt("cuda",
                      GpuBackend{"cuda", cuda_gemv_q4, cuda_gemv_q8, cuda_gemv_f32, cuda_gemm_q4, cuda_gemm_q8,
                                 cuda_forget},
                      device, &cuda_available, &cuda_why)) {
                record("cuda", true, true, device, g_status.reason);
                g_providers.back().active = true;
                return;
            }
        } else {
            cuda_why = reason;
            note(notes, "cuda: " + reason);
        }
        cuda_device = device;
    } else {
        cuda_why = "not tried (VIC_AX_GPU pins another provider)";
    }
    record("cuda", true, cuda_available, cuda_device, cuda_why);

    if (provider_wanted("hip")) {
        std::string device, reason;
        if (hip_init(&device, &reason)) {
            if (adopt("hip",
                      GpuBackend{"hip", hip_gemv_q4, hip_gemv_q8, hip_gemv_f32, hip_gemm_q4, hip_gemm_q8, hip_forget},
                      device, &hip_available, &hip_why)) {
                record("hip", true, true, device, g_status.reason);
                g_providers.back().active = true;
                return;
            }
        } else {
            hip_why = reason;
            note(notes, "hip: " + reason);
        }
        hip_device = device;
    } else {
        hip_why = "not tried (VIC_AX_GPU pins another provider)";
    }
    record("hip", true, hip_available, hip_device, hip_why);

#if defined(VIC_AX_METAL)
    if (provider_wanted("metal")) {
        if (init_metal()) {
            const std::string device = g_status.device;
            metal_device = device;
            if (adopt("metal", g_backend, device, &metal_available, &metal_why)) {
                record("metal", true, true, device, g_status.reason);
                g_providers.back().active = true;
                return;
            }
        } else {
            metal_why = g_status.reason;
            note(notes, metal_why);
        }
    } else {
        metal_why = "not tried (VIC_AX_GPU pins another provider)";
    }
    record("metal", true, metal_available, metal_device, metal_why);
#else
    record("metal", false, false, "", "not built (macOS only)");
#endif

#if defined(VIC_AX_OPENCL)
    if (provider_wanted("opencl")) {
        if (init_opencl()) {
            opencl_device = g_status.device;
            if (adopt("opencl",
                      GpuBackend{"opencl", opencl_gemv_q4, opencl_gemv_q8, opencl_gemv_f32, opencl_gemm_q4,
                                 opencl_gemm_q8, opencl_forget},
                      g_status.device, &opencl_available, &opencl_why)) {
                record("opencl", true, true, g_status.device, g_status.reason);
                g_providers.back().active = true;
                return;
            }
        } else {
            opencl_why = g_status.reason;
            note(notes, "opencl: " + g_status.reason);
        }
    } else {
        opencl_why = "not tried (VIC_AX_GPU pins another provider)";
    }
    record("opencl", true, opencl_available, opencl_device, opencl_why);
#else
    record("opencl", false, false, "", "not built (make AX_GPU=1)");
#endif

    if (!notes.empty()) g_status.reason = notes;
}

// Called once per matmul, so the steady state is a relaxed atomic load rather
// than a call into std::call_once.
std::atomic<bool> g_inited{false};

void init_once() {
    if (g_inited.load(std::memory_order_acquire)) return;
    static std::once_flag once;
    std::call_once(once, [] {
        init();
        g_inited.store(true, std::memory_order_release);
    });
}

}  // namespace

const GpuStatus& gpu_status() {
    init_once();
    return g_status;
}

const std::vector<GpuProvider>& gpu_providers() {
    init_once();
    return g_providers;
}

void gpu_forget(const void* begin, std::size_t bytes) {
    // Never initialises the GPU just to forget: nothing can be resident before
    // the first upload, and init_once() has run by then.
    if (begin == nullptr || bytes == 0 || !g_inited.load(std::memory_order_acquire)) return;
    if (g_backend_set && g_backend.forget != nullptr) g_backend.forget(begin, bytes);
}

bool gpu_gemv_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                 int in_dim, int group) {
    init_once();
    return g_status.ready && g_backend_set && g_backend.gemv_q4(q, scales, x, y, out_dim, in_dim, group);
}

bool gpu_gemv_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                 int in_dim, int group) {
    init_once();
    return g_status.ready && g_backend_set && g_backend.gemv_q8(q, scales, x, y, out_dim, in_dim, group);
}

bool gpu_gemv_f32(const float* w, const float* x, float* y, int out_dim, int in_dim) {
    init_once();
    return g_status.ready && g_backend_set && g_backend.gemv_f32(w, x, y, out_dim, in_dim);
}

bool gpu_gemm_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                 int in_dim, int tokens, int group, int ldy) {
    init_once();
    return g_status.prefill && g_backend_set && g_backend.gemm_q4(q, scales, x, y, out_dim, in_dim, tokens, group, ldy);
}

bool gpu_gemm_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                 int in_dim, int tokens, int group, int ldy) {
    init_once();
    return g_status.prefill && g_backend_set && g_backend.gemm_q8(q, scales, x, y, out_dim, in_dim, tokens, group, ldy);
}

}  // namespace vic::ax
