// Vic-AX GPU backend.
//
// Two providers, one interface:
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
#include <cmath>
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

void init() {
    if (g_status.compiled) return;
    g_status.compiled = true;

#if defined(VIC_AX_METAL)
    if (init_metal()) {
        if (!verify_backend(g_backend)) {
            g_status.reason = "metal: self-test failed (GPU output != CPU reference)";
            g_backend = GpuBackend{};
            return;
        }
        g_backend_set = true;
        g_status.ready = true;
        g_status.prefill = true;
        g_status.reason = "ready";
        return;
    }
#endif

#if defined(VIC_AX_OPENCL)
    if (!init_opencl()) return;
    g_backend = GpuBackend{"opencl", opencl_gemv_q4, opencl_gemv_q8, opencl_gemv_f32, opencl_gemm_q4, opencl_gemm_q8,
                           opencl_forget};
    if (!verify_backend(g_backend)) {
        g_status.reason = "self-test failed (GPU output != CPU reference)";
        g_backend = GpuBackend{};
        return;
    }
    g_backend_set = true;
    g_status.ready = true;
    g_status.prefill = true;
    g_status.reason = "ready";
#elif !defined(VIC_AX_METAL)
    g_status.reason = "not built (make AX_GPU=1, or build on macOS for Metal)";
#endif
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
