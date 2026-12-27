// Vic-AX GPU backend.
//
// Built only with AX_GPU=1 (`make AX_GPU=1`). It talks to an OpenCL driver
// through dlopen, so the default build has no link-time or runtime dependency.
// Before the GPU is offered to the scheduler it runs a self-test against the
// scalar CPU kernel; any mismatch disables it for the process.
#include <cmath>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "ax/ax.hpp"
#include "vic.hpp"

#ifdef VIC_AX_OPENCL
#include <dlfcn.h>
#endif

namespace vic::ax {
namespace {

GpuStatus g_status;

#ifdef VIC_AX_OPENCL

// Minimal OpenCL 1.2 surface, resolved at runtime.
struct OpenClApi {
    void* lib = nullptr;
    int (*GetPlatformIDs)(unsigned, void**, unsigned*) = nullptr;
    int (*GetDeviceIDs)(void*, unsigned, unsigned, void**, unsigned*) = nullptr;
    void* (*CreateContext)(const std::intptr_t*, unsigned, void**, void*, void*) = nullptr;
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
constexpr unsigned CL_MEM_WRITE_ONLY = 1 << 3;
constexpr unsigned CL_MEM_READ_WRITE = 1 << 0;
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

__kernel void gemv_f32(__global const float* w, __global const float* x, __global float* y,
                       const int in_dim, const int out_dim) {
    const int o = get_global_id(0);
    const __global float* row = w + (size_t)o * in_dim;
    float acc = 0.0f;
    for (int k = 0; k < in_dim; ++k) acc += row[k] * x[k];
    y[o] = acc;
}
)CLC";

struct GpuState {
    OpenClApi api;
    void* platform = nullptr;
    void* device = nullptr;
    void* context = nullptr;
    void* queue = nullptr;
    void* program = nullptr;
    void* kernel_q4 = nullptr;
    void* kernel_f32 = nullptr;
    std::unordered_map<const void*, void*> buffers;
    std::size_t buffer_bytes = 0;
    std::mutex mu;
};

GpuState& state() {
    static GpuState s;
    return s;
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

// Runs a tiny quantised GEMV on the GPU and compares it with the scalar CPU
// kernel, so a broken driver or kernel build never feeds the model.
bool self_test() {
    const int out_dim = 8, in_dim = 64, group = 32;
    std::vector<std::uint8_t> q(static_cast<std::size_t>(out_dim) * in_dim / 2);
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(out_dim) * (in_dim / group));
    std::vector<float> x(in_dim, 0.0f), y(static_cast<std::size_t>(out_dim), 0.0f);
    for (std::size_t i = 0; i < q.size(); ++i) q[i] = static_cast<std::uint8_t>((i * 37) & 0xFF);
    for (std::size_t i = 0; i < scales.size(); ++i) scales[i] = float_to_half(0.01f + 0.001f * float(i % 7));
    for (int i = 0; i < in_dim; ++i) x[i] = float(i % 11) - 5.0f;

    if (!gpu_gemv_q4(q.data(), scales.data(), x.data(), y.data(), out_dim, in_dim, group)) return false;
    std::vector<float> ref(static_cast<std::size_t>(out_dim), 0.0f);
    scalar_kernels().gemv_q4_f32(q.data(), scales.data(), x.data(), ref.data(), out_dim, in_dim, group);
    for (int i = 0; i < out_dim; ++i) {
        if (std::fabs(y[i] - ref[i]) > 1e-4f * (1.0f + std::fabs(ref[i]))) return false;
    }
    return true;
}

void init() {
    GpuState& s = state();
    if (g_status.compiled) return;
    g_status.compiled = true;
    g_status.api = "opencl";
    if (!load_api(s.api)) {
        g_status.reason = "OpenCL library not found";
        return;
    }
    unsigned count = 0;
    if (s.api.GetPlatformIDs(1, &s.platform, &count) != CL_SUCCESS || count == 0) {
        g_status.reason = "no OpenCL platform";
        return;
    }
    if (s.api.GetDeviceIDs(s.platform, CL_DEVICE_TYPE_ALL, 1, &s.device, &count) != CL_SUCCESS || count == 0) {
        g_status.reason = "no OpenCL device";
        return;
    }
    char name[256] = {0};
    s.api.GetDeviceInfo(s.device, CL_DEVICE_NAME, sizeof(name), name, nullptr);
    g_status.device = name;
    s.context = s.api.CreateContext(nullptr, 1, &s.device, nullptr, nullptr);
    if (s.context == nullptr) {
        g_status.reason = "context creation failed";
        return;
    }
    s.queue = s.api.CreateCommandQueue(s.context, s.device, 0, nullptr);
    if (s.queue == nullptr) {
        g_status.reason = "queue creation failed";
        return;
    }
    const char* src = kSource;
    s.program = s.api.CreateProgramWithSource(s.context, 1, &src, nullptr, nullptr);
    if (s.program == nullptr || s.api.BuildProgram(s.program, 1, &s.device, "", nullptr, nullptr) != CL_SUCCESS) {
        char log[1024] = {0};
        if (s.program != nullptr) {
            s.api.GetProgramBuildInfo(s.program, s.device, CL_PROGRAM_BUILD_LOG, sizeof(log) - 1, log, nullptr);
        }
        g_status.reason = std::string("kernel build failed: ") + log;
        return;
    }
    s.kernel_q4 = s.api.CreateKernel(s.program, "gemv_q4", nullptr);
    s.kernel_f32 = s.api.CreateKernel(s.program, "gemv_f32", nullptr);
    if (s.kernel_q4 == nullptr || s.kernel_f32 == nullptr) {
        g_status.reason = "kernel creation failed";
        return;
    }
    g_status.api = "opencl";
    g_status.reason = "ready";
    if (!self_test()) {
        g_status.ready = false;
        g_status.reason = "self-test failed (GPU output != CPU reference)";
        return;
    }
    g_status.ready = true;
}

void* device_buffer(GpuState& s, const void* host, std::size_t bytes, unsigned flags) {
    auto it = s.buffers.find(host);
    if (it != s.buffers.end()) return it->second;
    int err = 0;
    void* buf = s.api.CreateBuffer(s.context, flags, bytes, nullptr, &err);
    if (buf == nullptr || err != CL_SUCCESS) return nullptr;
    if (flags != CL_MEM_WRITE_ONLY) {
        if (s.api.EnqueueWriteBuffer(s.queue, buf, CL_TRUE, 0, bytes, host, 0, nullptr, nullptr) != CL_SUCCESS) {
            s.api.ReleaseMemObject(buf);
            return nullptr;
        }
    }
    s.buffers.emplace(host, buf);
    s.buffer_bytes += bytes;
    return buf;
}

bool gpu_gemv_q4_impl(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                      int in_dim, int group) {
    GpuState& s = state();
    init();
    if (!g_status.ready) return false;
    std::lock_guard<std::mutex> lock(s.mu);
    void* qbuf = device_buffer(s, q, static_cast<std::size_t>(out_dim) * (in_dim / 2), CL_MEM_READ_ONLY);
    void* sbuf = device_buffer(s, scales, static_cast<std::size_t>(out_dim) * (in_dim / group) * 2, CL_MEM_READ_ONLY);
    if (qbuf == nullptr || sbuf == nullptr) return false;
    int err = 0;
    void* xbuf = s.api.CreateBuffer(s.context, CL_MEM_READ_ONLY, static_cast<std::size_t>(in_dim) * 4, nullptr, &err);
    void* ybuf = s.api.CreateBuffer(s.context, CL_MEM_WRITE_ONLY, static_cast<std::size_t>(out_dim) * 4, nullptr, &err);
    if (xbuf == nullptr || ybuf == nullptr) return false;
    s.api.EnqueueWriteBuffer(s.queue, xbuf, CL_TRUE, 0, static_cast<std::size_t>(in_dim) * 4, x, 0, nullptr, nullptr);
    s.api.SetKernelArg(s.kernel_q4, 0, sizeof(void*), &qbuf);
    s.api.SetKernelArg(s.kernel_q4, 1, sizeof(void*), &sbuf);
    s.api.SetKernelArg(s.kernel_q4, 2, sizeof(void*), &xbuf);
    s.api.SetKernelArg(s.kernel_q4, 3, sizeof(void*), &ybuf);
    s.api.SetKernelArg(s.kernel_q4, 4, sizeof(int), &in_dim);
    s.api.SetKernelArg(s.kernel_q4, 5, sizeof(int), &group);
    const std::size_t global = static_cast<std::size_t>(out_dim);
    const int ok = s.api.EnqueueNDRangeKernel(s.queue, s.kernel_q4, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
    if (ok != CL_SUCCESS) {
        s.api.ReleaseMemObject(xbuf);
        s.api.ReleaseMemObject(ybuf);
        return false;
    }
    s.api.Finish(s.queue);
    s.api.EnqueueReadBuffer(s.queue, ybuf, CL_TRUE, 0, static_cast<std::size_t>(out_dim) * 4, y, 0, nullptr, nullptr);
    s.api.ReleaseMemObject(xbuf);
    s.api.ReleaseMemObject(ybuf);
    return true;
}

bool gpu_gemv_f32_impl(const float* w, const float* x, float* y, int out_dim, int in_dim) {
    GpuState& s = state();
    init();
    if (!g_status.ready) return false;
    std::lock_guard<std::mutex> lock(s.mu);
    void* wbuf = device_buffer(s, w, static_cast<std::size_t>(out_dim) * in_dim * 4, CL_MEM_READ_ONLY);
    if (wbuf == nullptr) return false;
    int err = 0;
    void* xbuf = s.api.CreateBuffer(s.context, CL_MEM_READ_ONLY, static_cast<std::size_t>(in_dim) * 4, nullptr, &err);
    void* ybuf = s.api.CreateBuffer(s.context, CL_MEM_WRITE_ONLY, static_cast<std::size_t>(out_dim) * 4, nullptr, &err);
    if (xbuf == nullptr || ybuf == nullptr) return false;
    s.api.EnqueueWriteBuffer(s.queue, xbuf, CL_TRUE, 0, static_cast<std::size_t>(in_dim) * 4, x, 0, nullptr, nullptr);
    s.api.SetKernelArg(s.kernel_f32, 0, sizeof(void*), &wbuf);
    s.api.SetKernelArg(s.kernel_f32, 1, sizeof(void*), &xbuf);
    s.api.SetKernelArg(s.kernel_f32, 2, sizeof(void*), &ybuf);
    s.api.SetKernelArg(s.kernel_f32, 3, sizeof(int), &in_dim);
    s.api.SetKernelArg(s.kernel_f32, 4, sizeof(int), &out_dim);
    const std::size_t global = static_cast<std::size_t>(out_dim);
    const int ok = s.api.EnqueueNDRangeKernel(s.queue, s.kernel_f32, 1, nullptr, &global, nullptr, 0, nullptr, nullptr);
    s.api.Finish(s.queue);
    s.api.EnqueueReadBuffer(s.queue, ybuf, CL_TRUE, 0, static_cast<std::size_t>(out_dim) * 4, y, 0, nullptr, nullptr);
    s.api.ReleaseMemObject(xbuf);
    s.api.ReleaseMemObject(ybuf);
    return ok == CL_SUCCESS;
}

#endif  // VIC_AX_OPENCL

}  // namespace

const GpuStatus& gpu_status() {
#ifdef VIC_AX_OPENCL
    state();
    init();
    return g_status;
#else
    static const GpuStatus status;
    return status;
#endif
}

bool gpu_gemv_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                 int in_dim, int group) {
#ifdef VIC_AX_OPENCL
    return gpu_gemv_q4_impl(q, scales, x, y, out_dim, in_dim, group);
#else
    (void)q;
    (void)scales;
    (void)x;
    (void)y;
    (void)out_dim;
    (void)in_dim;
    (void)group;
    return false;
#endif
}

bool gpu_gemv_f32(const float* w, const float* x, float* y, int out_dim, int in_dim) {
#ifdef VIC_AX_OPENCL
    return gpu_gemv_f32_impl(w, x, y, out_dim, in_dim);
#else
    (void)w;
    (void)x;
    (void)y;
    (void)out_dim;
    (void)in_dim;
    return false;
#endif
}

}  // namespace vic::ax
