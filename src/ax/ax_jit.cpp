// CUDA/HIP provider implementation. See ax_jit.hpp for the contract.
#include "ax/ax_jit.hpp"

#include <atomic>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ax/ax.hpp"
#include "ax/gpu_cache.hpp"
#include "plat.hpp"
#include "vic.hpp"
// Generated from src/ax/gpu_kernels.inc by the Makefile: the kernel text is
// compiled at run time by NVRTC/hipRTC, and by the host compiler in tests.
#include "gpu_kernels_src.h"

namespace vic::ax {
namespace {

// The driver and the run-time compiler expose the same shapes on both vendors,
// so one table serves both: only the loader differs.
struct Driver {
    void* lib = nullptr;
    int (*init)(unsigned) = nullptr;
    int (*device_count)(int*) = nullptr;
    int (*device_name)(char*, int, int) = nullptr;
    int (*driver_version)(int*) = nullptr;
    int (*set_device)(int) = nullptr;                   // HIP
    int (*ctx_create)(void**, unsigned, int) = nullptr;  // CUDA
    int (*ctx_destroy)(void*) = nullptr;
    int (*ctx_set_current)(void*) = nullptr;             // CUDA
    int (*device_attribute)(int*, int, int) = nullptr;   // CUDA
    int (*device_properties)(void*, int) = nullptr;      // HIP
    int (*synchronize)() = nullptr;
    int (*module_load)(void**, const void*) = nullptr;
    int (*module_unload)(void*) = nullptr;
    int (*module_function)(void**, void*, const char*) = nullptr;
    int (*mem_alloc)(void**, std::size_t) = nullptr;
    int (*mem_free)(void*) = nullptr;
    int (*copy_htod)(void*, const void*, std::size_t) = nullptr;
    int (*copy_dtoh)(void*, const void*, std::size_t) = nullptr;
    int (*launch)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, void*, void**,
                  void**) = nullptr;
};

struct Compiler {
    void* lib = nullptr;
    int (*create)(void**, const char*, const char*, int, const char* const*, const char* const*) = nullptr;
    int (*compile)(void*, int, const char* const*) = nullptr;
    int (*log_size)(void*, std::size_t*) = nullptr;
    int (*log)(void*, char*) = nullptr;
    int (*code_size)(void*, std::size_t*) = nullptr;
    int (*code)(void*, char*) = nullptr;
    int (*destroy)(void**) = nullptr;
};

struct Functions {
    void* q4 = nullptr;
    void* q8 = nullptr;
    void* f32 = nullptr;
    void* gemm_q4 = nullptr;
    void* gemm_q8 = nullptr;
    void* gemm_f32 = nullptr;
};

struct Device {
    Driver drv;
    Compiler rtc;
    bool cuda = false;
    bool ready = false;
    std::string name;
    std::string arch;  // NVRTC/hipRTC target option
    int index = 0;
    void* context = nullptr;
    void* module = nullptr;
    Functions fns;

    struct Resident {
        void* ptr = nullptr;
        std::size_t host_bytes = 0;
        std::size_t bytes = 0;
        std::uint64_t fp = 0;
    };
    std::unordered_map<const void*, Resident> resident;
    std::size_t resident_bytes = 0;
    void* scratch_x = nullptr;
    std::size_t scratch_x_bytes = 0;
    void* scratch_y = nullptr;
    std::size_t scratch_y_bytes = 0;
    std::mutex mu;
    // A provider that failed once is not asked again: a driver that goes away
    // mid-generation then costs one fallback, not one per matmul.
    std::atomic<bool> dead{false};
};

Device& cuda_state() {
    static Device* d = new Device;  // leaked: gpu_forget runs from destructors
    return *d;
}

Device& hip_state() {
    static Device* d = new Device;
    return *d;
}

template <typename T>
T sym(void* lib, const char* name) {
    if (lib == nullptr) return nullptr;
    return reinterpret_cast<T>(plat::library_symbol(lib, name));
}

// CUDA renamed several entry points with a _v2 suffix; current drivers export
// both spellings, the oldest ones only the plain name.
template <typename T>
T sym2(void* lib, const char* preferred, const char* fallback) {
    T fn = sym<T>(lib, preferred);
    return fn != nullptr ? fn : sym<T>(lib, fallback);
}

void* open_first(std::initializer_list<const char*> names) {
    for (const char* name : names) {
        if (void* lib = plat::open_library(name)) return lib;
    }
    return nullptr;
}

// ---------------------------------------------------------------- loaders

bool load_cuda_driver(Driver* d) {
    d->lib = open_first({"libcuda.so.1", "libcuda.so", "/usr/local/cuda/lib64/libcuda.so", "nvcuda.dll"});
    if (d->lib == nullptr) return false;
    void* lib = d->lib;
    d->init = sym<decltype(d->init)>(lib, "cuInit");
    d->device_count = sym<decltype(d->device_count)>(lib, "cuDeviceGetCount");
    d->device_name = sym<decltype(d->device_name)>(lib, "cuDeviceGetName");
    d->driver_version = sym<decltype(d->driver_version)>(lib, "cuDriverGetVersion");
    d->device_attribute = sym<decltype(d->device_attribute)>(lib, "cuDeviceGetAttribute");
    d->ctx_create = sym2<decltype(d->ctx_create)>(lib, "cuCtxCreate_v2", "cuCtxCreate");
    d->ctx_destroy = sym2<decltype(d->ctx_destroy)>(lib, "cuCtxDestroy_v2", "cuCtxDestroy");
    d->ctx_set_current = sym<decltype(d->ctx_set_current)>(lib, "cuCtxSetCurrent");
    d->synchronize = sym<decltype(d->synchronize)>(lib, "cuCtxSynchronize");
    d->module_load = sym<decltype(d->module_load)>(lib, "cuModuleLoadData");
    d->module_unload = sym<decltype(d->module_unload)>(lib, "cuModuleUnload");
    d->module_function = sym<decltype(d->module_function)>(lib, "cuModuleGetFunction");
    d->mem_alloc = sym2<decltype(d->mem_alloc)>(lib, "cuMemAlloc_v2", "cuMemAlloc");
    d->mem_free = sym2<decltype(d->mem_free)>(lib, "cuMemFree_v2", "cuMemFree");
    d->copy_htod = sym2<decltype(d->copy_htod)>(lib, "cuMemcpyHtoD_v2", "cuMemcpyHtoD");
    d->copy_dtoh = sym2<decltype(d->copy_dtoh)>(lib, "cuMemcpyDtoH_v2", "cuMemcpyDtoH");
    d->launch = sym<decltype(d->launch)>(lib, "cuLaunchKernel");
    return d->init != nullptr && d->device_count != nullptr && d->module_load != nullptr &&
           d->module_function != nullptr && d->mem_alloc != nullptr && d->launch != nullptr;
}

bool load_nvrtc(Compiler* c) {
    c->lib = open_first({"libnvrtc.so.12", "libnvrtc.so.11", "libnvrtc.so", "/usr/local/cuda/lib64/libnvrtc.so",
                         "nvrtc64_120_0.dll"});
    if (c->lib == nullptr) return false;
    void* lib = c->lib;
    c->create = sym<decltype(c->create)>(lib, "nvrtcCreateProgram");
    c->compile = sym<decltype(c->compile)>(lib, "nvrtcCompileProgram");
    c->log_size = sym<decltype(c->log_size)>(lib, "nvrtcGetProgramLogSize");
    c->log = sym<decltype(c->log)>(lib, "nvrtcGetProgramLog");
    c->code_size = sym<decltype(c->code_size)>(lib, "nvrtcGetPTXSize");
    c->code = sym<decltype(c->code)>(lib, "nvrtcGetPTX");
    c->destroy = sym<decltype(c->destroy)>(lib, "nvrtcDestroyProgram");
    return c->create != nullptr && c->compile != nullptr && c->code_size != nullptr && c->code != nullptr;
}

bool load_hip_runtime(Driver* d) {
    d->lib = open_first({"libamdhip64.so.6", "libamdhip64.so.5", "libamdhip64.so.4", "libamdhip64.so"});
    if (d->lib == nullptr) return false;
    void* lib = d->lib;
    d->init = sym<decltype(d->init)>(lib, "hipInit");
    d->device_count = sym<decltype(d->device_count)>(lib, "hipGetDeviceCount");
    d->device_name = sym<decltype(d->device_name)>(lib, "hipDeviceGetName");
    d->driver_version = sym<decltype(d->driver_version)>(lib, "hipRuntimeGetVersion");
    d->set_device = sym<decltype(d->set_device)>(lib, "hipSetDevice");
    d->synchronize = sym<decltype(d->synchronize)>(lib, "hipDeviceSynchronize");
    d->module_load = sym<decltype(d->module_load)>(lib, "hipModuleLoadData");
    d->module_unload = sym<decltype(d->module_unload)>(lib, "hipModuleUnload");
    d->module_function = sym<decltype(d->module_function)>(lib, "hipModuleGetFunction");
    d->mem_alloc = sym<decltype(d->mem_alloc)>(lib, "hipMalloc");
    d->mem_free = sym<decltype(d->mem_free)>(lib, "hipFree");
    d->copy_htod = sym<decltype(d->copy_htod)>(lib, "hipMemcpyHtoD");
    d->copy_dtoh = sym<decltype(d->copy_dtoh)>(lib, "hipMemcpyDtoH");
    d->launch = sym<decltype(d->launch)>(lib, "hipModuleLaunchKernel");
    // hipDeviceProp_t changes between ROCm releases, so it is only used to find
    // the gfx target by scanning, never field by field.
    d->device_properties = sym<decltype(d->device_properties)>(lib, "hipGetDevicePropertiesR0600");
    if (d->device_properties == nullptr) {
        d->device_properties = sym<decltype(d->device_properties)>(lib, "hipGetDeviceProperties");
    }
    return d->init != nullptr && d->device_count != nullptr && d->module_load != nullptr &&
           d->module_function != nullptr && d->mem_alloc != nullptr && d->launch != nullptr;
}

bool load_hiprtc(Compiler* c) {
    c->lib = open_first({"libhiprtc.so.6", "libhiprtc.so.5", "libhiprtc.so.4", "libhiprtc.so"});
    if (c->lib == nullptr) return false;
    void* lib = c->lib;
    c->create = sym<decltype(c->create)>(lib, "hiprtcCreateProgram");
    c->compile = sym<decltype(c->compile)>(lib, "hiprtcCompileProgram");
    c->log_size = sym<decltype(c->log_size)>(lib, "hiprtcGetProgramLogSize");
    c->log = sym<decltype(c->log)>(lib, "hiprtcGetProgramLog");
    c->code_size = sym<decltype(c->code_size)>(lib, "hiprtcGetCodeSize");
    c->code = sym<decltype(c->code)>(lib, "hiprtcGetCode");
    c->destroy = sym<decltype(c->destroy)>(lib, "hiprtcDestroyProgram");
    return c->create != nullptr && c->compile != nullptr && c->code_size != nullptr && c->code != nullptr;
}

std::string compiler_log(Compiler& c, void* program) {
    std::size_t n = 0;
    if (c.log_size == nullptr || c.log_size(program, &n) != 0 || n == 0) return "";
    std::vector<char> text(n + 1, 0);
    if (c.log(program, text.data()) != 0) return "";
    std::string out(text.data());
    while (!out.empty() && (out.back() == '\n' || out.back() == ' ')) out.pop_back();
    return out;
}

// Compiles gpu_kernels.inc for this device and resolves the entry points.
bool build_kernels(Device& dev, std::string* error) {
    Compiler& c = dev.rtc;
    void* program = nullptr;
    if (c.create(&program, kKernelSource, "vic_kernels.cu", 0, nullptr, nullptr) != 0 || program == nullptr) {
        *error = "cannot create the kernel program";
        return false;
    }
    std::vector<const char*> options = {"--std=c++14"};
    if (!dev.arch.empty()) options.push_back(dev.arch.c_str());
    if (c.compile(program, static_cast<int>(options.size()), options.data()) != 0) {
        const std::string log = compiler_log(c, program);
        c.destroy(&program);
        *error = "kernel compile failed" + (log.empty() ? std::string() : ": " + log);
        return false;
    }
    std::size_t size = 0;
    if (c.code_size(program, &size) != 0 || size == 0) {
        c.destroy(&program);
        *error = "the compiler produced no code";
        return false;
    }
    std::vector<char> code(size + 1, 0);
    if (c.code(program, code.data()) != 0) {
        c.destroy(&program);
        *error = "cannot read the compiled code";
        return false;
    }
    c.destroy(&program);
    if (dev.drv.module_load(&dev.module, code.data()) != 0 || dev.module == nullptr) {
        *error = "the driver rejected the compiled module";
        return false;
    }
    const std::pair<const char*, void**> entries[] = {
        {"vic_gemv_q4", &dev.fns.q4},      {"vic_gemv_q8", &dev.fns.q8},      {"vic_gemv_f32", &dev.fns.f32},
        {"vic_gemm_q4", &dev.fns.gemm_q4}, {"vic_gemm_q8", &dev.fns.gemm_q8}, {"vic_gemm_f32", &dev.fns.gemm_f32},
    };
    for (const auto& entry : entries) {
        if (dev.drv.module_function(entry.second, dev.module, entry.first) != 0 || *entry.second == nullptr) {
            *error = std::string("entry point missing: ") + entry.first;
            return false;
        }
    }
    return true;
}

// ----------------------------------------------------------------- device

bool bind_context(Device& dev) {
    if (dev.cuda) {
        return dev.drv.ctx_set_current == nullptr || dev.drv.ctx_set_current(dev.context) == 0;
    }
    return dev.drv.set_device == nullptr || dev.drv.set_device(dev.index) == 0;
}

void* scratch(Device& dev, void** slot, std::size_t* capacity, std::size_t bytes) {
    if (*capacity >= bytes) return *slot;
    if (*slot != nullptr) dev.drv.mem_free(*slot);
    void* ptr = nullptr;
    if (dev.drv.mem_alloc(&ptr, bytes) != 0 || ptr == nullptr) {
        *slot = nullptr;
        *capacity = 0;
        dev.dead.store(true);
        return nullptr;
    }
    *slot = ptr;
    *capacity = bytes;
    return ptr;
}

// Resident buffer for `data`, keyed by the host address it came from. A reused
// address with different bytes behind it is re-uploaded (gpu_cache.hpp).
void* upload(Device& dev, const void* key, std::size_t host_bytes, std::uint64_t fp, const void* data,
             std::size_t bytes) {
    auto it = dev.resident.find(key);
    if (it != dev.resident.end()) {
        if (it->second.bytes == bytes && it->second.host_bytes == host_bytes && it->second.fp == fp) {
            return it->second.ptr;
        }
        dev.drv.mem_free(it->second.ptr);
        dev.resident_bytes -= it->second.bytes;
        dev.resident.erase(it);
    }
    void* ptr = nullptr;
    if (dev.drv.mem_alloc(&ptr, bytes) != 0 || ptr == nullptr) {
        dev.dead.store(true);
        return nullptr;
    }
    if (dev.drv.copy_htod(ptr, data, bytes) != 0) {
        dev.drv.mem_free(ptr);
        dev.dead.store(true);
        return nullptr;
    }
    dev.resident.emplace(key, Device::Resident{ptr, host_bytes, bytes, fp});
    dev.resident_bytes += bytes;
    return ptr;
}

void* resident_weights(Device& dev, const void* data, std::size_t bytes) {
    return upload(dev, data, bytes, gpu_cache::fingerprint(data, bytes), data, bytes);
}

// The file stores half scales and the kernels take float, so they are converted
// once per tensor and then kept on the device.
void* resident_scales(Device& dev, const std::uint16_t* scales, std::size_t count) {
    const std::size_t host_bytes = count * sizeof(std::uint16_t);
    const std::uint64_t fp = gpu_cache::fingerprint(scales, host_bytes);
    auto it = dev.resident.find(scales);
    if (it != dev.resident.end() && it->second.bytes == count * sizeof(float) &&
        it->second.host_bytes == host_bytes && it->second.fp == fp) {
        return it->second.ptr;
    }
    std::vector<float> converted(count);
    for (std::size_t i = 0; i < count; ++i) converted[i] = half_to_float(scales[i]);
    return upload(dev, scales, host_bytes, fp, converted.data(), count * sizeof(float));
}

bool launch(Device& dev, void* fn, int out_dim, void** args) {
    const int warps = static_cast<int>(kGpuWarpsPerBlock);
    const unsigned grid = static_cast<unsigned>((out_dim + warps - 1) / warps);
    const unsigned block = 32u * kGpuWarpsPerBlock;
    if (dev.drv.launch(fn, grid, 1, 1, block, 1, 1, 0, nullptr, args, nullptr) != 0) {
        dev.dead.store(true);
        return false;
    }
    if (dev.drv.synchronize != nullptr && dev.drv.synchronize() != 0) {
        dev.dead.store(true);
        return false;
    }
    return true;
}

bool quantised(Device& dev, void* fn, const void* q, std::size_t q_bytes, const std::uint16_t* scales, int out_dim,
               int in_dim, const float* x, float* y, int tokens, int group, int ldy) {
    if (!dev.ready || dev.dead.load(std::memory_order_relaxed)) return false;
    if (out_dim <= 0 || in_dim <= 0 || tokens <= 0 || group <= 0 || in_dim % group != 0) return false;
    std::lock_guard<std::mutex> lock(dev.mu);
    if (!bind_context(dev)) return false;
    void* qdev = resident_weights(dev, q, q_bytes);
    void* sdev = resident_scales(dev, scales, static_cast<std::size_t>(out_dim) * (in_dim / group));
    if (qdev == nullptr || sdev == nullptr) return false;
    const std::size_t x_bytes = static_cast<std::size_t>(tokens) * in_dim * sizeof(float);
    const std::size_t y_bytes = static_cast<std::size_t>(tokens) * ldy * sizeof(float);
    void* xdev = scratch(dev, &dev.scratch_x, &dev.scratch_x_bytes, x_bytes);
    void* ydev = scratch(dev, &dev.scratch_y, &dev.scratch_y_bytes, y_bytes);
    if (xdev == nullptr || ydev == nullptr) return false;
    if (dev.drv.copy_htod(xdev, x, x_bytes) != 0) return false;
    if (tokens == 1) {
        void* args[] = {&qdev, &sdev, &xdev, &ydev, &out_dim, &in_dim, &group};
        if (!launch(dev, fn, out_dim, args)) return false;
    } else {
        void* args[] = {&qdev, &sdev, &xdev, &ydev, &out_dim, &in_dim, &tokens, &group, &ldy};
        if (!launch(dev, fn, out_dim, args)) return false;
    }
    return dev.drv.copy_dtoh(y, ydev, y_bytes) == 0;
}

bool dense(Device& dev, void* fn, const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens,
           int ldy) {
    if (!dev.ready || dev.dead.load(std::memory_order_relaxed)) return false;
    if (out_dim <= 0 || in_dim <= 0 || tokens <= 0) return false;
    std::lock_guard<std::mutex> lock(dev.mu);
    if (!bind_context(dev)) return false;
    void* wdev = resident_weights(dev, w, static_cast<std::size_t>(out_dim) * in_dim * sizeof(float));
    if (wdev == nullptr) return false;
    const std::size_t x_bytes = static_cast<std::size_t>(tokens) * in_dim * sizeof(float);
    const std::size_t y_bytes = static_cast<std::size_t>(tokens) * ldy * sizeof(float);
    void* xdev = scratch(dev, &dev.scratch_x, &dev.scratch_x_bytes, x_bytes);
    void* ydev = scratch(dev, &dev.scratch_y, &dev.scratch_y_bytes, y_bytes);
    if (xdev == nullptr || ydev == nullptr) return false;
    if (dev.drv.copy_htod(xdev, x, x_bytes) != 0) return false;
    if (tokens == 1) {
        void* args[] = {&wdev, &xdev, &ydev, &out_dim, &in_dim};
        if (!launch(dev, fn, out_dim, args)) return false;
    } else {
        void* args[] = {&wdev, &xdev, &ydev, &out_dim, &in_dim, &tokens, &ldy};
        if (!launch(dev, fn, out_dim, args)) return false;
    }
    return dev.drv.copy_dtoh(y, ydev, y_bytes) == 0;
}

void forget(Device& dev, const void* begin, std::size_t bytes) {
    if (!dev.ready) return;
    std::lock_guard<std::mutex> lock(dev.mu);
    if (!bind_context(dev)) return;
    for (auto it = dev.resident.begin(); it != dev.resident.end();) {
        if (gpu_cache::overlaps(it->first, it->second.host_bytes, begin, bytes)) {
            dev.drv.mem_free(it->second.ptr);
            dev.resident_bytes -= it->second.bytes;
            it = dev.resident.erase(it);
        } else {
            ++it;
        }
    }
}

// --------------------------------------------------------------- init/probe

GpuProbe probe_cuda() {
    GpuProbe p;
    Driver d;
    if (!load_cuda_driver(&d)) {
        p.reason = "no CUDA driver (libcuda.so.1 not found)";
        return p;
    }
    p.library = true;
    int version = 0;
    if (d.driver_version != nullptr && d.driver_version(&version) == 0 && version > 0) {
        p.version = "CUDA " + std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
    }
    int count = 0;
    if (d.init(0) != 0 || d.device_count(&count) != 0 || count == 0) {
        p.reason = "no CUDA device (cuInit or cuDeviceGetCount failed)";
        plat::close_library(d.lib);
        return p;
    }
    char name[256] = {0};
    if (d.device_name != nullptr) d.device_name(name, sizeof(name), 0);
    p.device = true;
    p.name = name;
    plat::close_library(d.lib);
    return p;
}

GpuProbe probe_hip() {
    GpuProbe p;
    Driver d;
    if (!load_hip_runtime(&d)) {
        p.reason = "no ROCm runtime (libamdhip64.so not found)";
        return p;
    }
    p.library = true;
    int version = 0;
    if (d.driver_version != nullptr && d.driver_version(&version) == 0 && version > 0) {
        p.version = "ROCm " + std::to_string(version / 10000) + "." + std::to_string((version % 10000) / 100);
    }
    int count = 0;
    if (d.init(0) != 0 || d.device_count(&count) != 0 || count == 0) {
        p.reason = "no ROCm device (hipInit or hipGetDeviceCount failed)";
        plat::close_library(d.lib);
        return p;
    }
    char name[256] = {0};
    if (d.device_name != nullptr) d.device_name(name, sizeof(name), 0);
    p.device = true;
    p.name = name;
    plat::close_library(d.lib);
    return p;
}

// hipDeviceProp_t changes between ROCm releases, so the gfx target is taken by
// scanning the filled buffer instead of depending on its layout.
std::string hip_arch(Driver& d, int index) {
    if (d.device_properties == nullptr) return "";
    std::vector<unsigned char> props(8192, 0);
    if (d.device_properties(props.data(), index) != 0) return "";
    for (std::size_t i = 0; i + 4 < props.size(); ++i) {
        if (props[i] != 'g' || props[i + 1] != 'f' || props[i + 2] != 'x') continue;
        if (props[i + 3] < '0' || props[i + 3] > '9') continue;
        std::string arch;
        for (std::size_t j = i; j < props.size(); ++j) {
            const unsigned char ch = props[j];
            const bool ok = (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'z') || ch == ':';
            if (!ok) break;
            arch.push_back(static_cast<char>(ch));
        }
        if (arch.size() > 3) return arch;
    }
    return "";
}

bool init_cuda(Device& dev, std::string* device, std::string* reason) {
    if (!load_cuda_driver(&dev.drv)) {
        *reason = "libcuda.so.1 not found";
        return false;
    }
    if (dev.drv.init(0) != 0) {
        *reason = "cuInit failed (no kernel driver loaded)";
        return false;
    }
    int count = 0;
    if (dev.drv.device_count(&count) != 0 || count == 0) {
        *reason = "no CUDA device";
        return false;
    }
    char name[256] = {0};
    if (dev.drv.device_name != nullptr) dev.drv.device_name(name, sizeof(name), dev.index);
    dev.name = name;
    if (dev.drv.ctx_create == nullptr || dev.drv.ctx_create(&dev.context, 0, dev.index) != 0 ||
        dev.context == nullptr) {
        *reason = "context creation failed";
        return false;
    }
    int major = 0, minor = 0;
    if (dev.drv.device_attribute != nullptr) {
        dev.drv.device_attribute(&major, 75 /* compute capability major */, dev.index);
        dev.drv.device_attribute(&minor, 76 /* compute capability minor */, dev.index);
    }
    if (major > 0) {
        dev.arch = "--gpu-architecture=sm_" + std::to_string(major) + std::to_string(minor);
    } else {
        // PTX for an older virtual architecture still runs on newer devices.
        dev.arch = "--gpu-architecture=compute_52";
    }
    if (!load_nvrtc(&dev.rtc)) {
        *reason = "libnvrtc not found (install the CUDA toolkit, or set VIC_AX_GPU=opencl)";
        return false;
    }
    if (!build_kernels(dev, reason)) return false;
    if (device != nullptr) *device = dev.name;
    return true;
}

bool init_hip(Device& dev, std::string* device, std::string* reason) {
    if (!load_hip_runtime(&dev.drv)) {
        *reason = "libamdhip64.so not found";
        return false;
    }
    if (dev.drv.init(0) != 0) {
        *reason = "hipInit failed (no kernel driver loaded)";
        return false;
    }
    int count = 0;
    if (dev.drv.device_count(&count) != 0 || count == 0) {
        *reason = "no ROCm device";
        return false;
    }
    if (dev.drv.set_device != nullptr && dev.drv.set_device(dev.index) != 0) {
        *reason = "hipSetDevice failed";
        return false;
    }
    char name[256] = {0};
    if (dev.drv.device_name != nullptr) dev.drv.device_name(name, sizeof(name), dev.index);
    dev.name = name;
    const std::string arch = hip_arch(dev.drv, dev.index);
    if (!arch.empty()) dev.arch = "--offload-arch=" + arch;
    if (!load_hiprtc(&dev.rtc)) {
        *reason = "libhiprtc not found (install rocm-llvm)";
        return false;
    }
    if (!build_kernels(dev, reason)) return false;
    if (device != nullptr) *device = dev.name;
    return true;
}

}  // namespace

// ------------------------------------------------------------------ public

GpuProbe cuda_probe() {
    return probe_cuda();
}

GpuProbe hip_probe() {
    return probe_hip();
}

bool cuda_init(std::string* device, std::string* reason) {
    Device& dev = cuda_state();
    dev.cuda = true;
    if (dev.ready) {
        if (device != nullptr) *device = dev.name;
        return true;
    }
    if (!init_cuda(dev, device, reason)) return false;
    dev.ready = true;
    return true;
}

bool hip_init(std::string* device, std::string* reason) {
    Device& dev = hip_state();
    dev.cuda = false;
    if (dev.ready) {
        if (device != nullptr) *device = dev.name;
        return true;
    }
    if (!init_hip(dev, device, reason)) return false;
    dev.ready = true;
    return true;
}

bool cuda_gemv_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                  int in_dim, int group) {
    Device& dev = cuda_state();
    return quantised(dev, dev.fns.q4, q, static_cast<std::size_t>(out_dim) * (in_dim / 2), scales, out_dim, in_dim, x,
                     y, 1, group, out_dim);
}

bool cuda_gemv_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                  int in_dim, int group) {
    Device& dev = cuda_state();
    return quantised(dev, dev.fns.q8, q, static_cast<std::size_t>(out_dim) * in_dim, scales, out_dim, in_dim, x, y, 1,
                     group, out_dim);
}

bool cuda_gemv_f32(const float* w, const float* x, float* y, int out_dim, int in_dim) {
    Device& dev = cuda_state();
    return dense(dev, dev.fns.f32, w, x, y, out_dim, in_dim, 1, out_dim);
}

bool cuda_gemm_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                  int in_dim, int tokens, int group, int ldy) {
    Device& dev = cuda_state();
    return quantised(dev, dev.fns.gemm_q4, q, static_cast<std::size_t>(out_dim) * (in_dim / 2), scales, out_dim,
                     in_dim, x, y, tokens, group, ldy);
}

bool cuda_gemm_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
                  int in_dim, int tokens, int group, int ldy) {
    Device& dev = cuda_state();
    return quantised(dev, dev.fns.gemm_q8, q, static_cast<std::size_t>(out_dim) * in_dim, scales, out_dim, in_dim, x,
                     y, tokens, group, ldy);
}

void cuda_forget(const void* begin, std::size_t bytes) {
    forget(cuda_state(), begin, bytes);
}

bool hip_gemv_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim, int in_dim,
                 int group) {
    Device& dev = hip_state();
    return quantised(dev, dev.fns.q4, q, static_cast<std::size_t>(out_dim) * (in_dim / 2), scales, out_dim, in_dim, x,
                     y, 1, group, out_dim);
}

bool hip_gemv_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim, int in_dim,
                 int group) {
    Device& dev = hip_state();
    return quantised(dev, dev.fns.q8, q, static_cast<std::size_t>(out_dim) * in_dim, scales, out_dim, in_dim, x, y, 1,
                     group, out_dim);
}

bool hip_gemv_f32(const float* w, const float* x, float* y, int out_dim, int in_dim) {
    Device& dev = hip_state();
    return dense(dev, dev.fns.f32, w, x, y, out_dim, in_dim, 1, out_dim);
}

bool hip_gemm_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim, int in_dim,
                 int tokens, int group, int ldy) {
    Device& dev = hip_state();
    return quantised(dev, dev.fns.gemm_q4, q, static_cast<std::size_t>(out_dim) * (in_dim / 2), scales, out_dim,
                     in_dim, x, y, tokens, group, ldy);
}

bool hip_gemm_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim, int in_dim,
                 int tokens, int group, int ldy) {
    Device& dev = hip_state();
    return quantised(dev, dev.fns.gemm_q8, q, static_cast<std::size_t>(out_dim) * in_dim, scales, out_dim, in_dim, x,
                     y, tokens, group, ldy);
}

void hip_forget(const void* begin, std::size_t bytes) {
    forget(hip_state(), begin, bytes);
}

}  // namespace vic::ax
