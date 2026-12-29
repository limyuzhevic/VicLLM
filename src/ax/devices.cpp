// Device probing and the fp32 offload path. See devices.hpp for the contract.
#include "ax/devices.hpp"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <vector>

#include "ax/ax.hpp"
#include "plat.hpp"

namespace vic::ax {
namespace {

void* open_first(std::initializer_list<const char*> names) {
    for (const char* name : names) {
        if (void* lib = plat::open_library(name)) return lib;
    }
    return nullptr;
}

template <typename T>
T sym(void* lib, const char* name) {
    if (lib == nullptr) return nullptr;
    return reinterpret_cast<T>(plat::library_symbol(lib, name));
}

// ml_dtypes-less float16 helpers are not needed here: everything the offload
// path touches is fp32 already.

// ------------------------------------------------------------------- CUDA
struct CudaApi {
    void* driver = nullptr;
    void* blas = nullptr;
    int (*cuInit)(unsigned) = nullptr;
    int (*cuDriverGetVersion)(int*) = nullptr;
    int (*cuDeviceGetCount)(int*) = nullptr;
    int (*cuDeviceGetName)(char*, int, int) = nullptr;
    int (*cuDeviceTotalMem)(std::size_t*, int) = nullptr;
    int (*cuMemAlloc)(void**, std::size_t) = nullptr;
    int (*cuMemFree)(void*) = nullptr;
    int (*cuMemcpyHtoD)(void*, const void*, std::size_t) = nullptr;
    int (*cuMemcpyDtoH)(void*, const void*, std::size_t) = nullptr;
    int (*cublasCreate)(void**) = nullptr;
    int (*cublasDestroy)(void*) = nullptr;
    int (*cublasSgemv)(void*, int, int, int, const float*, const void*, int, const float*, int, const float*, float*,
                       int) = nullptr;
    int (*cublasSgemm)(void*, int, int, int, int, int, const float*, const void*, int, const void*, int, const float*,
                       float*, int) = nullptr;

    bool load(int device_index, std::string* note);
    void unload();
    bool ready() const { return driver != nullptr && blas != nullptr && cublasCreate != nullptr; }
};

bool CudaApi::load(int device_index, std::string* note) {
    driver = open_first({"libcuda.so.1", "libcuda.so", "/usr/local/cuda/lib64/libcuda.so"});
    if (driver == nullptr) {
        if (note != nullptr) *note = "no CUDA driver (libcuda.so.1 not found)";
        return false;
    }
    cuInit = sym<decltype(cuInit)>(driver, "cuInit");
    cuDriverGetVersion = sym<decltype(cuDriverGetVersion)>(driver, "cuDriverGetVersion");
    cuDeviceGetCount = sym<decltype(cuDeviceGetCount)>(driver, "cuDeviceGetCount");
    cuDeviceGetName = sym<decltype(cuDeviceGetName)>(driver, "cuDeviceGetName");
    cuDeviceTotalMem = sym<decltype(cuDeviceTotalMem)>(driver, "cuDeviceTotalMem_v2");
    cuMemAlloc = sym<decltype(cuMemAlloc)>(driver, "cuMemAlloc_v2");
    cuMemFree = sym<decltype(cuMemFree)>(driver, "cuMemFree_v2");
    cuMemcpyHtoD = sym<decltype(cuMemcpyHtoD)>(driver, "cuMemcpyHtoD_v2");
    cuMemcpyDtoH = sym<decltype(cuMemcpyDtoH)>(driver, "cuMemcpyDtoH_v2");
    if (cuInit == nullptr || cuDeviceGetCount == nullptr || cuMemAlloc == nullptr) {
        if (note != nullptr) *note = "CUDA driver is missing the entry points VicLLM needs";
        return false;
    }
    int count = 0;
    if (cuInit(0) != 0 || cuDeviceGetCount(&count) != 0 || count <= device_index) {
        if (note != nullptr) *note = "no CUDA device at index " + std::to_string(device_index);
        return false;
    }
    blas = open_first({"libcublas.so.12", "libcublas.so.11", "libcublas.so",
                       "/usr/local/cuda/lib64/libcublas.so"});
    if (blas != nullptr) {
        // cuBLAS 12 exposes versioned names only in some builds; try both.
        cublasCreate = sym<decltype(cublasCreate)>(blas, "cublasCreate_v2");
        if (cublasCreate == nullptr) cublasCreate = sym<decltype(cublasCreate)>(blas, "cublasCreate");
        cublasDestroy = sym<decltype(cublasDestroy)>(blas, "cublasDestroy_v2");
        if (cublasDestroy == nullptr) cublasDestroy = sym<decltype(cublasDestroy)>(blas, "cublasDestroy");
        cublasSgemv = sym<decltype(cublasSgemv)>(blas, "cublasSgemv_v2");
        if (cublasSgemv == nullptr) cublasSgemv = sym<decltype(cublasSgemv)>(blas, "cublasSgemv");
        cublasSgemm = sym<decltype(cublasSgemm)>(blas, "cublasSgemm_v2");
        if (cublasSgemm == nullptr) cublasSgemm = sym<decltype(cublasSgemm)>(blas, "cublasSgemm");
    }
    if (note != nullptr && !ready()) *note = "driver found, but cuBLAS is missing so no kernels are available";
    return ready();
}

void CudaApi::unload() {
    if (blas != nullptr) plat::close_library(blas);
    if (driver != nullptr) plat::close_library(driver);
    *this = CudaApi{};
}

// ------------------------------------------------------------------- ROCm
struct RocmApi {
    void* runtime = nullptr;
    void* blas = nullptr;
    int (*hipInit)(unsigned) = nullptr;
    int (*hipGetDeviceCount)(int*) = nullptr;
    int (*hipSetDevice)(int) = nullptr;
    int (*hipMalloc)(void**, std::size_t) = nullptr;
    int (*hipFree)(void*) = nullptr;
    int (*hipMemcpyHtoD)(void*, const void*, std::size_t) = nullptr;
    int (*hipMemcpyDtoH)(void*, const void*, std::size_t) = nullptr;
    int (*hipblasCreate)(void**) = nullptr;
    int (*hipblasDestroy)(void*) = nullptr;
    int (*hipblasSgemv)(void*, int, int, int, const float*, const void*, int, const float*, int, const float*, float*,
                        int) = nullptr;
    int (*hipblasSgemm)(void*, int, int, int, int, int, const float*, const void*, int, const void*, int, const float*,
                        float*, int) = nullptr;

    bool load(int device_index, std::string* note);
    void unload();
    bool ready() const { return runtime != nullptr && blas != nullptr && hipblasCreate != nullptr; }
};

bool RocmApi::load(int device_index, std::string* note) {
    runtime = open_first({"libamdhip64.so.6", "libamdhip64.so.5", "libamdhip64.so.4", "libamdhip64.so"});
    if (runtime == nullptr) {
        if (note != nullptr) *note = "no ROCm runtime (libamdhip64.so not found)";
        return false;
    }
    hipInit = sym<decltype(hipInit)>(runtime, "hipInit");
    hipGetDeviceCount = sym<decltype(hipGetDeviceCount)>(runtime, "hipGetDeviceCount");
    hipSetDevice = sym<decltype(hipSetDevice)>(runtime, "hipSetDevice");
    hipMalloc = sym<decltype(hipMalloc)>(runtime, "hipMalloc");
    hipFree = sym<decltype(hipFree)>(runtime, "hipFree");
    hipMemcpyHtoD = sym<decltype(hipMemcpyHtoD)>(runtime, "hipMemcpyHtoD");
    hipMemcpyDtoH = sym<decltype(hipMemcpyDtoH)>(runtime, "hipMemcpyDtoH");
    int count = 0;
    if (hipInit == nullptr || hipGetDeviceCount == nullptr || (hipInit(0) != 0) ||
        hipGetDeviceCount(&count) != 0 || count <= device_index) {
        if (note != nullptr) *note = "no ROCm device at index " + std::to_string(device_index);
        return false;
    }
    if (hipSetDevice != nullptr) hipSetDevice(device_index);
    blas = open_first({"libhipblas.so.2", "libhipblas.so.1", "libhipblas.so"});
    if (blas != nullptr) {
        hipblasCreate = sym<decltype(hipblasCreate)>(blas, "hipblasCreate");
        hipblasDestroy = sym<decltype(hipblasDestroy)>(blas, "hipblasDestroy");
        hipblasSgemv = sym<decltype(hipblasSgemv)>(blas, "hipblasSgemv");
        hipblasSgemm = sym<decltype(hipblasSgemm)>(blas, "hipblasSgemm");
    }
    if (note != nullptr && !ready()) *note = "runtime found, but hipBLAS is missing so no kernels are available";
    return ready();
}

void RocmApi::unload() {
    if (blas != nullptr) plat::close_library(blas);
    if (runtime != nullptr) plat::close_library(runtime);
    *this = RocmApi{};
}

// ------------------------------------------------------------- CBLAS family
// OpenBLAS / MKL / Accelerate all expose the reference CBLAS entry points, so
// one set of function pointers serves every CPU BLAS.
struct BlasApi {
    void* lib = nullptr;
    void (*sgemv)(int, int, int, int, float, const float*, int, const float*, int, float, float*, int) = nullptr;
    void (*sgemm)(int, int, int, int, int, int, float, const float*, int, const float*, int, float, float*,
                  int) = nullptr;
    std::string name;
    bool load();
    void unload() {
        if (lib != nullptr) plat::close_library(lib);
        *this = BlasApi{};
    }
};

bool BlasApi::load() {
    struct Candidate {
        const char* path;
        const char* name;
    };
    const Candidate candidates[] = {
        {"libopenblas.so.0", "OpenBLAS"}, {"libopenblas.so", "OpenBLAS"},
        {"libmkl_rt.so.2", "MKL"},        {"libmkl_rt.so", "MKL"},
        {"libblis.so.4", "BLIS"},         {"libblis.so.3", "BLIS"},
        {"libatlas.so.3", "ATLAS"},       {"libcblas.so.3", "CBLAS"},
        {"/System/Library/Frameworks/Accelerate.framework/Accelerate", "Accelerate"},
        {"libAccelerate.so", "Accelerate"},
    };
    // Vendor BLAS sizes its pool from the host's CPU count, not from what this
    // process may use: in a two-core container OpenBLAS starts four spinning
    // threads, exhausts the cfs quota and turns 60 us GEMVs into 1-4 ms ones
    // (29 tok/s instead of 337 on the f16 demo). Every library here reads its
    // thread count from the environment when it initialises, so set that first,
    // leaving anything the user chose alone.
    for (const char* var : {"OPENBLAS_NUM_THREADS", "GOTO_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS",
                            "VECLIB_MAXIMUM_THREADS"}) {
        if (std::getenv(var) == nullptr) plat::set_env(var, std::to_string(threads()));
    }
    // A shim can be injected explicitly, which is how the tests drive this path
    // on a machine without a vendor BLAS.
    if (const char* override_path = std::getenv("VIC_BLAS_LIB"); override_path != nullptr && *override_path != '\0') {
        lib = plat::open_library(override_path);
        name = "external shim";
        if (lib == nullptr) return false;
    }
    for (const Candidate& candidate : candidates) {
        if (lib != nullptr) break;
        lib = plat::open_library(candidate.path);
        if (lib != nullptr) name = candidate.name;
    }
    if (lib == nullptr) return false;
    // MKL without the cblas prefix still exports cblas_*; try both spellings.
    sgemv = sym<decltype(sgemv)>(lib, "cblas_sgemv");
    if (sgemv == nullptr) sgemv = sym<decltype(sgemv)>(lib, "cblas_sgemv64_");
    sgemm = sym<decltype(sgemm)>(lib, "cblas_sgemm");
    if (sgemm == nullptr) sgemm = sym<decltype(sgemm)>(lib, "cblas_sgemm64_");
    if (sgemv == nullptr || sgemm == nullptr) {
        plat::close_library(lib);
        *this = BlasApi{};
        return false;
    }
    // Belt and braces for a library that was already loaded by someone else.
    if (void* setter = plat::library_symbol(lib, "openblas_set_num_threads64_"); setter != nullptr) {
        reinterpret_cast<void (*)(long long)>(setter)(static_cast<long long>(threads()));
    } else if (void* setter = plat::library_symbol(lib, "openblas_set_num_threads"); setter != nullptr) {
        reinterpret_cast<void (*)(int)>(setter)(threads());
    }
    return true;
}

constexpr int kCblasRowMajor = 101;
constexpr int kCblasNoTrans = 111;
constexpr int kCblasTrans = 112;

// ----------------------------------------------------------------- Vulkan
// Only the first few fields of VkPhysicalDeviceProperties are read, so the
// struct is passed as a zeroed buffer instead of pulling in the headers.
struct VulkanProbe {
    void* lib = nullptr;
    int (*vkCreateInstance)(const void*, const void*, void**) = nullptr;
    void (*vkDestroyInstance)(void*, const void*) = nullptr;
    int (*vkEnumeratePhysicalDevices)(void*, unsigned*, void**) = nullptr;
    void (*vkGetPhysicalDeviceProperties)(void*, void*) = nullptr;
    int (*vkEnumerateInstanceExtensionProperties)(const char*, unsigned*, void*) = nullptr;
    bool probe(std::string* device, std::string* version, unsigned* device_count);
    void close() {
        if (lib != nullptr) plat::close_library(lib);
        lib = nullptr;
    }
};

bool VulkanProbe::probe(std::string* device, std::string* version, unsigned* device_count) {
    lib = open_first({"libvulkan.so.1", "libvulkan.so", "/usr/lib/libvulkan.dylib"});
    if (lib == nullptr) return false;
    vkCreateInstance = sym<decltype(vkCreateInstance)>(lib, "vkCreateInstance");
    vkDestroyInstance = sym<decltype(vkDestroyInstance)>(lib, "vkDestroyInstance");
    vkEnumeratePhysicalDevices = sym<decltype(vkEnumeratePhysicalDevices)>(lib, "vkEnumeratePhysicalDevices");
    vkGetPhysicalDeviceProperties =
        sym<decltype(vkGetPhysicalDeviceProperties)>(lib, "vkGetPhysicalDeviceProperties");
    if (vkCreateInstance == nullptr || vkEnumeratePhysicalDevices == nullptr ||
        vkGetPhysicalDeviceProperties == nullptr) {
        return false;
    }
    // VkApplicationInfo + VkInstanceCreateInfo, laid out by hand (API 1.1).
    struct AppInfo {
        int sType = 0;
        const void* pNext = nullptr;
        const char* app = "vic";
        std::uint32_t app_version = 1;
        const char* engine = "vic";
        std::uint32_t engine_version = 1;
        std::uint32_t api_version = (1u << 22) | (1u << 12);  // 1.1.0
    } app;
    struct InstanceInfo {
        int sType = 1;
        const void* pNext = nullptr;
        std::uint32_t flags = 0;
        const AppInfo* app_info = nullptr;
        std::uint32_t layer_count = 0;
        const char* const* layers = nullptr;
        std::uint32_t extension_count = 0;
        const char* const* extensions = nullptr;
    } info;
    info.app_info = &app;
    void* instance = nullptr;
    if (vkCreateInstance(&info, nullptr, &instance) != 0 || instance == nullptr) {
        if (device_count != nullptr) *device_count = 0;
        return true;  // loader present, but no driver accepted the instance
    }
    unsigned count = 0;
    if (vkEnumeratePhysicalDevices(instance, &count, nullptr) != 0 || count == 0) {
        if (vkDestroyInstance != nullptr) vkDestroyInstance(instance, nullptr);
        *device_count = 0;
        return true;  // loader present, no ICD installed
    }
    std::vector<void*> list(count, nullptr);
    if (vkEnumeratePhysicalDevices(instance, &count, list.data()) != 0) {
        if (vkDestroyInstance != nullptr) vkDestroyInstance(instance, nullptr);
        return false;
    }
    alignas(8) unsigned char props[4096] = {0};
    vkGetPhysicalDeviceProperties(list[0], props);
    std::uint32_t api_version = 0, driver_version = 0;
    std::memcpy(&api_version, props + 0, 4);
    std::memcpy(&driver_version, props + 4, 4);
    const char* device_name = reinterpret_cast<const char*>(props + 20);  // char deviceName[256]
    if (device != nullptr) *device = device_name;
    char text[64];
    std::snprintf(text, sizeof(text), "Vulkan %u.%u.%u, driver %u", (api_version >> 22) & 0x7F,
                  (api_version >> 12) & 0x3FF, api_version & 0xFFF, driver_version);
    if (version != nullptr) *version = text;
    if (device_count != nullptr) *device_count = count;
    if (vkDestroyInstance != nullptr) vkDestroyInstance(instance, nullptr);
    return true;
}

// ---------------------------------------------------------------- OpenCL
struct OpenClProbe {
    void* lib = nullptr;
    int (*clGetPlatformIDs)(unsigned, void**, unsigned*) = nullptr;
    int (*clGetDeviceIDs)(void*, unsigned long, unsigned, void**, unsigned*) = nullptr;
    int (*clGetDeviceInfo)(void*, unsigned, std::size_t, void*, std::size_t*) = nullptr;
    std::string device, vendor, version;
    std::uint64_t memory = 0;
    bool probe();
};

bool OpenClProbe::probe() {
    lib = open_first({"libOpenCL.so.1", "libOpenCL.so", "/System/Library/Frameworks/OpenCL.framework/OpenCL"});
    if (lib == nullptr) return false;
    clGetPlatformIDs = sym<decltype(clGetPlatformIDs)>(lib, "clGetPlatformIDs");
    clGetDeviceIDs = sym<decltype(clGetDeviceIDs)>(lib, "clGetDeviceIDs");
    clGetDeviceInfo = sym<decltype(clGetDeviceInfo)>(lib, "clGetDeviceInfo");
    if (clGetPlatformIDs == nullptr || clGetDeviceIDs == nullptr || clGetDeviceInfo == nullptr) return false;
    void* platforms[8] = {nullptr};
    unsigned n = 0;
    constexpr unsigned long kAll = 0xFFFFFFFFull;
    if (clGetPlatformIDs(8, platforms, &n) != 0 || n == 0) return true;  // loader, no platform
    void* dev = nullptr;
    unsigned count = 0;
    for (unsigned i = 0; i < n && dev == nullptr; ++i) {
        if (clGetDeviceIDs(platforms[i], kAll, 1, &dev, &count) == 0 && count > 0) break;
    }
    if (dev == nullptr) return true;
    char buffer[256] = {0};
    std::size_t size = 0;
    constexpr unsigned kName = 0x102B, kVendor = 0x102C, kVersion = 0x102D, kMem = 0x101F;
    if (clGetDeviceInfo(dev, kName, sizeof(buffer), buffer, &size) == 0) device = buffer;
    std::memset(buffer, 0, sizeof(buffer));
    if (clGetDeviceInfo(dev, kVendor, sizeof(buffer), buffer, &size) == 0) vendor = buffer;
    std::memset(buffer, 0, sizeof(buffer));
    if (clGetDeviceInfo(dev, kVersion, sizeof(buffer), buffer, &size) == 0) version = buffer;
    std::uint64_t mem = 0;
    if (clGetDeviceInfo(dev, kMem, sizeof(mem), &mem, &size) == 0) memory = mem;
    return true;
}

// ------------------------------------------------------- Hexagon / QNN, SYCL
struct PresenceProbe {
    void* lib = nullptr;
    std::string path;
    bool open(std::initializer_list<const char*> names) {
        for (const char* name : names) {
            if (void* handle = plat::open_library(name)) {
                lib = handle;
                path = name;
                return true;
            }
        }
        return false;
    }
};

bool file_exists(const char* path) { return ::access(path, F_OK) == 0; }

// ------------------------------------------------------------------- state
struct Registry {
    std::vector<Device> list;
    bool probed = false;
};

Registry& registry() {
    static Registry r;
    return r;
}

// Recursive: select_device holds the lock and calls find_device/devices, and
// the offload hooks run while a selection is being validated.
std::recursive_mutex& big_lock() {
    static std::recursive_mutex m;
    return m;
}

// The selected provider, guarded by big_lock().
enum class Provider { None, Cuda, Rocm, Blas };

struct Active {
    Provider provider = Provider::None;
    CudaApi cuda;
    RocmApi rocm;
    BlasApi blas;
    void* handle = nullptr;  // cuBLAS / hipBLAS handle
    Device device;
    bool usable = false;
};

Active& active() {
    static Active a;
    return a;
}

bool run_gemv(Active& a, const float* w, const float* x, float* y, int out_dim, int in_dim);
bool run_gemm(Active& a, const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy);

// Same numbers as the scalar reference; a backend that disagrees is never used.
bool validate(Active& a) {
    constexpr int kOut = 37, kIn = 53, kTokens = 5;
    std::vector<float> w(std::size_t(kOut) * kIn), x(std::size_t(kIn) * kTokens), y(std::size_t(kOut) * kTokens);
    std::uint32_t seed = 12345;
    for (auto& v : w) {
        seed = seed * 1664525u + 1013904223u;
        v = float((seed >> 8) & 0xFFFF) / 32768.0f - 1.0f;
    }
    for (auto& v : x) {
        seed = seed * 1664525u + 1013904223u;
        v = float((seed >> 8) & 0xFFFF) / 32768.0f - 1.0f;
    }
    const Kernels& ref = scalar_kernels();
    std::vector<float> expected(std::size_t(kOut) * kTokens);
    ref.gemm_f32(w.data(), x.data(), expected.data(), kOut, kIn, kTokens, kOut);
    if (!run_gemm(a, w.data(), x.data(), y.data(), kOut, kIn, kTokens, kOut)) return false;
    for (std::size_t i = 0; i < y.size(); ++i) {
        if (!(std::fabs(y[i] - expected[i]) <= 1e-3f * std::max(1.0f, std::fabs(expected[i])))) return false;
    }
    // The GEMV entry point has to agree with the same reference.
    std::vector<float> y1(static_cast<std::size_t>(kOut), 0.0f);
    std::vector<float> expected1(static_cast<std::size_t>(kOut), 0.0f);
    ref.gemv_f32(w.data(), x.data(), expected1.data(), kOut, kIn);
    if (!run_gemv(a, w.data(), x.data(), y1.data(), kOut, kIn)) return false;
    for (std::size_t i = 0; i < y1.size(); ++i) {
        if (!(std::fabs(y1[i] - expected1[i]) <= 1e-3f * std::max(1.0f, std::fabs(expected1[i])))) return false;
    }
    if (!run_gemm(a, w.data(), x.data(), y.data(), kOut, kIn, kTokens, kOut)) return false;
    return true;
}

bool run_gemv(Active& a, const float* w, const float* x, float* y, int out_dim, int in_dim) {
    if (!a.usable) return false;
    if (a.provider == Provider::Blas) {
        a.blas.sgemv(kCblasRowMajor, kCblasNoTrans, out_dim, in_dim, 1.0f, w, in_dim, x, 1, 0.0f, y, 1);
        return true;
    }
    if (a.provider == Provider::Cuda) {
        CudaApi& c = a.cuda;
        void* dw = nullptr;
        void* dx = nullptr;
        void* dy = nullptr;
        const std::size_t wn = std::size_t(out_dim) * in_dim, xn = in_dim, yn = out_dim;
        bool ok = c.cuMemAlloc(&dw, wn * 4) == 0 && c.cuMemAlloc(&dx, xn * 4) == 0 && c.cuMemAlloc(&dy, yn * 4) == 0;
        if (ok) {
            ok = c.cuMemcpyHtoD(dw, w, wn * 4) == 0 && c.cuMemcpyHtoD(dx, x, xn * 4) == 0;
        }
        if (ok) {
            constexpr int kOpT = 1;
            const float alpha = 1.0f, beta = 0.0f;
            ok = c.cublasSgemv(a.handle, kOpT, out_dim, in_dim, &alpha, dw, in_dim, static_cast<float*>(dx), 1, &beta,
                               static_cast<float*>(dy), 1) == 0;
        }
        if (ok) ok = c.cuMemcpyDtoH(y, dy, yn * 4) == 0;
        if (dy != nullptr) c.cuMemFree(dy);
        if (dx != nullptr) c.cuMemFree(dx);
        if (dw != nullptr) c.cuMemFree(dw);
        return ok;
    }
    if (a.provider == Provider::Rocm) {
        RocmApi& r = a.rocm;
        void* dw = nullptr;
        void* dx = nullptr;
        void* dy = nullptr;
        const std::size_t wn = std::size_t(out_dim) * in_dim, xn = in_dim, yn = out_dim;
        bool ok = r.hipMalloc(&dw, wn * 4) == 0 && r.hipMalloc(&dx, xn * 4) == 0 && r.hipMalloc(&dy, yn * 4) == 0;
        if (ok) ok = r.hipMemcpyHtoD(dw, w, wn * 4) == 0 && r.hipMemcpyHtoD(dx, x, xn * 4) == 0;
        if (ok) {
            constexpr int kOpT = 1;
            const float alpha = 1.0f, beta = 0.0f;
            ok = r.hipblasSgemv(a.handle, kOpT, out_dim, in_dim, &alpha, dw, in_dim, static_cast<float*>(dx), 1, &beta,
                                static_cast<float*>(dy), 1) == 0;
        }
        if (ok) ok = r.hipMemcpyDtoH(y, dy, yn * 4) == 0;
        if (dy != nullptr) r.hipFree(dy);
        if (dx != nullptr) r.hipFree(dx);
        if (dw != nullptr) r.hipFree(dw);
        return ok;
    }
    return false;
}

bool run_gemm(Active& a, const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) {
    if (!a.usable) return false;
    if (ldy != out_dim) return false;  // the offload path writes packed rows only
    if (a.provider == Provider::Blas) {
        // Row-major y[tokens][out] = x[tokens][in] * w[out][in]^T.
        a.blas.sgemm(kCblasRowMajor, kCblasNoTrans, kCblasTrans, tokens, out_dim, in_dim, 1.0f, x, in_dim, w, in_dim,
                     0.0f, y, out_dim);
        return true;
    }
    if (a.provider == Provider::Cuda) {
        CudaApi& c = a.cuda;
        void* dw = nullptr;
        void* dx = nullptr;
        void* dy = nullptr;
        const std::size_t wn = std::size_t(out_dim) * in_dim, xn = std::size_t(in_dim) * tokens;
        const std::size_t yn = std::size_t(out_dim) * tokens;
        bool ok = c.cuMemAlloc(&dw, wn * 4) == 0 && c.cuMemAlloc(&dx, xn * 4) == 0 && c.cuMemAlloc(&dy, yn * 4) == 0;
        if (ok) ok = c.cuMemcpyHtoD(dw, w, wn * 4) == 0 && c.cuMemcpyHtoD(dx, x, xn * 4) == 0;
        if (ok) {
            constexpr int kOpN = 0, kOpT = 1;
            const float alpha = 1.0f, beta = 0.0f;
            // y[t][o] = sum_i x[t][i] w[o][i]; column-major C = op(W) * op(X).
            ok = c.cublasSgemm(a.handle, kOpT, kOpN, out_dim, tokens, in_dim, &alpha, dw, in_dim,
                               static_cast<float*>(dx), tokens, &beta, static_cast<float*>(dy), out_dim) == 0;
        }
        if (ok) ok = c.cuMemcpyDtoH(y, dy, yn * 4) == 0;
        if (dy != nullptr) c.cuMemFree(dy);
        if (dx != nullptr) c.cuMemFree(dx);
        if (dw != nullptr) c.cuMemFree(dw);
        return ok;
    }
    if (a.provider == Provider::Rocm) {
        RocmApi& r = a.rocm;
        void* dw = nullptr;
        void* dx = nullptr;
        void* dy = nullptr;
        const std::size_t wn = std::size_t(out_dim) * in_dim, xn = std::size_t(in_dim) * tokens;
        const std::size_t yn = std::size_t(out_dim) * tokens;
        bool ok = r.hipMalloc(&dw, wn * 4) == 0 && r.hipMalloc(&dx, xn * 4) == 0 && r.hipMalloc(&dy, yn * 4) == 0;
        if (ok) ok = r.hipMemcpyHtoD(dw, w, wn * 4) == 0 && r.hipMemcpyHtoD(dx, x, xn * 4) == 0;
        if (ok) {
            constexpr int kOpN = 0, kOpT = 1;
            const float alpha = 1.0f, beta = 0.0f;
            ok = r.hipblasSgemm(a.handle, kOpT, kOpN, out_dim, tokens, in_dim, &alpha, dw, in_dim,
                                static_cast<float*>(dx), tokens, &beta, static_cast<float*>(dy), out_dim) == 0;
        }
        if (ok) ok = r.hipMemcpyDtoH(y, dy, yn * 4) == 0;
        if (dy != nullptr) r.hipFree(dy);
        if (dx != nullptr) r.hipFree(dx);
        if (dw != nullptr) r.hipFree(dw);
        return ok;
    }
    return false;
}

void probe_all() {
    Registry& r = registry();
    r.list.clear();

    Device host;
    host.kind = DeviceKind::Cpu;
    host.name = cpu().model.empty() ? "host CPU" : cpu().model;
    host.vendor = "CPU";
    host.driver = summary();
    host.present = true;
    host.compute = true;
    r.list.push_back(host);

    {  // CUDA
        CudaApi api;
        std::string note;
        Device dev;
        dev.kind = DeviceKind::Cuda;
        dev.vendor = "NVIDIA";
        if (api.load(0, &note)) {
            int version = 0;
            if (api.cuDriverGetVersion != nullptr) api.cuDriverGetVersion(&version);
            char name[256] = {0};
            int device = 0;
            if (api.cuDeviceGetName != nullptr) api.cuDeviceGetName(name, sizeof(name), device);
            std::size_t mem = 0;
            if (api.cuDeviceTotalMem != nullptr) api.cuDeviceTotalMem(&mem, device);
            dev.present = true;
            dev.name = name[0] != '\0' ? name : "NVIDIA GPU";
            dev.driver = "CUDA " + std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
            dev.memory_bytes = mem;
            dev.compute = api.ready();
            dev.reason = dev.compute ? "" : "cuBLAS not found, so only enumeration works";
        } else {
            dev.name = "CUDA";
            dev.reason = note.empty() ? "no CUDA driver" : note;
        }
        api.unload();
        r.list.push_back(dev);
    }

    {  // ROCm
        RocmApi api;
        std::string note;
        Device dev;
        dev.kind = DeviceKind::Rocm;
        dev.vendor = "AMD";
        dev.name = "ROCm";
        if (api.load(0, &note)) {
            dev.present = true;
            dev.driver = "HIP";
            dev.compute = api.ready();
            dev.reason = dev.compute ? "" : "hipBLAS not found, so only enumeration works";
        } else {
            dev.reason = note;
        }
        api.unload();
        r.list.push_back(dev);
    }

    {  // Metal (Apple)
        Device dev;
        dev.kind = DeviceKind::Metal;
        dev.vendor = "Apple";
        dev.name = "Metal";
#ifdef __APPLE__
        void* framework = plat::open_library("/System/Library/Frameworks/Metal.framework/Metal");
        if (framework != nullptr) {
            using create_fn = void* (*)();
            auto create = reinterpret_cast<create_fn>(plat::library_symbol(framework, "MTLCreateSystemDefaultDevice"));
            if (create != nullptr) {
                void* device = create();
                if (device != nullptr) {
                    dev.present = true;
                    dev.driver = "Metal";
                    const GpuStatus& gpu = gpu_status();
                    if (gpu.api == "metal" && gpu.ready) {
                        dev.compute = true;
                        dev.reason = "";
                        if (!gpu.device.empty()) dev.name = gpu.device;
                    } else if (gpu.api == "metal") {
                        dev.reason = gpu.reason;
                    } else {
                        dev.reason = "device found; the Metal kernels are built on macOS only";
                    }
                }
            }
            plat::close_library(framework);
        }
        if (!dev.present) dev.reason = "no Metal device";
#else
        dev.reason = "Metal is macOS-only";
#endif
        r.list.push_back(dev);
    }

    {  // Vulkan
        VulkanProbe probe;
        Device dev;
        dev.kind = DeviceKind::Vulkan;
        dev.vendor = "Khronos";
        dev.name = "Vulkan";
        std::string name, version;
        unsigned count = 0;
        if (probe.probe(&name, &version, &count)) {
            if (count > 0) {
                dev.present = true;
                dev.name = name.empty() ? "Vulkan device" : name;
                dev.driver = version;
                dev.reason = "device found; VicLLM has no Vulkan kernel provider in this build";
            } else {
                dev.reason = "Vulkan loader present, but no driver (ICD) is installed";
            }
        } else {
            dev.reason = "no Vulkan loader (libvulkan.so.1)";
        }
        probe.close();
        r.list.push_back(dev);
    }

    {  // OpenCL: Adreno, Mali, Intel, PoCL...
        OpenClProbe probe;
        Device dev;
        dev.kind = DeviceKind::OpenCl;
        dev.vendor = "Khronos";
        dev.name = "OpenCL";
        if (probe.probe()) {
            if (!probe.device.empty()) {
                dev.present = true;
                dev.name = probe.device;
                dev.vendor = probe.vendor.empty() ? "OpenCL" : probe.vendor;
                dev.driver = probe.version;
                dev.memory_bytes = probe.memory;
                // The OpenCL kernels are compiled in only with AX_GPU=1.
                const GpuStatus& gpu = gpu_status();
                dev.compute = gpu.compiled && gpu.ready;
                if (dev.compute) {
                    dev.reason = "";
                } else if (gpu.compiled) {
                    dev.reason = gpu.reason;
                } else {
                    dev.reason = "device found; the OpenCL kernels need `make AX_GPU=1`";
                }
            } else {
                dev.reason = "OpenCL loader present, but no platform is installed";
            }
        } else {
            dev.reason = "no OpenCL loader (libOpenCL.so.1)";
        }
        if (probe.lib != nullptr) plat::close_library(probe.lib);
        r.list.push_back(dev);
    }

    {  // Snapdragon: Hexagon NPU through Qualcomm's QNN stack
        Device dev;
        dev.kind = DeviceKind::Hexagon;
        dev.vendor = "Qualcomm";
        dev.name = "Hexagon NPU";
        PresenceProbe qnn;
        const bool qnn_lib = qnn.open({"libQnnHtp.so", "libQnnHtpV73Stub.so", "libQnnHtpV69Stub.so",
                                       "libQnnSystem.so", "libQnnCpu.so"});
        const bool device_node = file_exists("/dev/fastrpc-cdsp") || file_exists("/dev/fastrpc-cdsp-secure") ||
                                 file_exists("/dev/adsprpc-smd") || file_exists("/dev/fastrpc-sdsp");
        if (qnn_lib || device_node) {
            dev.present = true;
            dev.driver = qnn_lib ? ("QNN " + qnn.path) : "CDSP device node";
            dev.reason = "NPU found; VicLLM reaches it through the vic_npu plugin ABI (see docs/AX.md)";
            // A plugin that claims the NPU is what makes it usable, not detection.
            const NpuBackend* npu = npu_active();
            if (npu != nullptr) {
                dev.compute = true;
                dev.reason = "";
            }
        } else {
            dev.reason = "no QNN libraries and no CDSP device node";
        }
        if (qnn.lib != nullptr) plat::close_library(qnn.lib);
        r.list.push_back(dev);
    }

    {  // SYCL / oneAPI (Intel GPUs, Level Zero)
        Device dev;
        dev.kind = DeviceKind::Sycl;
        dev.vendor = "Intel";
        dev.name = "SYCL";
        PresenceProbe sycl;
        if (sycl.open({"libsycl.so.8", "libsycl.so.7", "libsycl.so.6", "libsycl.so"})) {
            dev.present = true;
            dev.driver = sycl.path;
            dev.reason = "SYCL runtime found; VicLLM has no SYCL kernel provider in this build";
            plat::close_library(sycl.lib);
        } else {
            dev.reason = "no SYCL runtime (libsycl.so)";
        }
        r.list.push_back(dev);
    }

    {  // Android NNAPI (mobile accelerators behind one API)
        Device dev;
        dev.kind = DeviceKind::Nnapi;
        dev.vendor = "Android";
        dev.name = "NNAPI";
        PresenceProbe nn;
        if (nn.open({"libNeuralNetworks.so"})) {
            dev.present = true;
            dev.driver = nn.path;
            dev.reason = "NNAPI found; VicLLM has no NNAPI kernel provider in this build";
            plat::close_library(nn.lib);
        } else {
            dev.reason = "no NNAPI library (Android only)";
        }
        r.list.push_back(dev);
    }

    {  // CPU BLAS: the one accelerated path that needs no vendor runtime
        BlasApi api;
        Device dev;
        dev.kind = DeviceKind::Blas;
        dev.vendor = "CPU";
        dev.name = "BLAS";
        if (api.load()) {
            dev.present = true;
            dev.compute = true;
            dev.name = api.name;
            dev.driver = api.name + " (cblas_sgemm)";
            api.unload();
            r.list.push_back(dev);
        } else {
            dev.reason = "no cblas_sgemm provider (OpenBLAS, MKL, BLIS or Accelerate)";
            r.list.push_back(dev);
        }
    }

    r.probed = true;
}

void deactivate_locked(Active& a) {
    if (a.provider == Provider::Cuda && a.handle != nullptr && a.cuda.cublasDestroy != nullptr) {
        a.cuda.cublasDestroy(a.handle);
    }
    if (a.provider == Provider::Rocm && a.handle != nullptr && a.rocm.hipblasDestroy != nullptr) {
        a.rocm.hipblasDestroy(a.handle);
    }
    a.cuda.unload();
    a.rocm.unload();
    a.blas.unload();
    a = Active{};
}

}  // namespace

// ---------------------------------------------------------------- public API

const char* device_kind_name(DeviceKind kind) {
    switch (kind) {
        case DeviceKind::Cuda: return "cuda";
        case DeviceKind::Rocm: return "rocm";
        case DeviceKind::Metal: return "metal";
        case DeviceKind::Vulkan: return "vulkan";
        case DeviceKind::OpenCl: return "opencl";
        case DeviceKind::Hexagon: return "hexagon";
        case DeviceKind::Sycl: return "sycl";
        case DeviceKind::Nnapi: return "nnapi";
        case DeviceKind::Blas: return "blas";
        default: return "cpu";
    }
}

const std::vector<Device>& devices() {
    std::lock_guard<std::recursive_mutex> lock(big_lock());
    if (!registry().probed) probe_all();
    return registry().list;
}

const Device* find_device(const std::string& name) {
    // Accept "cuda", "cuda:1" and "nvidia"; the index is ignored because one
    // device per kind is what the kernels need.
    std::string base = name;
    const std::size_t colon = base.find(':');
    if (colon != std::string::npos) base = base.substr(0, colon);
    for (const Device& device : devices()) {
        if (base == device_kind_name(device.kind)) return &device;
        if (base == "gpu" && (device.kind == DeviceKind::Cuda || device.kind == DeviceKind::Rocm)) return &device;
    }
    return nullptr;
}

// A device that computes the right answer is not automatically the faster
// choice: cblas on the CPU is twenty times slower per decode GEMV (thread pool
// overhead per call) even where its SGEMM wins, and a GPU that wins at 8 tokens
// can lose at 1. `auto` therefore times both shapes a model actually issues -
// one 512x512 GEMV and one 512x512x8 GEMM - and switches only when the device
// wins both by 10%.
template <typename Fn>
double time_ms(Fn fn) {
    const auto t0 = std::chrono::steady_clock::now();
    int reps = 0;
    do {
        fn();
        ++reps;
    } while (std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() < 20.0 &&
             reps < 2000);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
}

bool faster_than_cpu(Active& a) {
    constexpr int kOut = 512, kIn = 512, kTokens = 8;
    std::vector<float> w(static_cast<std::size_t>(kOut) * kIn), x(static_cast<std::size_t>(kIn) * kTokens),
        y(static_cast<std::size_t>(kOut) * kTokens);
    std::uint32_t seed = 777;
    for (auto& v : w) {
        seed = seed * 1664525u + 1013904223u;
        v = float((seed >> 8) & 0xFFFF) / 32768.0f - 1.0f;
    }
    for (auto& v : x) {
        seed = seed * 1664525u + 1013904223u;
        v = float((seed >> 8) & 0xFFFF) / 32768.0f - 1.0f;
    }
    const Kernels& k = kernels();

    // Decode: one token, one GEMV per matmul.
    if (!run_gemv(a, w.data(), x.data(), y.data(), kOut, kIn)) return false;
    const double gemv_device = time_ms([&] { run_gemv(a, w.data(), x.data(), y.data(), kOut, kIn); });
    const auto cpu_gemv = [&] {
        if (k.gemv_f32 != nullptr) k.gemv_f32(w.data(), x.data(), y.data(), kOut, kIn);
        else scalar_kernels().gemv_f32(w.data(), x.data(), y.data(), kOut, kIn);
    };
    cpu_gemv();
    const double gemv_cpu = time_ms(cpu_gemv);

    // Prefill: a batch big enough to amortise a launch or a transfer.
    if (!run_gemm(a, w.data(), x.data(), y.data(), kOut, kIn, kTokens, kOut)) return false;
    const double gemm_device =
        time_ms([&] { run_gemm(a, w.data(), x.data(), y.data(), kOut, kIn, kTokens, kOut); });
    const auto cpu_gemm = [&] {
        if (k.gemm_f32_blocked != nullptr) k.gemm_f32_blocked(w.data(), x.data(), y.data(), kOut, kIn, kTokens, kOut);
        else if (k.gemm_f32 != nullptr) k.gemm_f32(w.data(), x.data(), y.data(), kOut, kIn, kTokens, kOut);
        else scalar_kernels().gemm_f32(w.data(), x.data(), y.data(), kOut, kIn, kTokens, kOut);
    };
    cpu_gemm();
    const double gemm_cpu = time_ms(cpu_gemm);

    if (!(gemv_device > 0.0 && gemv_cpu > 0.0 && gemm_device > 0.0 && gemm_cpu > 0.0)) return false;
    return gemv_cpu >= gemv_device * 1.1 && gemm_cpu >= gemm_device * 1.1;
}

bool select_device(const std::string& name) {
    std::lock_guard<std::recursive_mutex> lock(big_lock());
    if (!registry().probed) probe_all();
    Active& a = active();
    deactivate_locked(a);

    if (name.empty() || name == "cpu" || name == "none") {
        a.provider = Provider::None;
        a.device = registry().list.front();
        return true;
    }
    if (name == "auto") {
        // Only real accelerators are candidates. A CPU cblas is not one, and
        // loading it is not free: OpenBLAS leaves a spinning thread pool behind
        // even after dlclose, which costs this process 20x throughput on the
        // kernels it was meant to speed up (measured, see docs/PERF.md). `auto`
        // never touches it; `--device blas` is there for people who want it.
        for (const Device& device : registry().list) {
            if (!device.compute || device.kind == DeviceKind::Cpu) continue;
            if (device.kind != DeviceKind::Cuda && device.kind != DeviceKind::Rocm) continue;
            const std::string kind = device_kind_name(device.kind);
            if (!select_device(kind)) continue;
            if (faster_than_cpu(active())) return true;
            deactivate_locked(active());
        }
        return select_device("cpu");
    }

    const Device* device = find_device(name);
    if (device == nullptr) return false;
    a.device = *device;
    if (!device->present) return false;
    if (!device->compute) return false;
    if (device->kind == DeviceKind::Blas) {
        if (!a.blas.load()) return false;
        a.provider = Provider::Blas;
        a.usable = true;
        if (!validate(a)) {
            a.usable = false;
            deactivate_locked(a);
            return false;
        }
        return true;
    }
    if (device->kind == DeviceKind::Cuda) {
        std::string note;
        if (!a.cuda.load(0, &note)) {
            a.cuda.unload();
            return false;
        }
        if (a.cuda.cublasCreate == nullptr || a.cuda.cublasCreate(&a.handle) != 0) {
            a.cuda.unload();
            return false;
        }
        a.provider = Provider::Cuda;
        a.usable = true;
        if (!validate(a)) {
            a.usable = false;
            deactivate_locked(a);
            return false;
        }
        return true;
    }
    if (device->kind == DeviceKind::Rocm) {
        std::string note;
        if (!a.rocm.load(0, &note)) {
            a.rocm.unload();
            return false;
        }
        if (a.rocm.hipblasCreate == nullptr || a.rocm.hipblasCreate(&a.handle) != 0) {
            a.rocm.unload();
            return false;
        }
        a.provider = Provider::Rocm;
        a.usable = true;
        if (!validate(a)) {
            a.usable = false;
            deactivate_locked(a);
            return false;
        }
        return true;
    }
    return false;  // Metal, Vulkan, OpenCL, SYCL, NNAPI: enumeration only
}

void clear_device() {
    std::lock_guard<std::recursive_mutex> lock(big_lock());
    deactivate_locked(active());
}

const Device* active_device() {
    std::lock_guard<std::recursive_mutex> lock(big_lock());
    const Active& a = active();
    if (a.provider == Provider::None) return nullptr;
    return &a.device;
}

std::string device_status() {
    std::lock_guard<std::recursive_mutex> lock(big_lock());
    const Active& a = active();
    if (a.provider == Provider::None) return "cpu kernel tier (no offload device)";
    return std::string(device_kind_name(a.device.kind)) + " " + a.device.name +
           (a.usable ? "" : " (not usable)");
}

bool device_gemv_f32(const float* w, const float* x, float* y, int out_dim, int in_dim) {
    std::lock_guard<std::recursive_mutex> lock(big_lock());
    Active& a = active();
    if (!a.usable) return false;
    return run_gemv(a, w, x, y, out_dim, in_dim);
}

bool device_gemm_f32(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) {
    std::lock_guard<std::recursive_mutex> lock(big_lock());
    Active& a = active();
    if (!a.usable) return false;
    return run_gemm(a, w, x, y, out_dim, in_dim, tokens, ldy);
}

bool device_self_test() {
    std::lock_guard<std::recursive_mutex> lock(big_lock());
    Active& a = active();
    if (!a.usable) return false;
    return validate(a);
}

}  // namespace vic::ax
