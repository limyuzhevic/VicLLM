// .vic container v1: writer, reader, weight codec and runtime lock.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "json.hpp"

#define VIC_VERSION "0.1.0"

namespace vic {

constexpr std::uint16_t kFormatVersion = 1;
constexpr std::uint16_t kRuntimeAbi = 1;
constexpr std::size_t kPreambleSize = 64;
constexpr std::size_t kDirEntrySize = 128;
constexpr std::size_t kTensorAlign = 64;

extern const char kMagic[8];

#ifdef _OPENMP
#define VIC_PARALLEL _Pragma("omp parallel")
#define VIC_PARALLEL_FOR _Pragma("omp parallel for schedule(static)")
#define VIC_OMP_FOR _Pragma("omp for schedule(static)")
#else
#define VIC_PARALLEL
#define VIC_PARALLEL_FOR
#define VIC_OMP_FOR
#endif

// ---------------------------------------------------------------- errors
class VicError : public std::runtime_error {
 public:
    explicit VicError(const std::string& what) : std::runtime_error(what) {}
};
class NotAVicModelError : public VicError {
 public:
    explicit NotAVicModelError(const std::string& what) : VicError(what) {}
};
class UnsupportedModelError : public VicError {
 public:
    explicit UnsupportedModelError(const std::string& what) : VicError(what) {}
};
class CorruptModelError : public VicError {
 public:
    explicit CorruptModelError(const std::string& what) : VicError(what) {}
};
class RuntimeLockError : public VicError {
 public:
    explicit RuntimeLockError(const std::string& what) : VicError(what) {}
};

// ---------------------------------------------------------------- codec
enum class DType : std::uint8_t { F32 = 0, F16 = 1, Q8 = 2, Q4 = 3 };

const char* dtype_name(DType dtype);
DType dtype_from_name(const std::string& name);

struct TensorEntry {
    std::string name;
    DType dtype = DType::F32;
    std::uint8_t ndim = 0;
    std::uint16_t group = 0;
    std::array<std::uint32_t, 4> shape{0, 0, 0, 0};
    std::uint64_t offset = 0;  // relative to the data region
    std::uint64_t nbytes = 0;  // packed weights + scales
    std::uint32_t crc = 0;
    std::uint32_t scale_nbytes = 0;

    std::uint64_t n_elements() const;
    std::uint64_t data_nbytes() const { return nbytes - scale_nbytes; }
    bool is_matrix() const { return ndim == 2; }
    std::uint32_t rows() const { return shape[0]; }
    std::uint32_t cols() const { return shape[1]; }
};

struct EncodedTensor {
    std::string name;
    DType dtype = DType::F32;
    std::uint8_t ndim = 0;
    std::array<std::uint32_t, 4> shape{0, 0, 0, 0};
    std::vector<std::uint8_t> data;
    std::vector<std::uint8_t> scales;
    std::uint16_t group = 0;

    std::uint64_t n_elements() const;
    std::uint64_t nbytes() const { return data.size() + scales.size(); }
};

EncodedTensor quantize_tensor(const std::string& name, const float* src,
                              const std::array<std::uint32_t, 4>& shape, std::uint8_t ndim,
                              const std::string& scheme, std::uint16_t group = 32);
std::vector<float> dequantize_tensor(const TensorEntry& entry, const std::uint8_t* payload);
void dequantize_rows(const TensorEntry& entry, const std::uint8_t* payload, std::uint32_t row_begin,
                     std::uint32_t row_end, float* out);

float half_to_float(std::uint16_t h);
std::uint16_t float_to_half(float f);

// y[t * ldy + o] = sum_k x[t * in_dim + k] * w[o * in_dim + k]
void matmul(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens,
            int ldy = -1);

std::string human_bytes(std::uint64_t bytes);

// ---------------------------------------------------------------- writer
struct WriteResult {
    std::uint64_t file_size = 0;
    std::uint64_t data_bytes = 0;
    std::uint64_t param_count = 0;
    std::size_t tensor_count = 0;
};

class VicWriter {
 public:
    VicWriter(const std::string& path, json::Value header, const std::string* sign_key = nullptr,
              std::size_t header_reserve = 0);
    ~VicWriter();
    VicWriter(const VicWriter&) = delete;
    VicWriter& operator=(const VicWriter&) = delete;

    void add(EncodedTensor tensor);
    WriteResult finish();

 private:
    std::string path_;
    std::FILE* file_ = nullptr;
    json::Value header_;
    std::string sign_key_;
    bool signed_ = false;
    std::uint64_t data_offset_ = 0;
    std::uint64_t cursor_ = 0;
    std::vector<TensorEntry> entries_;
    bool finished_ = false;
};

// ---------------------------------------------------------------- reader
struct OpenOptions {
    bool require_dot_vic = true;
    bool verify_crc = true;
    const std::string* sign_key = nullptr;
    bool require_signed = false;
    std::uint64_t cache_bytes = 0;  // 0 = pick a budget from the model size
    bool fused_gemv = true;         // decode-time q4/q8 kernels that skip the fp32 cache
};

class VicModel {
 public:
    static std::unique_ptr<VicModel> open(const std::string& path, const OpenOptions& opts = {});
    ~VicModel();
    VicModel(const VicModel&) = delete;
    VicModel& operator=(const VicModel&) = delete;

    const json::Value& header() const { return header_; }
    const std::vector<TensorEntry>& tensors() const { return entries_; }
    const TensorEntry* find(const std::string& name) const;

    const std::uint8_t* data(const TensorEntry& entry) const;
    const std::uint8_t* scales(const TensorEntry& entry) const;
    const std::uint8_t* payload(const TensorEntry& entry) const { return data(entry); }

    std::uint64_t file_size() const { return file_size_; }
    std::uint64_t data_region_bytes() const { return data_region_bytes_; }
    std::uint64_t data_offset() const { return data_offset_; }
    std::uint64_t param_count() const { return param_count_; }
    std::string path() const { return path_; }

    std::vector<float> tensor_f32(const std::string& name) const;
    bool has(const std::string& name) const { return find(name) != nullptr; }

    void linear(const std::string& name, const float* x, int tokens, float* y);
    void embedding_rows(const std::string& name, const std::int32_t* ids, int count, float* out);

    void clear_cache();

 private:
    VicModel() = default;
    const std::vector<float>* cache_get(const std::string& name) const;
    void cache_put(const std::string& name, std::vector<float>&& weights) const;

    std::string path_;
    int fd_ = -1;
    const std::uint8_t* map_ = nullptr;
    std::size_t map_size_ = 0;
    std::uint64_t file_size_ = 0;
    std::uint64_t data_offset_ = 0;
    std::uint64_t data_region_bytes_ = 0;
    std::uint64_t param_count_ = 0;
    json::Value header_;
    std::vector<TensorEntry> entries_;
    std::unordered_map<std::string, std::size_t> index_;

    mutable std::unordered_map<std::string, std::vector<float>> cache_;
    mutable std::deque<std::string> cache_order_;
    mutable std::uint64_t cache_bytes_used_ = 0;
    std::uint64_t cache_budget_ = 512ull * 1024 * 1024;
    bool fused_gemv_ = true;
};

}  // namespace vic
