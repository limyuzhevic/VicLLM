// .vic container v1: writer, reader, weight codec and runtime lock.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <deque>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "compress.hpp"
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
// Storage schemes. BF16 is a plain bf16 image; BF16X and DF11 are the two
// lossless re-encodings from compress.hpp (11.5 and ~11 bits per weight).
// ALIAS is never seen after the directory is read: it marks an entry whose
// payload is byte-identical to an earlier tensor (tied embeddings, duplicated
// layers) and is resolved into a second pointer at the same bytes.
enum class DType : std::uint8_t {
    F32 = 0,
    F16 = 1,
    Q8 = 2,
    Q4 = 3,
    BF16 = 4,
    BF16X = 5,
    DF11 = 6,
    ALIAS = 7
};

// True for the schemes whose weights decode to bf16 and use the codec kernels.
inline bool is_bf16_family(DType d) {
    return d == DType::BF16 || d == DType::BF16X || d == DType::DF11;
}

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
    bool aliased = false;  // payload shared with an earlier tensor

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

// Inline: these sit in the inner loop of every fp16 dequantise, so keeping them
// out of line cost ~2x on fp16 KV reads.
inline float half_to_float(std::uint16_t h) {
    std::uint32_t sign = std::uint32_t(h & 0x8000u) << 16;
    std::uint32_t exp = (h >> 10) & 0x1Fu;
    std::uint32_t man = h & 0x3FFu;
    std::uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while ((man & 0x400u) == 0) {
                man <<= 1;
                --exp;
            }
            man &= 0x3FFu;
            bits = sign | (exp << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

inline std::uint16_t float_to_half(float value) {
    std::uint32_t x;
    std::memcpy(&x, &value, sizeof x);
    std::uint32_t sign = (x >> 16) & 0x8000u;
    std::uint32_t exp_bits = (x >> 23) & 0xFFu;
    std::uint32_t man = x & 0x007FFFFFu;
    if (exp_bits == 0xFF) return std::uint16_t(sign | 0x7C00u | (man ? 0x0200u : 0u));
    int exp = static_cast<int>(exp_bits) - 127 + 15;
    if (exp >= 31) return std::uint16_t(sign | 0x7C00u);
    if (exp <= 0) {
        if (exp < -10) return std::uint16_t(sign);
        man |= 0x00800000u;
        int shift = 14 - exp;
        std::uint32_t half_man = man >> shift;
        std::uint32_t rem = man & ((1u << shift) - 1u);
        std::uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_man & 1u))) ++half_man;
        return std::uint16_t(sign | half_man);
    }
    std::uint32_t half = sign | (std::uint32_t(exp) << 10) | (man >> 13);
    std::uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return std::uint16_t(half);
}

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
    std::map<std::string, std::size_t> seen_;  // content key -> first entry
    bool finished_ = false;
};

// ---------------------------------------------------------------- reader
struct OpenOptions {
    bool require_dot_vic = true;
    bool verify_crc = true;
    const std::string* sign_key = nullptr;
    bool require_signed = false;
    std::uint64_t cache_bytes = 0;  // 0 = min(f32 weights, 256 MiB)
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
    void* map_handle_ = nullptr;  // Windows section handle
    std::uint64_t file_size_ = 0;
    std::uint64_t data_offset_ = 0;
    std::uint64_t data_region_bytes_ = 0;
    std::uint64_t param_count_ = 0;
    json::Value header_;
    std::vector<TensorEntry> entries_;
    std::unordered_map<std::string, std::size_t> index_;

    // Decoded Huffman table per DF11 tensor, built on first use.
    const codec::HuffmanLut& df11_lut(const TensorEntry& entry) const;

    mutable std::unordered_map<std::string, codec::HuffmanLut> df11_luts_;
    mutable std::unordered_map<std::string, std::vector<float>> cache_;
    mutable std::deque<std::string> cache_order_;
    mutable std::uint64_t cache_bytes_used_ = 0;
    std::uint64_t cache_budget_ = 512ull * 1024 * 1024;
    bool fused_gemv_ = true;
};

}  // namespace vic
