#include "gguf.hpp"

#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>

#include "arch.hpp"
#include "plat.hpp"
#include "vic.hpp"

namespace vic {
namespace {

constexpr std::uint32_t kGgufMagic = 0x46554747u;  // "GGUF"

enum class MetaType : std::uint32_t {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
};

// A bounds-checked cursor over the mapped file.
class Cursor {
 public:
    Cursor(const std::uint8_t* base, std::size_t size) : base_(base), size_(size) {}

    void need(std::uint64_t n) const {
        if (pos_ + n > size_) throw CorruptModelError("GGUF file ends in the middle of its header");
    }
    std::uint8_t u8() {
        need(1);
        return base_[pos_++];
    }
    std::uint16_t u16() {
        need(2);
        std::uint16_t v = 0;
        std::memcpy(&v, base_ + pos_, 2);
        pos_ += 2;
        return v;
    }
    std::uint32_t u32() {
        need(4);
        std::uint32_t v = 0;
        std::memcpy(&v, base_ + pos_, 4);
        pos_ += 4;
        return v;
    }
    std::uint64_t u64() {
        need(8);
        std::uint64_t v = 0;
        std::memcpy(&v, base_ + pos_, 8);
        pos_ += 8;
        return v;
    }
    std::int64_t i64() { return static_cast<std::int64_t>(u64()); }
    std::string str() {
        const std::uint64_t n = u64();
        need(n);
        std::string s(reinterpret_cast<const char*>(base_ + pos_), static_cast<std::size_t>(n));
        pos_ += n;
        return s;
    }
    std::uint64_t pos() const { return pos_; }

 private:
    const std::uint8_t* base_;
    std::size_t size_;
    std::uint64_t pos_ = 0;
};

json::Value read_value(Cursor& c, MetaType type, int depth) {
    if (depth > 4) throw CorruptModelError("GGUF metadata is nested too deeply");
    switch (type) {
        case MetaType::Uint8: return json::Value::number_of(c.u8());
        case MetaType::Int8: return json::Value::number_of(static_cast<std::int8_t>(c.u8()));
        case MetaType::Uint16: return json::Value::number_of(c.u16());
        case MetaType::Int16: return json::Value::number_of(static_cast<std::int16_t>(c.u16()));
        case MetaType::Uint32: return json::Value::number_of(c.u32());
        case MetaType::Int32: return json::Value::number_of(static_cast<std::int32_t>(c.u32()));
        case MetaType::Float32: {
            const std::uint32_t bits = c.u32();
            float f = 0.0f;
            std::memcpy(&f, &bits, 4);
            return json::Value::number_of(f);
        }
        case MetaType::Bool: return json::Value::boolean_of(c.u8() != 0);
        case MetaType::String: return json::Value::string_of(c.str());
        case MetaType::Uint64: return json::Value::number_of(static_cast<double>(c.u64()));
        case MetaType::Int64: return json::Value::number_of(static_cast<double>(c.i64()));
        case MetaType::Float64: {
            const std::uint64_t bits = c.u64();
            double d = 0.0;
            std::memcpy(&d, &bits, 8);
            return json::Value::number_of(d);
        }
        case MetaType::Array: {
            const MetaType inner = static_cast<MetaType>(c.u32());
            const std::uint64_t count = c.u64();
            if (count > (1ull << 24)) throw CorruptModelError("GGUF metadata array is implausibly long");
            json::Value arr = json::Value::array_of();
            arr.array.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(count, 4096)));
            for (std::uint64_t i = 0; i < count; ++i) arr.array.push_back(read_value(c, inner, depth + 1));
            return arr;
        }
        default:
            throw CorruptModelError("GGUF metadata has an unknown value type " +
                                    std::to_string(static_cast<std::uint32_t>(type)));
    }
}

// The K-quants pack 256 values per block with per-group scales.
constexpr std::uint32_t QK_K = 256;

struct BlockQ2K {
    std::uint8_t scales[16];
    std::uint8_t qs[64];
    std::uint16_t d;
    std::uint16_t dmin;
};
struct BlockQ3K {
    std::uint8_t hmask[32];
    std::uint8_t qs[64];
    std::uint8_t scales[12];
    std::uint16_t d;
};
struct BlockQ4K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::uint8_t scales[12];
    std::uint8_t qs[128];
};
struct BlockQ5K {
    std::uint16_t d;
    std::uint16_t dmin;
    std::uint8_t scales[12];
    std::uint8_t qh[32];
    std::uint8_t qs[128];
};
struct BlockQ6K {
    std::uint8_t ql[128];
    std::uint8_t qh[64];
    std::int8_t scales[16];
    std::uint16_t d;
};

inline float half_at(const std::uint8_t* p) {
    std::uint16_t h = 0;
    std::memcpy(&h, p, 2);
    return half_to_float(h);
}

// The 8 six-bit scales of a K-quant block live in 12 bytes, low nibbles first.
inline void scale_min_k4(int j, const std::uint8_t* q, std::uint8_t* sc, std::uint8_t* m) {
    if (j < 4) {
        *sc = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *sc = static_cast<std::uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<std::uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void dequant_q4_0(const std::uint8_t* src, std::size_t n, float* out) {
    for (std::size_t b = 0; b < n / 32; ++b) {
        const float d = half_at(src + b * 18);
        const std::uint8_t* q = src + b * 18 + 2;
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j] = d * static_cast<float>((q[j] & 0x0F) - 8);
            out[b * 32 + j + 16] = d * static_cast<float>((q[j] >> 4) - 8);
        }
    }
}

void dequant_q4_1(const std::uint8_t* src, std::size_t n, float* out) {
    for (std::size_t b = 0; b < n / 32; ++b) {
        const float d = half_at(src + b * 20);
        const float m = half_at(src + b * 20 + 2);
        const std::uint8_t* q = src + b * 20 + 4;
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j] = d * static_cast<float>(q[j] & 0x0F) + m;
            out[b * 32 + j + 16] = d * static_cast<float>(q[j] >> 4) + m;
        }
    }
}

void dequant_q5_0(const std::uint8_t* src, std::size_t n, float* out) {
    for (std::size_t b = 0; b < n / 32; ++b) {
        const float d = half_at(src + b * 22);
        // ggml keeps the 5th bits before the nibbles: d, qh[4], qs[16].
        std::uint32_t high = 0;
        std::memcpy(&high, src + b * 22 + 2, 4);
        const std::uint8_t* qs = src + b * 22 + 6;
        for (int j = 0; j < 16; ++j) {
            const int x0 = (qs[j] & 0x0F) | (static_cast<int>((high >> j) & 1) << 4);
            const int x1 = (qs[j] >> 4) | (static_cast<int>((high >> (j + 16)) & 1) << 4);
            out[b * 32 + j] = d * static_cast<float>(x0 - 16);
            out[b * 32 + j + 16] = d * static_cast<float>(x1 - 16);
        }
    }
}

void dequant_q5_1(const std::uint8_t* src, std::size_t n, float* out) {
    for (std::size_t b = 0; b < n / 32; ++b) {
        const float d = half_at(src + b * 24);
        const float m = half_at(src + b * 24 + 2);
        // d, m, qh[4], qs[16].
        std::uint32_t high = 0;
        std::memcpy(&high, src + b * 24 + 4, 4);
        const std::uint8_t* qs = src + b * 24 + 8;
        for (int j = 0; j < 16; ++j) {
            const int x0 = (qs[j] & 0x0F) | (static_cast<int>((high >> j) & 1) << 4);
            const int x1 = (qs[j] >> 4) | (static_cast<int>((high >> (j + 16)) & 1) << 4);
            out[b * 32 + j] = d * static_cast<float>(x0) + m;
            out[b * 32 + j + 16] = d * static_cast<float>(x1) + m;
        }
    }
}

void dequant_q8_0(const std::uint8_t* src, std::size_t n, float* out) {
    for (std::size_t b = 0; b < n / 32; ++b) {
        const float d = half_at(src + b * 34);
        const auto* q = reinterpret_cast<const std::int8_t*>(src + b * 34 + 2);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * static_cast<float>(q[j]);
    }
}

void dequant_q2_k(const std::uint8_t* src, std::size_t n, float* out) {
    for (std::size_t b = 0; b < n / QK_K; ++b) {
        const auto* blk = reinterpret_cast<const BlockQ2K*>(src + b * sizeof(BlockQ2K));
        const float d = half_to_float(blk->d);
        const float dmin = half_to_float(blk->dmin);
        const std::uint8_t* q = blk->qs;
        int is = 0;
        float* y = out + b * QK_K;
        for (int half = 0; half < 2; ++half) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                const std::uint8_t s0 = blk->scales[is++];
                const float dl0 = d * static_cast<float>(s0 & 0x0F);
                const float ml0 = dmin * static_cast<float>(s0 >> 4);
                for (int l = 0; l < 16; ++l) y[l] = dl0 * static_cast<float>((q[l] >> shift) & 3) - ml0;
                const std::uint8_t s1 = blk->scales[is++];
                const float dl1 = d * static_cast<float>(s1 & 0x0F);
                const float ml1 = dmin * static_cast<float>(s1 >> 4);
                for (int l = 0; l < 16; ++l) y[16 + l] = dl1 * static_cast<float>((q[16 + l] >> shift) & 3) - ml1;
                shift += 2;
                y += 32;
            }
            q += 32;
        }
    }
}

void dequant_q3_k(const std::uint8_t* src, std::size_t n, float* out) {
    for (std::size_t b = 0; b < n / QK_K; ++b) {
        const auto* blk = reinterpret_cast<const BlockQ3K*>(src + b * sizeof(BlockQ3K));
        const float d_all = half_to_float(blk->d);
        const std::uint8_t* q = blk->qs;
        const std::uint8_t* hm = blk->hmask;
        // 16 six-bit scales: four low nibble pairs in bytes 0..7, their high
        // bits packed two-per-byte in bytes 8..11.
        std::uint32_t aux[4] = {0, 0, 0, 0};
        std::memcpy(aux, blk->scales, 12);
        const std::uint32_t tmp = aux[2];
        const std::uint32_t kmask1 = 0x03030303u;
        const std::uint32_t kmask2 = 0x0f0f0f0fu;
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        const auto* scales = reinterpret_cast<const std::int8_t*>(aux);
        int is = 0;
        std::uint8_t m = 1;
        float* y = out + b * QK_K;
        for (int half = 0; half < 2; ++half) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                const float dl0 = d_all * static_cast<float>(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    const int v = (q[l] >> shift) & 3;
                    y[l] = dl0 * static_cast<float>(v - ((hm[l] & m) ? 0 : 4));
                }
                const float dl1 = d_all * static_cast<float>(scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    const int v = (q[16 + l] >> shift) & 3;
                    y[16 + l] = dl1 * static_cast<float>(v - ((hm[16 + l] & m) ? 0 : 4));
                }
                shift += 2;
                m = static_cast<std::uint8_t>(m << 1);
                y += 32;
            }
            q += 32;
        }
    }
}

void dequant_q4_k(const std::uint8_t* src, std::size_t n, float* out) {
    for (std::size_t b = 0; b < n / QK_K; ++b) {
        const auto* blk = reinterpret_cast<const BlockQ4K*>(src + b * sizeof(BlockQ4K));
        const float d = half_to_float(blk->d);
        const float dmin = half_to_float(blk->dmin);
        const std::uint8_t* q = blk->qs;
        int is = 0;
        float* y = out + b * QK_K;
        for (int j = 0; j < QK_K; j += 64) {
            std::uint8_t sc0, m0, sc1, m1;
            scale_min_k4(is + 0, blk->scales, &sc0, &m0);
            scale_min_k4(is + 1, blk->scales, &sc1, &m1);
            const float d1 = d * static_cast<float>(sc0), lo1 = dmin * static_cast<float>(m0);
            const float d2 = d * static_cast<float>(sc1), lo2 = dmin * static_cast<float>(m1);
            for (int l = 0; l < 32; ++l) y[l] = d1 * static_cast<float>(q[l] & 0x0F) - lo1;
            for (int l = 0; l < 32; ++l) y[32 + l] = d2 * static_cast<float>(q[l] >> 4) - lo2;
            q += 32;
            is += 2;
            y += 64;
        }
    }
}

void dequant_q5_k(const std::uint8_t* src, std::size_t n, float* out) {
    for (std::size_t b = 0; b < n / QK_K; ++b) {
        const auto* blk = reinterpret_cast<const BlockQ5K*>(src + b * sizeof(BlockQ5K));
        const float d = half_to_float(blk->d);
        const float dmin = half_to_float(blk->dmin);
        const std::uint8_t* ql = blk->qs;
        const std::uint8_t* qh = blk->qh;
        int is = 0;
        std::uint8_t u1 = 1, u2 = 2;
        float* y = out + b * QK_K;
        for (int j = 0; j < QK_K; j += 64) {
            std::uint8_t sc0, m0, sc1, m1;
            scale_min_k4(is + 0, blk->scales, &sc0, &m0);
            scale_min_k4(is + 1, blk->scales, &sc1, &m1);
            const float d1 = d * static_cast<float>(sc0), lo1 = dmin * static_cast<float>(m0);
            const float d2 = d * static_cast<float>(sc1), lo2 = dmin * static_cast<float>(m1);
            for (int l = 0; l < 32; ++l) {
                const int v = (ql[l] & 0x0F) + ((qh[l] & u1) ? 16 : 0);
                y[l] = d1 * static_cast<float>(v) - lo1;
            }
            for (int l = 0; l < 32; ++l) {
                const int v = (ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                y[32 + l] = d2 * static_cast<float>(v) - lo2;
            }
            ql += 32;
            is += 2;
            u1 = static_cast<std::uint8_t>(u1 << 2);
            u2 = static_cast<std::uint8_t>(u2 << 2);
            y += 64;
        }
    }
}

void dequant_q6_k(const std::uint8_t* src, std::size_t n, float* out) {
    for (std::size_t b = 0; b < n / QK_K; ++b) {
        const auto* blk = reinterpret_cast<const BlockQ6K*>(src + b * sizeof(BlockQ6K));
        const float d = half_to_float(blk->d);
        const std::uint8_t* ql = blk->ql;
        const std::uint8_t* qh = blk->qh;
        const std::int8_t* sc = blk->scales;
        float* y = out + b * QK_K;
        for (int half = 0; half < 2; ++half) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<std::int8_t>((ql[l] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = static_cast<std::int8_t>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = static_cast<std::int8_t>((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = static_cast<std::int8_t>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
                y[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
                y[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
                y[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

}  // namespace

const char* ggml_type_name(std::uint32_t type) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::F32: return "F32";
        case GgmlType::F16: return "F16";
        case GgmlType::Q4_0: return "Q4_0";
        case GgmlType::Q4_1: return "Q4_1";
        case GgmlType::Q5_0: return "Q5_0";
        case GgmlType::Q5_1: return "Q5_1";
        case GgmlType::Q8_0: return "Q8_0";
        case GgmlType::Q8_1: return "Q8_1";
        case GgmlType::Q2_K: return "Q2_K";
        case GgmlType::Q3_K: return "Q3_K";
        case GgmlType::Q4_K: return "Q4_K";
        case GgmlType::Q5_K: return "Q5_K";
        case GgmlType::Q6_K: return "Q6_K";
        case GgmlType::Q8_K: return "Q8_K";
        case GgmlType::BF16: return "BF16";
    }
    return "unknown";
}

bool ggml_type_supported(std::uint32_t type) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::F32:
        case GgmlType::F16:
        case GgmlType::BF16:
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0:
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K: return true;
        default: return false;
    }
}

std::uint32_t ggml_block_size(std::uint32_t type) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::Q4_0:
        case GgmlType::Q4_1:
        case GgmlType::Q5_0:
        case GgmlType::Q5_1:
        case GgmlType::Q8_0: return 32;
        case GgmlType::Q2_K:
        case GgmlType::Q3_K:
        case GgmlType::Q4_K:
        case GgmlType::Q5_K:
        case GgmlType::Q6_K: return QK_K;
        default: return 1;
    }
}

std::uint64_t ggml_block_bytes(std::uint32_t type) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::F32: return 4;
        case GgmlType::F16: return 2;
        case GgmlType::BF16: return 2;
        case GgmlType::Q4_0: return 18;
        case GgmlType::Q4_1: return 20;
        case GgmlType::Q5_0: return 22;
        case GgmlType::Q5_1: return 24;
        case GgmlType::Q8_0: return 34;
        case GgmlType::Q2_K: return sizeof(BlockQ2K);
        case GgmlType::Q3_K: return sizeof(BlockQ3K);
        case GgmlType::Q4_K: return sizeof(BlockQ4K);
        case GgmlType::Q5_K: return sizeof(BlockQ5K);
        case GgmlType::Q6_K: return sizeof(BlockQ6K);
        default: return 0;
    }
}

std::uint64_t GgufTensor::elems() const {
    std::uint64_t n = 1;
    for (const auto dim : shape) n *= dim;
    return n;
}

std::uint64_t GgufTensor::nbytes() const {
    const std::uint64_t bs = ggml_block_size(type);
    if (bs <= 1) return elems() * ggml_block_bytes(type);
    if (elems() % bs != 0) {
        throw CorruptModelError("tensor '" + name + "' has " + std::to_string(elems()) +
                                " elements, which is not a whole number of " + ggml_type_name(type) + " blocks");
    }
    return (elems() / bs) * ggml_block_bytes(type);
}

GgufFile::GgufFile(const std::string& path) : path_(path) {
    fd_ = plat::open_read(path.c_str());
    if (fd_ < 0) throw VicError("cannot open '" + path + "': " + std::strerror(errno));
    std::uint64_t file_bytes = 0;
    if (!plat::fd_size(fd_, &file_bytes)) throw VicError("cannot stat '" + path + "'");
    size_ = static_cast<std::size_t>(file_bytes);
    plat::Mapping mapping;
    if (!plat::map_read_only(fd_, size_, &mapping)) throw VicError("cannot map '" + path + "'");
    map_ = mapping.data;
    map_handle_ = mapping.handle;
    if (size_ < 24) throw VicError("'" + path + "' is too small to be a GGUF file");

    Cursor c(map_, size_);
    if (c.u32() != kGgufMagic) throw NotAVicModelError("'" + path + "' is not a GGUF file (bad magic)");
    version_ = c.u32();
    if (version_ < 2 || version_ > 3) {
        throw UnsupportedModelError("GGUF version " + std::to_string(version_) + " is not supported (2 and 3 are)");
    }
    const std::uint64_t tensor_count = c.u64();
    const std::uint64_t kv_count = c.u64();
    if (tensor_count > (1ull << 24) || kv_count > (1ull << 20)) throw CorruptModelError("GGUF header is implausible");

    for (std::uint64_t i = 0; i < kv_count; ++i) {
        const std::string key = c.str();
        const MetaType type = static_cast<MetaType>(c.u32());
        metadata_.set(key, read_value(c, type, 0));
    }

    std::uint32_t alignment = 32;
    if (const json::Value* align = metadata_.find("general.alignment"); align != nullptr) {
        const double v = align->num_or(32);
        if (v >= 1 && v <= 4096) alignment = static_cast<std::uint32_t>(v);
    }

    struct RawInfo {
        std::string name;
        std::vector<std::uint64_t> dims;
        std::uint32_t type = 0;
        std::uint64_t offset = 0;
    };
    std::vector<RawInfo> infos;
    infos.reserve(static_cast<std::size_t>(tensor_count));
    for (std::uint64_t i = 0; i < tensor_count; ++i) {
        RawInfo info;
        info.name = c.str();
        const std::uint32_t ndim = c.u32();
        if (ndim == 0 || ndim > 4) throw CorruptModelError("GGUF tensor '" + info.name + "' has a bad rank");
        info.dims.reserve(ndim);
        for (std::uint32_t d = 0; d < ndim; ++d) info.dims.push_back(c.u64());
        info.type = c.u32();
        info.offset = c.u64();
        infos.push_back(std::move(info));
    }

    data_begin_ = (c.pos() + alignment - 1) / alignment * alignment;
    if (data_begin_ > size_) throw CorruptModelError("GGUF data section starts past the end of the file");

    tensors_.reserve(infos.size());
    for (const RawInfo& info : infos) {
        GgufTensor t;
        t.name = info.name;
        t.type = info.type;
        t.offset = info.offset;
        // GGUF dims run fastest-first; HF shapes run slowest-first.
        for (auto it = info.dims.rbegin(); it != info.dims.rend(); ++it) {
            t.shape.push_back(static_cast<std::uint32_t>(*it));
        }
        if (!ggml_type_supported(t.type)) {
            throw UnsupportedModelError("tensor '" + t.name + "' uses " + ggml_type_name(t.type) +
                                        " quantisation, which this build cannot read yet; re-quantise the file to "
                                        "Q4_K_M, Q6_K or Q8_0");
        }
        if (data_begin_ + t.offset + t.nbytes() > size_) {
            throw CorruptModelError("GGUF tensor '" + t.name + "' runs past the end of the file");
        }
        tensors_.push_back(std::move(t));
    }
}

GgufFile::~GgufFile() {
    if (map_ != nullptr) {
        plat::Mapping mapping{map_, size_, map_handle_};
        plat::unmap(mapping);
    }
    plat::close_fd(fd_);
}

const json::Value* GgufFile::meta(const std::string& key) const { return metadata_.find(key); }

std::string GgufFile::meta_string(const std::string& key) const {
    const json::Value* v = metadata_.find(key);
    return v != nullptr && v->is_string() ? v->string : std::string();
}

double GgufFile::meta_number(const std::string& key, double fallback) const {
    const json::Value* v = metadata_.find(key);
    return v != nullptr && v->is_number() ? v->number : fallback;
}

std::uint64_t GgufFile::meta_uint(const std::string& key, std::uint64_t fallback) const {
    const json::Value* v = metadata_.find(key);
    if (v == nullptr || !v->is_number()) return fallback;
    return static_cast<std::uint64_t>(v->number);
}

std::vector<float> GgufFile::get_f32(const GgufTensor& t) const {
    std::vector<float> out(static_cast<std::size_t>(t.elems()));
    ggml_dequantize(t.type, map_ + data_begin_ + t.offset, out.size(), out.data());
    unpermute_qk(t, out);
    return out;
}

// llama.cpp's converter rewrites the q/k rows of a LLaMA-family checkpoint into
// its interleaved-rope order (convert_hf_to_gguf.py: `undo_permute`): rows are
// regrouped as [head][0..d/2)[d/2..d) per head_dim, so the runtime's half-split
// RoPE pairs land next to each other in memory. This converter keeps the HF
// layout, so the permutation has to be undone or every attention score is
// computed from the wrong projection rows.
namespace {
bool arch_permutes_qk(const std::string& arch) {
    return arch == "llama" || arch == "granite" || arch == "llada" || arch == "nanbeige";
}
}  // namespace

void GgufFile::unpermute_qk(const GgufTensor& t, std::vector<float>& data) const {
    const std::size_t dot = t.name.rfind('.');
    if (dot == std::string::npos) return;
    const std::string leaf = t.name.substr(dot + 1);
    const std::string field = t.name.substr(0, dot);
    const bool is_q = field.size() >= 6 && field.compare(field.size() - 6, 6, "attn_q") == 0;
    const bool is_k = field.size() >= 6 && field.compare(field.size() - 6, 6, "attn_k") == 0;
    if (!is_q && !is_k) return;
    if (leaf != "weight" && leaf != "bias") return;

    const std::string arch = meta_string("general.architecture");
    if (!arch_permutes_qk(arch)) return;

    std::uint64_t heads = meta_uint(arch + ".attention.head_count", 0);
    if (!is_q) heads = meta_uint(arch + ".attention.head_count_kv", heads);
    if (heads == 0) return;

    if (t.shape.empty()) return;
    const std::uint64_t rows = t.shape[0];
    if (rows == 0 || rows % heads != 0) return;
    const std::uint64_t cols = t.elems() / rows;
    const std::uint64_t head_dim = rows / heads;
    if (head_dim % 2 != 0) return;

    // Inverse of permute(): row h*head_dim + i*(head_dim/2) + j in HF order is
    // row h*head_dim + 2*j + i in the file.
    std::vector<float> swapped(data.size());
    for (std::uint64_t h = 0; h < heads; ++h) {
        for (std::uint64_t i = 0; i < 2; ++i) {
            for (std::uint64_t j = 0; j < head_dim / 2; ++j) {
                const std::uint64_t dst = (h * head_dim + i * (head_dim / 2) + j) * cols;
                const std::uint64_t src = (h * head_dim + 2 * j + i) * cols;
                std::memcpy(swapped.data() + dst, data.data() + src, cols * sizeof(float));
            }
        }
    }
    data.swap(swapped);
}

void ggml_dequantize(std::uint32_t type, const std::uint8_t* src, std::size_t n, float* out) {
    switch (static_cast<GgmlType>(type)) {
        case GgmlType::F32: std::memcpy(out, src, n * 4); return;
        case GgmlType::F16: {
            const auto* p = reinterpret_cast<const std::uint16_t*>(src);
            for (std::size_t i = 0; i < n; ++i) out[i] = half_to_float(p[i]);
            return;
        }
        case GgmlType::BF16: {
            const auto* p = reinterpret_cast<const std::uint16_t*>(src);
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint32_t bits = std::uint32_t(p[i]) << 16;
                std::memcpy(&out[i], &bits, 4);
            }
            return;
        }
        case GgmlType::Q4_0: dequant_q4_0(src, n, out); return;
        case GgmlType::Q4_1: dequant_q4_1(src, n, out); return;
        case GgmlType::Q5_0: dequant_q5_0(src, n, out); return;
        case GgmlType::Q5_1: dequant_q5_1(src, n, out); return;
        case GgmlType::Q8_0: dequant_q8_0(src, n, out); return;
        case GgmlType::Q2_K: dequant_q2_k(src, n, out); return;
        case GgmlType::Q3_K: dequant_q3_k(src, n, out); return;
        case GgmlType::Q4_K: dequant_q4_k(src, n, out); return;
        case GgmlType::Q5_K: dequant_q5_k(src, n, out); return;
        case GgmlType::Q6_K: dequant_q6_k(src, n, out); return;
        default:
            throw UnsupportedModelError(std::string("cannot dequantise ") + ggml_type_name(type) +
                                        " tensors yet; re-quantise to Q4_K_M, Q6_K or Q8_0");
    }
}

std::string gguf_canonical_name(const std::string& name) {
    if (name == "token_embd.weight") return "model.embed_tokens.weight";
    if (name == "output_norm.weight") return "model.norm.weight";
    if (name == "output.weight") return "lm_head.weight";
    if (name.rfind("blk.", 0) != 0) return std::string();  // rope_freqs, token_types, ...
    const std::size_t dot = name.find('.', 4);
    if (dot == std::string::npos) return std::string();
    const std::string prefix = "model.layers." + name.substr(4, dot - 4) + ".";
    const std::string rest = name.substr(dot + 1);

    struct Map {
        const char* gguf;
        const char* hf;
    };
    static const Map kMap[] = {
        {"attn_norm.weight", "input_layernorm.weight"},
        {"attn_norm.bias", "input_layernorm.bias"},
        {"attn_q.weight", "self_attn.q_proj.weight"},
        {"attn_q.bias", "self_attn.q_proj.bias"},
        {"attn_k.weight", "self_attn.k_proj.weight"},
        {"attn_k.bias", "self_attn.k_proj.bias"},
        {"attn_v.weight", "self_attn.v_proj.weight"},
        {"attn_v.bias", "self_attn.v_proj.bias"},
        {"attn_output.weight", "self_attn.o_proj.weight"},
        {"attn_output.bias", "self_attn.o_proj.bias"},
        {"attn_q_norm.weight", "self_attn.q_norm.weight"},
        {"attn_k_norm.weight", "self_attn.k_norm.weight"},
        {"ffn_norm.weight", "post_attention_layernorm.weight"},
        {"ffn_norm.bias", "post_attention_layernorm.bias"},
        {"post_attention_norm.weight", "pre_feedforward_layernorm.weight"},
        {"post_ffw_norm.weight", "post_feedforward_layernorm.weight"},
        {"ffn_gate.weight", "mlp.gate_proj.weight"},
        {"ffn_gate.bias", "mlp.gate_proj.bias"},
        {"ffn_up.weight", "mlp.up_proj.weight"},
        {"ffn_up.bias", "mlp.up_proj.bias"},
        {"ffn_down.weight", "mlp.down_proj.weight"},
        {"ffn_down.bias", "mlp.down_proj.bias"},
        {"ffn_gate_inp.weight", "mlp.router.weight"},
    };
    for (const Map& m : kMap) {
        if (rest == m.gguf) return prefix + m.hf;
    }
    return std::string();
}

json::Value gguf_config(const json::Value& metadata) {
    const json::Value* arch_value = metadata.find("general.architecture");
    const std::string arch = arch_value != nullptr && arch_value->is_string() ? arch_value->string : std::string();
    if (arch.empty()) return json::Value::object_of();

    std::string type = arch;
    if (arch == "gemma3") type = "gemma3_text";  // llama.cpp names the text tower

    const auto num = [&](const std::string& key, double fallback) {
        const json::Value* v = metadata.find(arch + "." + key);
        return v != nullptr && v->is_number() ? v->number : fallback;
    };
    json::Value config = json::Value::object_of();
    config.set("model_type", json::Value::string_of(type));
    config.set("num_hidden_layers", json::Value::number_of(num("block_count", 0)));
    config.set("hidden_size", json::Value::number_of(num("embedding_length", 0)));
    config.set("num_attention_heads", json::Value::number_of(num("attention.head_count", 0)));
    config.set("num_key_value_heads",
               json::Value::number_of(num("attention.head_count_kv", num("attention.head_count", 0))));
    config.set("intermediate_size", json::Value::number_of(num("feed_forward_length", 0)));
    config.set("max_position_embeddings", json::Value::number_of(num("context_length", 4096)));
    config.set("rms_norm_eps", json::Value::number_of(num("attention.layer_norm_rms_epsilon", 1e-5)));
    if (metadata.find(arch + ".attention.key_length") != nullptr) {
        config.set("head_dim", json::Value::number_of(num("attention.key_length", 0)));
    }
    if (const json::Value* rope = metadata.find(arch + ".rope.freq_base"); rope != nullptr) {
        config.set("rope_theta", json::Value::number_of(rope->num_or(10000.0)));
    }
    if (const json::Value* factor = metadata.find(arch + ".rope.scaling.factor");
        factor != nullptr && factor->num_or(1.0) > 1.0) {
        json::Value scaling = json::Value::object_of();
        scaling.set("type", json::Value::string_of("linear"));
        scaling.set("factor", json::Value::number_of(factor->num_or(1.0)));
        config.set("rope_scaling", std::move(scaling));
    }
    if (const json::Value* experts = metadata.find(arch + ".expert_count"); experts != nullptr) {
        config.set("num_local_experts", json::Value::number_of(experts->num_or(0)));
        config.set("num_experts_per_tok", json::Value::number_of(num("expert_used_count", 2)));
        config.set("intermediate_size",
                   json::Value::number_of(num("expert_feed_forward_length", num("feed_forward_length", 0))));
    }
    if (const json::Value* vocab = metadata.find("tokenizer.ggml.tokens");
        vocab != nullptr && vocab->is_array()) {
        config.set("vocab_size", json::Value::number_of(static_cast<double>(vocab->array.size())));
    }
    if (type == "gemma2" || type == "gemma3_text") {
        if (const json::Value* cap = metadata.find(arch + ".attn_logit_softcapping"); cap != nullptr) {
            config.set("attn_logit_softcapping", json::Value::number_of(cap->num_or(0)));
        }
        if (const json::Value* cap = metadata.find(arch + ".final_logit_softcapping"); cap != nullptr) {
            config.set("final_logit_softcapping", json::Value::number_of(cap->num_or(0)));
        }
        if (const json::Value* win = metadata.find(arch + ".attention.sliding_window"); win != nullptr) {
            config.set("sliding_window", json::Value::number_of(win->num_or(0)));
        }
    }
    return config;
}

json::Value gguf_tokenizer_json(const json::Value& metadata) {
    const json::Value* tokens = metadata.find("tokenizer.ggml.tokens");
    if (tokens == nullptr || !tokens->is_array() || tokens->array.empty()) {
        throw UnsupportedModelError("this GGUF file carries no vocabulary");
    }
    const json::Value* model = metadata.find("tokenizer.ggml.model");
    const std::string kind = model != nullptr && model->is_string() ? model->string : "gpt2";
    if (kind != "gpt2" && kind != "qwen2") {
        throw UnsupportedModelError("this GGUF file uses a '" + kind +
                                    "' (sentencepiece) vocabulary; VicLLM needs BPE merges, so put the model's "
                                    "tokenizer.json next to the .gguf file");
    }
    json::Value vocab = json::Value::object_of();
    for (std::size_t i = 0; i < tokens->array.size(); ++i) {
        if (!tokens->array[i].is_string()) continue;
        vocab.set(tokens->array[i].string, json::Value::number_of(static_cast<double>(i)));
    }
    json::Value bpe = json::Value::object_of();
    bpe.set("type", json::Value::string_of("BPE"));
    bpe.set("vocab", std::move(vocab));
    if (const json::Value* merges = metadata.find("tokenizer.ggml.merges");
        merges != nullptr && merges->is_array()) {
        json::Value list = json::Value::array_of();
        for (const auto& m : merges->array) {
            if (m.is_string()) list.array.push_back(json::Value::string_of(m.string));
        }
        bpe.set("merges", std::move(list));
    }

    json::Value out = json::Value::object_of();
    out.set("model", std::move(bpe));
    // GGUF vocabularies are the GPT-2 byte-level ones, which is exactly what a
    // byte-level BPE tokenizer.json declares.
    json::Value pre = json::Value::object_of();
    pre.set("type", json::Value::string_of("ByteLevel"));
    pre.set("add_prefix_space", json::Value::boolean_of(false));
    pre.set("trim_offsets", json::Value::boolean_of(true));
    pre.set("use_regex", json::Value::boolean_of(true));
    out.set("pre_tokenizer", std::move(pre));
    json::Value decoder = json::Value::object_of();
    decoder.set("type", json::Value::string_of("ByteLevel"));
    out.set("decoder", std::move(decoder));

    const auto id_of = [&](const char* key) -> std::int32_t {
        const json::Value* v = metadata.find(key);
        return v != nullptr && v->is_number() ? static_cast<std::int32_t>(v->num_or(-1)) : -1;
    };
    json::Value added = json::Value::array_of();
    const auto add_token = [&](std::int32_t id, bool special) {
        if (id < 0 || static_cast<std::size_t>(id) >= tokens->array.size()) return;
        if (!tokens->array[static_cast<std::size_t>(id)].is_string()) return;
        json::Value item = json::Value::object_of();
        item.set("id", json::Value::number_of(id));
        item.set("content", json::Value::string_of(tokens->array[static_cast<std::size_t>(id)].string));
        item.set("single_word", json::Value::boolean_of(false));
        item.set("lstrip", json::Value::boolean_of(false));
        item.set("rstrip", json::Value::boolean_of(false));
        item.set("normalized", json::Value::boolean_of(false));
        item.set("special", json::Value::boolean_of(special));
        added.array.push_back(std::move(item));
    };
    add_token(id_of("tokenizer.ggml.bos_token_id"), true);
    add_token(id_of("tokenizer.ggml.eos_token_id"), true);
    add_token(id_of("tokenizer.ggml.padding_token_id"), true);
    add_token(id_of("tokenizer.ggml.unknown_token_id"), true);
    if (const json::Value* types = metadata.find("tokenizer.ggml.token_type");
        types != nullptr && types->is_array()) {
        for (std::size_t i = 0; i < types->array.size(); ++i) {
            const double t = types->array[i].num_or(0);
            if (t == 3.0 || t == 4.0) add_token(static_cast<std::int32_t>(i), true);  // control / user-defined
        }
    }
    if (!added.array.empty()) out.set("added_tokens", std::move(added));
    return out;
}

}  // namespace vic
