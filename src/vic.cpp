#include "ax/ax.hpp"
#include "ax/devices.hpp"
#include "vic.hpp"

#include <fcntl.h>
#include <sys/stat.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <ctime>
#include <limits>

#include "plat.hpp"
#include "sha256.hpp"

namespace vic {

const char kMagic[8] = {'V', 'I', 'C', 'L', 'L', 'M', '0', '1'};

namespace {

constexpr std::uint32_t kFlagSigned = 1u;

// Prefill batches below this stay on the CPU: the GPU only wins once a few
// tokens amortise the activation upload.
constexpr int kGpuPrefillTokens = 8;

inline void put_u16(std::uint8_t* p, std::uint16_t v) {
    p[0] = std::uint8_t(v);
    p[1] = std::uint8_t(v >> 8);
}
inline void put_u32(std::uint8_t* p, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = std::uint8_t(v >> (8 * i));
}
inline void put_u64(std::uint8_t* p, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = std::uint8_t(v >> (8 * i));
}
inline std::uint16_t get_u16(const std::uint8_t* p) {
    return std::uint16_t(p[0]) | (std::uint16_t(p[1]) << 8);
}
inline std::uint32_t get_u32(const std::uint8_t* p) {
    std::uint32_t v = 0;
    for (int i = 3; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}
inline std::uint64_t get_u64(const std::uint8_t* p) {
    std::uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}

bool ends_with_ci(const std::string& s, const std::string& suffix) {
    if (s.size() < suffix.size()) return false;
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        char a = s[s.size() - suffix.size() + i];
        char b = suffix[i];
        if (std::tolower(static_cast<unsigned char>(a)) != std::tolower(static_cast<unsigned char>(b)))
            return false;
    }
    return true;
}

std::string iso8601_now() {
    std::time_t t = std::time(nullptr);
    std::tm tm{};
    plat::utc_time(t, &tm);
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) { return (v + a - 1) / a * a; }

}  // namespace

// ---------------------------------------------------------------- basics
const char* dtype_name(DType dtype) {
    switch (dtype) {
        case DType::F32: return "f32";
        case DType::F16: return "f16";
        case DType::Q8: return "q8";
        case DType::Q4: return "q4";
        case DType::BF16: return "bf16";
        case DType::BF16X: return "bf16x";
        case DType::DF11: return "df11";
        case DType::ALIAS: return "alias";
    }
    return "?";
}

DType dtype_from_name(const std::string& name) {
    if (name == "f32") return DType::F32;
    if (name == "f16") return DType::F16;
    if (name == "q8") return DType::Q8;
    if (name == "q4") return DType::Q4;
    if (name == "bf16") return DType::BF16;
    if (name == "bf16x") return DType::BF16X;
    if (name == "df11") return DType::DF11;
    throw VicError("unknown storage scheme '" + name +
                   "' (expected f32, f16, q8, q4, bf16, bf16x or df11)");
}

std::uint64_t TensorEntry::n_elements() const {
    std::uint64_t n = 1;
    for (int i = 0; i < ndim; ++i) n *= shape[i];
    return n;
}

std::uint64_t EncodedTensor::n_elements() const {
    std::uint64_t n = 1;
    for (int i = 0; i < ndim; ++i) n *= shape[i];
    return n;
}

std::string human_bytes(std::uint64_t bytes) {
    static const char* units[] = {"B", "KiB", "MiB", "GiB", "TiB"};
    double v = static_cast<double>(bytes);
    int u = 0;
    while (v >= 1024.0 && u < 4) {
        v /= 1024.0;
        ++u;
    }
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.1f %s", v, units[u]);
    return buf;
}

// ---------------------------------------------------------------- fp16

// ---------------------------------------------------------------- matmul
void matmul(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) {
    if (ldy < 0) ldy = out_dim;
    const ax::Kernels& k = ax::kernels();
    if (tokens == 1) {
        if (ax::gpu_gemv_f32(w, x, y, out_dim, in_dim)) return;
        k.gemv_f32(w, x, y, out_dim, in_dim);
        return;
    }
    if (ax::npu_active() != nullptr && tokens >= 2 && ax::npu_gemm_f32(w, x, y, out_dim, in_dim, tokens, ldy)) {
        return;
    }
    if (tokens >= 4 && ax::wide_enabled() && k.gemm_f32_blocked != nullptr) {
        k.gemm_f32_blocked(w, x, y, out_dim, in_dim, tokens, ldy);
        return;
    }
    k.gemm_f32(w, x, y, out_dim, in_dim, tokens, ldy);
}

// ---------------------------------------------------------------- quantise
EncodedTensor quantize_tensor(const std::string& name, const float* src,
                              const std::array<std::uint32_t, 4>& shape, std::uint8_t ndim,
                              const std::string& scheme, std::uint16_t group) {
    EncodedTensor out;
    out.name = name;
    out.shape = shape;
    out.ndim = ndim;
    out.dtype = dtype_from_name(scheme);

    std::uint64_t n = 1;
    for (int i = 0; i < ndim; ++i) n *= shape[i];

    if (out.dtype == DType::F32) {
        out.data.resize(n * 4);
        std::memcpy(out.data.data(), src, n * 4);
        return out;
    }
    if (out.dtype == DType::F16) {
        out.data.resize(n * 2);
        auto* dst = reinterpret_cast<std::uint16_t*>(out.data.data());
        for (std::uint64_t i = 0; i < n; ++i) dst[i] = float_to_half(src[i]);
        return out;
    }
    if (out.dtype == DType::BF16) {
        out.data.resize(n * 2);
        auto* dst = reinterpret_cast<std::uint16_t*>(out.data.data());
        for (std::uint64_t i = 0; i < n; ++i) dst[i] = f32_to_bf16(src[i]);
        return out;
    }
    if (out.dtype == DType::BF16X || out.dtype == DType::DF11) {
        // Leading dimensions fold into rows, so 1-D norms and higher-rank
        // tensors code the same way a matrix does.
        const std::uint32_t cols = ndim == 0 ? 1u : shape[ndim - 1];
        const std::uint32_t rows = static_cast<std::uint32_t>(n / cols);
        const bool ok = out.dtype == DType::BF16X ? codec::bf16x_encode(src, rows, cols, &out.data, &out.scales)
                                                  : codec::df11_encode(src, rows, cols, &out.data, &out.scales);
        if (!ok) throw VicError("tensor '" + name + "' cannot use the " + dtype_name(out.dtype) + " codec");
        return out;
    }
    if (group == 0) throw VicError("quantised tensors need a non-zero group size");
    if (ndim == 2 && shape[1] % group != 0) {
        throw VicError("tensor '" + name + "' has " + std::to_string(shape[1]) +
                       " columns which is not a multiple of group " + std::to_string(group));
    }
    out.group = group;
    std::uint64_t n_groups = (n + group - 1) / group;
    out.scales.resize(n_groups * 2);
    auto* scales = reinterpret_cast<std::uint16_t*>(out.scales.data());

    if (out.dtype == DType::Q8) {
        out.data.resize(n_groups * group);
        auto* q = reinterpret_cast<std::int8_t*>(out.data.data());
        for (std::uint64_t g = 0; g < n_groups; ++g) {
            std::uint64_t begin = g * group;
            std::uint64_t end = std::min<std::uint64_t>(begin + group, n);
            float absmax = 0.0f;
            for (std::uint64_t i = begin; i < end; ++i) absmax = std::max(absmax, std::fabs(src[i]));
            float scale = absmax / 127.0f;
            scales[g] = float_to_half(scale);
            float s = half_to_float(scales[g]);
            float inv = s > 0.0f ? 1.0f / s : 0.0f;
            for (std::uint64_t i = begin; i < end; ++i) {
                long v = std::lrint(src[i] * inv);
                v = std::max(-127L, std::min(127L, v));
                q[i] = static_cast<std::int8_t>(v);
            }
            for (std::uint64_t i = end; i < begin + group; ++i) q[i] = 0;
        }
        return out;
    }

    // Q4: two signed values per byte, stored biased by +8.
    out.data.resize(n_groups * group / 2);
    auto* packed = out.data.data();
    for (std::uint64_t g = 0; g < n_groups; ++g) {
        std::uint64_t begin = g * group;
        std::uint64_t end = std::min<std::uint64_t>(begin + group, n);
        float absmax = 0.0f;
        for (std::uint64_t i = begin; i < end; ++i) absmax = std::max(absmax, std::fabs(src[i]));
        float scale = absmax / 7.0f;
        scales[g] = float_to_half(scale);
        float s = half_to_float(scales[g]);
        float inv = s > 0.0f ? 1.0f / s : 0.0f;
        std::uint8_t* block = packed + g * group / 2;
        for (std::uint64_t j = 0; j < group; j += 2) {
            std::uint64_t i0 = begin + j;
            std::uint64_t i1 = i0 + 1;
            auto quant = [&](std::uint64_t idx) -> std::uint8_t {
                if (idx >= end) return 8;
                long v = std::lrint(src[idx] * inv);
                v = std::max(-8L, std::min(7L, v));
                return static_cast<std::uint8_t>(v + 8);
            };
            std::uint8_t lo = quant(i0);
            std::uint8_t hi = quant(i1);
            block[j / 2] = std::uint8_t(lo | (hi << 4));
        }
    }
    return out;
}

// ---------------------------------------------------------------- dequantise
namespace {

// Locates the streams of a BF16X or DF11 tensor and checks the frame header
// against the directory entry, so a truncated or spliced payload cannot make
// the decoder walk off the mapping.
struct CodecView {
    const std::uint8_t* data = nullptr;     // BF16X row stream, or the DF11 literal plane
    const std::uint8_t* huff = nullptr;     // DF11 exponent stream
    const std::uint32_t* row_off = nullptr;
    const std::uint8_t* lengths = nullptr;  // DF11 code lengths
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
};

// A codec tensor is rows x cols where the trailing dimension is the row width,
// so a 1-D norm codes as a single row.
std::pair<std::uint32_t, std::uint32_t> codec_shape(const TensorEntry& entry) {
    const std::uint32_t cols = entry.ndim == 0 ? 1u : entry.shape[entry.ndim - 1];
    return {static_cast<std::uint32_t>(entry.n_elements() / cols), cols};
}

CodecView codec_view(const TensorEntry& entry, const std::uint8_t* payload) {
    if (entry.scale_nbytes < sizeof(codec::SideHeader)) {
        throw CorruptModelError("tensor '" + entry.name + "' has no codec frame");
    }
    const std::uint8_t* side = payload + entry.data_nbytes();
    codec::SideHeader header;
    std::memcpy(&header, side, sizeof header);
    const bool bf16x = entry.dtype == DType::BF16X;
    if (header.tag != (bf16x ? codec::kBf16xTag : codec::kDf11Tag)) {
        throw CorruptModelError("tensor '" + entry.name + "' has a mismatched codec frame");
    }
    const auto shape = codec_shape(entry);
    if (header.rows != shape.first || header.cols != shape.second) {
        throw CorruptModelError("tensor '" + entry.name + "' codec frame disagrees with its shape");
    }
    CodecView view;
    view.rows = header.rows;
    view.cols = header.cols;
    view.data = payload;
    if (bf16x) {
        view.row_off = reinterpret_cast<const std::uint32_t*>(side + sizeof header);
    } else {
        view.huff = payload + std::size_t(header.rows) * header.cols;
        view.lengths = side + sizeof header;
        view.row_off = reinterpret_cast<const std::uint32_t*>(side + sizeof header + 256);
    }
    return view;
}

// Decodes [row_begin, row_end) of a codec tensor. `cols` is the trailing
// dimension, which is the row width for a matrix and the whole extent for a
// 1-D tensor.
void dequantize_codec_rows(const TensorEntry& entry, const std::uint8_t* payload, std::uint32_t row_begin,
                           std::uint32_t row_end, std::uint32_t cols, float* out) {
    const CodecView view = codec_view(entry, payload);
    codec::HuffmanLut lut;
    if (entry.dtype == DType::DF11) {
        lut.build(view.lengths);
        if (!lut.valid()) throw CorruptModelError("tensor '" + entry.name + "' has an invalid Huffman table");
    }
    std::vector<std::uint16_t> row(cols);
    for (std::uint32_t r = row_begin; r < row_end; ++r) {
        if (entry.dtype == DType::BF16X) {
            codec::bf16x_decode_row(view.data + view.row_off[r], cols, row.data());
        } else {
            codec::df11_decode_row(view.data, view.huff, view.row_off, r, lut, cols, row.data());
        }
        float* dst = out + std::size_t(r - row_begin) * cols;
        for (std::uint32_t c = 0; c < cols; ++c) dst[c] = bf16_to_f32(row[c]);
    }
}

}  // namespace

std::vector<float> dequantize_tensor(const TensorEntry& entry, const std::uint8_t* payload) {
    const std::uint64_t n = entry.n_elements();
    std::vector<float> out(n);
    if (entry.dtype == DType::F32) {
        std::memcpy(out.data(), payload, n * 4);
        return out;
    }
    if (entry.dtype == DType::F16) {
        auto* src = reinterpret_cast<const std::uint16_t*>(payload);
        for (std::uint64_t i = 0; i < n; ++i) out[i] = half_to_float(src[i]);
        return out;
    }
    if (entry.dtype == DType::BF16) {
        auto* src = reinterpret_cast<const std::uint16_t*>(payload);
        for (std::uint64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
        return out;
    }
    if (entry.dtype == DType::BF16X || entry.dtype == DType::DF11) {
        const auto shape = codec_shape(entry);
        dequantize_codec_rows(entry, payload, 0, shape.first, shape.second, out.data());
        return out;
    }
    const std::uint8_t* scales_ptr = payload + entry.data_nbytes();
    auto* scales = reinterpret_cast<const std::uint16_t*>(scales_ptr);
    const std::uint16_t group = entry.group;
    if (group == 0) throw CorruptModelError("quantised tensor has group size 0");
    const std::uint64_t n_groups = (n + group - 1) / group;
    if (entry.dtype == DType::Q8) {
        auto* q = reinterpret_cast<const std::int8_t*>(payload);
        for (std::uint64_t g = 0; g < n_groups; ++g) {
            float s = half_to_float(scales[g]);
            std::uint64_t begin = g * group;
            std::uint64_t end = std::min<std::uint64_t>(begin + group, n);
            for (std::uint64_t i = begin; i < end; ++i) out[i] = float(q[i]) * s;
        }
        return out;
    }
    if (entry.dtype == DType::Q4) {
        for (std::uint64_t g = 0; g < n_groups; ++g) {
            float s = half_to_float(scales[g]);
            std::uint64_t begin = g * group;
            std::uint64_t end = std::min<std::uint64_t>(begin + group, n);
            const std::uint8_t* block = payload + g * group / 2;
            for (std::uint64_t i = begin; i < end; ++i) {
                std::uint64_t j = i - begin;
                std::uint8_t byte = block[j / 2];
                int v = (j % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
                out[i] = float(v - 8) * s;
            }
        }
        return out;
    }
    throw CorruptModelError("unknown storage scheme");
}

void dequantize_rows(const TensorEntry& entry, const std::uint8_t* payload, std::uint32_t row_begin,
                     std::uint32_t row_end, float* out) {
    if (!entry.is_matrix()) throw VicError("dequantize_rows needs a 2-D tensor");
    if (row_begin >= row_end || row_end > entry.rows()) throw VicError("row range out of bounds");
    const std::uint32_t cols = entry.cols();
    if (entry.dtype == DType::F32) {
        std::memcpy(out, payload + std::size_t(row_begin) * cols * 4, std::size_t(row_end - row_begin) * cols * 4);
        return;
    }
    if (entry.dtype == DType::F16) {
        auto* src = reinterpret_cast<const std::uint16_t*>(payload) + std::size_t(row_begin) * cols;
        const std::uint64_t n = std::uint64_t(row_end - row_begin) * cols;
        for (std::uint64_t i = 0; i < n; ++i) out[i] = half_to_float(src[i]);
        return;
    }
    if (entry.dtype == DType::BF16) {
        auto* src = reinterpret_cast<const std::uint16_t*>(payload) + std::size_t(row_begin) * cols;
        const std::uint64_t n = std::uint64_t(row_end - row_begin) * cols;
        for (std::uint64_t i = 0; i < n; ++i) out[i] = bf16_to_f32(src[i]);
        return;
    }
    if (entry.dtype == DType::BF16X || entry.dtype == DType::DF11) {
        dequantize_codec_rows(entry, payload, row_begin, row_end, cols, out);
        return;
    }
    if (entry.group == 0 || cols % entry.group != 0) {
        throw UnsupportedModelError("quantised tensor rows are not group aligned");
    }
    const std::uint32_t groups_per_row = cols / entry.group;
    const std::uint8_t* scales_ptr = payload + entry.data_nbytes();
    auto* scales = reinterpret_cast<const std::uint16_t*>(scales_ptr);
    if (entry.dtype == DType::Q8) {
        const std::int8_t* q = reinterpret_cast<const std::int8_t*>(payload);
        for (std::uint32_t r = row_begin; r < row_end; ++r) {
            const std::int8_t* qrow = q + std::size_t(r) * cols;
            const std::uint16_t* srow = scales + std::size_t(r) * groups_per_row;
            float* orow = out + std::size_t(r - row_begin) * cols;
            for (std::uint32_t g = 0; g < groups_per_row; ++g) {
                float s = half_to_float(srow[g]);
                const std::int8_t* qb = qrow + g * entry.group;
                float* ob = orow + g * entry.group;
                for (std::uint32_t j = 0; j < entry.group; ++j) ob[j] = float(qb[j]) * s;
            }
        }
        return;
    }
    if (entry.dtype == DType::Q4) {
        const std::uint32_t row_bytes = cols / 2;
        for (std::uint32_t r = row_begin; r < row_end; ++r) {
            const std::uint8_t* qrow = payload + std::size_t(r) * row_bytes;
            const std::uint16_t* srow = scales + std::size_t(r) * groups_per_row;
            float* orow = out + std::size_t(r - row_begin) * cols;
            for (std::uint32_t g = 0; g < groups_per_row; ++g) {
                float s = half_to_float(srow[g]);
                const std::uint8_t* qb = qrow + g * entry.group / 2;
                float* ob = orow + g * entry.group;
                for (std::uint32_t j = 0; j < entry.group; ++j) {
                    std::uint8_t byte = qb[j / 2];
                    int v = (j % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
                    ob[j] = float(v - 8) * s;
                }
            }
        }
        return;
    }
    throw CorruptModelError("unknown storage scheme");
}

// ---------------------------------------------------------------- writer
VicWriter::VicWriter(const std::string& path, json::Value header, const std::string* sign_key,
                     std::size_t header_reserve)
    : path_(path), header_(std::move(header)) {
    if (!ends_with_ci(path_, ".vic")) {
        throw NotAVicModelError("VicLLM models live in .vic files; refusing to write '" + path_ + "'");
    }
    header_.set("format", json::Value::string_of("vic"));
    header_.set("format_version", json::Value::number_of(kFormatVersion));

    json::Value runtime = header_.find("runtime") ? *header_.find("runtime") : json::Value::object_of();
    if (!runtime.find("min_abi")) runtime.set("min_abi", json::Value::number_of(kRuntimeAbi));
    if (!runtime.find("requires")) {
        json::Value req = json::Value::array_of();
        req.array.push_back(json::Value::string_of(std::string("vicllm>=") + VIC_VERSION));
        runtime.set("requires", req);
    }
    if (!runtime.find("capabilities")) {
        json::Value caps = json ::Value::array_of();
        caps.array.push_back(json::Value::string_of("exec"));
        runtime.set("capabilities", caps);
    }
    header_.set("runtime", runtime);
    header_.set("producer", json::Value::string_of(std::string("vicc ") + VIC_VERSION));
    if (!header_.find("created")) header_.set("created", json::Value::string_of(iso8601_now()));

    if (sign_key != nullptr) {
        sign_key_ = *sign_key;
        signed_ = true;
        json::Value integrity = json::Value::object_of();
        integrity.set("hmac_sha256", json::Value::string_of(std::string(64, '0')));
        header_.set("integrity", integrity);
    }

    const std::size_t estimate = json::dump(header_, -1).size();
    const std::size_t reserve = std::max<std::size_t>(header_reserve, estimate + 262144);
    data_offset_ = kPreambleSize + align_up(reserve, 64);
    file_ = std::fopen(path_.c_str(), "wb+");
    if (file_ == nullptr) {
        throw VicError("cannot create '" + path_ + "': " + std::strerror(errno));
    }
}

VicWriter::~VicWriter() {
    if (file_ != nullptr) std::fclose(file_);
}

void VicWriter::add(EncodedTensor tensor) {
    if (finished_) throw VicError("writer already finished");
    if (tensor.name.size() > 63) throw VicError("tensor name longer than 63 bytes: " + tensor.name);

    // Tied embeddings and repeated layers ship byte-identical payloads. Write
    // the bytes once and point the second entry at them.
    char key[96];
    std::uint32_t crc = crc32(tensor.data.data(), tensor.data.size());
    crc = crc32(tensor.scales.data(), tensor.scales.size(), crc);
    std::snprintf(key, sizeof key, "%u|%u|%u|%u|%u|%u|%u|%llu|%u", unsigned(tensor.dtype),
                  unsigned(tensor.ndim), unsigned(tensor.shape[0]), unsigned(tensor.shape[1]),
                  unsigned(tensor.shape[2]), unsigned(tensor.shape[3]), unsigned(tensor.group),
                  static_cast<unsigned long long>(tensor.nbytes()), crc);
    const auto hit = seen_.find(key);
    if (hit != seen_.end()) {
        TensorEntry entry;
        entry.name = tensor.name;
        entry.dtype = DType::ALIAS;
        entry.offset = hit->second;  // resolved into the shared payload on read
        entries_.push_back(std::move(entry));
        return;
    }
    seen_.emplace(key, entries_.size());

    const std::uint64_t pad = (kTensorAlign - (cursor_ % kTensorAlign)) % kTensorAlign;
    cursor_ += pad;
    if (std::fseek(file_, static_cast<long>(data_offset_ + cursor_), SEEK_SET) != 0) {
        throw VicError("seek failed while writing " + tensor.name);
    }
    if (!tensor.data.empty()) std::fwrite(tensor.data.data(), 1, tensor.data.size(), file_);
    if (!tensor.scales.empty()) std::fwrite(tensor.scales.data(), 1, tensor.scales.size(), file_);
    if (std::ferror(file_)) throw VicError("write failed for " + tensor.name);

    TensorEntry entry;
    entry.name = tensor.name;
    entry.dtype = tensor.dtype;
    entry.ndim = tensor.ndim;
    entry.group = tensor.group;
    entry.shape = tensor.shape;
    entry.offset = cursor_;
    entry.nbytes = tensor.nbytes();
    entry.scale_nbytes = static_cast<std::uint32_t>(tensor.scales.size());
    entry.crc = crc;
    entries_.push_back(std::move(entry));
    cursor_ += tensor.nbytes();
}

WriteResult VicWriter::finish() {
    if (finished_) throw VicError("writer already finished");
    if (entries_.empty()) throw VicError("refusing to write a .vic model with no tensors");

    std::uint64_t params = 0;
    std::uint64_t fp16_bytes = 0;
    for (const auto& e : entries_) {
        // An aliased entry carries no shape of its own; it still counts as a
        // parameter of the model.
        const std::uint64_t n = e.dtype == DType::ALIAS ? entries_[e.offset].n_elements()
                                                        : e.n_elements();
        params += n;
        fp16_bytes += n * 2;
    }

    json::Value stats = json::Value::object_of();
    stats.set("tensor_count", json::Value::number_of(double(entries_.size())));
    stats.set("params", json::Value::number_of(double(params)));
    stats.set("storage_bytes", json::Value::number_of(double(cursor_)));
    stats.set("fp16_bytes", json::Value::number_of(double(fp16_bytes)));
    stats.set("bits_per_weight", json::Value::number_of(double(cursor_) * 8.0 / double(params)));
    stats.set("compression_vs_fp16", json::Value::number_of(double(fp16_bytes) / double(cursor_)));
    header_.set("stats", stats);

    std::vector<std::uint8_t> dir(entries_.size() * kDirEntrySize, 0);
    std::uint64_t schemes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (std::size_t i = 0; i < entries_.size(); ++i) {
        const TensorEntry& e = entries_[i];
        std::uint8_t* d = dir.data() + i * kDirEntrySize;
        std::memcpy(d, e.name.data(), e.name.size());
        d[64] = static_cast<std::uint8_t>(e.dtype);
        d[65] = e.ndim;
        put_u16(d + 66, e.group);
        for (int k = 0; k < 4; ++k) put_u32(d + 68 + k * 4, e.shape[k]);
        put_u64(d + 84, e.offset);
        put_u64(d + 92, e.nbytes);
        put_u32(d + 100, e.crc);
        put_u32(d + 104, e.scale_nbytes);
        ++schemes[static_cast<int>(e.dtype)];
    }

    json::Value quant = header_.find("quant") ? *header_.find("quant") : json::Value::object_of();
    json::Value counts = json::Value::object_of();
    for (int k = 0; k < 8; ++k) {
        if (schemes[k] > 0) counts.set(dtype_name(DType(k)), json::Value::number_of(double(schemes[k])));
    }
    quant.set("tensor_counts", counts);
    if (!quant.find("scheme")) quant.set("scheme", json::Value::string_of("mixed"));
    header_.set("quant", quant);
    header_.set("tensor_count", json::Value::number_of(double(entries_.size())));

    std::string header_bytes = json::dump(header_, -1);
    if (signed_) {
        json::Value unsigned_header = header_;
        json::Value integrity = json::Value::object_of();
        const json::Value* old = header_.find("integrity");
        if (old != nullptr && old->is_object()) {
            for (const auto& kv : old->object) {
                if (kv.first != "hmac_sha256") integrity.set(kv.first, kv.second);
            }
        }
        unsigned_header.set("integrity", integrity);
        std::string message = "vic-sig-v1";
        message.push_back('\0');
        message += json::dump(unsigned_header, -1);
        message.append(reinterpret_cast<const char*>(dir.data()), dir.size());
        Sha256Digest sig = hmac_sha256(sign_key_, message.data(), message.size());
        json::Value integ = json::Value::object_of();
        integ.set("hmac_sha256", json::Value::string_of(hex(sig)));
        header_.set("integrity", integ);
        header_bytes = json::dump(header_, -1);
    }

    const Sha256Digest digest = sha256(header_bytes);
    const std::uint64_t file_size = data_offset_ + align_up(cursor_, 64);
    if (kPreambleSize + header_bytes.size() + dir.size() > data_offset_) {
        throw VicError("header metadata does not fit its reserved region; rebuild with a larger reserve");
    }

    std::vector<std::uint8_t> preamble(kPreambleSize, 0);
    std::memcpy(preamble.data(), kMagic, 8);
    put_u16(preamble.data() + 8, kFormatVersion);
    put_u16(preamble.data() + 10, kRuntimeAbi);
    put_u32(preamble.data() + 12, signed_ ? kFlagSigned : 0u);
    put_u32(preamble.data() + 16, static_cast<std::uint32_t>(header_bytes.size()));
    put_u32(preamble.data() + 20, static_cast<std::uint32_t>(dir.size()));
    put_u32(preamble.data() + 24, static_cast<std::uint32_t>(entries_.size()));
    put_u64(preamble.data() + 28, data_offset_);
    put_u64(preamble.data() + 36, file_size);
    std::memcpy(preamble.data() + 44, digest.data(), 16);

    if (std::fseek(file_, 0, SEEK_SET) != 0) throw VicError("seek failed");
    std::fwrite(preamble.data(), 1, preamble.size(), file_);
    std::fwrite(header_bytes.data(), 1, header_bytes.size(), file_);
    std::fwrite(dir.data(), 1, dir.size(), file_);
    std::fflush(file_);
    if (std::ferror(file_)) throw VicError("failed writing .vic header");

    if (!plat::truncate_stream(file_, file_size)) {
        throw VicError("failed to size .vic file: " + std::string(std::strerror(errno)));
    }
    std::fclose(file_);
    file_ = nullptr;
    finished_ = true;

    WriteResult result;
    result.file_size = file_size;
    result.data_bytes = cursor_;
    result.param_count = params;
    result.tensor_count = entries_.size();
    return result;
}

// ---------------------------------------------------------------- reader
std::unique_ptr<VicModel> VicModel::open(const std::string& path, const OpenOptions& opts) {
    if (opts.require_dot_vic && !ends_with_ci(path, ".vic")) {
        throw NotAVicModelError("VicLLM only executes .vic files; '" + path + "' is not one");
    }
    std::unique_ptr<VicModel> model(new VicModel());
    model->path_ = path;
    model->fused_gemv_ = opts.fused_gemv;

    model->fd_ = plat::open_read(path.c_str());
    if (model->fd_ < 0) throw VicError("cannot open '" + path + "': " + std::strerror(errno));
    if (!plat::fd_size(model->fd_, &model->file_size_)) throw VicError("cannot stat '" + path + "'");
    if (model->file_size_ < kPreambleSize) {
        throw NotAVicModelError("'" + path + "' is too small to be a .vic model");
    }
    model->map_size_ = static_cast<std::size_t>(model->file_size_);
    plat::Mapping mapping;
    if (!plat::map_read_only(model->fd_, model->map_size_, &mapping)) {
        plat::close_fd(model->fd_);
        model->fd_ = -1;
        throw VicError("cannot map '" + path + "'");
    }
    model->map_ = mapping.data;
    model->map_handle_ = mapping.handle;
    plat::close_fd(model->fd_);
    model->fd_ = -1;

    const std::uint8_t* p = model->map_;
    if (std::memcmp(p, kMagic, 8) != 0) {
        throw NotAVicModelError("'" + path + "' does not start with the VICLLM magic; not a .vic model");
    }
    const std::uint16_t version = get_u16(p + 8);
    const std::uint16_t abi = get_u16(p + 10);
    const std::uint32_t flags = get_u32(p + 12);
    const std::uint32_t header_len = get_u32(p + 16);
    const std::uint32_t dir_len = get_u32(p + 20);
    const std::uint32_t n_tensors = get_u32(p + 24);
    model->data_offset_ = get_u64(p + 28);
    const std::uint64_t declared_size = get_u64(p + 36);

    if (version != kFormatVersion) {
        throw UnsupportedModelError("format version " + std::to_string(version) + " is not supported by this runtime (expects " +
                                   std::to_string(kFormatVersion) + ")");
    }
    if (abi > kRuntimeAbi) {
        throw UnsupportedModelError("model requires VicLLM runtime ABI " + std::to_string(abi) +
                                    "; this runtime is ABI " + std::to_string(kRuntimeAbi));
    }
    if (declared_size != model->file_size_) {
        throw CorruptModelError("file size mismatch: header says " + std::to_string(declared_size) + ", file is " +
                                std::to_string(model->file_size_));
    }
    if (header_len > (64u << 20) || dir_len != n_tensors * kDirEntrySize) {
        throw CorruptModelError("invalid header/directory sizes");
    }
    // The directory sits between the header and the data, so what has to fit
    // is preamble + header + directory; the payload then runs to file_size_.
    if (model->data_offset_ % 64 != 0 || model->data_offset_ > model->file_size_ ||
        kPreambleSize + std::uint64_t(header_len) + dir_len > model->data_offset_) {
        throw CorruptModelError("invalid data offset");
    }

    const std::uint8_t* header_ptr = p + kPreambleSize;
    const std::string header_bytes(reinterpret_cast<const char*>(header_ptr), header_len);
    const Sha256Digest digest = sha256(header_bytes);
    if (std::memcmp(digest.data(), p + 44, 16) != 0) {
        throw CorruptModelError("header digest mismatch (the .vic metadata was modified)");
    }
    try {
        model->header_ = json::parse(header_bytes);
    } catch (const std::exception& e) {
        throw CorruptModelError(std::string("cannot parse .vic header: ") + e.what());
    }

    const json::Value* runtime = model->header_.find("runtime");
    if (runtime != nullptr && runtime->is_object()) {
        const json::Value* min_abi = runtime->find("min_abi");
        if (min_abi != nullptr && min_abi->is_number() && min_abi->number > kRuntimeAbi) {
            throw UnsupportedModelError("model requires runtime ABI " + std::to_string(int(min_abi->number)) +
                                        "; this is ABI " + std::to_string(kRuntimeAbi) + ". Upgrade VicLLM.");
        }
        const json::Value* caps = runtime->find("capabilities");
        bool executable = (caps == nullptr);
        if (caps != nullptr && caps->is_array()) {
            for (const auto& c : caps->array) {
                if (c.is_string() && c.string == "exec") executable = true;
            }
        }
        if (!executable) throw RuntimeLockError("this .vic is not marked executable by VicLLM");
    }

    const json::Value* integrity = model->header_.find("integrity");
    const bool is_signed = (flags & kFlagSigned) != 0;
    if (is_signed) {
        if (opts.sign_key == nullptr) {
            throw RuntimeLockError("this .vic is signed; provide the signing key to execute it");
        }
        if (integrity == nullptr || integrity->find("hmac_sha256") == nullptr) {
            throw CorruptModelError("signed .vic is missing its signature");
        }
        json::Value unsigned_header = model->header_;
        json::Value clean = json::Value::object_of();
        for (const auto& kv : integrity->object) {
            if (kv.first != "hmac_sha256") clean.set(kv.first, kv.second);
        }
        unsigned_header.set("integrity", clean);
        std::string message = "vic-sig-v1";
        message.push_back('\0');
        message += json::dump(unsigned_header, -1);
        message.append(reinterpret_cast<const char*>(header_ptr + header_len), dir_len);
        const Sha256Digest expected = hmac_sha256(*opts.sign_key, message.data(), message.size());
        if (hex(expected) != integrity->find("hmac_sha256")->str_or("")) {
            throw RuntimeLockError("signature mismatch: this .vic was not signed with that key");
        }
    } else if (opts.require_signed) {
        throw RuntimeLockError("this .vic is unsigned and the runtime was asked for signed models only");
    }

    const std::uint8_t* dir_ptr = header_ptr + header_len;
    model->entries_.reserve(n_tensors);
    model->data_region_bytes_ = model->file_size_ - model->data_offset_;
    for (std::uint32_t i = 0; i < n_tensors; ++i) {
        const std::uint8_t* d = dir_ptr + std::size_t(i) * kDirEntrySize;
        TensorEntry e;
        std::size_t name_len = 0;
        while (name_len < 64 && d[name_len] != 0) ++name_len;
        if (name_len == 0 || name_len == 64) throw CorruptModelError("bad tensor name in directory");
        e.name.assign(reinterpret_cast<const char*>(d), name_len);
        e.ndim = d[65];
        if (e.ndim > 4) throw CorruptModelError("bad tensor rank for " + e.name);
        e.dtype = static_cast<DType>(d[64]);
        if (static_cast<int>(e.dtype) > static_cast<int>(DType::ALIAS)) {
            throw CorruptModelError("bad tensor dtype for " + e.name);
        }
        e.group = get_u16(d + 66);
        for (int k = 0; k < 4; ++k) e.shape[k] = get_u32(d + 68 + k * 4);
        e.offset = get_u64(d + 84);
        e.nbytes = get_u64(d + 92);
        e.crc = get_u32(d + 100);
        e.scale_nbytes = get_u32(d + 104);
        if (e.dtype == DType::ALIAS) {
            // offset carries the index of the tensor that owns the bytes.
            if (e.nbytes != 0 || e.scale_nbytes != 0) {
                throw CorruptModelError("alias entry '" + e.name + "' carries a payload");
            }
            if (e.offset >= model->entries_.size()) {
                throw CorruptModelError("alias entry '" + e.name + "' points at a missing tensor");
            }
        } else {
            for (int k = 0; k < e.ndim; ++k) {
                if (e.shape[k] == 0) throw CorruptModelError("zero-sized dimension for " + e.name);
            }
            if (e.scale_nbytes > e.nbytes) throw CorruptModelError("bad scale size for " + e.name);
            if (e.offset + e.nbytes > model->data_region_bytes_) {
                throw CorruptModelError("tensor '" + e.name + "' points outside the data region");
            }
            if ((e.dtype == DType::Q8 || e.dtype == DType::Q4) && e.group == 0) {
                throw CorruptModelError("quantised tensor '" + e.name + "' has no group size");
            }
        }
        if (model->index_.count(e.name) != 0) throw CorruptModelError("duplicate tensor '" + e.name + "'");
        model->index_[e.name] = model->entries_.size();
        model->entries_.push_back(std::move(e));
    }

    // Resolve aliases into a second pointer at shared bytes, so nothing below
    // this point knows the tensor was deduplicated.
    for (std::size_t i = 0; i < model->entries_.size(); ++i) {
        TensorEntry& e = model->entries_[i];
        if (e.dtype != DType::ALIAS) continue;
        const TensorEntry& src = model->entries_[e.offset];
        if (src.dtype == DType::ALIAS) {
            throw CorruptModelError("alias entry '" + e.name + "' chains to another alias");
        }
        e.dtype = src.dtype;
        e.ndim = src.ndim;
        e.group = src.group;
        e.shape = src.shape;
        e.offset = src.offset;
        e.nbytes = src.nbytes;
        e.crc = src.crc;
        e.scale_nbytes = src.scale_nbytes;
        e.aliased = true;
    }

    for (const auto& e : model->entries_) model->param_count_ += e.n_elements();

    if (opts.cache_bytes != 0) {
        model->cache_budget_ = opts.cache_bytes;
    } else {
        // mmap is the point: dequantising a whole model into f32 and holding it
        // would turn a 2 GiB f16 file into 8 GiB of RAM. Cache a window of hot
        // tensors instead and let --cache-mb ask for more.
        const std::uint64_t f32_bytes = model->param_count_ * sizeof(float);
        model->cache_budget_ = std::min<std::uint64_t>(f32_bytes, 256ull << 20);
    }

    if (opts.verify_crc) {
        for (const auto& e : model->entries_) {
            const std::uint32_t crc = crc32(model->payload(e), e.nbytes);
            if (crc != e.crc) {
                throw CorruptModelError("CRC mismatch for tensor '" + e.name + "' (file damaged)");
            }
        }
    }
    return model;
}

VicModel::~VicModel() {
    // The GPU keeps weights resident by host address; the mapping and the f32
    // cache are about to be released, and the next model may land on the same
    // addresses.
    for (const auto& kv : cache_) ax::gpu_forget(kv.second.data(), kv.second.size() * sizeof(float));
    if (map_ != nullptr) ax::gpu_forget(map_, map_size_);
    if (map_ != nullptr) {
        plat::Mapping mapping{map_, map_size_, map_handle_};
        plat::unmap(mapping);
    }
    plat::close_fd(fd_);
}

const TensorEntry* VicModel::find(const std::string& name) const {
    auto it = index_.find(name);
    if (it == index_.end()) return nullptr;
    return &entries_[it->second];
}

const std::uint8_t* VicModel::data(const TensorEntry& entry) const {
    if (data_offset_ + entry.offset + entry.nbytes > file_size_) throw CorruptModelError("tensor out of bounds");
    return map_ + data_offset_ + entry.offset;
}

const std::uint8_t* VicModel::scales(const TensorEntry& entry) const {
    return data(entry) + entry.data_nbytes();
}

std::vector<float> VicModel::tensor_f32(const std::string& name) const {
    const TensorEntry* entry = find(name);
    if (entry == nullptr) throw VicError("missing tensor '" + name + "'");
    return dequantize_tensor(*entry, payload(*entry));
}

const std::vector<float>* VicModel::cache_get(const std::string& name) const {
    auto it = cache_.find(name);
    if (it == cache_.end()) return nullptr;
    for (auto o = cache_order_.begin(); o != cache_order_.end(); ++o) {
        if (*o == name) {
            cache_order_.erase(o);
            break;
        }
    }
    cache_order_.push_back(name);
    return &it->second;
}

void VicModel::cache_put(const std::string& name, std::vector<float>&& weights) const {
    const std::uint64_t bytes = weights.size() * sizeof(float);
    if (bytes > cache_budget_) {
        ax::gpu_forget(weights.data(), bytes);  // freed on return
        return;
    }
    if (auto old = cache_.find(name); old != cache_.end()) {
        ax::gpu_forget(old->second.data(), old->second.size() * sizeof(float));
        cache_bytes_used_ -= old->second.size() * sizeof(float);
        cache_.erase(old);
        for (auto o = cache_order_.begin(); o != cache_order_.end(); ++o) {
            if (*o == name) {
                cache_order_.erase(o);
                break;
            }
        }
    }
    while (cache_bytes_used_ + bytes > cache_budget_ && !cache_order_.empty()) {
        const std::string victim = cache_order_.front();
        cache_order_.pop_front();
        auto it = cache_.find(victim);
        if (it != cache_.end()) {
            ax::gpu_forget(it->second.data(), it->second.size() * sizeof(float));
            cache_bytes_used_ -= it->second.size() * sizeof(float);
            cache_.erase(it);
        }
    }
    cache_bytes_used_ += bytes;
    cache_order_.push_back(name);
    cache_[name] = std::move(weights);
}

void VicModel::clear_cache() {
    for (const auto& kv : cache_) ax::gpu_forget(kv.second.data(), kv.second.size() * sizeof(float));
    cache_.clear();
    cache_order_.clear();
    cache_bytes_used_ = 0;
}

const codec::HuffmanLut& VicModel::df11_lut(const TensorEntry& entry) const {
    auto it = df11_luts_.find(entry.name);
    if (it != df11_luts_.end()) return it->second;
    const std::uint8_t* side = payload(entry) + entry.data_nbytes();
    codec::HuffmanLut lut;
    lut.build(side + sizeof(codec::SideHeader));
    if (!lut.valid()) throw CorruptModelError("tensor '" + entry.name + "' has an invalid Huffman table");
    return df11_luts_.emplace(entry.name, lut).first->second;
}

void VicModel::linear(const std::string& name, const float* x, int tokens, float* y) {
    const TensorEntry* entry = find(name);
    if (entry == nullptr) throw VicError("missing tensor '" + name + "'");
    if (!entry->is_matrix()) throw VicError("tensor '" + name + "' is not a matrix");
    const int out_dim = static_cast<int>(entry->rows());
    const int in_dim = static_cast<int>(entry->cols());
    if (tokens <= 0) return;

    const bool quantized = entry->dtype == DType::Q4 || entry->dtype == DType::Q8;
    if (fused_gemv_ && quantized && entry->group > 0 && in_dim % entry->group == 0) {
        const std::uint8_t* q = payload(*entry);
        const auto* scales = reinterpret_cast<const std::uint16_t*>(q + entry->data_nbytes());
        const ax::Kernels& k = ax::kernels();
        const bool int8 = ax::precision() == ax::Precision::Int8 && entry->group == 32;
        if (tokens == 1) {
            if (entry->dtype == DType::Q4) {
                if (ax::gpu_gemv_q4(q, scales, x, y, out_dim, in_dim, entry->group)) return;
                if (int8 && k.gemv_q4_int8 != nullptr) k.gemv_q4_int8(q, scales, x, y, out_dim, in_dim, entry->group);
                else if (k.gemv_q4_f32 != nullptr) k.gemv_q4_f32(q, scales, x, y, out_dim, in_dim, entry->group);
                else ax::scalar_kernels().gemv_q4_f32(q, scales, x, y, out_dim, in_dim, entry->group);
            } else {
                if (ax::gpu_gemv_q8(reinterpret_cast<const std::int8_t*>(q), scales, x, y, out_dim, in_dim, entry->group)) {
                    return;
                }
                if (int8 && k.gemv_q8_int8 != nullptr) k.gemv_q8_int8(reinterpret_cast<const std::int8_t*>(q), scales, x, y, out_dim, in_dim, entry->group);
                else if (k.gemv_q8_f32 != nullptr) k.gemv_q8_f32(reinterpret_cast<const std::int8_t*>(q), scales, x, y, out_dim, in_dim, entry->group);
                else ax::scalar_kernels().gemv_q8_f32(reinterpret_cast<const std::int8_t*>(q), scales, x, y, out_dim, in_dim, entry->group);
            }
            return;
        }
        // Prefill on the GPU once a batch is big enough to amortise the transfers.
        // An explicitly selected NPU plugin keeps priority.
        if (tokens >= kGpuPrefillTokens && ax::npu_active() == nullptr) {
            const bool done = entry->dtype == DType::Q4
                                  ? ax::gpu_gemm_q4(q, scales, x, y, out_dim, in_dim, tokens, entry->group, out_dim)
                                  : ax::gpu_gemm_q8(reinterpret_cast<const std::int8_t*>(q), scales, x, y, out_dim,
                                                    in_dim, tokens, entry->group, out_dim);
            if (done) return;
        }
        if (int8) {
            if (entry->dtype == DType::Q4 && ax::npu_active() != nullptr &&
                ax::npu_gemm_q4(q, scales, x, y, out_dim, in_dim, tokens, entry->group, out_dim)) {
                return;
            }
            if (entry->dtype == DType::Q8 && ax::npu_active() != nullptr &&
                ax::npu_gemm_q8(reinterpret_cast<const std::int8_t*>(q), scales, x, y, out_dim, in_dim, tokens,
                                entry->group, out_dim)) {
                return;
            }
            if (tokens >= 2 && ax::wide_enabled()) {
                if (entry->dtype == DType::Q4 && k.gemm_q4_int8_wide != nullptr) {
                    k.gemm_q4_int8_wide(q, scales, x, y, out_dim, in_dim, tokens, entry->group, out_dim);
                    return;
                }
                if (entry->dtype == DType::Q8 && k.gemm_q8_int8_wide != nullptr) {
                    k.gemm_q8_int8_wide(reinterpret_cast<const std::int8_t*>(q), scales, x, y, out_dim, in_dim,
                                        tokens, entry->group, out_dim);
                    return;
                }
            }
            if (entry->dtype == DType::Q4 && k.gemm_q4_int8 != nullptr) {
                k.gemm_q4_int8(q, scales, x, y, out_dim, in_dim, tokens, entry->group, out_dim);
                return;
            }
            if (entry->dtype == DType::Q8 && k.gemm_q8_int8 != nullptr) {
                k.gemm_q8_int8(reinterpret_cast<const std::int8_t*>(q), scales, x, y, out_dim, in_dim, tokens, entry->group, out_dim);
                return;
            }
        }
    }
    // bf16-family weights are decoded inside the dot product: a decode step
    // reads each weight once, so a decompressed copy would only double the
    // bytes that move.
    if (is_bf16_family(entry->dtype) && ax::active_device() == nullptr) {
        const std::uint8_t* base = payload(*entry);
        if (entry->dtype == DType::BF16) {
            const auto* w = reinterpret_cast<const std::uint16_t*>(base);
            if (tokens == 1) codec::gemv_bf16(w, x, y, out_dim, in_dim);
            else codec::gemm_bf16(w, x, y, out_dim, in_dim, tokens, out_dim);
            return;
        }
        const CodecView view = codec_view(*entry, base);
        if (entry->dtype == DType::BF16X) {
            if (tokens == 1) codec::gemv_bf16x(view.data, view.row_off, x, y, out_dim, in_dim);
            else codec::gemm_bf16x(view.data, view.row_off, x, y, out_dim, in_dim, tokens, out_dim);
        } else {
            const codec::HuffmanLut& lut = df11_lut(*entry);
            if (tokens == 1) codec::gemv_df11(view.data, view.huff, view.row_off, lut, x, y, out_dim, in_dim);
            else codec::gemm_df11(view.data, view.huff, view.row_off, lut, x, y, out_dim, in_dim, tokens, out_dim);
        }
        return;
    }
    if (const std::vector<float>* cached = cache_get(name)) {
        if (ax::active_device() != nullptr) {
            if (tokens == 1 && ax::device_gemv_f32(cached->data(), x, y, out_dim, in_dim)) return;
            if (tokens > 1 && ax::device_gemm_f32(cached->data(), x, y, out_dim, in_dim, tokens, out_dim)) return;
        }
        matmul(cached->data(), x, y, out_dim, in_dim, tokens);
        return;
    }
    // Half-precision weights are used straight from the mapping: a decode step
    // reads each weight once, so converting inside the dot product halves the
    // bytes that matter and skips the f16 -> f32 pass a cache miss would pay.
    if (entry->dtype == DType::F16 && ax::active_device() == nullptr && ax::f16_direct_enabled()) {
        const ax::Kernels& k = ax::kernels();
        const auto* w = reinterpret_cast<const std::uint16_t*>(payload(*entry));
        if (tokens == 1 && k.gemv_f16 != nullptr) {
            k.gemv_f16(w, x, y, out_dim, in_dim);
            return;
        }
        if (tokens > 1 && k.gemm_f16 != nullptr) {
            k.gemm_f16(w, x, y, out_dim, in_dim, tokens, out_dim);
            return;
        }
    }
    const std::uint64_t bytes = entry->n_elements() * sizeof(float);
    if (bytes <= cache_budget_) {
        std::vector<float> weights = dequantize_tensor(*entry, payload(*entry));
        if (ax::active_device() != nullptr) {
            if (tokens == 1 && ax::device_gemv_f32(weights.data(), x, y, out_dim, in_dim)) {
                cache_put(name, std::move(weights));
                return;
            }
            if (tokens > 1 && ax::device_gemm_f32(weights.data(), x, y, out_dim, in_dim, tokens, out_dim)) {
                cache_put(name, std::move(weights));
                return;
            }
        }
        matmul(weights.data(), x, y, out_dim, in_dim, tokens);
        cache_put(name, std::move(weights));
        return;
    }
    const std::uint64_t target = 16ull << 20;
    std::uint32_t rows_per_chunk = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(1, target / (std::uint64_t(in_dim) * sizeof(float))));
    std::vector<float> buffer(std::size_t(rows_per_chunk) * in_dim);
    for (std::uint32_t r0 = 0; r0 < entry->rows(); r0 += rows_per_chunk) {
        const std::uint32_t r1 = std::min<std::uint32_t>(entry->rows(), r0 + rows_per_chunk);
        dequantize_rows(*entry, payload(*entry), r0, r1, buffer.data());
        matmul(buffer.data(), x, y + r0, static_cast<int>(r1 - r0), in_dim, tokens, out_dim);
        // The scratch buffer is refilled with the next rows at the same address.
        ax::gpu_forget(buffer.data(), buffer.size() * sizeof(float));
    }
}

void VicModel::embedding_rows(const std::string& name, const std::int32_t* ids, int count, float* out) {
    const TensorEntry* entry = find(name);
    if (entry == nullptr) throw VicError("missing embedding tensor '" + name + "'");
    if (!entry->is_matrix()) throw VicError("embedding tensor is not a matrix");
    const std::uint32_t cols = entry->cols();
    // Codec rows gather straight from the mapping: only the requested rows are
    // decoded, instead of decompressing the whole embedding table.
    if (is_bf16_family(entry->dtype)) {
        const std::uint8_t* base = payload(*entry);
        CodecView view;
        if (entry->dtype != DType::BF16) view = codec_view(*entry, base);
        const codec::HuffmanLut* lut = entry->dtype == DType::DF11 ? &df11_lut(*entry) : nullptr;
        std::vector<std::uint16_t> row(cols);
        for (int i = 0; i < count; ++i) {
            const std::int32_t id = ids[i];
            if (id < 0 || std::uint32_t(id) >= entry->rows()) throw VicError("token id out of range");
            float* dst = out + std::size_t(i) * cols;
            if (entry->dtype == DType::BF16) {
                const auto* src = reinterpret_cast<const std::uint16_t*>(base) + std::size_t(id) * cols;
                for (std::uint32_t c = 0; c < cols; ++c) dst[c] = bf16_to_f32(src[c]);
                continue;
            }
            if (entry->dtype == DType::BF16X) {
                codec::bf16x_decode_row(view.data + view.row_off[id], cols, row.data());
            } else {
                codec::df11_decode_row(view.data, view.huff, view.row_off, std::uint32_t(id), *lut, cols,
                                       row.data());
            }
            for (std::uint32_t c = 0; c < cols; ++c) dst[c] = bf16_to_f32(row[c]);
        }
        return;
    }
    if (const std::vector<float>* cached = cache_get(name)) {
        for (int i = 0; i < count; ++i) {
            const std::int32_t id = ids[i];
            if (id < 0 || std::uint32_t(id) >= entry->rows()) throw VicError("token id out of range");
            std::memcpy(out + std::size_t(i) * cols, cached->data() + std::size_t(id) * cols, cols * sizeof(float));
        }
        return;
    }
    for (int i = 0; i < count; ++i) {
        const std::int32_t id = ids[i];
        if (id < 0 || std::uint32_t(id) >= entry->rows()) throw VicError("token id out of range");
        dequantize_rows(*entry, payload(*entry), std::uint32_t(id), std::uint32_t(id) + 1,
                        out + std::size_t(i) * cols);
    }
}

}  // namespace vic
