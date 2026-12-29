// Weight codecs: BF16X and DF11 (DFloat11).
//
// Both codecs store a matrix as bf16 values re-encoded losslessly, so every
// decoded weight is a 16-bit float pattern that widens to f32 with a shift.
// They differ in where the bits go:
//
//   BF16X  A group of 16 values shares one 8-bit exponent ceiling (emax). Each
//          value keeps its 7-bit mantissa, 1-bit sign, and a 3-bit exponent
//          delta below emax. 8 + 16 + 112 + 48 = 184 bits per 16 values, or
//          11.5 bits per weight. A delta of 7 marks an escape: the byte that
//          follows in the row's escape area holds the real delta (8..15) and
//          the position. A group whose exponent spread exceeds 15 (or that
//          holds inf/NaN) is stored raw: emax 0xFF, then 32 literal bytes.
//
//   DF11   The 8-bit bf16 exponent is Huffman-coded per tensor; the sign and
//          mantissa travel as one literal byte per weight. Exponent entropy in
//          a trained transformer sits near 3 bits, so a weight costs about 11
//          bits while every bit of the original is preserved by construction.
//
// Both are framed per row: row_off[r] .. row_off[r+1] bounds row r, so decode
// can start anywhere and rows decode in parallel. The frame lives in the
// tensor's side blob (the .vic "scales" region) and begins with SideHeader.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace vic {

// bf16 is the interchange format for both codecs.
inline std::uint16_t f32_to_bf16(float v) {
    std::uint32_t x;
    std::memcpy(&x, &v, sizeof x);
    const std::uint32_t lsb = (x >> 16) & 1u;
    x += 0x7FFFu + lsb;  // round to nearest, ties to even
    return static_cast<std::uint16_t>(x >> 16);
}

inline float bf16_to_f32(std::uint16_t bits) {
    const std::uint32_t x = std::uint32_t(bits) << 16;
    float f;
    std::memcpy(&f, &x, sizeof f);
    return f;
}

namespace codec {

constexpr int kGroup = 16;         // BF16X values per group
constexpr int kGroupBytes = 23;    // emax 1 + signs 2 + mantissas 14 + deltas 6
constexpr std::uint8_t kRawGroup = 0xFF;   // emax sentinel: 16 literal bf16 follow
constexpr int kRawGroupBytes = 32;

constexpr std::uint32_t kBf16xTag = 0x42313658u;  // "B16X"
constexpr std::uint32_t kDf11Tag = 0x44463131u;   // "DF11"

struct SideHeader {
    std::uint32_t tag = 0;
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
    std::uint32_t aux = 0;  // DF11: Huffman-coded bytes; BF16X: 0
};

// Side blob sizes, including the header and the rows+1 offset table.
std::size_t bf16x_side_bytes(std::uint32_t rows);
std::size_t df11_side_bytes(std::uint32_t rows);

// Encoders write `data` and `side`. Both return false and leave the outputs
// untouched if the tensor cannot be coded (BF16X refuses an empty tensor).
bool bf16x_encode(const float* src, std::uint32_t rows, std::uint32_t cols, std::vector<std::uint8_t>* data,
                  std::vector<std::uint8_t>* side);
bool df11_encode(const float* src, std::uint32_t rows, std::uint32_t cols, std::vector<std::uint8_t>* data,
                 std::vector<std::uint8_t>* side);

// Canonical Huffman decoder for DF11: a single-level 12-bit lookup table.
struct HuffmanLut {
    static constexpr int kBits = 12;
    std::uint16_t entry[1 << kBits];  // symbol << 4 | code length
    std::uint8_t lengths[256];
    void build(const std::uint8_t* code_lengths);
    bool valid() const { return valid_; }
    bool valid_ = false;
};

// Decoders. `row_off` has rows+1 entries; row r occupies [row_off[r], row_off[r+1]).
void bf16x_decode_row(const std::uint8_t* row, std::uint32_t cols, std::uint16_t* out);
// DF11 rows are split: `other` holds one literal byte per weight (sign<<7|mant),
// `huff` holds the exponent stream, and row_off indexes into `huff`.
void df11_decode_row(const std::uint8_t* other, const std::uint8_t* huff, const std::uint32_t* row_off,
                     std::uint32_t row, const HuffmanLut& lut, std::uint32_t cols, std::uint16_t* out);

// Code-length construction, exposed for the encoder and its tests.
void huffman_lengths(const std::uint32_t* freq, int max_len, std::uint8_t* lengths);

enum class Tier { Scalar = 0, Avx2 = 1, Avx512 = 2, Neon = 3 };
const char* tier_name(Tier tier);
Tier best_tier();

// Fused decode-and-dot kernels. `x` is in_dim wide, `y` gets out_dim values;
// GEMM variants add a token loop with stride `ldy` over `y`.
void gemv_bf16(const std::uint16_t* w, const float* x, float* y, int out_dim, int in_dim);
void gemv_bf16x(const std::uint8_t* data, const std::uint32_t* row_off, const float* x, float* y, int out_dim,
                int in_dim);
void gemv_df11(const std::uint8_t* other, const std::uint8_t* huff, const std::uint32_t* row_off,
               const HuffmanLut& lut, const float* x, float* y, int out_dim, int in_dim);
void gemm_bf16(const std::uint16_t* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy);
void gemm_bf16x(const std::uint8_t* data, const std::uint32_t* row_off, const float* x, float* y, int out_dim,
                int in_dim, int tokens, int ldy);
void gemm_df11(const std::uint8_t* other, const std::uint8_t* huff, const std::uint32_t* row_off,
               const HuffmanLut& lut, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy);

// Explicit tier entry points: the tests drive every tier and compare it with
// the scalar reference, and --isa selects one the way it does for Vic-AX.
void gemv_bf16x_tier(Tier tier, const std::uint8_t* data, const std::uint32_t* row_off, const float* x,
                     float* y, int out_dim, int in_dim);
void gemv_df11_tier(Tier tier, const std::uint8_t* other, const std::uint8_t* huff,
                    const std::uint32_t* row_off, const HuffmanLut& lut, const float* x, float* y, int out_dim,
                    int in_dim);
void gemv_bf16_tier(Tier tier, const std::uint16_t* w, const float* x, float* y, int out_dim, int in_dim);

}  // namespace codec
}  // namespace vic
