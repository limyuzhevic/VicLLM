// BF16X and DF11 codecs, plus the decode-and-dot kernels that consume them.
#include "compress.hpp"

#include <algorithm>
#include <cstring>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ax/ax.hpp"
#include "vic.hpp"  // VIC_PARALLEL / VIC_OMP_FOR

#if defined(__x86_64__) || defined(_M_X64)
#define VIC_CODEC_X86 1
#include <immintrin.h>
#else
#define VIC_CODEC_X86 0
#endif

#if defined(__aarch64__) || defined(_M_ARM64)
#define VIC_CODEC_NEON 1
#include <arm_neon.h>
#else
#define VIC_CODEC_NEON 0
#endif

#if VIC_CODEC_X86
#define CODEC_AVX2 __attribute__((target("avx2,fma")))
#define CODEC_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq")))
#else
#define CODEC_AVX2
#define CODEC_AVX512
#endif

namespace vic::codec {

namespace {

constexpr int kMaxInDim = 1 << 16;

// ---------------------------------------------------------------- BF16X
// 7-bit mantissa field helpers. The mantissa plane is 112 bits, which does not
// fit a machine word, so it is handled as a 14-byte array.
inline std::uint32_t mant_get(const std::uint8_t* plane, int i) {
    const int bit = 7 * i;
    std::uint8_t pair[2] = {plane[bit >> 3], 0};
    if ((bit >> 3) + 1 < 14) pair[1] = plane[(bit >> 3) + 1];
    const std::uint32_t v = (std::uint32_t(pair[1]) << 8) | pair[0];
    return (v >> (bit & 7)) & 0x7Fu;
}

inline void mant_put(std::uint8_t* plane, int i, std::uint32_t value) {
    const int bit = 7 * i;
    for (int b = 0; b < 7; ++b) {
        if ((value >> b) & 1u) plane[(bit + b) >> 3] |= std::uint8_t(1u << ((bit + b) & 7));
    }
}

void bf16x_encode_group(const std::uint16_t* v, std::uint8_t* g, std::vector<std::uint8_t>* esc) {
    std::uint16_t e[kGroup];
    std::uint16_t emax = 0, emin = 0xFF;
    bool nonfinite = false;
    for (int i = 0; i < kGroup; ++i) {
        e[i] = static_cast<std::uint16_t>((v[i] >> 7) & 0xFFu);
        if (e[i] == 0xFFu) nonfinite = true;
        emax = std::max(emax, e[i]);
        emin = std::min(emin, e[i]);
    }
    if (nonfinite || std::uint32_t(emax - emin) > 15u) {
        g[0] = kRawGroup;
        std::memset(g + 1, 0, kGroupBytes - 1);
        const std::size_t at = esc->size();
        esc->resize(at + kRawGroupBytes);
        std::memcpy(esc->data() + at, v, kRawGroupBytes);
        return;
    }
    std::memset(g, 0, kGroupBytes);
    g[0] = static_cast<std::uint8_t>(emax);
    std::uint32_t signs = 0;
    std::uint64_t delta = 0;
    for (int i = 0; i < kGroup; ++i) {
        signs |= (std::uint32_t(v[i] >> 15) & 1u) << i;
        mant_put(g + 3, i, v[i] & 0x7Fu);
        const std::uint32_t d = std::uint32_t(emax - e[i]);
        if (d <= 6) {
            delta |= std::uint64_t(d) << (3 * i);
        } else {
            delta |= std::uint64_t(7) << (3 * i);
            esc->push_back(static_cast<std::uint8_t>((i << 4) | d));
        }
    }
    std::memcpy(g + 1, &signs, 2);
    std::memcpy(g + 17, &delta, 6);
}

void bf16x_decode_group(const std::uint8_t* g, std::uint16_t* out, const std::uint8_t** esc) {
    if (g[0] == kRawGroup) {
        std::memcpy(out, *esc, kRawGroupBytes);
        *esc += kRawGroupBytes;
        return;
    }
    const std::uint32_t emax = g[0];
    std::uint32_t signs;
    std::memcpy(&signs, g + 1, 2);
    std::uint64_t delta = 0;
    std::memcpy(&delta, g + 17, 6);

    std::uint8_t d[kGroup];
    for (int i = 0; i < kGroup; ++i) d[i] = static_cast<std::uint8_t>((delta >> (3 * i)) & 7u);
    // Escapes follow the fixed streams in element order and name their position.
    for (int i = 0; i < kGroup; ++i) {
        if (d[i] != 7) continue;
        const std::uint8_t code = **esc;
        *esc += 1;
        const int pos = code >> 4;
        if (pos >= kGroup) throw std::runtime_error("BF16X escape names an out-of-range position");
        d[pos] = static_cast<std::uint8_t>(code & 0x0F);
    }
    for (int i = 0; i < kGroup; ++i) {
        const std::uint32_t e = emax - d[i];
        const std::uint32_t m = mant_get(g + 3, i);
        const std::uint32_t s = (signs >> i) & 1u;
        out[i] = static_cast<std::uint16_t>((s << 15) | ((e & 0xFFu) << 7) | m);
    }
}

struct BitWriter {
    std::vector<std::uint8_t>* out;
    std::uint64_t buf = 0;
    int bits = 0;
    void put(std::uint32_t code, int len) {
        buf = (buf << len) | code;
        bits += len;
        while (bits >= 8) {
            bits -= 8;
            out->push_back(static_cast<std::uint8_t>(buf >> bits));
        }
        buf &= (bits == 0) ? 0ull : ((1ull << bits) - 1);
    }
    void flush() {
        if (bits > 0) {
            out->push_back(static_cast<std::uint8_t>(buf << (8 - bits)));
            buf = 0;
            bits = 0;
        }
    }
};

struct BitReader {
    const std::uint8_t* p;
    const std::uint8_t* end;
    std::uint64_t buf = 0;
    int bits = 0;
    inline std::uint32_t peek(int n) {
        while (bits < n) {
            buf = (buf << 8) | (p < end ? *p++ : 0);
            bits += 8;
        }
        return static_cast<std::uint32_t>((buf >> (bits - n)) & ((1ull << n) - 1));
    }
    inline void consume(int n) { bits -= n; }
};

void canonical_codes(const std::uint8_t* lengths, std::uint32_t* codes) {
    std::vector<std::pair<int, int>> order;
    for (int s = 0; s < 256; ++s) {
        if (lengths[s] != 0) order.emplace_back(lengths[s], s);
    }
    std::sort(order.begin(), order.end());
    std::uint32_t code = 0;
    int prev = order.empty() ? 0 : order.front().first;
    for (const auto& item : order) {
        code <<= (item.first - prev);
        prev = item.first;
        codes[item.second] = code;
        ++code;
    }
}

// ---------------------------------------------------------------- dot kernels
inline float dot_bf16_scalar(const std::uint16_t* w, const float* x, int n) {
    float a0 = 0.0f, a1 = 0.0f;
    int k = 0;
    for (; k + 1 < n; k += 2) {
        a0 += bf16_to_f32(w[k]) * x[k];
        a1 += bf16_to_f32(w[k + 1]) * x[k + 1];
    }
    if (k < n) a0 += bf16_to_f32(w[k]) * x[k];
    return a0 + a1;
}

#if VIC_CODEC_X86
CODEC_AVX2 float dot_bf16_avx2(const std::uint16_t* w, const float* x, int n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 15 < n; k += 16) {
        const __m256 w0 = _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k))), 16));
        const __m256 w1 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k + 8))), 16));
        a0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x + k), a0);
        a1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x + k + 8), a1);
    }
    const __m256 s = _mm256_add_ps(a0, a1);
    float lane[8];
    _mm256_storeu_ps(lane, s);
    float acc = ((lane[0] + lane[1]) + (lane[2] + lane[3])) + ((lane[4] + lane[5]) + (lane[6] + lane[7]));
    for (; k < n; ++k) acc += bf16_to_f32(w[k]) * x[k];
    return acc;
}

CODEC_AVX512 float dot_bf16_avx512(const std::uint16_t* w, const float* x, int n) {
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    int k = 0;
    for (; k + 31 < n; k += 32) {
        const __m512 w0 = _mm512_castsi512_ps(
            _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k))), 16));
        const __m512 w1 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k + 16))), 16));
        a0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + k), a0);
        a1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + k + 16), a1);
    }
    float acc = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    for (; k < n; ++k) acc += bf16_to_f32(w[k]) * x[k];
    return acc;
}

// Decodes one group into f32 lanes. The bf16 pattern shifted left by 16 is the
// f32 pattern, so the whole group is one integer expression. Returns false when
// the group needs the escape or raw path, leaving the escape cursor untouched.
CODEC_AVX512 inline __attribute__((always_inline)) bool bf16x_group_f32_avx512(const std::uint8_t* g, const std::uint8_t** esc, __m512* out) {
    if (g[0] == kRawGroup) {
        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(*esc));
        *esc += kRawGroupBytes;
        *out = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
        return true;
    }
    std::uint32_t signs;
    std::memcpy(&signs, g + 1, 2);
    std::uint64_t m_lo, m_hi, d48;
    std::memcpy(&m_lo, g + 3, 8);
    std::memcpy(&m_hi, g + 10, 8);
    std::memcpy(&d48, g + 17, 6);

    const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i sign_v =
        _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(static_cast<int>(signs)), lane), _mm512_set1_epi32(1));
    const __m512i mshift = _mm512_setr_epi64(0, 7, 14, 21, 28, 35, 42, 49);
    const __m512i mask7 = _mm512_set1_epi64(0x7F);
    const __m512i mant_lo =
        _mm512_and_si512(_mm512_srlv_epi64(_mm512_set1_epi64(static_cast<long long>(m_lo)), mshift), mask7);
    const __m512i mant_hi =
        _mm512_and_si512(_mm512_srlv_epi64(_mm512_set1_epi64(static_cast<long long>(m_hi)), mshift), mask7);
    const __m512i dshift = _mm512_setr_epi64(0, 3, 6, 9, 12, 15, 18, 21);
    const __m512i mask3 = _mm512_set1_epi64(7);
    const __m512i d_lo = _mm512_and_si512(
        _mm512_srlv_epi64(_mm512_set1_epi64(static_cast<long long>(d48)), dshift), mask3);
    const __m512i d_hi = _mm512_and_si512(
        _mm512_srlv_epi64(_mm512_set1_epi64(static_cast<long long>(d48 >> 24)), dshift), mask3);
    const __m512i delta =
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi64_epi32(d_lo)), _mm512_cvtepi64_epi32(d_hi), 1);
    const __m512i mant =
        _mm512_inserti64x4(_mm512_castsi256_si512(_mm512_cvtepi64_epi32(mant_lo)), _mm512_cvtepi64_epi32(mant_hi), 1);
    const __m512i exp = _mm512_sub_epi32(_mm512_set1_epi32(static_cast<int>(g[0])), delta);
    const __m512i bits = _mm512_or_si512(
        _mm512_or_si512(_mm512_slli_epi32(sign_v, 31), _mm512_slli_epi32(exp, 23)), _mm512_slli_epi32(mant, 16));
    __m512 v = _mm512_castsi512_ps(bits);
    // A delta of 7 marks an escape: the lane is rebuilt from the row's escape
    // area. Trained weights hit this for a few percent of values, so the lanes
    // are patched in place rather than sending the whole group down a scalar
    // path.
    __mmask16 escaped = _mm512_cmpeq_epi32_mask(delta, _mm512_set1_epi32(7));
    while (escaped != 0) {
        escaped = static_cast<__mmask16>(escaped & (escaped - 1));
        const std::uint8_t code = **esc;
        *esc += 1;
        const int pos = code >> 4;
        const std::uint32_t e = std::uint32_t(g[0]) - (code & 0x0F);
        const std::uint16_t pattern = static_cast<std::uint16_t>(((signs >> pos) & 1u) << 15) |
                                      static_cast<std::uint16_t>((e & 0xFFu) << 7) |
                                      static_cast<std::uint16_t>(mant_get(g + 3, pos));
        v = _mm512_mask_mov_ps(v, static_cast<__mmask16>(1u << pos), _mm512_set1_ps(bf16_to_f32(pattern)));
    }
    *out = v;
    return true;
}
#endif

// Fused single-row paths: the group's f32 lanes go straight into the
// accumulator, so a decode step never touches memory. Batch-1 decode is the
// case this exists for; the GEMM path below keeps a decoded row buffer because
// there every decoded value feeds several tokens.
CODEC_AVX512 float bf16x_row_dot_avx512(const std::uint8_t* row, const float* x, int cols) {
    const std::uint32_t ng = (cols + kGroup - 1) / kGroup;
    const std::uint8_t* esc = row + std::size_t(ng) * kGroupBytes;
    const std::uint32_t full = static_cast<std::uint32_t>(cols) / kGroup;
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    std::uint32_t g = 0;
    // Two groups per step: the escape test is a branch in the hot loop, so the
    // common case pays it once per 32 weights instead of once per 16.
    for (; g + 1 < full; g += 2) {
        const std::uint8_t* g0 = row + std::size_t(g) * kGroupBytes;
        const std::uint8_t* g1 = g0 + kGroupBytes;
        __m512 v0, v1;
        if (bf16x_group_f32_avx512(g0, &esc, &v0) && bf16x_group_f32_avx512(g1, &esc, &v1)) {
            a0 = _mm512_fmadd_ps(v0, _mm512_loadu_ps(x + std::size_t(g) * kGroup), a0);
            a1 = _mm512_fmadd_ps(v1, _mm512_loadu_ps(x + std::size_t(g + 1) * kGroup), a1);
        } else {
            // Neither call consumed the escape cursor, so redo both the slow way.
            std::uint16_t t0[kGroup], t1[kGroup];
            bf16x_decode_group(g0, t0, &esc);
            bf16x_decode_group(g1, t1, &esc);
            a0 = _mm512_fmadd_ps(
                _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(t0))), 16)),
                _mm512_loadu_ps(x + std::size_t(g) * kGroup), a0);
            a1 = _mm512_fmadd_ps(
                _mm512_castsi512_ps(_mm512_slli_epi32(
                    _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(t1))), 16)),
                _mm512_loadu_ps(x + std::size_t(g + 1) * kGroup), a1);
        }
    }
    for (; g < full; ++g) {
        const std::uint8_t* group = row + std::size_t(g) * kGroupBytes;
        __m512 v;
        if (!bf16x_group_f32_avx512(group, &esc, &v)) {
            std::uint16_t tmp[kGroup];
            bf16x_decode_group(group, tmp, &esc);
            v = _mm512_castsi512_ps(_mm512_slli_epi32(
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(tmp))), 16));
        }
        a0 = _mm512_fmadd_ps(v, _mm512_loadu_ps(x + std::size_t(g) * kGroup), a0);
    }
    float acc = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    if (full < ng) {
        std::uint16_t tmp[kGroup];
        bf16x_decode_group(row + std::size_t(full) * kGroupBytes, tmp, &esc);
        for (std::uint32_t i = 0; full * kGroup + i < static_cast<std::uint32_t>(cols); ++i) {
            acc += bf16_to_f32(tmp[i]) * x[full * kGroup + i];
        }
    }
    return acc;
}

CODEC_AVX512 float df11_row_dot_avx512(const std::uint8_t* other, const std::uint8_t* huff,
                                       const std::uint32_t* row_off, const HuffmanLut& lut, std::uint32_t row,
                                       const float* x, int cols) {
    const std::uint8_t* p = huff + row_off[row];
    const std::uint8_t* lit = other + std::size_t(row) * cols;
    const std::uint16_t* table = lut.entry;
    std::uint64_t buf = 0;
    int bits = 0;
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    const __m256i mask80 = _mm256_set1_epi16(0x80);
    const __m256i mask7F = _mm256_set1_epi16(0x7F);
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        alignas(32) std::uint8_t exps[16];
        for (int i = 0; i < 16; ++i) {
            if (bits <= 31) {
                // Codes run most-significant bit first across the bytes, so the
                // next four bytes are assembled big-endian. The stream keeps
                // four pad bytes past the last row, so this read is always in
                // bounds.
                buf = (buf << 32) | (std::uint64_t(p[0]) << 24) | (std::uint64_t(p[1]) << 16) |
                      (std::uint64_t(p[2]) << 8) | std::uint64_t(p[3]);
                p += 4;
                bits += 32;
            }
            const std::uint16_t e = table[(buf >> (bits - HuffmanLut::kBits)) & 0xFFFu];
            bits -= e & 0x0F;
            exps[i] = static_cast<std::uint8_t>(e >> 4);
        }
        const __m256i l16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(lit + c)));
        const __m256i e16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(exps)));
        const __m256i v16 = _mm256_or_si256(
            _mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(l16, mask80), 8), _mm256_slli_epi16(e16, 7)),
            _mm256_and_si256(l16, mask7F));
        const __m512 wv =
            _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16));
        if (((c >> 4) & 1) == 0) a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x + c), a0);
        else a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x + c), a1);
    }
    float acc = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    for (; c < cols; ++c) {
        if (bits <= 31) {
            buf = (buf << 32) | (std::uint64_t(p[0]) << 24) | (std::uint64_t(p[1]) << 16) |
                  (std::uint64_t(p[2]) << 8) | std::uint64_t(p[3]);
            p += 4;
            bits += 32;
        }
        const std::uint16_t e = table[(buf >> (bits - HuffmanLut::kBits)) & 0xFFFu];
        bits -= e & 0x0F;
        const std::uint8_t l = lit[c];
        const std::uint16_t v = static_cast<std::uint16_t>((std::uint16_t(e >> 4) << 7) |
                                                           (std::uint16_t(l & 0x80u) << 8) | (l & 0x7Fu));
        acc += bf16_to_f32(v) * x[c];
    }
    return acc;
}

#if VIC_CODEC_NEON
float dot_bf16_neon(const std::uint16_t* w, const float* x, int n) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 7 < n; k += 8) {
        const uint16x8_t wv = vld1q_u16(w + k);
        a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(wv)), 16)), vld1q_f32(x + k));
        a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(wv)), 16)), vld1q_f32(x + k + 4));
    }
    float acc = vaddvq_f32(vaddq_f32(a0, a1));
    for (; k < n; ++k) acc += bf16_to_f32(w[k]) * x[k];
    return acc;
}
#endif

float dot_bf16_tier(Tier tier, const std::uint16_t* w, const float* x, int n) {
#if VIC_CODEC_X86
    if (tier == Tier::Avx512 && ax::cpu().avx512f) return dot_bf16_avx512(w, x, n);
    if (tier == Tier::Avx2 && ax::cpu().avx2) return dot_bf16_avx2(w, x, n);
#elif VIC_CODEC_NEON
    if (tier == Tier::Neon) return dot_bf16_neon(w, x, n);
#endif
    (void)tier;
    return dot_bf16_scalar(w, x, n);
}

#if VIC_CODEC_X86
CODEC_AVX512 void bf16x_decode_row_avx512(const std::uint8_t* row, std::uint32_t ng, std::uint16_t* out) {
    const std::uint8_t* esc = row + std::size_t(ng) * kGroupBytes;
    for (std::uint32_t g = 0; g < ng; ++g) {
        const std::uint8_t* group = row + std::size_t(g) * kGroupBytes;
        __m512 v;
        if (bf16x_group_f32_avx512(group, &esc, &v)) {
            // The group arrives as f32 patterns; the bf16 pattern is the high
            // half of each lane, so shift back down before narrowing.
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + std::size_t(g) * kGroup),
                                _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_castps_si512(v), 16)));
        } else {
            bf16x_decode_group(group, out + std::size_t(g) * kGroup, &esc);
        }
    }
}
#endif

void bf16x_decode_row_tier(Tier tier, const std::uint8_t* row, std::uint32_t cols, std::uint16_t* out) {
    const std::uint32_t ng = (cols + kGroup - 1) / kGroup;
#if VIC_CODEC_X86
    if (tier == Tier::Avx512 && ax::cpu().avx512f) {
        bf16x_decode_row_avx512(row, ng, out);
        return;
    }
#endif
    (void)tier;
    const std::uint8_t* esc = row + std::size_t(ng) * kGroupBytes;
    for (std::uint32_t g = 0; g < ng; ++g) {
        bf16x_decode_group(row + std::size_t(g) * kGroupBytes, out + std::size_t(g) * kGroup, &esc);
    }
}

void df11_decode_row_tier(Tier tier, const std::uint8_t* other, const std::uint8_t* huff,
                          const std::uint32_t* row_off, const HuffmanLut& lut, std::uint32_t row,
                          std::uint32_t cols, std::uint16_t* out) {
    (void)tier;
    BitReader br{huff + row_off[row], huff + row_off[row + 1] + 4};
    const std::uint8_t* lit = other + std::size_t(row) * cols;
    for (std::uint32_t c = 0; c < cols; ++c) {
        const std::uint16_t fill = lut.entry[br.peek(HuffmanLut::kBits)];
        br.consume(fill & 0x0F);
        const std::uint8_t l = lit[c];
        out[c] = static_cast<std::uint16_t>((std::uint16_t(fill >> 4) << 7) | (std::uint16_t(l & 0x80u) << 8) |
                                            (l & 0x7Fu));
    }
}

// One row buffer per thread, reused across every row that thread owns.
struct RowScratch {
    std::vector<std::uint16_t> buf;
    explicit RowScratch(int in_dim) : buf(std::size_t((in_dim + kGroup - 1) / kGroup) * kGroup) {}
};

template <class Decode>
void gemm_body(Tier tier, int out_dim, int in_dim, int tokens, const float* x, float* y, int ldy,
               const Decode& decode_row) {
    if (in_dim <= 0 || in_dim > kMaxInDim) throw std::runtime_error("codec GEMM: unsupported in_dim");
    VIC_PARALLEL
    {
        RowScratch scratch(in_dim);
        VIC_OMP_FOR
        for (int o = 0; o < out_dim; ++o) {
            decode_row(o, scratch.buf.data());
            for (int t = 0; t < tokens; ++t) {
                y[std::size_t(t) * ldy + o] =
                    dot_bf16_tier(tier, scratch.buf.data(), x + std::size_t(t) * in_dim, in_dim);
            }
        }
    }
}

}  // namespace

// ---------------------------------------------------------------- Huffman
void huffman_lengths(const std::uint32_t* freq, int max_len, std::uint8_t* lengths) {
    std::memset(lengths, 0, 256);
    struct Node {
        std::uint64_t freq;
        int node;
        bool operator<(const Node& o) const { return freq > o.freq; }
    };
    std::vector<int> parent;
    std::vector<int> leaf_of;  // symbol -> leaf node index
    leaf_of.assign(256, -1);
    std::priority_queue<Node> pq;
    int used = 0;
    for (int s = 0; s < 256; ++s) {
        if (freq[s] == 0) continue;
        parent.push_back(-1);
        leaf_of[static_cast<std::size_t>(s)] = static_cast<int>(parent.size()) - 1;
        pq.push(Node{freq[s], leaf_of[static_cast<std::size_t>(s)]});
        ++used;
    }
    if (used == 0) return;
    if (used == 1) {
        for (int s = 0; s < 256; ++s) {
            if (freq[s] != 0) lengths[s] = 1;
        }
        return;
    }
    while (pq.size() > 1) {
        const Node a = pq.top();
        pq.pop();
        const Node b = pq.top();
        pq.pop();
        parent.push_back(-1);
        const int n = static_cast<int>(parent.size()) - 1;
        parent[static_cast<std::size_t>(a.node)] = n;
        parent[static_cast<std::size_t>(b.node)] = n;
        pq.push(Node{a.freq + b.freq, n});
    }
    for (int s = 0; s < 256; ++s) {
        if (leaf_of[static_cast<std::size_t>(s)] < 0) continue;
        int depth = 0;
        for (int n = leaf_of[static_cast<std::size_t>(s)]; parent[static_cast<std::size_t>(n)] >= 0;
             n = parent[static_cast<std::size_t>(n)]) {
            ++depth;
        }
        lengths[s] = static_cast<std::uint8_t>(depth);
    }
    // Length-limit: clamping shortens the long codes and raises the Kraft sum
    // above 1, so lengthen the shortest codes until the code is prefix-free
    // again. Incomplete codes are fine; only prefix-freeness matters.
    bool clamped = false;
    for (int s = 0; s < 256; ++s) {
        if (lengths[s] > max_len) {
            lengths[s] = static_cast<std::uint8_t>(max_len);
            clamped = true;
        }
    }
    if (!clamped) return;
    const long long limit = 1LL << max_len;
    for (int guard = 0; guard < 4096; ++guard) {
        long long kraft = 0;
        for (int s = 0; s < 256; ++s) {
            if (lengths[s] != 0) kraft += 1LL << (max_len - lengths[s]);
        }
        if (kraft <= limit) break;
        int best = -1;
        for (int s = 0; s < 256; ++s) {
            if (lengths[s] == 0 || lengths[s] >= max_len) continue;
            if (best < 0 || lengths[s] < lengths[best] ||
                (lengths[s] == lengths[best] && freq[s] < freq[best])) {
                best = s;
            }
        }
        if (best < 0) break;
        ++lengths[best];
    }
}

void HuffmanLut::build(const std::uint8_t* code_lengths) {
    std::memset(entry, 0, sizeof entry);
    std::memcpy(lengths, code_lengths, 256);
    valid_ = false;
    std::vector<std::pair<int, int>> order;
    for (int s = 0; s < 256; ++s) {
        if (lengths[s] == 0) continue;
        if (lengths[s] > kBits) return;
        order.emplace_back(lengths[s], s);
    }
    if (order.empty()) return;
    std::sort(order.begin(), order.end());
    std::uint32_t code = 0;
    int prev = order.front().first;
    for (const auto& item : order) {
        code <<= (item.first - prev);
        prev = item.first;
        const int shift = kBits - item.first;
        const std::uint16_t fill = static_cast<std::uint16_t>((item.second << 4) | item.first);
        for (int k = 0; k < (1 << shift); ++k) entry[(code << shift) | std::uint32_t(k)] = fill;
        ++code;
    }
    valid_ = true;
}

const char* tier_name(Tier tier) {
    switch (tier) {
        case Tier::Scalar: return "scalar";
        case Tier::Avx2: return "avx2";
        case Tier::Avx512: return "avx512";
        case Tier::Neon: return "neon";
    }
    return "?";
}

Tier best_tier() {
#if VIC_CODEC_X86
    const ax::CpuFeatures& c = ax::cpu();
    if (c.avx512f && c.avx512bw && c.avx512vl) return Tier::Avx512;
    if (c.avx2) return Tier::Avx2;
    return Tier::Scalar;
#elif VIC_CODEC_NEON
    return Tier::Neon;
#else
    return Tier::Scalar;
#endif
}

std::size_t bf16x_side_bytes(std::uint32_t rows) {
    return sizeof(SideHeader) + sizeof(std::uint32_t) * (std::size_t(rows) + 1);
}

std::size_t df11_side_bytes(std::uint32_t rows) {
    return sizeof(SideHeader) + 256 + sizeof(std::uint32_t) * (std::size_t(rows) + 1);
}

// ---------------------------------------------------------------- encoders
bool bf16x_encode(const float* src, std::uint32_t rows, std::uint32_t cols, std::vector<std::uint8_t>* data,
                  std::vector<std::uint8_t>* side) {
    if (rows == 0 || cols == 0) return false;
    const std::uint32_t ng = (cols + kGroup - 1) / kGroup;
    std::vector<std::uint8_t> out;
    out.reserve(std::size_t(rows) * ng * kGroupBytes);
    std::vector<std::uint32_t> row_off;
    row_off.reserve(rows + 1);
    std::vector<std::uint8_t> esc;
    std::uint16_t group[kGroup];
    for (std::uint32_t r = 0; r < rows; ++r) {
        row_off.push_back(static_cast<std::uint32_t>(out.size()));
        esc.clear();
        const float* row = src + std::size_t(r) * cols;
        const std::size_t head = out.size();
        out.resize(head + std::size_t(ng) * kGroupBytes);
        for (std::uint32_t g = 0; g < ng; ++g) {
            for (int i = 0; i < kGroup; ++i) {
                std::uint32_t c = g * kGroup + std::uint32_t(i);
                if (c >= cols) c = cols - 1;  // pad with the last value: keeps emax honest
                group[i] = f32_to_bf16(row[c]);
            }
            bf16x_encode_group(group, out.data() + head + std::size_t(g) * kGroupBytes, &esc);
        }
        out.insert(out.end(), esc.begin(), esc.end());
    }
    row_off.push_back(static_cast<std::uint32_t>(out.size()));
    std::vector<std::uint8_t> s(bf16x_side_bytes(rows));
    SideHeader h{kBf16xTag, rows, cols, 0};
    std::memcpy(s.data(), &h, sizeof h);
    std::memcpy(s.data() + sizeof h, row_off.data(), row_off.size() * sizeof(std::uint32_t));
    *data = std::move(out);
    *side = std::move(s);
    return true;
}

bool df11_encode(const float* src, std::uint32_t rows, std::uint32_t cols, std::vector<std::uint8_t>* data,
                 std::vector<std::uint8_t>* side) {
    if (rows == 0 || cols == 0) return false;
    const std::uint64_t n = std::uint64_t(rows) * cols;
    std::vector<std::uint16_t> bits(n);
    std::uint32_t freq[256] = {0};
    for (std::uint64_t i = 0; i < n; ++i) {
        bits[i] = f32_to_bf16(src[i]);
        ++freq[(bits[i] >> 7) & 0xFFu];
    }
    std::uint8_t lengths[256];
    huffman_lengths(freq, HuffmanLut::kBits, lengths);
    std::uint32_t codes[256] = {0};
    canonical_codes(lengths, codes);

    std::vector<std::uint8_t> out;
    out.reserve(std::size_t(n) + n / 3);
    out.resize(std::size_t(n));  // literal sign|mantissa plane
    std::vector<std::uint32_t> row_off;
    row_off.reserve(rows + 1);
    BitWriter bw{&out};
    for (std::uint32_t r = 0; r < rows; ++r) {
        row_off.push_back(static_cast<std::uint32_t>(out.size() - std::size_t(n)));
        for (std::uint32_t c = 0; c < cols; ++c) {
            const std::uint16_t b = bits[std::size_t(r) * cols + c];
            out[std::size_t(r) * cols + c] = static_cast<std::uint8_t>(((b >> 8) & 0x80u) | (b & 0x7Fu));
            const std::uint32_t e = (b >> 7) & 0xFFu;
            bw.put(codes[e], lengths[e]);
        }
        bw.flush();
    }
    row_off.push_back(static_cast<std::uint32_t>(out.size() - std::size_t(n)));
    out.insert(out.end(), 4, 0);  // lets the reader peek a full index past the last row
    std::vector<std::uint8_t> s(df11_side_bytes(rows));
    SideHeader h{kDf11Tag, rows, cols, static_cast<std::uint32_t>(out.size() - std::size_t(n))};
    std::memcpy(s.data(), &h, sizeof h);
    std::memcpy(s.data() + sizeof h, lengths, 256);
    std::memcpy(s.data() + sizeof h + 256, row_off.data(), row_off.size() * sizeof(std::uint32_t));
    *data = std::move(out);
    *side = std::move(s);
    return true;
}

// ---------------------------------------------------------------- decoders
void bf16x_decode_row(const std::uint8_t* row, std::uint32_t cols, std::uint16_t* out) {
    const std::uint32_t ng = (cols + kGroup - 1) / kGroup;
    const std::uint8_t* esc = row + std::size_t(ng) * kGroupBytes;
    const std::uint32_t full = cols / kGroup;
    for (std::uint32_t g = 0; g < full; ++g) {
        bf16x_decode_group(row + std::size_t(g) * kGroupBytes, out + std::size_t(g) * kGroup, &esc);
    }
    // The last group is padded to 16 values in the stream but `out` only has
    // room for cols, so the tail lands in a local first.
    if (full < ng) {
        std::uint16_t tail[kGroup];
        bf16x_decode_group(row + std::size_t(full) * kGroupBytes, tail, &esc);
        for (std::uint32_t i = 0; full * kGroup + i < cols; ++i) out[full * kGroup + i] = tail[i];
    }
}

void df11_decode_row(const std::uint8_t* other, const std::uint8_t* huff, const std::uint32_t* row_off,
                     std::uint32_t row, const HuffmanLut& lut, std::uint32_t cols, std::uint16_t* out) {
    df11_decode_row_tier(Tier::Scalar, other, huff, row_off, lut, row, cols, out);
}

// ---------------------------------------------------------------- kernels
void gemv_bf16_tier(Tier tier, const std::uint16_t* w, const float* x, float* y, int out_dim, int in_dim) {
    VIC_PARALLEL
    {
        VIC_OMP_FOR
        for (int o = 0; o < out_dim; ++o) {
            y[o] = dot_bf16_tier(tier, w + std::size_t(o) * in_dim, x, in_dim);
        }
    }
}

void gemv_bf16x_tier(Tier tier, const std::uint8_t* data, const std::uint32_t* row_off, const float* x, float* y,
                     int out_dim, int in_dim) {
    if (in_dim <= 0 || in_dim > kMaxInDim) throw std::runtime_error("BF16X kernel: unsupported in_dim");
#if VIC_CODEC_X86
    if (tier == Tier::Avx512 && ax::cpu().avx512f) {
        VIC_PARALLEL
        {
            VIC_OMP_FOR
            for (int o = 0; o < out_dim; ++o) {
                y[o] = bf16x_row_dot_avx512(data + row_off[o], x, in_dim);
            }
        }
        return;
    }
#endif
    VIC_PARALLEL
    {
        RowScratch scratch(in_dim);
        VIC_OMP_FOR
        for (int o = 0; o < out_dim; ++o) {
            bf16x_decode_row_tier(tier, data + row_off[o], static_cast<std::uint32_t>(in_dim), scratch.buf.data());
            y[o] = dot_bf16_tier(tier, scratch.buf.data(), x, in_dim);
        }
    }
}

void gemv_df11_tier(Tier tier, const std::uint8_t* other, const std::uint8_t* huff,
                    const std::uint32_t* row_off, const HuffmanLut& lut, const float* x, float* y, int out_dim,
                    int in_dim) {
    if (in_dim <= 0 || in_dim > kMaxInDim) throw std::runtime_error("DF11 kernel: unsupported in_dim");
#if VIC_CODEC_X86
    if (tier == Tier::Avx512 && ax::cpu().avx512f) {
        VIC_PARALLEL
        {
            VIC_OMP_FOR
            for (int o = 0; o < out_dim; ++o) {
                y[o] = df11_row_dot_avx512(other, huff, row_off, lut, static_cast<std::uint32_t>(o), x, in_dim);
            }
        }
        return;
    }
#endif
    VIC_PARALLEL
    {
        RowScratch scratch(in_dim);
        VIC_OMP_FOR
        for (int o = 0; o < out_dim; ++o) {
            df11_decode_row_tier(tier, other, huff, row_off, lut, static_cast<std::uint32_t>(o),
                                 static_cast<std::uint32_t>(in_dim), scratch.buf.data());
            y[o] = dot_bf16_tier(tier, scratch.buf.data(), x, in_dim);
        }
    }
}

void gemv_bf16(const std::uint16_t* w, const float* x, float* y, int out_dim, int in_dim) {
    gemv_bf16_tier(best_tier(), w, x, y, out_dim, in_dim);
}

void gemv_bf16x(const std::uint8_t* data, const std::uint32_t* row_off, const float* x, float* y, int out_dim,
                int in_dim) {
    gemv_bf16x_tier(best_tier(), data, row_off, x, y, out_dim, in_dim);
}

void gemv_df11(const std::uint8_t* other, const std::uint8_t* huff, const std::uint32_t* row_off,
               const HuffmanLut& lut, const float* x, float* y, int out_dim, int in_dim) {
    gemv_df11_tier(best_tier(), other, huff, row_off, lut, x, y, out_dim, in_dim);
}

void gemm_bf16(const std::uint16_t* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) {
    const Tier tier = best_tier();
    gemm_body(tier, out_dim, in_dim, tokens, x, y, ldy, [&](int o, std::uint16_t* buf) {
        std::memcpy(buf, w + std::size_t(o) * in_dim, std::size_t(in_dim) * sizeof(std::uint16_t));
    });
}

void gemm_bf16x(const std::uint8_t* data, const std::uint32_t* row_off, const float* x, float* y, int out_dim,
                int in_dim, int tokens, int ldy) {
    const Tier tier = best_tier();
    gemm_body(tier, out_dim, in_dim, tokens, x, y, ldy, [&](int o, std::uint16_t* buf) {
        bf16x_decode_row_tier(tier, data + row_off[o], static_cast<std::uint32_t>(in_dim), buf);
    });
}

void gemm_df11(const std::uint8_t* other, const std::uint8_t* huff, const std::uint32_t* row_off,
               const HuffmanLut& lut, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) {
    const Tier tier = best_tier();
    gemm_body(tier, out_dim, in_dim, tokens, x, y, ldy, [&](int o, std::uint16_t* buf) {
        df11_decode_row_tier(tier, other, huff, row_off, lut, static_cast<std::uint32_t>(o),
                             static_cast<std::uint32_t>(in_dim), buf);
    });
}

}  // namespace vic::codec
