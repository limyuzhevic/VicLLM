// Vic-AX CPU kernels: scalar reference plus AVX2 / AVX-512 / VNNI tiers.
//
// Quantised decode kernels come in two flavours:
//   *_f32 : dequantise the group to floats and dot with fp32 activations
//   *_int8: quantise activations to int8 per group (W8A8) and use integer
//           dot products (vpmaddubsw on AVX2, vpdpbusd on AVX-512 VNNI)
// The AVX2 / AVX-512 tiers are x86-only; other targets build the scalar tier
// (and, on a Mac, Metal for the heavy matmuls).
#if defined(__x86_64__) || defined(_M_X64)
#define VIC_AX_X86 1
#include <immintrin.h>
#else
#define VIC_AX_X86 0
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

#include "ax/ax.hpp"
#include "vic.hpp"

#ifdef _OPENMP
#define AX_PAR _Pragma("omp parallel for schedule(static)")
#else
#define AX_PAR
#endif

#define AX_AVX2 __attribute__((target("avx2,fma,f16c")))
#define AX_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq")))
#define AX_VNNI __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")))

namespace vic::ax {
namespace {

struct Activations {
    std::vector<std::int8_t> q;      // tokens * in_dim
    std::vector<float> scale;        // tokens * groups
    std::vector<std::int32_t> sum;   // tokens * groups (sum of q, for q4 bias / q8 offset)
};

thread_local Activations g_act;

// Symmetric per-group int8 quantisation of the activations.
void quantize_activations(const float* x, int tokens, int in_dim, int group, Activations& act) {
    const int groups = in_dim / group;
    act.q.resize(static_cast<std::size_t>(tokens) * in_dim);
    act.scale.resize(static_cast<std::size_t>(tokens) * groups);
    act.sum.resize(static_cast<std::size_t>(tokens) * groups);
    for (int t = 0; t < tokens; ++t) {
        for (int g = 0; g < groups; ++g) {
            const float* xb = x + static_cast<std::size_t>(t) * in_dim + g * group;
            float absmax = 0.0f;
            for (int j = 0; j < group; ++j) absmax = std::max(absmax, std::fabs(xb[j]));
            const float s = absmax / 127.0f;
            const float inv = s > 0.0f ? 1.0f / s : 0.0f;
            std::int8_t* qb = act.q.data() + static_cast<std::size_t>(t) * in_dim + g * group;
            std::int32_t sum = 0;
            for (int j = 0; j < group; ++j) {
                long v = std::lrint(xb[j] * inv);
                v = std::max(-127L, std::min(127L, v));
                qb[j] = static_cast<std::int8_t>(v);
                sum += static_cast<std::int32_t>(v);
            }
            act.scale[static_cast<std::size_t>(t) * groups + g] = s;
            act.sum[static_cast<std::size_t>(t) * groups + g] = sum;
        }
    }
}

inline float dot_scalar(const float* a, const float* b, int n) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    int k = 0;
    for (; k + 3 < n; k += 4) {
        a0 += a[k] * b[k];
        a1 += a[k + 1] * b[k + 1];
        a2 += a[k + 2] * b[k + 2];
        a3 += a[k + 3] * b[k + 3];
    }
    for (; k < n; ++k) a0 += a[k] * b[k];
    return (a0 + a1) + (a2 + a3);
}

// ---------------------------------------------------------------- scalar
void gemv_f32_scalar(const float* w, const float* x, float* y, int out_dim, int in_dim) {
    for (int o = 0; o < out_dim; ++o) {
        y[o] = dot_scalar(w + static_cast<std::size_t>(o) * in_dim, x, in_dim);
    }
}

void gemv_q4_f32_scalar(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y,
                        int out_dim, int in_dim, int group) {
    const int groups = in_dim / group;
    std::vector<float> sumx(static_cast<std::size_t>(groups), 0.0f);
    for (int g = 0; g < groups; ++g) {
        float s = 0.0f;
        const float* xb = x + g * group;
        for (int j = 0; j < group; ++j) s += xb[j];
        sumx[std::size_t(g)] = s;
    }
    for (int o = 0; o < out_dim; ++o) {
        const std::uint8_t* qrow = q + static_cast<std::size_t>(o) * (in_dim / 2);
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        float total = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const float s = half_to_float(srow[g]);
            const std::uint8_t* qb = qrow + g * (group / 2);
            const float* xb = x + g * group;
            float sub = 0.0f;
            for (int j = 0; j < group / 2; ++j) {
                const std::uint8_t byte = qb[j];
                sub += float(byte & 0x0F) * xb[2 * j];
                sub += float(byte >> 4) * xb[2 * j + 1];
            }
            total += s * (sub - 8.0f * sumx[std::size_t(g)]);
        }
        y[o] = total;
    }
}

void gemv_q8_f32_scalar(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y,
                        int out_dim, int in_dim, int group) {
    const int groups = in_dim / group;
    for (int o = 0; o < out_dim; ++o) {
        const std::int8_t* qrow = q + static_cast<std::size_t>(o) * in_dim;
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        float total = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const float s = half_to_float(srow[g]);
            const std::int8_t* qb = qrow + g * group;
            const float* xb = x + g * group;
            float sub = 0.0f;
            for (int j = 0; j < group; ++j) sub += float(qb[j]) * xb[j];
            total += s * sub;
        }
        y[o] = total;
    }
}

void gemv_q4_int8_scalar(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y,
                         int out_dim, int in_dim, int group) {
    quantize_activations(x, 1, in_dim, group, g_act);
    const int groups = in_dim / group;
    const std::int8_t* xq = g_act.q.data();
    for (int o = 0; o < out_dim; ++o) {
        const std::uint8_t* qrow = q + static_cast<std::size_t>(o) * (in_dim / 2);
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        float total = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const std::uint8_t* qb = qrow + g * (group / 2);
            const std::int8_t* xb = xq + g * group;
            std::int32_t acc = 0;
            for (int j = 0; j < group / 2; ++j) {
                const std::uint8_t byte = qb[j];
                acc += (byte & 0x0F) * xb[2 * j];
                acc += (byte >> 4) * xb[2 * j + 1];
            }
            acc -= 8 * g_act.sum[std::size_t(g)];
            total += float(acc) * (half_to_float(srow[g]) * g_act.scale[std::size_t(g)]);
        }
        y[o] = total;
    }
}

void gemv_q8_int8_scalar(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y,
                         int out_dim, int in_dim, int group) {
    quantize_activations(x, 1, in_dim, group, g_act);
    const int groups = in_dim / group;
    const std::int8_t* xq = g_act.q.data();
    for (int o = 0; o < out_dim; ++o) {
        const std::int8_t* qrow = q + static_cast<std::size_t>(o) * in_dim;
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        float total = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const std::int8_t* qb = qrow + g * group;
            const std::int8_t* xb = xq + g * group;
            std::int32_t acc = 0;
            for (int j = 0; j < group; ++j) acc += qb[j] * xb[j];
            total += float(acc) * (half_to_float(srow[g]) * g_act.scale[std::size_t(g)]);
        }
        y[o] = total;
    }
}

void gemm_q4_int8_scalar(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y,
                         int out_dim, int in_dim, int tokens, int group, int ldy) {
    const int groups = in_dim / group;
    quantize_activations(x, tokens, in_dim, group, g_act);
    for (int o = 0; o < out_dim; ++o) {
        const std::uint8_t* qrow = q + static_cast<std::size_t>(o) * (in_dim / 2);
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        for (int t = 0; t < tokens; ++t) {
            const std::int8_t* xq = g_act.q.data() + static_cast<std::size_t>(t) * in_dim;
            float total = 0.0f;
            for (int g = 0; g < groups; ++g) {
                const std::uint8_t* qb = qrow + g * (group / 2);
                const std::int8_t* xb = xq + g * group;
                std::int32_t acc = 0;
                for (int j = 0; j < group / 2; ++j) {
                    const std::uint8_t byte = qb[j];
                    acc += (byte & 0x0F) * xb[2 * j];
                    acc += (byte >> 4) * xb[2 * j + 1];
                }
                acc -= 8 * g_act.sum[static_cast<std::size_t>(t) * groups + g];
                total += float(acc) * (half_to_float(srow[g]) * g_act.scale[static_cast<std::size_t>(t) * groups + g]);
            }
            y[static_cast<std::size_t>(t) * ldy + o] = total;
        }
    }
}

void gemm_q8_int8_scalar(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y,
                         int out_dim, int in_dim, int tokens, int group, int ldy) {
    const int groups = in_dim / group;
    quantize_activations(x, tokens, in_dim, group, g_act);
    for (int o = 0; o < out_dim; ++o) {
        const std::int8_t* qrow = q + static_cast<std::size_t>(o) * in_dim;
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        for (int t = 0; t < tokens; ++t) {
            const std::int8_t* xq = g_act.q.data() + static_cast<std::size_t>(t) * in_dim;
            float total = 0.0f;
            for (int g = 0; g < groups; ++g) {
                const std::int8_t* qb = qrow + g * group;
                const std::int8_t* xb = xq + g * group;
                std::int32_t acc = 0;
                for (int j = 0; j < group; ++j) acc += qb[j] * xb[j];
                total += float(acc) * (half_to_float(srow[g]) * g_act.scale[static_cast<std::size_t>(t) * groups + g]);
            }
            y[static_cast<std::size_t>(t) * ldy + o] = total;
        }
    }
}

void gemm_f32_scalar(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) {
    for (int t = 0; t < tokens; ++t) {
        gemv_f32_scalar(w, x + static_cast<std::size_t>(t) * in_dim, y + static_cast<std::size_t>(t) * ldy,
                        out_dim, in_dim);
    }
}

void rmsnorm_scalar(const float* x, int tokens, int dim, float eps, const float* weight, float* out) {
    for (int t = 0; t < tokens; ++t) {
        const float* row = x + static_cast<std::size_t>(t) * dim;
        float* dst = out + static_cast<std::size_t>(t) * dim;
        double ss = 0.0;
        for (int i = 0; i < dim; ++i) ss += double(row[i]) * row[i];
        const float scale = 1.0f / std::sqrt(static_cast<float>(ss / dim) + eps);
        for (int i = 0; i < dim; ++i) dst[i] = row[i] * scale * weight[i];
    }
}

float dot_f32_scalar(const float* a, const float* b, int n) {
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

void axpy_f32_scalar(float* y, const float* x, float a, int n) {
    for (int i = 0; i < n; ++i) y[i] += a * x[i];
}

void dequant_f16_scalar(const std::uint16_t* src, float* dst, int n) {
    for (int i = 0; i < n; ++i) dst[i] = half_to_float(src[i]);
}

void dequant_q8_scalar(const std::int8_t* q, const std::uint16_t* scales, float* dst, int head_dim, int group) {
    const int groups = head_dim / group;
    for (int g = 0; g < groups; ++g) {
        const float s = half_to_float(scales[g]);
        for (int j = 0; j < group; ++j) dst[g * group + j] = float(q[g * group + j]) * s;
    }
}

void dequant_q4_scalar(const std::uint8_t* q, const std::uint16_t* scales, float* dst, int head_dim, int group) {
    const int groups = head_dim / group;
    for (int g = 0; g < groups; ++g) {
        const float s = half_to_float(scales[g]);
        for (int j = 0; j < group; j += 2) {
            const std::uint8_t byte = q[g * (group / 2) + j / 2];
            dst[g * group + j] = float(int(byte & 0x0F) - 8) * s;
            dst[g * group + j + 1] = float(int(byte >> 4) - 8) * s;
        }
    }
}

}  // namespace

const Kernels& scalar_kernels() {
    static const Kernels k{"scalar", Isa::Scalar, true,     gemv_f32_scalar, gemv_q4_f32_scalar,
                           gemv_q8_f32_scalar, gemv_q4_int8_scalar, gemv_q8_int8_scalar,
                           gemm_q4_int8_scalar, gemm_q8_int8_scalar, gemm_f32_scalar, rmsnorm_scalar,
                           gemm_f32_scalar, nullptr, nullptr,
                           dot_f32_scalar, axpy_f32_scalar, dequant_f16_scalar,
                           dequant_q8_scalar, dequant_q4_scalar};
    return k;
}

#if VIC_AX_X86
namespace {

// ---------------------------------------------------------------- AVX2
AX_AVX2 inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

AX_AVX2 inline std::int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

// 16 packed q4 bytes -> 32 unsigned bytes holding values 0..15 in order.
AX_AVX2 inline __m256i unpack_q4_32(__m128i packed) {
    const __m128i mask = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_and_si128(packed, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
    __m128i a = _mm_unpacklo_epi8(lo, hi);
    __m128i b = _mm_unpackhi_epi8(lo, hi);
    return _mm256_set_m128i(b, a);
}

AX_AVX2 void gemv_f32_avx2(const float* w, const float* x, float* y, int out_dim, int in_dim) {
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const float* wr = w + static_cast<std::size_t>(o) * in_dim;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        int k = 0;
        for (; k + 31 < in_dim; k += 32) {
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(x + k), a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k + 8), _mm256_loadu_ps(x + k + 8), a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k + 16), _mm256_loadu_ps(x + k + 16), a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k + 24), _mm256_loadu_ps(x + k + 24), a3);
        }
        for (; k + 7 < in_dim; k += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(x + k), a0);
        __m256 acc = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
        float sum = hsum256_ps(acc);
        for (; k < in_dim; ++k) sum += wr[k] * x[k];
        y[o] = sum;
    }
}

AX_AVX2 void gemv_q4_f32_avx2(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y,
                              int out_dim, int in_dim, int group) {
    const int groups = in_dim / group;
    std::vector<float> sumx(static_cast<std::size_t>(groups), 0.0f);
    for (int g = 0; g < groups; ++g) {
        const float* xb = x + g * group;
        float s = 0.0f;
        for (int j = 0; j < group; ++j) s += xb[j];
        sumx[std::size_t(g)] = s;
    }
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const std::uint8_t* qrow = q + static_cast<std::size_t>(o) * (in_dim / 2);
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        __m256 acc = _mm256_setzero_ps();
        float bias = 0.0f;
        for (int g = 0; g < groups; ++g) {
            __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qrow + g * (group / 2)));
            __m256i w8 = unpack_q4_32(packed);
            __m128i b0 = _mm256_castsi256_si128(w8);
            __m128i b1 = _mm256_extracti128_si256(w8, 1);
            __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b0));
            __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(b0, 8)));
            __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(b1));
            __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(b1, 8)));
            const float* xb = x + g * group;
            __m256 d = _mm256_mul_ps(f0, _mm256_loadu_ps(xb));
            d = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), d);
            d = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb + 16), d);
            d = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb + 24), d);
            const float s = half_to_float(srow[g]);
            acc = _mm256_fmadd_ps(d, _mm256_set1_ps(s), acc);
            bias += s * sumx[std::size_t(g)];
        }
        y[o] = hsum256_ps(acc) - 8.0f * bias;
    }
}

AX_AVX2 void gemv_q8_f32_avx2(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y,
                              int out_dim, int in_dim, int group) {
    const int groups = in_dim / group;
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const std::int8_t* qrow = q + static_cast<std::size_t>(o) * in_dim;
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        float total = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const std::int8_t* qb = qrow + g * group;
            __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qb));
            __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qb + 16));
            __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0));
            __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b0, 8)));
            __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1));
            __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b1, 8)));
            const float* xb = x + g * group;
            __m256 d = _mm256_mul_ps(f0, _mm256_loadu_ps(xb));
            d = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + 8), d);
            d = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb + 16), d);
            d = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb + 24), d);
            total += hsum256_ps(d) * half_to_float(srow[g]);
        }
        y[o] = total;
    }
}

AX_AVX2 void gemv_q4_int8_avx2(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y,
                               int out_dim, int in_dim, int group) {
    quantize_activations(x, 1, in_dim, group, g_act);
    const int groups = in_dim / group;
    const std::int8_t* xq = g_act.q.data();
    const float* sx = g_act.scale.data();
    const std::int32_t* sq = g_act.sum.data();
    const __m256i ones = _mm256_set1_epi16(1);
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const std::uint8_t* qrow = q + static_cast<std::size_t>(o) * (in_dim / 2);
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        float total = 0.0f;
        for (int g = 0; g < groups; ++g) {
            __m256i w = unpack_q4_32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qrow + g * (group / 2))));
            __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + g * group));
            __m256i prod16 = _mm256_maddubs_epi16(w, xv);
            __m256i prod32 = _mm256_madd_epi16(prod16, ones);
            const std::int32_t acc = hsum256_epi32(prod32) - 8 * sq[g];
            total += float(acc) * (half_to_float(srow[g]) * sx[g]);
        }
        y[o] = total;
    }
}

AX_AVX2 void rmsnorm_avx2(const float* x, int tokens, int dim, float eps, const float* weight, float* out) {
    for (int t = 0; t < tokens; ++t) {
        const float* row = x + static_cast<std::size_t>(t) * dim;
        float* dst = out + static_cast<std::size_t>(t) * dim;
        __m256 ss = _mm256_setzero_ps();
        int i = 0;
        for (; i + 7 < dim; i += 8) {
            __m256 v = _mm256_loadu_ps(row + i);
            ss = _mm256_fmadd_ps(v, v, ss);
        }
        float sum = hsum256_ps(ss);
        for (; i < dim; ++i) sum += row[i] * row[i];
        const float inv = 1.0f / std::sqrt(sum / dim + eps);
        const __m256 scale = _mm256_set1_ps(inv);
        for (i = 0; i + 7 < dim; i += 8) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(row + i), scale);
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(v, _mm256_loadu_ps(weight + i)));
        }
        for (; i < dim; ++i) dst[i] = row[i] * inv * weight[i];
    }
}

AX_AVX2 void gemm_f32_avx2(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) {
    for (int t = 0; t < tokens; ++t) {
        const float* xt = x + static_cast<std::size_t>(t) * in_dim;
        float* yt = y + static_cast<std::size_t>(t) * ldy;
        AX_PAR
        for (int o = 0; o < out_dim; ++o) {
            const float* wr = w + static_cast<std::size_t>(o) * in_dim;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            int k = 0;
            for (; k + 31 < in_dim; k += 32) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(xt + k), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k + 8), _mm256_loadu_ps(xt + k + 8), a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k + 16), _mm256_loadu_ps(xt + k + 16), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k + 24), _mm256_loadu_ps(xt + k + 24), a3);
            }
            for (; k + 7 < in_dim; k += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(xt + k), a0);
            float sum = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
            for (; k < in_dim; ++k) sum += wr[k] * xt[k];
            yt[o] = sum;
        }
    }
}

// Token-blocked GEMM: one weight load feeds four activation rows, so the weight
// row stays in L1 while the token block streams past. Used for prefill once the
// prompt is long enough that activation reuse pays for the extra registers.
AX_AVX2 void gemm_f32_blocked_avx2(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens,
                                   int ldy) {
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const float* wr = w + static_cast<std::size_t>(o) * in_dim;
        int t = 0;
        for (; t + 3 < tokens; t += 4) {
            const float* x0 = x + static_cast<std::size_t>(t) * in_dim;
            const float* x1 = x0 + in_dim;
            const float* x2 = x1 + in_dim;
            const float* x3 = x2 + in_dim;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            int k = 0;
            for (; k + 7 < in_dim; k += 8) {
                const __m256 wv = _mm256_loadu_ps(wr + k);
                a0 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x0 + k), a0);
                a1 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x1 + k), a1);
                a2 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x2 + k), a2);
                a3 = _mm256_fmadd_ps(wv, _mm256_loadu_ps(x3 + k), a3);
            }
            float s0 = hsum256_ps(a0), s1 = hsum256_ps(a1), s2 = hsum256_ps(a2), s3 = hsum256_ps(a3);
            for (; k < in_dim; ++k) {
                const float wv = wr[k];
                s0 += wv * x0[k];
                s1 += wv * x1[k];
                s2 += wv * x2[k];
                s3 += wv * x3[k];
            }
            y[static_cast<std::size_t>(t) * ldy + o] = s0;
            y[static_cast<std::size_t>(t + 1) * ldy + o] = s1;
            y[static_cast<std::size_t>(t + 2) * ldy + o] = s2;
            y[static_cast<std::size_t>(t + 3) * ldy + o] = s3;
        }
        for (; t < tokens; ++t) {
            const float* xt = x + static_cast<std::size_t>(t) * in_dim;
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            int k = 0;
            for (; k + 31 < in_dim; k += 32) {
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(xt + k), a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k + 8), _mm256_loadu_ps(xt + k + 8), a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k + 16), _mm256_loadu_ps(xt + k + 16), a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k + 24), _mm256_loadu_ps(xt + k + 24), a3);
            }
            for (; k + 7 < in_dim; k += 8) a0 = _mm256_fmadd_ps(_mm256_loadu_ps(wr + k), _mm256_loadu_ps(xt + k), a0);
            float sum = hsum256_ps(_mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
            for (; k < in_dim; ++k) sum += wr[k] * xt[k];
            y[static_cast<std::size_t>(t) * ldy + o] = sum;
        }
    }
}

// Int8 q4 GEMM with the same token block: each packed group is unpacked once
// and used for four activation rows.
AX_AVX2 void gemm_q4_int8_wide_avx2(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y,
                                    int out_dim, int in_dim, int tokens, int group, int ldy) {
    quantize_activations(x, tokens, in_dim, group, g_act);
    const int groups = in_dim / group;
    const std::int8_t* xq = g_act.q.data();
    const float* sx = g_act.scale.data();
    const std::int32_t* sq = g_act.sum.data();
    const __m256i ones = _mm256_set1_epi16(1);
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const std::uint8_t* qrow = q + static_cast<std::size_t>(o) * (in_dim / 2);
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        int t = 0;
        for (; t + 3 < tokens; t += 4) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int g = 0; g < groups; ++g) {
                const __m256i w =
                    unpack_q4_32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qrow + g * (group / 2))));
                const float sw = half_to_float(srow[g]);
                const std::int8_t* x0 = xq + static_cast<std::size_t>(t) * in_dim + g * group;
                const std::int8_t* x1 = x0 + in_dim;
                const std::int8_t* x2 = x1 + in_dim;
                const std::int8_t* x3 = x2 + in_dim;
                const std::size_t b0 = static_cast<std::size_t>(t) * groups + g;
                const std::size_t b1 = b0 + groups, b2 = b1 + groups, b3 = b2 + groups;
                const std::int32_t d0 = hsum256_epi32(_mm256_madd_epi16(
                    _mm256_maddubs_epi16(w, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0))), ones));
                const std::int32_t d1 = hsum256_epi32(_mm256_madd_epi16(
                    _mm256_maddubs_epi16(w, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1))), ones));
                const std::int32_t d2 = hsum256_epi32(_mm256_madd_epi16(
                    _mm256_maddubs_epi16(w, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2))), ones));
                const std::int32_t d3 = hsum256_epi32(_mm256_madd_epi16(
                    _mm256_maddubs_epi16(w, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3))), ones));
                a0 += sw * sx[b0] * float(d0 - 8 * sq[b0]);
                a1 += sw * sx[b1] * float(d1 - 8 * sq[b1]);
                a2 += sw * sx[b2] * float(d2 - 8 * sq[b2]);
                a3 += sw * sx[b3] * float(d3 - 8 * sq[b3]);
            }
            y[static_cast<std::size_t>(t) * ldy + o] = a0;
            y[static_cast<std::size_t>(t + 1) * ldy + o] = a1;
            y[static_cast<std::size_t>(t + 2) * ldy + o] = a2;
            y[static_cast<std::size_t>(t + 3) * ldy + o] = a3;
        }
        for (; t < tokens; ++t) {
            float acc = 0.0f;
            const std::int8_t* xt = xq + static_cast<std::size_t>(t) * in_dim;
            for (int g = 0; g < groups; ++g) {
                const __m256i w =
                    unpack_q4_32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qrow + g * (group / 2))));
                const __m256i prod =
                    _mm256_maddubs_epi16(w, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt + g * group)));
                const std::int32_t v = hsum256_epi32(_mm256_madd_epi16(prod, ones));
                const std::size_t b = static_cast<std::size_t>(t) * groups + g;
                acc += half_to_float(srow[g]) * sx[b] * float(v - 8 * sq[b]);
            }
            y[static_cast<std::size_t>(t) * ldy + o] = acc;
        }
    }
}

AX_AVX2 float dot_f32_avx2(const float* a, const float* b, int n) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i + 8 <= n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    float acc = hsum256_ps(_mm256_add_ps(s0, s1));
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

AX_AVX2 void axpy_f32_avx2(float* y, const float* x, float a, int n) {
    const __m256 va = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
        _mm256_storeu_ps(y + i + 8,
                         _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8)));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += a * x[i];
}

AX_AVX2 void dequant_f16_avx2(const std::uint16_t* src, float* dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i))));
    }
    for (; i < n; ++i) dst[i] = half_to_float(src[i]);
}

AX_AVX2 void dequant_q8_avx2(const std::int8_t* q, const std::uint16_t* scales, float* dst, int head_dim,
                             int group) {
    const int groups = head_dim / group;
    for (int g = 0; g < groups; ++g) {
        const float sf = half_to_float(scales[g]);
        const __m256 s = _mm256_set1_ps(sf);
        const std::int8_t* qb = q + g * group;
        float* d = dst + g * group;
        int j = 0;
        for (; j + 8 <= group; j += 8) {
            const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qb + j));
            const __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes)), s);
            _mm256_storeu_ps(d + j, f);
        }
        for (; j < group; ++j) d[j] = float(qb[j]) * sf;
    }
}

AX_AVX2 void dequant_q4_avx2(const std::uint8_t* q, const std::uint16_t* scales, float* dst, int head_dim,
                             int group) {
    const int groups = head_dim / group;
    const __m128i nib = _mm_set1_epi8(0x0F);
    const __m128i bias = _mm_set1_epi8(8);
    for (int g = 0; g < groups; ++g) {
        const float sf = half_to_float(scales[g]);
        const __m256 s = _mm256_set1_ps(sf);
        const std::uint8_t* qb = q + g * (group / 2);
        float* d = dst + g * group;
        int j = 0;
        for (; j + 16 <= group; j += 16) {
            const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(qb + j / 2));
            const __m128i lo = _mm_and_si128(bytes, nib);
            const __m128i hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), nib);
            const __m128i inter = _mm_sub_epi8(_mm_unpacklo_epi8(lo, hi), bias);
            const __m256 f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(inter)), s);
            const __m256 f1 =
                _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(inter, 8))), s);
            _mm256_storeu_ps(d + j, f0);
            _mm256_storeu_ps(d + j + 8, f1);
        }
        for (; j < group; j += 2) {
            const std::uint8_t byte = qb[j / 2];
            d[j] = float(int(byte & 0x0F) - 8) * sf;
            d[j + 1] = float(int(byte >> 4) - 8) * sf;
        }
    }
}

// Signed int8 x int8 products: vpmaddubsw wants an unsigned first operand, so
// take the weight magnitudes and flip the activation signs to match. Weights are
// clamped to +-127, so |w| never overflows and each int16 pair sum stays in range.
AX_AVX2 inline __m256i madd_q8_avx2(const __m256i w, const __m256i xv) {
    return _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(xv, w));
}

AX_AVX2 void gemv_q8_int8_avx2(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y,
                               int out_dim, int in_dim, int group) {
    quantize_activations(x, 1, in_dim, group, g_act);
    const int groups = in_dim / group;
    const std::int8_t* xq = g_act.q.data();
    const float* sx = g_act.scale.data();
    const __m256i ones = _mm256_set1_epi16(1);
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const std::int8_t* qrow = q + static_cast<std::size_t>(o) * in_dim;
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        // Scale each group's int32 lanes into a vector accumulator so the row
        // needs one horizontal sum instead of one per group.
        __m256 total = _mm256_setzero_ps();
        for (int g = 0; g < groups; ++g) {
            const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qrow + g * group));
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + g * group));
            const __m256i prod32 = _mm256_madd_epi16(madd_q8_avx2(w, xv), ones);
            total = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod32),
                                    _mm256_set1_ps(half_to_float(srow[g]) * sx[g]), total);
        }
        y[o] = hsum256_ps(total);
    }
}

// One weight unpack feeds four prompt tokens, same blocking as the q4 kernel.
AX_AVX2 void gemm_q8_int8_avx2(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y,
                               int out_dim, int in_dim, int tokens, int group, int ldy) {
    quantize_activations(x, tokens, in_dim, group, g_act);
    const int groups = in_dim / group;
    const std::int8_t* xq = g_act.q.data();
    const float* sx = g_act.scale.data();
    const __m256i ones = _mm256_set1_epi16(1);
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const std::int8_t* qrow = q + static_cast<std::size_t>(o) * in_dim;
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        int t = 0;
        for (; t + 3 < tokens; t += 4) {
            __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            for (int g = 0; g < groups; ++g) {
                const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qrow + g * group));
                const float sw = half_to_float(srow[g]);
                const __m256i xv0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + static_cast<std::size_t>(t) * in_dim + g * group));
                const __m256i xv1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + static_cast<std::size_t>(t + 1) * in_dim + g * group));
                const __m256i xv2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + static_cast<std::size_t>(t + 2) * in_dim + g * group));
                const __m256i xv3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + static_cast<std::size_t>(t + 3) * in_dim + g * group));
                const std::size_t b0 = static_cast<std::size_t>(t) * groups + g;
                a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(madd_q8_avx2(w, xv0), ones)),
                                     _mm256_set1_ps(sw * sx[b0]), a0);
                a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(madd_q8_avx2(w, xv1), ones)),
                                     _mm256_set1_ps(sw * sx[b0 + groups]), a1);
                a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(madd_q8_avx2(w, xv2), ones)),
                                     _mm256_set1_ps(sw * sx[b0 + 2 * groups]), a2);
                a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(madd_q8_avx2(w, xv3), ones)),
                                     _mm256_set1_ps(sw * sx[b0 + 3 * groups]), a3);
            }
            y[static_cast<std::size_t>(t) * ldy + o] = hsum256_ps(a0);
            y[static_cast<std::size_t>(t + 1) * ldy + o] = hsum256_ps(a1);
            y[static_cast<std::size_t>(t + 2) * ldy + o] = hsum256_ps(a2);
            y[static_cast<std::size_t>(t + 3) * ldy + o] = hsum256_ps(a3);
        }
        for (; t < tokens; ++t) {
            __m256 acc = _mm256_setzero_ps();
            const std::int8_t* xt = xq + static_cast<std::size_t>(t) * in_dim;
            for (int g = 0; g < groups; ++g) {
                const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qrow + g * group));
                const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt + g * group));
                const __m256i prod32 = _mm256_madd_epi16(madd_q8_avx2(w, xv), ones);
                const float s = half_to_float(srow[g]) * sx[static_cast<std::size_t>(t) * groups + g];
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(prod32), _mm256_set1_ps(s), acc);
            }
            y[static_cast<std::size_t>(t) * ldy + o] = hsum256_ps(acc);
        }
    }
}

AX_AVX2 void gemm_q4_int8_avx2(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y,
                               int out_dim, int in_dim, int tokens, int group, int ldy) {
    gemm_q4_int8_wide_avx2(q, scales, x, y, out_dim, in_dim, tokens, group, ldy);
}

}  // namespace
#endif  // VIC_AX_X86

const Kernels& avx2_kernels() {
#if !VIC_AX_X86
    return scalar_kernels();
#else
    static const Kernels k{"avx2", Isa::Avx2, true,
                           gemv_f32_avx2,       gemv_q4_f32_avx2,  gemv_q8_f32_avx2,
                           gemv_q4_int8_avx2,   gemv_q8_int8_avx2,  gemm_q4_int8_avx2,
                           gemm_q8_int8_avx2,   gemm_f32_avx2,      rmsnorm_avx2,
                           gemm_f32_blocked_avx2, gemm_q4_int8_wide_avx2, gemm_q8_int8_avx2,
                           dot_f32_avx2, axpy_f32_avx2, dequant_f16_avx2,
                           dequant_q8_avx2, dequant_q4_avx2};
    return k;
#endif
}


#if VIC_AX_X86
namespace {

// ---------------------------------------------------------------- AVX-512
AX_AVX512 void gemv_f32_avx512(const float* w, const float* x, float* y, int out_dim, int in_dim) {
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const float* wr = w + static_cast<std::size_t>(o) * in_dim;
        __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
        int k = 0;
        for (; k + 63 < in_dim; k += 64) {
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k), _mm512_loadu_ps(x + k), a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k + 16), _mm512_loadu_ps(x + k + 16), a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k + 32), _mm512_loadu_ps(x + k + 32), a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k + 48), _mm512_loadu_ps(x + k + 48), a3);
        }
        for (; k + 15 < in_dim; k += 16) a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k), _mm512_loadu_ps(x + k), a0);
        float sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
        for (; k < in_dim; ++k) sum += wr[k] * x[k];
        y[o] = sum;
    }
}

AX_AVX512 void rmsnorm_avx512(const float* x, int tokens, int dim, float eps, const float* weight, float* out) {
    for (int t = 0; t < tokens; ++t) {
        const float* row = x + static_cast<std::size_t>(t) * dim;
        float* dst = out + static_cast<std::size_t>(t) * dim;
        __m512 ss = _mm512_setzero_ps();
        int i = 0;
        for (; i + 15 < dim; i += 16) {
            __m512 v = _mm512_loadu_ps(row + i);
            ss = _mm512_fmadd_ps(v, v, ss);
        }
        float sum = _mm512_reduce_add_ps(ss);
        for (; i < dim; ++i) sum += row[i] * row[i];
        const float inv = 1.0f / std::sqrt(sum / dim + eps);
        const __m512 scale = _mm512_set1_ps(inv);
        for (i = 0; i + 15 < dim; i += 16) {
            __m512 v = _mm512_mul_ps(_mm512_loadu_ps(row + i), scale);
            _mm512_storeu_ps(dst + i, _mm512_mul_ps(v, _mm512_loadu_ps(weight + i)));
        }
        for (; i < dim; ++i) dst[i] = row[i] * inv * weight[i];
    }
}

AX_AVX512 void gemm_f32_avx512(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) {
    for (int t = 0; t < tokens; ++t) {
        const float* xt = x + static_cast<std::size_t>(t) * in_dim;
        float* yt = y + static_cast<std::size_t>(t) * ldy;
        AX_PAR
        for (int o = 0; o < out_dim; ++o) {
            const float* wr = w + static_cast<std::size_t>(o) * in_dim;
            __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            int k = 0;
            for (; k + 63 < in_dim; k += 64) {
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k), _mm512_loadu_ps(xt + k), a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k + 16), _mm512_loadu_ps(xt + k + 16), a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k + 32), _mm512_loadu_ps(xt + k + 32), a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k + 48), _mm512_loadu_ps(xt + k + 48), a3);
            }
            for (; k + 15 < in_dim; k += 16) a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k), _mm512_loadu_ps(xt + k), a0);
            float sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
            for (; k < in_dim; ++k) sum += wr[k] * xt[k];
            yt[o] = sum;
        }
    }
}

AX_AVX512 void gemm_f32_blocked_avx512(const float* w, const float* x, float* y, int out_dim, int in_dim,
                                       int tokens, int ldy) {
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const float* wr = w + static_cast<std::size_t>(o) * in_dim;
        int t = 0;
        for (; t + 3 < tokens; t += 4) {
            const float* x0 = x + static_cast<std::size_t>(t) * in_dim;
            const float* x1 = x0 + in_dim;
            const float* x2 = x1 + in_dim;
            const float* x3 = x2 + in_dim;
            __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            int k = 0;
            for (; k + 15 < in_dim; k += 16) {
                const __m512 wv = _mm512_loadu_ps(wr + k);
                a0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x0 + k), a0);
                a1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x1 + k), a1);
                a2 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x2 + k), a2);
                a3 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(x3 + k), a3);
            }
            float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
            float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
            for (; k < in_dim; ++k) {
                const float wv = wr[k];
                s0 += wv * x0[k];
                s1 += wv * x1[k];
                s2 += wv * x2[k];
                s3 += wv * x3[k];
            }
            y[static_cast<std::size_t>(t) * ldy + o] = s0;
            y[static_cast<std::size_t>(t + 1) * ldy + o] = s1;
            y[static_cast<std::size_t>(t + 2) * ldy + o] = s2;
            y[static_cast<std::size_t>(t + 3) * ldy + o] = s3;
        }
        for (; t < tokens; ++t) {
            const float* xt = x + static_cast<std::size_t>(t) * in_dim;
            __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            int k = 0;
            for (; k + 63 < in_dim; k += 64) {
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k), _mm512_loadu_ps(xt + k), a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k + 16), _mm512_loadu_ps(xt + k + 16), a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k + 32), _mm512_loadu_ps(xt + k + 32), a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k + 48), _mm512_loadu_ps(xt + k + 48), a3);
            }
            for (; k + 15 < in_dim; k += 16) {
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(wr + k), _mm512_loadu_ps(xt + k), a0);
            }
            float sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
            for (; k < in_dim; ++k) sum += wr[k] * xt[k];
            y[static_cast<std::size_t>(t) * ldy + o] = sum;
        }
    }
}

// ---------------------------------------------------------------- VNNI
AX_VNNI inline std::int32_t hsum_vnni(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

AX_VNNI inline __m256i unpack_q4_vnni(__m128i packed) {
    const __m128i mask = _mm_set1_epi8(0x0F);
    __m128i lo = _mm_and_si128(packed, mask);
    __m128i hi = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
    return _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
}

// Two 32-value groups per iteration: one 512-bit vpdpbusd covers 64 products,
// the per-group scales ride in the low/high eight float lanes, and a single
// reduction happens after the loop.
AX_VNNI void gemv_q4_int8_vnni(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y,
                               int out_dim, int in_dim, int group) {
    quantize_activations(x, 1, in_dim, group, g_act);
    const int groups = in_dim / group;
    const std::int8_t* xq = g_act.q.data();
    const float* sx = g_act.scale.data();
    const std::int32_t* sq = g_act.sum.data();
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const std::uint8_t* qrow = q + static_cast<std::size_t>(o) * (in_dim / 2);
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        __m512 acc = _mm512_setzero_ps();
        int g = 0;
        for (; g + 1 < groups; g += 2) {
            const std::uint8_t* qb = qrow + g * (group / 2);
            const std::uint8_t* qb2 = qb + group / 2;
            __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qb));
            (void)qb2;
            __m128i p0 = _mm256_castsi256_si128(packed);
            __m128i p1 = _mm256_extracti128_si256(packed, 1);
            const __m128i m = _mm_set1_epi8(0x0F);
            __m128i l0 = _mm_and_si128(p0, m), h0 = _mm_and_si128(_mm_srli_epi16(p0, 4), m);
            __m128i l1 = _mm_and_si128(p1, m), h1 = _mm_and_si128(_mm_srli_epi16(p1, 4), m);
            __m512i w = _mm512_castsi128_si512(_mm_unpacklo_epi8(l0, h0));
            w = _mm512_inserti32x4(w, _mm_unpackhi_epi8(l0, h0), 1);
            w = _mm512_inserti32x4(w, _mm_unpacklo_epi8(l1, h1), 2);
            w = _mm512_inserti32x4(w, _mm_unpackhi_epi8(l1, h1), 3);
            const __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(xq + g * group));
            const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w, xv);
            const float s0 = half_to_float(srow[g]) * sx[g];
            const float s1 = half_to_float(srow[g + 1]) * sx[g + 1];
            __m512 sv = _mm512_castps256_ps512(_mm256_set1_ps(s0));
            sv = _mm512_insertf32x8(sv, _mm256_set1_ps(s1), 1);
            // Each group spans 8 int32 lanes, so the +8 bias is split over lanes.
            __m512 bv = _mm512_castps256_ps512(_mm256_set1_ps(s0 * float(sq[g])));
            bv = _mm512_insertf32x8(bv, _mm256_set1_ps(s1 * float(sq[g + 1])), 1);
            acc = _mm512_add_ps(acc, _mm512_sub_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(p), sv), bv));
        }
        float total = _mm512_reduce_add_ps(acc);
        if (g < groups) {
            __m256i w = unpack_q4_vnni(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qrow + g * (group / 2))));
            __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + g * group));
            const __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, xv);
            const std::int32_t v = hsum_vnni(p) - 8 * sq[g];
            total += float(v) * (half_to_float(srow[g]) * sx[g]);
        }
        y[o] = total;
    }
}

AX_VNNI void gemv_q8_int8_vnni(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y,
                               int out_dim, int in_dim, int group) {
    quantize_activations(x, 1, in_dim, group, g_act);
    const int groups = in_dim / group;
    const std::int8_t* xq = g_act.q.data();
    const float* sx = g_act.scale.data();
    const std::int32_t* sq = g_act.sum.data();
    const __m512i sign_bit = _mm512_set1_epi8(static_cast<char>(0x80));
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const std::int8_t* qrow = q + static_cast<std::size_t>(o) * in_dim;
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        __m512 acc = _mm512_setzero_ps();
        int g = 0;
        for (; g + 1 < groups; g += 2) {
            const __m512i w = _mm512_loadu_si512(reinterpret_cast<const void*>(qrow + g * group));
            const __m512i wu = _mm512_xor_si512(w, sign_bit);
            const __m512i xv = _mm512_loadu_si512(reinterpret_cast<const void*>(xq + g * group));
            const __m512i p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), wu, xv);
            const float s0 = half_to_float(srow[g]) * sx[g];
            const float s1 = half_to_float(srow[g + 1]) * sx[g + 1];
            __m512 sv = _mm512_castps256_ps512(_mm256_set1_ps(s0));
            sv = _mm512_insertf32x8(sv, _mm256_set1_ps(s1), 1);
            __m512 bv = _mm512_castps256_ps512(_mm256_set1_ps(16.0f * s0 * float(sq[g])));
            bv = _mm512_insertf32x8(bv, _mm256_set1_ps(16.0f * s1 * float(sq[g + 1])), 1);
            acc = _mm512_add_ps(acc, _mm512_sub_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(p), sv), bv));
        }
        float total = _mm512_reduce_add_ps(acc);
        if (g < groups) {
            const __m256i sign256 = _mm256_set1_epi8(static_cast<char>(0x80));
            const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qrow + g * group));
            const __m256i wu = _mm256_xor_si256(w, sign256);
            const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xq + g * group));
            const __m256i p = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, xv);
            const std::int32_t v = hsum_vnni(p) - 128 * sq[g];
            total += float(v) * (half_to_float(srow[g]) * sx[g]);
        }
        y[o] = total;
    }
}

AX_VNNI void gemm_q4_int8_vnni(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y,
                               int out_dim, int in_dim, int tokens, int group, int ldy) {
    quantize_activations(x, tokens, in_dim, group, g_act);
    const int groups = in_dim / group;
    const std::int8_t* xq = g_act.q.data();
    const float* sx = g_act.scale.data();
    const std::int32_t* sq = g_act.sum.data();
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const std::uint8_t* qrow = q + static_cast<std::size_t>(o) * (in_dim / 2);
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        for (int t = 0; t < tokens; ++t) y[static_cast<std::size_t>(t) * ldy + o] = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const __m256i w = unpack_q4_vnni(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qrow + g * (group / 2))));
            const float sw = half_to_float(srow[g]);
            for (int t = 0; t < tokens; ++t) {
                const __m256i xv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xq + static_cast<std::size_t>(t) * in_dim + g * group));
                const __m256i acc = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w, xv);
                const std::int32_t v = hsum_vnni(acc) - 8 * sq[static_cast<std::size_t>(t) * groups + g];
                y[static_cast<std::size_t>(t) * ldy + o] +=
                    float(v) * (sw * sx[static_cast<std::size_t>(t) * groups + g]);
            }
        }
    }
}

AX_VNNI void gemm_q8_int8_vnni(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y,
                               int out_dim, int in_dim, int tokens, int group, int ldy) {
    quantize_activations(x, tokens, in_dim, group, g_act);
    const int groups = in_dim / group;
    const std::int8_t* xq = g_act.q.data();
    const float* sx = g_act.scale.data();
    const std::int32_t* sq = g_act.sum.data();
    const __m256i sign_bit = _mm256_set1_epi8(static_cast<char>(0x80));
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const std::int8_t* qrow = q + static_cast<std::size_t>(o) * in_dim;
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        for (int t = 0; t < tokens; ++t) y[static_cast<std::size_t>(t) * ldy + o] = 0.0f;
        for (int g = 0; g < groups; ++g) {
            const __m256i w = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qrow + g * group));
            const __m256i wu = _mm256_xor_si256(w, sign_bit);
            const float sw = half_to_float(srow[g]);
            for (int t = 0; t < tokens; ++t) {
                const __m256i xv = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(xq + static_cast<std::size_t>(t) * in_dim + g * group));
                const __m256i acc = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu, xv);
                const std::int32_t v = hsum_vnni(acc) - 128 * sq[static_cast<std::size_t>(t) * groups + g];
                y[static_cast<std::size_t>(t) * ldy + o] +=
                    float(v) * (sw * sx[static_cast<std::size_t>(t) * groups + g]);
            }
        }
    }
}

// 32 packed q4 bytes (two 32-value groups) -> 64 ordered unsigned bytes.
AX_VNNI inline __m512i unpack_q4_64(const std::uint8_t* packed) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed));
    const __m128i p0 = _mm256_castsi256_si128(v);
    const __m128i p1 = _mm256_extracti128_si256(v, 1);
    const __m128i m = _mm_set1_epi8(0x0F);
    const __m128i l0 = _mm_and_si128(p0, m), h0 = _mm_and_si128(_mm_srli_epi16(p0, 4), m);
    const __m128i l1 = _mm_and_si128(p1, m), h1 = _mm_and_si128(_mm_srli_epi16(p1, 4), m);
    __m512i w = _mm512_castsi128_si512(_mm_unpacklo_epi8(l0, h0));
    w = _mm512_inserti32x4(w, _mm_unpackhi_epi8(l0, h0), 1);
    w = _mm512_inserti32x4(w, _mm_unpacklo_epi8(l1, h1), 2);
    w = _mm512_inserti32x4(w, _mm_unpackhi_epi8(l1, h1), 3);
    return w;
}

// One 32-value group against one token row (odd-group tail).
AX_VNNI inline float q4_group_dot(const std::uint8_t* qg, const std::int8_t* xg) {
    const __m256i w = unpack_q4_vnni(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qg)));
    const __m256i xv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xg));
    return float(hsum_vnni(_mm256_dpbusd_epi32(_mm256_setzero_si256(), w, xv)));
}

AX_VNNI inline __m512 group_pair_scales(float s0, float s1) {
    __m512 sv = _mm512_castps256_ps512(_mm256_set1_ps(s0));
    return _mm512_insertf32x8(sv, _mm256_set1_ps(s1), 1);
}

// Wide Q4 prefill: 64 values (two groups) per vpdpbusd and four prompt tokens per
// weight unpack. Per-group scales ride in the low/high eight float lanes; the +8
// bias is accumulated in scalar and applied once per output element.
AX_VNNI void gemm_q4_int8_wide_vnni(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y,
                                    int out_dim, int in_dim, int tokens, int group, int ldy) {
    quantize_activations(x, tokens, in_dim, group, g_act);
    const int groups = in_dim / group;
    const std::int8_t* xq = g_act.q.data();
    const float* sx = g_act.scale.data();
    const std::int32_t* sq = g_act.sum.data();
    const int gp = groups & ~1;
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const std::uint8_t* qrow = q + static_cast<std::size_t>(o) * (in_dim / 2);
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        int t = 0;
        for (; t + 3 < tokens; t += 4) {
            __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            for (int g = 0; g < gp; g += 2) {
                const __m512i w = unpack_q4_64(qrow + g * (group / 2));
                const float sw0 = half_to_float(srow[g]);
                const float sw1 = half_to_float(srow[g + 1]);
                const std::int8_t* x0 = xq + static_cast<std::size_t>(t) * in_dim + g * group;
                const std::int8_t* x1 = x0 + in_dim;
                const std::int8_t* x2 = x1 + in_dim;
                const std::int8_t* x3 = x2 + in_dim;
                const std::size_t q0 = static_cast<std::size_t>(t) * groups + g;
                const std::size_t q1 = q0 + groups, q2 = q1 + groups, q3 = q2 + groups;
                // Activation scales differ per token, so each token gets its own
                // [sw0*sx0 x8 | sw1*sx1 x8] vector.
                const __m512 sv0 = group_pair_scales(sw0 * sx[q0], sw1 * sx[q0 + 1]);
                const __m512 sv1 = group_pair_scales(sw0 * sx[q1], sw1 * sx[q1 + 1]);
                const __m512 sv2 = group_pair_scales(sw0 * sx[q2], sw1 * sx[q2 + 1]);
                const __m512 sv3 = group_pair_scales(sw0 * sx[q3], sw1 * sx[q3 + 1]);
                a0 = _mm512_add_ps(a0, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(
                    _mm512_setzero_si512(), w, _mm512_loadu_si512(reinterpret_cast<const void*>(x0)))), sv0));
                a1 = _mm512_add_ps(a1, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(
                    _mm512_setzero_si512(), w, _mm512_loadu_si512(reinterpret_cast<const void*>(x1)))), sv1));
                a2 = _mm512_add_ps(a2, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(
                    _mm512_setzero_si512(), w, _mm512_loadu_si512(reinterpret_cast<const void*>(x2)))), sv2));
                a3 = _mm512_add_ps(a3, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(
                    _mm512_setzero_si512(), w, _mm512_loadu_si512(reinterpret_cast<const void*>(x3)))), sv3));
                b0 += sw0 * sx[q0] * float(sq[q0]) + sw1 * sx[q0 + 1] * float(sq[q0 + 1]);
                b1 += sw0 * sx[q1] * float(sq[q1]) + sw1 * sx[q1 + 1] * float(sq[q1 + 1]);
                b2 += sw0 * sx[q2] * float(sq[q2]) + sw1 * sx[q2 + 1] * float(sq[q2 + 1]);
                b3 += sw0 * sx[q3] * float(sq[q3]) + sw1 * sx[q3 + 1] * float(sq[q3 + 1]);
            }
            float r0 = _mm512_reduce_add_ps(a0) - 8.0f * b0;
            float r1 = _mm512_reduce_add_ps(a1) - 8.0f * b1;
            float r2 = _mm512_reduce_add_ps(a2) - 8.0f * b2;
            float r3 = _mm512_reduce_add_ps(a3) - 8.0f * b3;
            for (int g = gp; g < groups; ++g) {
                const float sw = half_to_float(srow[g]);
                const std::size_t q0 = static_cast<std::size_t>(t) * groups + g;
                r0 += sw * sx[q0] * (q4_group_dot(qrow + g * (group / 2),
                                                 xq + static_cast<std::size_t>(t) * in_dim + g * group) -
                                     8.0f * float(sq[q0]));
                r1 += sw * sx[q0 + groups] * (q4_group_dot(qrow + g * (group / 2),
                                                          xq + static_cast<std::size_t>(t + 1) * in_dim + g * group) -
                                              8.0f * float(sq[q0 + groups]));
                r2 += sw * sx[q0 + 2 * groups] * (q4_group_dot(qrow + g * (group / 2),
                                                              xq + static_cast<std::size_t>(t + 2) * in_dim +
                                                                  g * group) -
                                                  8.0f * float(sq[q0 + 2 * groups]));
                r3 += sw * sx[q0 + 3 * groups] * (q4_group_dot(qrow + g * (group / 2),
                                                              xq + static_cast<std::size_t>(t + 3) * in_dim +
                                                                  g * group) -
                                                  8.0f * float(sq[q0 + 3 * groups]));
            }
            y[static_cast<std::size_t>(t) * ldy + o] = r0;
            y[static_cast<std::size_t>(t + 1) * ldy + o] = r1;
            y[static_cast<std::size_t>(t + 2) * ldy + o] = r2;
            y[static_cast<std::size_t>(t + 3) * ldy + o] = r3;
        }
        for (; t < tokens; ++t) {
            const float* sxt = sx + static_cast<std::size_t>(t) * groups;
            const std::int32_t* sqt = sq + static_cast<std::size_t>(t) * groups;
            const std::int8_t* xt = xq + static_cast<std::size_t>(t) * in_dim;
            float acc = 0.0f;
            for (int g = 0; g < gp; g += 2) {
                const __m256i w = unpack_q4_vnni(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(qrow + g * (group / 2))));
                const __m256i p = _mm256_dpbusd_epi32(
                    _mm256_setzero_si256(), w,
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt + g * group)));
                acc += (float(hsum_vnni(p)) - 8.0f * float(sqt[g])) * sxt[g] * half_to_float(srow[g]);
                const __m256i w2 = unpack_q4_vnni(
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(qrow + (g + 1) * (group / 2))));
                const __m256i p2 = _mm256_dpbusd_epi32(
                    _mm256_setzero_si256(), w2,
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt + (g + 1) * group)));
                acc += (float(hsum_vnni(p2)) - 8.0f * float(sqt[g + 1])) * sxt[g + 1] * half_to_float(srow[g + 1]);
            }
            for (int g = gp; g < groups; ++g) {
                acc += half_to_float(srow[g]) * sxt[g] *
                       (q4_group_dot(qrow + g * (group / 2), xt + g * group) - 8.0f * float(sqt[g]));
            }
            y[static_cast<std::size_t>(t) * ldy + o] = acc;
        }
    }
}

// Wide Q8 prefill: 64 int8 weights per vpdpbusd (two groups), four tokens per
// weight load. The 0x80 offset is removed from the accumulated sum once.
AX_VNNI void gemm_q8_int8_wide_vnni(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y,
                                    int out_dim, int in_dim, int tokens, int group, int ldy) {
    quantize_activations(x, tokens, in_dim, group, g_act);
    const int groups = in_dim / group;
    const std::int8_t* xq = g_act.q.data();
    const float* sx = g_act.scale.data();
    const std::int32_t* sq = g_act.sum.data();
    const __m512i sign_bit = _mm512_set1_epi8(static_cast<char>(0x80));
    const int gp = groups & ~1;
    AX_PAR
    for (int o = 0; o < out_dim; ++o) {
        const std::int8_t* qrow = q + static_cast<std::size_t>(o) * in_dim;
        const std::uint16_t* srow = scales + static_cast<std::size_t>(o) * groups;
        int t = 0;
        for (; t + 3 < tokens; t += 4) {
            __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            for (int g = 0; g < gp; g += 2) {
                const __m512i w = _mm512_xor_si512(
                    _mm512_loadu_si512(reinterpret_cast<const void*>(qrow + g * group)), sign_bit);
                const float sw0 = half_to_float(srow[g]);
                const float sw1 = half_to_float(srow[g + 1]);
                const std::int8_t* x0 = xq + static_cast<std::size_t>(t) * in_dim + g * group;
                const std::int8_t* x1 = x0 + in_dim;
                const std::int8_t* x2 = x1 + in_dim;
                const std::int8_t* x3 = x2 + in_dim;
                const std::size_t q0 = static_cast<std::size_t>(t) * groups + g;
                const std::size_t q1 = q0 + groups, q2 = q1 + groups, q3 = q2 + groups;
                const __m512 sv0 = group_pair_scales(sw0 * sx[q0], sw1 * sx[q0 + 1]);
                const __m512 sv1 = group_pair_scales(sw0 * sx[q1], sw1 * sx[q1 + 1]);
                const __m512 sv2 = group_pair_scales(sw0 * sx[q2], sw1 * sx[q2 + 1]);
                const __m512 sv3 = group_pair_scales(sw0 * sx[q3], sw1 * sx[q3 + 1]);
                a0 = _mm512_add_ps(a0, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(
                    _mm512_setzero_si512(), w, _mm512_loadu_si512(reinterpret_cast<const void*>(x0)))), sv0));
                a1 = _mm512_add_ps(a1, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(
                    _mm512_setzero_si512(), w, _mm512_loadu_si512(reinterpret_cast<const void*>(x1)))), sv1));
                a2 = _mm512_add_ps(a2, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(
                    _mm512_setzero_si512(), w, _mm512_loadu_si512(reinterpret_cast<const void*>(x2)))), sv2));
                a3 = _mm512_add_ps(a3, _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_dpbusd_epi32(
                    _mm512_setzero_si512(), w, _mm512_loadu_si512(reinterpret_cast<const void*>(x3)))), sv3));
                b0 += sw0 * sx[q0] * float(sq[q0]) + sw1 * sx[q0 + 1] * float(sq[q0 + 1]);
                b1 += sw0 * sx[q1] * float(sq[q1]) + sw1 * sx[q1 + 1] * float(sq[q1 + 1]);
                b2 += sw0 * sx[q2] * float(sq[q2]) + sw1 * sx[q2 + 1] * float(sq[q2 + 1]);
                b3 += sw0 * sx[q3] * float(sq[q3]) + sw1 * sx[q3 + 1] * float(sq[q3 + 1]);
            }
            float r0 = _mm512_reduce_add_ps(a0) - 128.0f * b0;
            float r1 = _mm512_reduce_add_ps(a1) - 128.0f * b1;
            float r2 = _mm512_reduce_add_ps(a2) - 128.0f * b2;
            float r3 = _mm512_reduce_add_ps(a3) - 128.0f * b3;
            const __m256i sign256 = _mm256_set1_epi8(static_cast<char>(0x80));
            for (int g = gp; g < groups; ++g) {
                const float sw = half_to_float(srow[g]);
                const std::size_t q0 = static_cast<std::size_t>(t) * groups + g;
                const __m256i wg = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qrow + g * group)), sign256);
                const std::int8_t* xg0 = xq + static_cast<std::size_t>(t) * in_dim + g * group;
                const std::int8_t* xg1 = xg0 + in_dim;
                const std::int8_t* xg2 = xg1 + in_dim;
                const std::int8_t* xg3 = xg2 + in_dim;
                const __m256i p0 = _mm256_dpbusd_epi32(
                    _mm256_setzero_si256(), wg, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xg0)));
                const __m256i p1 = _mm256_dpbusd_epi32(
                    _mm256_setzero_si256(), wg, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xg1)));
                const __m256i p2 = _mm256_dpbusd_epi32(
                    _mm256_setzero_si256(), wg, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xg2)));
                const __m256i p3 = _mm256_dpbusd_epi32(
                    _mm256_setzero_si256(), wg, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xg3)));
                r0 += sw * sx[q0] * (float(hsum_vnni(p0)) - 128.0f * float(sq[q0]));
                r1 += sw * sx[q0 + groups] * (float(hsum_vnni(p1)) - 128.0f * float(sq[q0 + groups]));
                r2 += sw * sx[q0 + 2 * groups] * (float(hsum_vnni(p2)) - 128.0f * float(sq[q0 + 2 * groups]));
                r3 += sw * sx[q0 + 3 * groups] * (float(hsum_vnni(p3)) - 128.0f * float(sq[q0 + 3 * groups]));
            }
            y[static_cast<std::size_t>(t) * ldy + o] = r0;
            y[static_cast<std::size_t>(t + 1) * ldy + o] = r1;
            y[static_cast<std::size_t>(t + 2) * ldy + o] = r2;
            y[static_cast<std::size_t>(t + 3) * ldy + o] = r3;
        }
        for (; t < tokens; ++t) {
            const float* sxt = sx + static_cast<std::size_t>(t) * groups;
            const std::int32_t* sqt = sq + static_cast<std::size_t>(t) * groups;
            const std::int8_t* xt = xq + static_cast<std::size_t>(t) * in_dim;
            float acc = 0.0f;
            const __m256i sign256 = _mm256_set1_epi8(static_cast<char>(0x80));
            for (int g = 0; g < groups; ++g) {
                const __m256i w = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qrow + g * group)), sign256);
                const __m256i p = _mm256_dpbusd_epi32(
                    _mm256_setzero_si256(), w,
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xt + g * group)));
                acc += (float(hsum_vnni(p)) - 128.0f * float(sqt[g])) * sxt[g] * half_to_float(srow[g]);
            }
            y[static_cast<std::size_t>(t) * ldy + o] = acc;
        }
    }
}

AX_AVX512 float dot_f32_avx512(const float* a, const float* b, int n) {
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    }
    for (; i + 16 <= n; i += 16) s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    float acc = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
}

AX_AVX512 void axpy_f32_avx512(float* y, const float* x, float a, int n) {
    const __m512 va = _mm512_set1_ps(a);
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        _mm512_storeu_ps(y + i, _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
        _mm512_storeu_ps(y + i + 16,
                         _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i + 16), _mm512_loadu_ps(y + i + 16)));
    }
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(y + i, _mm512_fmadd_ps(va, _mm512_loadu_ps(x + i), _mm512_loadu_ps(y + i)));
    }
    for (; i < n; ++i) y[i] += a * x[i];
}

AX_AVX512 void dequant_f16_avx512(const std::uint16_t* src, float* dst, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))));
    }
    for (; i < n; ++i) dst[i] = half_to_float(src[i]);
}

AX_AVX512 void dequant_q8_avx512(const std::int8_t* q, const std::uint16_t* scales, float* dst, int head_dim,
                                 int group) {
    const int groups = head_dim / group;
    for (int g = 0; g < groups; ++g) {
        const float sf = half_to_float(scales[g]);
        const __m512 s = _mm512_set1_ps(sf);
        const std::int8_t* qb = q + g * group;
        float* d = dst + g * group;
        int j = 0;
        for (; j + 16 <= group; j += 16) {
            const __m512i v = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(qb + j)));
            _mm512_storeu_ps(d + j, _mm512_mul_ps(_mm512_cvtepi32_ps(v), s));
        }
        for (; j < group; ++j) d[j] = float(qb[j]) * sf;
    }
}

}  // namespace
#endif  // VIC_AX_X86

const Kernels& avx512_kernels() {
#if !VIC_AX_X86
    return scalar_kernels();
#else
    static const Kernels k{"avx512", Isa::Avx512, false,
                           gemv_f32_avx512,   gemv_q4_f32_avx2, gemv_q8_f32_avx2,
                           nullptr,           nullptr,           nullptr,
                           nullptr,           gemm_f32_avx512,  rmsnorm_avx512,
                           gemm_f32_blocked_avx512, nullptr,     nullptr,
                           dot_f32_avx512, axpy_f32_avx512, dequant_f16_avx512,
                           dequant_q8_avx512, dequant_q4_avx2};
    return k;
#endif
}

const Kernels& vnni_kernels() {
#if !VIC_AX_X86
    return scalar_kernels();
#else
    static const Kernels k{"avx512-vnni", Isa::Avx512Vnni, true,
                           gemv_f32_avx512,   gemv_q4_f32_avx2,  gemv_q8_f32_avx2,
                           gemv_q4_int8_vnni, gemv_q8_int8_vnni, gemm_q4_int8_vnni,
                           gemm_q8_int8_vnni, gemm_f32_avx512,   rmsnorm_avx512,
                           gemm_f32_blocked_avx512, gemm_q4_int8_wide_vnni, gemm_q8_int8_wide_vnni,
                           dot_f32_avx512, axpy_f32_avx512, dequant_f16_avx512,
                           dequant_q8_avx512, dequant_q4_avx2};
    return k;
#endif
}

}  // namespace vic::ax
