/* Sample Vic-AX NPU backend plugin.
 *
 * Demonstrates the ABI documented in docs/AX_PHASE3.md. It exports both
 * vic_npu_query_v2() (preferred: int8 weights + capability mask) and the older
 * vic_npu_query() so the v1 fallback path stays exercised. This one is a
 * portable C implementation (no NPU) so the loader and the validation gate can
 * be run on any machine:
 *
 *   cc -O2 -shared -fPIC -o vic-npu-sample.so plugins/npu_sample.c
 *   VIC_NPU_PLUGIN=./vic-npu-sample.so ./build/vic ax
 */
#include <stdint.h>
#include <string.h>

#define VIC_NPU_CAP_INT8_ACT 1u
#define VIC_NPU_CAP_Q8_WEIGHTS 2u

typedef struct vic_npu_backend {
    int abi_version;
    const char* name;
    const char* vendor;
    const char* device;
    int (*gemm_q4)(const unsigned char* q, const unsigned short* scales, const float* x, float* y,
                        int out_dim, int in_dim, int tokens, int group, int ldy);
    int (*gemm_f32)(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy);
} vic_npu_backend;

static float half_to_float(unsigned short h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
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
    memcpy(&f, &bits, sizeof f);
    return f;
}

static int q4_gemm(const unsigned char* q, const unsigned short* scales, const float* x, float* y, int out_dim,
                   int in_dim, int tokens, int group, int ldy) {
    const int groups = in_dim / group;
    for (int o = 0; o < out_dim; ++o) {
        const unsigned char* qrow = q + (size_t)o * (in_dim / 2);
        const unsigned short* srow = scales + (size_t)o * groups;
        for (int t = 0; t < tokens; ++t) {
            const float* xt = x + (size_t)t * in_dim;
            float acc = 0.0f;
            for (int g = 0; g < groups; ++g) {
                float dot = 0.0f, sumx = 0.0f;
                for (int j = 0; j < group; j += 2) {
                    const unsigned char byte = qrow[g * (group / 2) + j / 2];
                    dot += (float)(byte & 0x0F) * xt[g * group + j];
                    dot += (float)(byte >> 4) * xt[g * group + j + 1];
                }
                for (int j = 0; j < group; ++j) sumx += xt[g * group + j];
                acc += half_to_float(srow[g]) * (dot - 8.0f * sumx);
            }
            y[(size_t)t * ldy + o] = acc;
        }
    }
    return 0;
}

static int f32_gemm(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) {
    for (int o = 0; o < out_dim; ++o) {
        for (int t = 0; t < tokens; ++t) {
            const float* xr = x + (size_t)t * in_dim;
            const float* wr = w + (size_t)o * in_dim;
            float acc = 0.0f;
            for (int k = 0; k < in_dim; ++k) acc += wr[k] * xr[k];
            y[(size_t)t * ldy + o] = acc;
        }
    }
    return 0;
}

typedef struct vic_npu_backend_v2 {
    int abi_version;
    unsigned int caps;
    const char* name;
    const char* vendor;
    const char* device;
    int (*gemm_q4)(const unsigned char* q, const unsigned short* scales, const float* x, float* y,
                   int out_dim, int in_dim, int tokens, int group, int ldy);
    int (*gemm_f32)(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy);
    int (*gemm_q8)(const signed char* q, const unsigned short* scales, const float* x, float* y,
                   int out_dim, int in_dim, int tokens, int group, int ldy);
} vic_npu_backend_v2;

static int q8_gemm(const signed char* q, const unsigned short* scales, const float* x, float* y, int out_dim,
                   int in_dim, int tokens, int group, int ldy) {
    const int groups = in_dim / group;
    for (int o = 0; o < out_dim; ++o) {
        const signed char* qrow = q + (size_t)o * in_dim;
        const unsigned short* srow = scales + (size_t)o * groups;
        for (int t = 0; t < tokens; ++t) {
            const float* xt = x + (size_t)t * in_dim;
            float acc = 0.0f;
            for (int g = 0; g < groups; ++g) {
                float dot = 0.0f;
                for (int j = 0; j < group; ++j) dot += (float)qrow[g * group + j] * xt[g * group + j];
                acc += half_to_float(srow[g]) * dot;
            }
            y[(size_t)t * ldy + o] = acc;
        }
    }
    return 0;
}

static vic_npu_backend g_backend = {1, "sample-cpu", "vic", "portable C sample plugin", q4_gemm, f32_gemm};
static vic_npu_backend_v2 g_backend_v2 = {2, VIC_NPU_CAP_INT8_ACT | VIC_NPU_CAP_Q8_WEIGHTS, "sample-cpu",
                                          "vic", "portable C sample plugin (ABI v2)", q4_gemm, f32_gemm,
                                          q8_gemm};

const vic_npu_backend_v2* vic_npu_query_v2(void) { return &g_backend_v2; }
const vic_npu_backend* vic_npu_query(void) { return &g_backend; }
