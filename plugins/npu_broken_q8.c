/* Deliberately broken ABI v2 plugin: q4 and f32 are correct, int8 weights are
 * not. The loader must reject it on the q8 entry point and the runtime must keep
 * using the CPU kernels:
 *
 *   cc -O2 -shared -fPIC -o vic-npu-broken-q8.so plugins/npu_broken_q8.c
 *   VIC_NPU_PLUGIN=./vic-npu-broken-q8.so ./build/vic ax
 */
#include <stddef.h>
#include <stdint.h>
#include <string.h>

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

static float half_to_float(unsigned short h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        bits = sign;
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof f);
    return f;
}

static int good_q4(const unsigned char* q, const unsigned short* scales, const float* x, float* y, int out_dim,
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

static int good_f32(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) {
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

static int zero_q8(const signed char* q, const unsigned short* scales, const float* x, float* y, int out_dim,
                   int in_dim, int tokens, int group, int ldy) {
    (void)q;
    (void)scales;
    (void)x;
    (void)in_dim;
    (void)group;
    for (int t = 0; t < tokens; ++t) {
        for (int o = 0; o < out_dim; ++o) y[(size_t)t * ldy + o] = 0.0f;
    }
    return 0;
}

static vic_npu_backend_v2 g_backend = {2, 3u, "broken-q8", "demo", "wrong int8 weights on purpose", good_q4,
                                       good_f32, zero_q8};

const vic_npu_backend_v2* vic_npu_query_v2(void) { return &g_backend; }
