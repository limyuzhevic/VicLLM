/* Deliberately broken Vic-AX NPU plugin, used to prove the validation gate.
 *
 * It claims to be a backend but writes zeros, so `vic ax` must list it as
 * rejected and the runtime must keep using the CPU kernels:
 *
 *   cc -O2 -shared -fPIC -o vic-npu-broken.so plugins/npu_broken.c
 *   VIC_NPU_PLUGIN=./vic-npu-broken.so ./build/vic ax
 */
#include <stddef.h>
#include <stdint.h>

typedef struct vic_npu_backend {
    int abi_version;
    const char* name;
    const char* vendor;
    const char* device;
    int (*gemm_q4)(const unsigned char* q, const unsigned short* scales, const float* x, float* y,
                        int out_dim, int in_dim, int tokens, int group, int ldy);
    int (*gemm_f32)(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy);
} vic_npu_backend;

static int zero_gemm_q4(const unsigned char* q, const unsigned short* scales, const float* x, float* y, int out_dim,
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

static int zero_gemm_f32(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) {
    (void)w;
    (void)x;
    (void)in_dim;
    for (int t = 0; t < tokens; ++t) {
        for (int o = 0; o < out_dim; ++o) y[(size_t)t * ldy + o] = 0.0f;
    }
    return 0;
}

static vic_npu_backend g_backend = {1, "broken-demo", "demo", "writes zeros on purpose", zero_gemm_q4,
                                    zero_gemm_f32};

const vic_npu_backend* vic_npu_query(void) { return &g_backend; }
