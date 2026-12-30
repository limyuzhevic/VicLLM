// Device code for the JIT GPU backends (CUDA through NVRTC, ROCm through
// hipRTC). The same text is compiled twice: at run time by the vendor compiler,
// and by the host compiler in tests (`VIC_EMULATE`), so the arithmetic is
// covered on machines without a GPU.
//
// Layout, one warp per output row:
//   * lane l owns weight groups l, l+32, ...  Consecutive lanes read consecutive
//     16-byte chunks of the row, which is what the memory system wants; the
//     OpenCL/Metal kernels use one thread per row instead and read with a
//     2 KiB stride.
//   * the per-group partials are summed with a warp shuffle, so no shared
//     memory or block-wide barrier is involved.
//   * prefill loads a weight chunk once and multiplies it by up to VIC_MAX_T
//     token rows before moving on, which is the same trick the CPU wide GEMM
//     uses: weight traffic is amortised over the batch.
//
// Scales arrive as float. Converting the file's half scales on the host once
// per tensor keeps half-precision decoding out of device code entirely (the
// GPU sources need no headers, so NVRTC/hipRTC can compile them with nothing
// but the target flag).

#define VIC_WARPS 4
#define VIC_BLOCK (32 * VIC_WARPS)
#define VIC_MAX_T 8

#if !defined(VIC_EMULATE)
#if defined(VIC_HIP)
#define VIC_SHFL(v, o) __shfl_down((v), (o))
#else
#define VIC_SHFL(v, o) __shfl_down_sync(0xFFFFFFFFu, (v), (o))
#endif
#define VIC_KERNEL extern "C" __global__
#define VIC_DEVICE __device__ __forceinline__
#define VIC_MIN(a, b) ((a) < (b) ? (a) : (b))
#endif

// 32 q4 values (16 bytes, one group when group == 32) dotted with xb.
VIC_DEVICE void vic_q4_group(const unsigned char* wb, const float* xb, int group, float* dot, float* sumx) {
    float d = 0.0f, s = 0.0f;
    if (group == 32) {
        const unsigned int* w4 = (const unsigned int*)wb;
        for (int k = 0; k < 4; ++k) {
            const unsigned int v = w4[k];
            const float* xk = xb + k * 8;
            for (int b = 0; b < 4; ++b) {
                const int lo = (int)((v >> (8 * b)) & 0xFu);
                const int hi = (int)((v >> (8 * b + 4)) & 0xFu);
                d += (float)lo * xk[2 * b] + (float)hi * xk[2 * b + 1];
                s += xk[2 * b] + xk[2 * b + 1];
            }
        }
    } else {
        for (int j = 0; j < group / 2; ++j) {
            const int byte = wb[j];
            d += (float)(byte & 0xF) * xb[2 * j] + (float)(byte >> 4) * xb[2 * j + 1];
        }
        for (int j = 0; j < group; ++j) s += xb[j];
    }
    *dot = d;
    *sumx = s;
}

// One group of q8 weights dotted with xb.
VIC_DEVICE void vic_q8_group(const signed char* wb, const float* xb, int group, float* dot) {
    float d = 0.0f;
    if (group % 4 == 0) {
        const unsigned int* w4 = (const unsigned int*)wb;
        for (int k = 0; k < group / 4; ++k) {
            const unsigned int v = w4[k];
            const float* xk = xb + k * 4;
            d += (float)(signed char)(v & 0xFFu) * xk[0];
            d += (float)(signed char)((v >> 8) & 0xFFu) * xk[1];
            d += (float)(signed char)((v >> 16) & 0xFFu) * xk[2];
            d += (float)(signed char)((v >> 24) & 0xFFu) * xk[3];
        }
    } else {
        for (int j = 0; j < group; ++j) d += (float)wb[j] * xb[j];
    }
    *dot = d;
}

VIC_DEVICE float vic_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += VIC_SHFL(v, off);
    return v;
}

VIC_KERNEL void vic_gemv_q4(const unsigned char* q, const float* scales, const float* x, float* y, int out_dim,
                            int in_dim, int group) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * VIC_WARPS + (threadIdx.x >> 5);
    float acc = 0.0f;
    if (row < out_dim) {
        const int groups = in_dim / group;
        const unsigned char* rp = q + (long long)row * (in_dim / 2);
        const float* sp = scales + (long long)row * groups;
        for (int g = lane; g < groups; g += 32) {
            float dot = 0.0f, sumx = 0.0f;
            vic_q4_group(rp + g * (group / 2), x + g * group, group, &dot, &sumx);
            acc += sp[g] * (dot - 8.0f * sumx);
        }
    }
    acc = vic_warp_sum(acc);
    if (lane == 0 && row < out_dim) y[row] = acc;
}

VIC_KERNEL void vic_gemv_q8(const signed char* q, const float* scales, const float* x, float* y, int out_dim,
                            int in_dim, int group) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * VIC_WARPS + (threadIdx.x >> 5);
    float acc = 0.0f;
    if (row < out_dim) {
        const int groups = in_dim / group;
        const signed char* rp = q + (long long)row * in_dim;
        const float* sp = scales + (long long)row * groups;
        for (int g = lane; g < groups; g += 32) {
            float dot = 0.0f;
            vic_q8_group(rp + g * group, x + g * group, group, &dot);
            acc += sp[g] * dot;
        }
    }
    acc = vic_warp_sum(acc);
    if (lane == 0 && row < out_dim) y[row] = acc;
}

VIC_KERNEL void vic_gemv_f32(const float* w, const float* x, float* y, int out_dim, int in_dim) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * VIC_WARPS + (threadIdx.x >> 5);
    float acc = 0.0f;
    if (row < out_dim) {
        const float* rp = w + (long long)row * in_dim;
        // float4 needs a 16-byte aligned row, which only holds when the row
        // length is a multiple of four; a misaligned vector load faults.
        if ((in_dim & 3) == 0) {
            for (int k = lane * 4; k < in_dim; k += 128) {
                const float4 a = *(const float4*)(rp + k);
                const float4 b = *(const float4*)(x + k);
                acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
            }
        } else {
            for (int k = lane; k < in_dim; k += 32) acc += rp[k] * x[k];
        }
    }
    acc = vic_warp_sum(acc);
    if (lane == 0 && row < out_dim) y[row] = acc;
}

VIC_KERNEL void vic_gemm_q4(const unsigned char* q, const float* scales, const float* x, float* y, int out_dim,
                            int in_dim, int tokens, int group, int ldy) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * VIC_WARPS + (threadIdx.x >> 5);
    const int groups = in_dim / group;
    for (int t0 = 0; t0 < tokens; t0 += VIC_MAX_T) {
        const int tn = VIC_MIN(VIC_MAX_T, tokens - t0);
        float acc[VIC_MAX_T];
        for (int i = 0; i < VIC_MAX_T; ++i) acc[i] = 0.0f;
        if (row < out_dim) {
            const unsigned char* rp = q + (long long)row * (in_dim / 2);
            const float* sp = scales + (long long)row * groups;
            for (int g = lane; g < groups; g += 32) {
                float dot[VIC_MAX_T], sumx[VIC_MAX_T];
                for (int i = 0; i < VIC_MAX_T; ++i) {
                    dot[i] = 0.0f;
                    sumx[i] = 0.0f;
                }
                if (group == 32) {
                    const unsigned int* w4 = (const unsigned int*)(rp + g * 16);
                    for (int k = 0; k < 4; ++k) {
                        const unsigned int v = w4[k];
                        for (int i = 0; i < tn; ++i) {
                            const float* xk = x + (long long)(t0 + i) * in_dim + g * 32 + k * 8;
                            for (int b = 0; b < 4; ++b) {
                                const int lo = (int)((v >> (8 * b)) & 0xFu);
                                const int hi = (int)((v >> (8 * b + 4)) & 0xFu);
                                dot[i] += (float)lo * xk[2 * b] + (float)hi * xk[2 * b + 1];
                                sumx[i] += xk[2 * b] + xk[2 * b + 1];
                            }
                        }
                    }
                } else {
                    const unsigned char* wb = rp + g * (group / 2);
                    for (int i = 0; i < tn; ++i) {
                        vic_q4_group(wb, x + (long long)(t0 + i) * in_dim + g * group, group, &dot[i], &sumx[i]);
                    }
                }
                for (int i = 0; i < tn; ++i) acc[i] += sp[g] * (dot[i] - 8.0f * sumx[i]);
            }
        }
        for (int i = 0; i < tn; ++i) {
            const float v = vic_warp_sum(acc[i]);
            if (lane == 0 && row < out_dim) y[(long long)(t0 + i) * ldy + row] = v;
        }
    }
}

VIC_KERNEL void vic_gemm_q8(const signed char* q, const float* scales, const float* x, float* y, int out_dim,
                            int in_dim, int tokens, int group, int ldy) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * VIC_WARPS + (threadIdx.x >> 5);
    const int groups = in_dim / group;
    for (int t0 = 0; t0 < tokens; t0 += VIC_MAX_T) {
        const int tn = VIC_MIN(VIC_MAX_T, tokens - t0);
        float acc[VIC_MAX_T];
        for (int i = 0; i < VIC_MAX_T; ++i) acc[i] = 0.0f;
        if (row < out_dim) {
            const signed char* rp = q + (long long)row * in_dim;
            const float* sp = scales + (long long)row * groups;
            for (int g = lane; g < groups; g += 32) {
                float dot[VIC_MAX_T];
                for (int i = 0; i < VIC_MAX_T; ++i) dot[i] = 0.0f;
                for (int i = 0; i < tn; ++i) {
                    vic_q8_group(rp + g * group, x + (long long)(t0 + i) * in_dim + g * group, group, &dot[i]);
                }
                for (int i = 0; i < tn; ++i) acc[i] += sp[g] * dot[i];
            }
        }
        for (int i = 0; i < tn; ++i) {
            const float v = vic_warp_sum(acc[i]);
            if (lane == 0 && row < out_dim) y[(long long)(t0 + i) * ldy + row] = v;
        }
    }
}

VIC_KERNEL void vic_gemm_f32(const float* w, const float* x, float* y, int out_dim, int in_dim, int tokens, int ldy) {
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * VIC_WARPS + (threadIdx.x >> 5);
    for (int t0 = 0; t0 < tokens; t0 += VIC_MAX_T) {
        const int tn = VIC_MIN(VIC_MAX_T, tokens - t0);
        float acc[VIC_MAX_T];
        for (int i = 0; i < VIC_MAX_T; ++i) acc[i] = 0.0f;
        if (row < out_dim) {
            const float* rp = w + (long long)row * in_dim;
            if ((in_dim & 3) == 0) {
                for (int k = lane * 4; k < in_dim; k += 128) {
                    const float4 a = *(const float4*)(rp + k);
                    for (int i = 0; i < tn; ++i) {
                        const float4 b = *(const float4*)(x + (long long)(t0 + i) * in_dim + k);
                        acc[i] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
                    }
                }
            } else {
                for (int k = lane; k < in_dim; k += 32) {
                    const float a = rp[k];
                    for (int i = 0; i < tn; ++i) acc[i] += a * x[(long long)(t0 + i) * in_dim + k];
                }
            }
        }
        for (int i = 0; i < tn; ++i) {
            const float v = vic_warp_sum(acc[i]);
            if (lane == 0 && row < out_dim) y[(long long)(t0 + i) * ldy + row] = v;
        }
    }
}
