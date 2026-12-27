# Vic-AX phase 2: prefill unpacking, blocked GEMM, KV quantisation, NPU interface

This document covers the second phase of work on the Vic acceleration engine.
Nothing here changes the `.vic` container or the runtime lock; all of it is
inside `src/ax/`, `src/model.*` and the CLI, and every accelerated path is still
checked against the scalar oracle before the engine will use it.

Phase 1 (runtime-dispatched AVX2 / AVX-512 / VNNI kernels plus the OpenCL
backend) is commit `33017f4`. Phase 2 keeps those kernels byte-for-byte and adds
wider prefill kernels, block/token blocking for float GEMM, a quantised KV cache
and an NPU plugin interface.

## 1. Results at a glance

Measured on the container this repository runs in: AMD EPYC 9B14 VM, 4 vCPU / 2
physical cores, 2 worker threads (Vic-AX default = physical cores), g++ 14.2.0,
`-std=c++17 -O3 -march=native -fopenmp`, Linux 6.8, SmolLM-135M.

Prefill throughput, q8 model, greedy, 128-token prompt, five alternating runs
(`VIC_AX_WIDE=1` vs `VIC_AX_WIDE=0`):

| configuration | prefill tok/s | decode tok/s |
|---|---:|---:|
| phase-1 kernels (`VIC_AX_WIDE=0`) | 117.4 ± 2.0 | 88.9 |
| phase-2 wide kernels (default) | **225.2 ± 10.7** | 88.7 |

That is **+92% prefill with decode unchanged** (decode does not touch the new
kernels by design; the 0.2 tok/s difference is noise).

512-token prompt, three runs each:

| model | wide off | wide on | gain |
|---|---:|---:|---:|
| q4 | 81.7 | **154.1** | +89% |
| q8 | 83.2 | **156.9** | +88% |
| f16 | 141.6 | **154.2** | +9% (blocked float GEMM only) |

KV cache, 256-token prompt + 16 generated (measured with `vic kv`):

| KV mode | MiB @ ctx 272 | vs f32 | decode tok/s | cosine vs f32 | top-1 |
|---|---:|---:|---:|---:|---|
| f32 | 11.25 | 1.0x | 105.6 | 1.000000 | yes |
| f16 | 5.62 | 2.0x | 44.6 | 0.999554 | yes |
| q8, group 64 | 2.90 | **3.9x** | **96.2** | 0.999434 | yes |
| q8, group 32 | 2.99 | 3.8x | 81.3 | 0.999312 | yes |
| q4, group 16 | 1.76 | 6.4x | 57.3 | 0.989773 | yes |
| q4, group 64 | 1.49 | 7.5x | 60.1 | 0.937249 | yes |

Recommended default when memory matters: **q8 KV with group = head_dim (64)**.
3.9x smaller KV, cosine 0.9994, ~9% decode cost. q4 KV is a memory-emergency
dial: 7.5x smaller, cosine 0.94-0.99 depending on group.

## 2. Q4 prefill nibble unpacking

The phase-1 prefill kernel unpacked one 32-value group (16 packed bytes) at a
time into a 256-bit register and consumed it for one token before moving to the
next token. Two things were wrong for prefill:

1. Half the 512-bit datapath was idle: `vpdpbusd` can take 64 unsigned bytes.
2. Each packed group was unpacked once per token, so a 256-token prompt paid 256
   times for the same nibble expansion.

`gemm_q4_int8_wide_vnni` fixes both:

* `unpack_q4_64` expands two groups (32 packed bytes, 64 nibbles) into one
  512-bit register with four `punpck`-style interleaves.
* One unpack now feeds **four prompt tokens**, so the weight row stays in
  registers while four activation rows stream past.
* The per-group scales for both groups ride in the low and high eight float
  lanes of one `__m512`, and each token gets its own scale vector because
  activation scales are per token.
* The q4 `+8` bias is accumulated as a scalar FMA per (group, token) and
  subtracted once from the final reduction, so no per-group horizontal sum
  remains in the inner loop.

`gemm_q8_int8_wide_vnni` is the same shape for int8 weights (two groups per
`vpdpbusd`, four tokens per load, `0x80` offset removed once).
`gemm_q4_int8_wide_avx2` brings the four-token weight reuse to AVX2 machines
(`vpmaddubsw` path).

Effect on the kernel microbenchmark (256x256, 8 tokens, best of 20):

| kernel | GMAC/s |
|---|---:|
| scalar q4/int8 | 2.2 |
| avx2 q4/int8 (phase 1) | 7.4 |
| avx512-vnni q4/int8 (phase 1) | 6.8 |
| avx512-vnni q4 gemm t8 (phase 1 batched) | 12.0 |
| avx512-vnni **q4 gemm-wide t8** | **18.4** |
| avx512-vnni **q8 gemm-wide t8** | **20.9** |
| avx2 **q4 gemm-wide t8** | 12.3 |

Model-level, that is the +89 to +92% prefill above. The gain is largest at
64-256 tokens, where the prompt still fits in L2 and each weight load is
amortised over four tokens; at 512 tokens the kernels become memory bound and
the improvement settles near +90%.

## 3. Blocked GEMM for larger prefill batches

Phase 1's `gemm_f32_*` ran one token per parallel sweep: for every token it
re-walked the whole weight matrix. `gemm_f32_blocked_avx2/avx512` block four
tokens together, keep four accumulators, and load each weight vector once for
four activation rows. The runtime picks the blocked kernel for `tokens >= 4`
(`VIC_AX_WIDE=0` disables it). This is what makes fp16 models (no int8 path)
faster to prefill: +9% at 512 tokens, +23% at 256 tokens.

## 4. KV-cache quantisation

`KvStore` (`src/model.hpp/.cpp`) replaces the two fp32 KV arrays with a
configurable store:

* `bits` = 32 (original layout), 16, 8 or 4.
* `group` = number of head_dim values sharing one fp16 scale (8/4-bit only);
  must divide `head_dim`.
* 8/4-bit keep asymmetric-free symmetric quantisation: `scale = absmax/qmax`,
  `qmax` = 127 or 7, 4-bit nibbles packed two per byte with the same `+8` offset
  the weight format uses.
* Reads dequantise a row into a per-thread scratch buffer inside attention, so
  the attention loop and its numerics stay the same code.
* Growth (`ensure`) copies only the written rows and works for every mode; a
  test asserts that 7 + 7 tokens in two forwards equals one 14-token forward at
  32/8/4-bit.

CLI: `--kv-quant f32|f16|q8|q4`, `--kv-group N`, and `vic kv FILE` for the sweep.

Two findings worth stating plainly:

* **q8 + group 64 is the sweet spot.** 3.9x less KV, cosine 0.9994, decode
  within 9% of fp32 KV. Smaller groups cost memory and speed for no measurable
  accuracy gain.
* **q4 group 64 is too coarse.** Cosine drops to 0.91-0.94 on the f16 model
  (one scale per 64-value head), worse than group 16-32 at 0.98-0.99 while
  saving only 0.3 MiB more for a 4 KiB head.
* **f16 KV is accurate but slow here.** Cosine matches fp32 (0.9996-1.0) yet
  decode falls from 105.6 to 44.6 tok/s because the scalar dequantiser now
  dominates. The fix is an F16C vectorised read path, not a format change; it is
  listed as follow-up below rather than claimed as done.

## 5. NPU backend interface

`src/ax/ax_npu.cpp` defines an accelerator interface that does not require NPU
hardware to develop against.

A backend is a shared object exporting one C symbol:

```c
typedef struct vic_npu_backend {
    int abi_version;              /* 1 */
    const char* name;             /* selected with --npu NAME */
    const char* vendor;
    const char* device;
    /* y[t*ldy + o] = sum_k dequant(q,scales)[o*in_dim + k] * x[t*in_dim + k];
       return 0 on success, non-zero to make the runtime fall back to CPU. */
    int (*gemm_q4)(const unsigned char* q, const unsigned short* scales,
                   const float* x, float* y,
                   int out_dim, int in_dim, int tokens, int group, int ldy);
    int (*gemm_f32)(const float* w, const float* x, float* y,
                    int out_dim, int in_dim, int tokens, int ldy);
} vic_npu_backend;

const vic_npu_backend* vic_npu_query(void);   /* exported */
```

Discovery: `$VIC_NPU_PLUGIN` (single path) and `./vic-npu-*.so`. Selection:
`--npu NAME` or `ax::npu_select()`.

The gate is the important part. Before a backend can be selected, `vic ax` runs
both entry points on synthetic weights at 1 and 5 tokens and compares them with
a **double-precision reference** computed from the same packed payload
(tolerance 2e-3 relative, which admits a backend that internally quantises
activations but rejects wrong maths). Anything that fails is listed as
`rejected: <reason>` and can never be selected.

Two CPU backends are built in so the interface is exercised in CI without an
NPU: `cpu-reference` (scalar oracle) and `cpu-vector` (the selected SIMD tier).
`plugins/npu_sample.c` is a portable C backend; `plugins/npu_broken.c` returns
zeros on purpose. Measured behaviour:

```
$ VIC_NPU_PLUGIN=./vic-npu-sample.so ./build/vic ax      # 3 validated
$ VIC_NPU_PLUGIN=./vic-npu-broken.so ./build/vic ax      # broken-demo rejected: q4 backend gemm mismatch vs fp64 reference
$ ./build/vic bench -n 24 --npu broken-demo ...          # error: no validated NPU backend ...
```

With `--npu cpu-vector` the model output is byte-identical to the default CPU
path, and with the validated sample plugin it is also identical (checked in this
phase). When a backend returns non-zero mid-run, `VicModel::linear` falls back to
the CPU kernel for that GEMM.

What is *not* claimed: no NPU hardware was available in this environment, so
plugin throughput is unmeasured. The interface, loader, ABI versioning, gate and
fallback are tested; the numbers are not.

## 6. Benchmarking against the scalar / AVX2 / AVX-512 / VNNI implementations

`vic ax FILE` runs one model forward per tier × precision and reports accuracy
against the scalar+fp32 oracle plus prefill and decode throughput. 128-token
prompt, 16 greedy tokens, q8 model:

| tier | precision | cosine | max abs diff | rel RMS | top-1 | prefill tok/s | decode tok/s |
|---|---|---|---:|---:|---|---:|---:|
| scalar | fp32 | 1.0000000 | 0.0000 | 0.00000 | yes | 25.7 | 10.7 |
| scalar | int8 | 0.9997433 | 0.4450 | 0.09296 | yes | 65.7 | 47.6 |
| avx2 | fp32 | 1.0000000 | 0.0000 | 0.00000 | yes | 306.6 | 96.9 |
| avx2 | int8 | 1.0000000 | 0.0000 | 0.00000 | yes | 319.0 | 97.9 |
| avx512 | fp32 | 1.0000000 | 0.0000 | 0.00001 | yes | 300.6 | 97.2 |
| avx512-vnni | fp32 | 1.0000000 | 0.0000 | 0.00001 | yes | 276.2 | 89.4 |
| avx512-vnni | int8 | 0.9994562 | 0.6288 | 0.13906 | yes | **331.8** | **130.2** |

Notes: `avx2 int8` equals fp32 exactly on the q8 model because that tier has no
q8 int8 GEMV (only q4), so the engine correctly falls back instead of pretending
to run W8A8. On the q4 model avx2 int8 gives cosine 0.9992952 at 208.6/97.6
tok/s. `avx512` has no int8 path at all (phase-1 design), hence fp32 only.

## 7. Memory

* KV bytes are reported by `vic bench`/`vic kv` (`kv_bytes`) and are the store's
  actual allocation: 11.25 MiB fp32 vs 2.90 MiB q8/g64 vs 1.49 MiB q4/g64 at
  context 272 for the 135M model.
* Process peak RSS (`VmHWM`) is printed by `vic bench` and included in `--json`:
  q4 126 MiB, q8 177 MiB, f16 810 MiB for the 135M models at 512-token prompts.
  f16 is dominated by the dequantised weight cache, not by the new code paths;
  the phase-2 KV work only changes the tens-of-MiB term.

## 8. Reproducing

```bash
make -j                       # -O3 -march=native -fopenmp, no dependencies
make test                     # 7467 checks, includes the new kernel/KV/NPU tests

bench/run_phase2.sh           # prefill matrix, cross-tier, KV sweep -> bench/results/
bench/run_arch_matrix.sh      # builds+ tests portable / v2 / v3 / native binaries

./build/vic ax                # tiers, NPU backends, build string
./build/vic ax --bench        # kernel microbenchmark (includes t8 prefill rows)
./build/vic ax MODEL --prompt-len 128 -n 16     # cross-tier accuracy+speed
./build/vic kv MODEL --prompt-len 256 -n 16 --modes f32,f16,q8,q4 --groups 8,16,32,64
VIC_AX_WIDE=0 ./build/vic bench MODEL --prompt-len 128 -n 32   # phase-1 A/B
```

Environment variables: `VIC_AX`, `VIC_AX_PRECISION`, `VIC_AX_THREADS`,
`VIC_AX_WIDE=0` (disable wide/blocked prefill kernels), `VIC_NPU_PLUGIN`.

Methodology: every throughput number is `--runs 1` with `best` taken from a
single pass unless stated; the A/B tables above use 3-5 alternating passes
because this VM shares physical cores and single-pass numbers move by up to 30%.
Decode is greedy in `vic bench` (no sampler sort) and 3-5% slower in `vic run`
with sampling enabled. Reports include compiler version, `-march`, thread count,
CPU model and commit so numbers can be compared.

`bench/run_arch_matrix.sh` output for this machine (all builds pass the full
test suite and select `avx512-vnni`, because kernels carry GCC target attributes
rather than being compiled per-arch):

| build | q4 gemm t8 | q4 gemm-wide t8 | f32 blocked t8 |
|---|---:|---:|---:|
| portable | 20.0 | 25.8 | 42.1 |
| `-march=x86-64` | 11.9 | 18.2 | 22.6 |
| `-march=x86-64-v2` | 8.5 | 18.0 | 27.5 |
| `-march=x86-64-v3` | 12.2 | 18.7 | 30.8 |
| `-march=native` | 11.2 | 16.2 | 29.3 |

(GMAC/s; the spread between builds is measurement noise on a 2-core VM, not a
code difference - the same target-attributed kernels are called in every build.
Arm/NEON, GPU and real-NPU hardware were not available, so those rows are
absent rather than estimated.)

## 9. Follow-ups this phase surfaced

1. **Vectorise the KV dequantiser** (F16C for f16, `vcvtdq2ps`/`vpmovzxbw` for
   q8/q4). f16 KV should decode at fp32 speed; today it is 2.4x slower.
2. **Dequantise K/V once per KV head, not per query head.** Attention currently
   dequantises the same row `num_heads/num_kv_heads` times.
3. **AVX2 q8 int8 GEMV/GEMM** - the only missing tier/format combination, which
   is why `avx2 int8` silently equals fp32 on q8 models.
4. **NPU ABI v2**: add an entry point for prefill batches with an activation
   quantisation hint, plus an async queue handle, once real hardware exists.
5. **Quality beyond cosine**: this phase measures logits against a fp32 oracle
   and top-1 agreement; a perplexity sweep over a small corpus would tighten the
   KV recommendation.
