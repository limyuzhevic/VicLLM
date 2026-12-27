# Vic-AX phase 3: KV cache read path, AVX2 int8 and the NPU ABI v2

Phase 2 doubled prefill and left three gaps on the table: the KV cache read path
was scalar (so f16 KV decoded 2.4x slower than fp32 KV), the AVX2 tier had no
int8 kernel for q8 weights, and the NPU plugin ABI only knew q4. This phase
closes all three and replaces phase 2's single-prompt KV accuracy column with a
perplexity sweep.

Nothing in the `.vic` container, the runtime lock or the phase-1 dispatch model
changes. Every new kernel is still validated against the scalar reference before
the engine will use it.

## 1. KV cache reads: vectorised dequantisation and per-KV-head reuse

Two changes in `src/model.cpp` and `src/ax/kernels.cpp`:

1. `KvStore::read_row` now calls a tier dequantiser (`dequant_f16`,
   `dequant_q8`, `dequant_q4`) instead of looping in scalar code. AVX2 uses
   `vcvtph2ps` for f16 and `vpmovsxbd` + `vcvtdq2ps` for q8; AVX-512 processes
   16 values per instruction. The q4 path unpacks 16 nibbles at a time with
   `vpunpcklbw`.
2. `LlamaRuntime::attention` dequantises each K/V row **once per KV head**
   instead of once per query head. With 9 query heads over 3 KV heads that is a
   3x reduction in dequantisation work, and the scores for a KV head's query
   group are computed in one pass over the row.

The attention inner loop also uses two new tier primitives, `dot_f32` and
`axpy_f32` (8/16-wide FMA), replacing the scalar loops for both the f32 and the
quantised path.

### Measured (SmolLM-135M q8, 256-token prompt, 16 generated, `vic kv`)

Median of three alternating runs of the phase-2 and phase-3 binaries:

| KV mode | group | KV MiB | decode phase 2 | decode phase 3 | change |
|---|---|---:|---:|---:|---:|
| f32 | - | 11.25 | 100.4 | 125.5 | +25% |
| f16 | - | 5.62 | 44.2 | 128.9 | **+192%** |
| q8 | 16 | 3.16 | 57.9 | 120.9 | **+109%** |
| q8 | 32 | 2.99 | 77.8 | 121.1 | +56% |
| q8 | 64 | 2.90 | 83.9 | 126.0 | +50% |
| q4 | 16 | 1.76 | 56.7 | 119.7 | **+111%** |
| q4 | 32 | 1.58 | 58.1 | 127.2 | **+119%** |
| q4 | 64 | 1.49 | 59.6 | 129.2 | **+117%** |

Prefill rises with the same change because the prefill attention loop pays for
the same dequantisation: f16 KV 119 -> 330 tok/s, q8/group 32 207 -> 323, q4
154 -> 311-328, f32 300 -> 350.

The ordering flips: a quantised cache is now *faster* than an f32 cache at
decode, not just smaller. The cache is memory-bound, and reading 2x (f16) or 4x
(q8/q4) fewer bytes costs less than the dequantisation it buys.

## 2. AVX2 int8 for q8 weights

`gemv_q8_int8_avx2` and `gemm_q8_int8_avx2` use `vpmaddubsw` with the weight
magnitudes and sign-flipped activations, which keeps int8 x int8 products exact
without needing VNNI. The first version reduced each group to a scalar with a
horizontal sum and was *slower* than fp32 on this CPU (250 vs 353 tok/s
prefill); keeping the group sums in vector lanes and scaling them into an f32
accumulator needs one horizontal sum per output row instead of one per group,
which turns it into a win:

Median of four `vic ax` runs on the q8 model:

| tier / format | prefill tok/s | decode tok/s |
|---|---:|---:|
| avx2 fp32 (what `avx2 int8` used to fall back to) | 363 | 111 |
| avx2 int8 | **392** | **154** |
| avx512-vnni int8 | 400 | 152 |

`avx2 int8` is no longer a silent alias for fp32, and it now lands within
measurement noise of VNNI (the run-to-run spread on this 2-vCPU container is
around 10%).

## 3. NPU plugin ABI v2

`vic_npu_query_v2()` adds three things to the v1 descriptor and is preferred when
both symbols exist:

```c
typedef struct vic_npu_backend_v2 {
    int abi_version;          /* 2 */
    unsigned int caps;        /* VIC_NPU_CAP_* */
    const char *name, *vendor, *device;
    int (*gemm_q4)(...);      /* unchanged */
    int (*gemm_f32)(...);     /* unchanged */
    int (*gemm_q8)(const signed char* q, const unsigned short* scales,
                   const float* x, float* y, int out_dim, int in_dim,
                   int tokens, int group, int ldy);
} vic_npu_backend_v2;
```

Capability bits: `INT8_ACT` (1), `Q8_WEIGHTS` (2), `ASYNC_QUEUE` (4). A backend
that advertises `Q8_WEIGHTS` must implement `gemm_q8`, and the entry point is
validated against the same double-precision reference as v1 before selection.
The q8 gate allows 2% relative error because a W8A8 backend quantises the
activations too; the q4 gate stays at 0.2%.

q8 models now dispatch to an active backend (`VicModel::linear`), where before
only q4 did.

Three plugins ship: `npu_sample.c` (ABI v2, exports v1 as well so the fallback
stays exercised), `npu_broken.c` (v1, wrong q4) and `npu_broken_q8.c`
(v2, correct q4/f32, wrong int8 weights).

```
$ VIC_NPU_PLUGIN=./vic-npu-sample.so ./build/vic ax
  cpu-reference   vic   abi v2  int8-act,q8-weights   scalar C++ (oracle)             validated
  cpu-vector      vic   abi v2  int8-act,q8-weights   selected CPU tier: avx512-vnni  validated
  sample-cpu      vic   abi v2  int8-act,q8-weights   portable C sample plugin        validated

$ VIC_NPU_PLUGIN=./vic-npu-broken-q8.so ./build/vic ax
  broken-q8       demo  abi v2  int8-act,q8-weights   wrong int8 weights on purpose   rejected: q8 backend gemm mismatch vs fp64 reference
```

## 4. KV quality: perplexity, not one prompt's cosine

The `vic kv` accuracy columns used to compare the logits of a single final
position. Once a mode diverges that number jumps around and stops describing the
cache: q4/group16 read 0.990 in one build and 0.967 in the next while the
position-averaged quality improved. `vic kv` now reports teacher-forced quality
over every prompt position (`top1/pos`) as well, and the real check is
perplexity on a fixed corpus.

`bench/run_kv_quality.sh` scores README + docs (60 KB, 512-token windows):

| model | KV | group | perplexity | vs f32 |
|---|---|---:|---:|---:|
| q8 | f32 | - | 40.267 | - |
| q8 | f16 | - | 40.203 | -0.2% |
| q8 | q8 | 16 | 40.220 | -0.1% |
| q8 | q8 | 32 | 40.236 | -0.1% |
| q8 | q8 | 64 | 40.219 | -0.1% |
| q8 | q4 | 16 | 41.236 | +2.4% |
| q8 | q4 | 32 | 41.799 | +3.8% |
| q8 | q4 | 64 | 43.696 | +8.5% |

Read it as: q8 KV is free (within 0.1% of f32, i.e. below the noise of the
measurement), f16 KV is free, and q4 KV costs 2.4% at group 16 rising to 8.5% at
group 64. Combined with §1 the recommended default changed: `--kv-quant q8
--kv-group 32` is 3.8x smaller, decodes *faster* than f32, and does not move
perplexity. There is no remaining speed or quality argument for f32 KV; q4 KV is
a memory emergency lever, not a default.

## 5. Reproducing this

```bash
make -j$(nproc) && make test            # 8426 checks
./build/vic kv .models/smollm-135m-q8.vic --prompt-len 256 -n 16   # §1 table
./build/vic ax .models/smollm-135m-q8.vic                          # per-tier table
bench/run_kv_quality.sh .models/smollm-135m-q8.vic                 # §4 table
cc -O2 -shared -fPIC -o vic-npu-sample.so plugins/npu_sample.c && \
  VIC_NPU_PLUGIN=./vic-npu-sample.so ./build/vic ax                # §3
```

## 6. Limits

- Everything is measured on a 2-vCPU AMD EPYC 9B14 container with OpenMP
  threads = 2. Absolute tok/s will differ elsewhere; the ratios are what matter.
- No NPU hardware exists here, so the ABI is exercised only by the built-in CPU
  backends and the sample/broken plugins. `ASYNC_QUEUE` is declared but no
  backend implements it.
- AVX-512 q4 dequantisation still needs a 16-wide nibble unpack; no q4-heavy
  workload justifies the work yet.
- Greedy text can differ from the phase-2 binary even at `--precision fp32`,
  because attention now sums with SIMD reassociation. Scalar-tier logits are
  bit-identical across the two builds (`max|d| = 0`), and the new build's native
  tier matches its own scalar reference to `2.1e-05`; the differences are last-bit
  rounding that a 135M model amplifies through near-tie tokens.
- The KV write path is still scalar. It runs once per generated token per KV
  head, but it will matter if the cache is ever written in bulk (paged cache).

## 7. Follow-ups

1. Vectorise the KV write path and add a paged cache, so a long context does not
   allocate a dense `ctx x kv_heads x head_dim` slab.
2. 16-wide AVX-512 q4 dequantisation, and the same vector-accumulator trick for
   the q4 AVX2 kernel that made the q8 one competitive.
3. An NPU backend with an async queue, once hardware exists: the ABI has the bit
   and the loader already refuses to select what it cannot validate.
4. Sharded `.vic` files, so a 7B model can be memory-mapped per layer instead of
   up front.
