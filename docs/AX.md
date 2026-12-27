# Vic-AX: the VIC Acceleration Engine

Vic-AX is the part of the runtime that decides *how* each matrix operation runs.
It is compiled into `libvic` and used by the container reader, so a `.vic` file
is unchanged: acceleration is a property of the runtime, not of the format.

## Design

```
scheduler (src/ax/ax.cpp)
  detect CPU -> candidate tiers -> validate each against scalar -> select
      |
      +-- kernels (src/ax/kernels.cpp)
      |     scalar  |  avx2  |  avx512  |  avx512-vnni
      |
      +-- GPU (src/ax/ax_gpu.cpp, AX_GPU=1)
            OpenCL via dlopen, self-tested before use
```

* All tiers are compiled into one binary with GCC function `target`
  attributes, so the baseline binary runs on any x86-64 CPU.
* Selection happens once, lazily, guarded by `std::call_once`.
* Every candidate is executed on synthetic q4/q8/f32/RMSNorm inputs and its
  output is compared with the scalar reference. A tier that does not reproduce
  the reference within tolerance is rejected and listed with the reason in
  `vic ax`.
* `VIC_AX=scalar|avx2|avx512|vnni` (or `--isa`) pins a tier; the same validation
  applies.

## Kernel tiers

| tier | f32 GEMV/GEMM | q4 | q8 | RMSNorm |
|------|---------------|----|----|---------|
| scalar | 4-way unrolled C++ | group dequant | group dequant | C++ |
| avx2 | 8-wide FMA, 4 accumulators | `vpmaddubsw` + `vpmaddwd` int8, and vectorised fp32 dequant | vectorised fp32 dequant | 8-wide |
| avx512 | 16-wide FMA, 4 accumulators | AVX2 int8 path | vectorised fp32 dequant | 16-wide |
| avx512-vnni | 16-wide FMA | 512-bit `vpdpbusd`, 2 groups/instr | 512-bit `vpdpbusd`, 2 groups/instr | 16-wide |

Quantised decode kernels come in two flavours:

* `*_f32`: dequantise each 32-value group to floats and dot with fp32
  activations. Used with `--precision fp32`. Reproduces the dequantised
  reference to ~`1e-6`.
* `*_int8`: W8A8. The activation row is quantised to int8 per group
  (`sx = absmax/127`), weights stay int4/int8 in the file, and the dot products
  run as unsigned x signed integer MACs (`vpdpbusd` on VNNI, `vpmaddubsw` +
  `vpmaddwd` on AVX2). Each group contributes `sx * sw * int32_sum`, with the q4
  `+8` bias subtracted as `8 * sum(qx)` and the q8 `+128` bias as
  `128 * sum(qx)`. This is the default (`--precision auto`).

Batched variants (`gemm_q4_int8`, `gemm_q8_int8`) reuse each unpacked weight
group across all prompt tokens, which is why prefill is much faster than the
per-token dequantise-and-cache path it replaced.

## Threading

* Kernels parallelise over output rows with OpenMP (`static` schedule).
* Default worker count is the number of **physical** cores (from
  `/proc/cpuinfo`), bounded by the cgroup CPU quota. SMT siblings slow these
  small GEMVs down; `--threads` overrides.
* Scratch buffers for quantised activations are `thread_local`; the parallel
  loops capture raw pointers to them before entering the region.

## GPU backend

* Compiled only with `AX_GPU=1`; resolved with `dlopen` at runtime, no headers
  or link dependency.
* Uses the same scheduler contract: `gpu_status()` reports
  `compiled / ready / reason`, and `gpu_gemv_q4` / `gpu_gemv_f32` return `false`
  when the device is unavailable so the caller falls back to the CPU tier.
* On first use it builds the OpenCL program, runs a small quantised GEMV and
  compares it with the scalar kernel. A mismatch disables the GPU for the
  process.
* Weight buffers are cached by host pointer, so mmap'd weights upload once.
* The kernels are a functional baseline (one work item per output row). Tiled
  GEMM and local-memory reduction are future work; there is no GPU on the
  development machine, so this path is marked experimental.

## Environment

| variable | effect |
|----------|--------|
| `VIC_AX` | force tier: `scalar`, `avx2`, `avx512`, `vnni`, `auto` |
| `VIC_AX_PRECISION` | `int8` (W8A8), `fp32`, `auto` |
| `VIC_AX_THREADS` | worker threads |
| `OMP_NUM_THREADS` | respected if set and `VIC_AX_THREADS` is not |

## Measurements (AMD EPYC 9B14, 2 physical cores / 4 threads)

SmolLM-135M-Instruct, greedy, 64 tokens:

| tier | decode | prefill |
|------|-------:|--------:|
| scalar | 44 tok/s | - |
| avx2 | 101 tok/s | - |
| avx512-vnni | 117-126 tok/s | 214 tok/s |

Before Vic-AX the runtime did 21.5 tok/s decode and 35 tok/s prefill.

Microbenchmark (`vic ax --bench`, 1024x1024 q4 GEMV, best of 20):

| kernel | GMAC/s |
|--------|-------:|
| scalar q4/fp32 | 1.4 |
| scalar q4/int8 | 2.7 |
| avx2 q4/fp32 | 17 |
| avx2 q4/int8 | 16 |
| avx512-vnni q4/int8 | 21 |

Quality: W8A8 costs +0.09 perplexity on q8 (28.96 -> 29.05) and +0.16 on q4
(35.69 -> 35.85) on the 598-token test passage. `--precision fp32` matches the
dequantised reference logits to `7e-6`.

## Limits

* The int8 kernels assume `group == 32`; other group sizes use the scalar path.
* Only decode (`tokens == 1`) and the batched prefill GEMM are accelerated;
  attention itself is still scalar apart from RMSNorm.
* AVX-512 is used for f32 math; VNNI only for int8. There is no AVX-512 int8
  fallback without VNNI (AVX2 covers q4).
* The GPU backend is not validated on hardware in this repository.

## Phase 2

The wide prefill kernels (two groups per `vpdpbusd`, four tokens per weight
load), the token-blocked float GEMM, the quantised KV cache and the NPU plugin
interface are documented, with measurements and methodology, in
[AX_PHASE2.md](AX_PHASE2.md).
