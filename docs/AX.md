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
      |     scalar  |  avx2  |  avx512  |  avx512-vnni  |  neon (AArch64)
      |
      +-- GPU (src/ax/ax_gpu.cpp)
            CUDA and ROCm through NVRTC/hipRTC (ax_jit.cpp), Metal on macOS
            (ax_metal.mm), OpenCL with AX_GPU=1; every provider is self-tested
            against the scalar kernels before use
```

* All tiers are compiled into one binary with GCC function `target`
  attributes, so the baseline binary runs on any x86-64 CPU. The NEON tier needs
  no attribute: ASIMD is part of the AArch64 baseline, so a portable arm64 build
  uses it.
* Selection happens once, lazily, guarded by `std::call_once`.
* Every candidate is executed on synthetic q4/q8/f32/RMSNorm inputs and its
  output is compared with the scalar reference. A tier that does not reproduce
  the reference within tolerance is rejected and listed with the reason in
  `vic ax`.
* `VIC_AX=scalar|avx2|avx512|vnni|neon` (or `--isa`) pins a tier; the same
  validation applies. `--isa` names that do not exist on the current CPU are
  rejected and the previous tier stays selected.

## Kernel tiers

| tier | f32 GEMV/GEMM | q4 | q8 | RMSNorm |
|------|---------------|----|----|---------|
| scalar | 4-way unrolled C++ | group dequant | group dequant | C++ |
| avx2 | 8-wide FMA, 4 accumulators | `vpmaddubsw` + `vpmaddwd` int8, and vectorised fp32 dequant | `vpmaddubsw` int8 (abs/sign trick) + vectorised fp32 dequant | 8-wide |
| avx512 | 16-wide FMA, 4 accumulators | AVX2 int8 path | vectorised fp32 dequant | 16-wide |
| avx512-vnni | 16-wide FMA | 512-bit `vpdpbusd`, 2 groups/instr | 512-bit `vpdpbusd`, 2 groups/instr | 16-wide |
| neon | 4-wide FMA, 4 accumulators | nibble unpack + `vmlal_s16` int8 dot | `vmull_s8`/`vpadalq_s16` int8 dot | 4-wide |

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

AVX2 has no VNNI, so int8 x int8 products use `vpmaddubsw(abs(w), sign(x, w))`:
the weight magnitudes are the unsigned operand and the activations carry the
sign. Group sums stay in vector lanes and are scaled into an f32 accumulator, so
an output row costs one horizontal sum instead of one per group. That is what
makes `avx2 int8` faster than `avx2 fp32` on q8 weights rather than slower.

### Half weights

`gemv_f16` and `gemm_f16` consume `f16` matrices straight from the mapping: the
dot product converts each 8/16-wide block with the hardware convert
(`vcvtph2ps` on x86, `vcvt_f32_f16` on NEON) and multiplies immediately, so the
tensor is never materialised as f32. The prefill variant keeps the converted
weight vector in a register while four token rows stream past, so a 2-byte weight
is fetched once per four tokens instead of once per token. Decode traffic is
halved and the f32 weight cache is no longer involved; `VIC_AX_F16=0` restores
the dequantise-to-f32 path. Numbers: [PERF.md](PERF.md).

### Choosing a device

A provider has to pass two gates, in order. `verify_backend` runs every entry
point on a synthetic layer and compares with the scalar kernels; then
`compare_gemv` times one 512x2048 q8 GEMV on the device and on the selected CPU
kernel, and the device is used only if it is at least 10% faster. Correctness
alone is not enough: POCL and Intel's CPU OpenCL runtime are correct and five to
ten times slower than the AVX kernels. `VIC_AX_GPU=1` forces the backend on
(driver bring-up), `VIC_AX_GPU=0` turns it off, and `vic ax` prints the measured
ratio either way. Numbers: [PERF.md](PERF.md).

### Attention helpers

`dot_f32`, `axpy_f32` and the single-row dequantisers `dequant_f16`,
`dequant_q8`, `dequant_q4` are part of the same tier struct. The KV cache calls
`dequant_*` on read, and `LlamaRuntime::attention` uses `dot_f32` for scores and
`axpy_f32` for the weighted sum, dequantising each K/V row once per KV head
instead of once per query head. See [AX_PHASE3.md](AX_PHASE3.md).

## Threading

* Kernels parallelise over output rows with OpenMP (`static` schedule).
* Default worker count is the number of **physical** cores (from
  `/proc/cpuinfo`), bounded by the cgroup CPU quota. SMT siblings slow these
  small GEMVs down; `--threads` overrides.
* Scratch buffers for quantised activations are `thread_local`; the parallel
  loops capture raw pointers to them before entering the region.

## GPU backend

Four providers, one `GpuBackend` table of function pointers:

| provider | built when | how it reaches the driver |
| --- | --- | --- |
| CUDA | always (`src/ax/ax_jit.cpp`) | `dlopen` of `libcuda.so.1`, kernels compiled at run time by `libnvrtc.so` |
| ROCm | always (`src/ax/ax_jit.cpp`) | `dlopen` of `libamdhip64.so`, kernels compiled at run time by `libhiprtc.so` |
| Metal | always on macOS (`VIC_AX_METAL`) | `src/ax/ax_metal.mm`, system frameworks |
| OpenCL | `make AX_GPU=1` (`VIC_AX_OPENCL`) | `dlopen`, no headers or link dependency |

CUDA and ROCm are always in the binary because neither costs a build-time
dependency: no vendor header is included, nothing is linked, and a machine
without the driver gets a one-line reason from `vic ax`. The device source
(`src/ax/gpu_kernels.inc`) is shared by both and carries no vendor headers
either: half scales are converted to float on the host once per tensor, so no
device-side `cuda_fp16.h`/`hip_fp16.h` is needed. It is compiled for the device
that is present (`--gpu-architecture=sm_86`, `--offload-arch=gfx1100`).

Providers are tried in the order CUDA, ROCm, Metal, OpenCL. `VIC_AX_GPU=<name>`
pins one: its self-test still applies, the speed gate does not. `vic ax` prints
a row per provider, present or not, so a missing driver never reads as a broken
build:

```
gpu providers:
  cuda                                  NVIDIA GeForce RTX 4090
  hip                                   libamdhip64.so not found
  metal                                 not built (macOS only)
  opencl                                not built (make AX_GPU=1)
```

### Kernel shape

One warp per output row; lane `l` owns weight groups `l`, `l + 32`, ...  A group
of 32 q4 weights is 16 bytes, so consecutive lanes read consecutive 16-byte
chunks of the row - the OpenCL and Metal kernels use one work item per row and
read with a stride of `in_dim / 2` bytes, which is why they need a 10% speed
gate to survive. The per-group partials are summed with `__shfl_down`, so no
shared memory or block-wide barrier is involved.

Prefill loads each weight chunk once and multiplies it by up to `VIC_MAX_T` (8)
token rows before moving on, the same amortisation the CPU wide GEMM uses, and
chunks larger batches. Scales arrive as float, activations and results stream
through two grow-only scratch buffers, and weights stay resident keyed by host
address (with the same fingerprint guard as the other providers).

The sources are covered by `make test`: the test suite compiles
`src/ax/gpu_kernels.inc` with the host compiler, reduces `__global__` to a plain
function, plays each GPU thread with a real thread and emulates `__shfl_down`
with a barrier plus a shared slot. That checks the arithmetic, the row guard,
the generic `group != 32` path and the prefill chunking on a machine with no
GPU. What it cannot check is the driver plumbing itself - that is what the
self-test does on the user's machine before the first matmul runs there.

* Entry points: `gpu_gemv_q4`, `gpu_gemv_q8`, `gpu_gemv_f32` (decode) and
  `gpu_gemm_q4`, `gpu_gemm_q8` (prefill, `y[t * ldy + o]`).
* `gpu_status()` reports `compiled / ready / prefill / api / device / reason`.
  Every entry point returns `false` when its provider is not ready, so the
  caller falls back to the CPU tier.
* On first use `verify_backend()` runs all five kernels on synthetic data and
  compares them with the scalar kernels (prefill against a double-precision
  dequantised reference, because it keeps fp32 activations). A mismatch, a
  failed kernel build or a missing device disables the GPU for the process -
  the failure mode is always "slower", never "wrong".
* Weight buffers are cached by host pointer, so mmap'd weights upload once:
  Metal keeps an `MTLBuffer` per tensor, OpenCL a `cl_mem` per tensor.
* Decode sends q4 and q8 GEMVs to the GPU; `kGpuPrefillTokens` (8) is the batch
  size at which prefill moves to the GPU. An explicitly selected NPU plugin
  keeps priority over the GPU.
* The OpenCL and Metal kernels are a straight baseline (one work item per output
  row, no threadgroup tiling or local-memory reduction yet); the CUDA/ROCm
  kernels are warp-per-row with a shuffle reduction and token-blocked prefill.

## Environment

| variable | effect |
|----------|--------|
| `VIC_AX` | force tier: `scalar`, `avx2`, `avx512`, `vnni`, `neon`, `auto` |
| `VIC_AX_GPU` | `1`/`0` force on/off, or `cuda`, `hip`, `metal`, `opencl` to pin a provider |
| `VIC_AX_PRECISION` | `int8` (W8A8), `fp32`, `auto` |
| `VIC_AX_THREADS` | worker threads |
| `OMP_NUM_THREADS` | respected if set and `VIC_AX_THREADS` is not |

## Measurements (AMD EPYC 9B14, 2 physical cores / 4 threads)

SmolLM-135M-Instruct, greedy, 64 tokens:

| tier | decode | prefill |
|------|-------:|--------:|
| scalar | 44 tok/s | - |
| avx2 fp32 | 111 tok/s | 363 tok/s |
| avx2 int8 | 154 tok/s | 392 tok/s |
| avx512-vnni int8 | 152 tok/s | 400 tok/s |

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
  attention runs on the tier's `dot_f32`/`axpy_f32` and vectorised KV
  dequantisation, but the softmax itself is scalar.
* AVX-512 is used for f32 math; VNNI only for int8. The int8 fallback without
  VNNI is the AVX2 path, which now covers both q4 and q8.
* The GPU kernels are validated by host emulation in the test suite; the driver
  path (dlopen, NVRTC/hipRTC, launches) is validated by the self-test on the
  machine that has the card. No CUDA or ROCm hardware is available in this
  repository, so no timings are published for either.

## Phase 3

The KV-cache read path (vectorised dequantisation, one dequant per KV head),
AVX2 int8 kernels for q8 weights, the NPU plugin ABI v2 and the KV perplexity
sweep are documented in [AX_PHASE3.md](AX_PHASE3.md).

## Phase 2

The wide prefill kernels (two groups per `vpdpbusd`, four tokens per weight
load), the token-blocked float GEMM, the quantised KV cache and the NPU plugin
interface are documented, with measurements and methodology, in
[AX_PHASE2.md](AX_PHASE2.md).
