# Performance log

Measured numbers, the command that produced them, and what changed. Every table
here comes from a run in this repository; nothing is estimated.

Host for all CPU numbers: 2 physical cores / 4 vCPU container (AMD EPYC 9B14,
`avx512-vnni` selected), `-O3 -march=native -fopenmp`, greedy, 64 generated
tokens. `vic bench` reports prefill, decode and peak RSS.

Reproduce the models (they are random weights, so the numbers are pure compute):

```
vic demo -o /tmp/dense_q4.vic  --hidden 512 --layers 6 --heads 8 --kv-heads 4 --ffn 1376 --vocab 4096 --scheme q4
vic demo -o /tmp/dense_q8.vic  ... --scheme q8
vic demo -o /tmp/dense_f16.vic ... --scheme f16
vic demo -o /tmp/dense_f32.vic ... --scheme f32
vic demo -o /tmp/moe8.vic      --hidden 512 --layers 6 --ffn 512 --experts 8 --scheme q4
vic bench /tmp/dense_f16.vic --prompt-len 512

```

## Phase 4: stream half weights, group MoE prefill

Two changes, both aimed at the same thing: read every weight byte as few times
as possible.

### f16 weights are consumed straight from the mapping

A `.vic` file can hold `f16` matrices (`--quant f16`, or the fallback for shapes
that do not divide into groups). The runtime used to dequantise them into a f32
copy - once per forward when the tensor did not fit the 256 MiB cache, and 4
bytes per weight when it did. Half weights are now converted inside the dot
product (`gemv_f16`, and a token-blocked `gemm_f16` for prefill), so decode reads
2 bytes per weight and no f32 copy exists.

Dense demo (hidden 512, 6 layers, 39 MiB file), 512-token prompt:

| f16 weights | prefill tok/s | decode tok/s | peak RSS |
|-------------|--------------:|-------------:|---------:|
| dequantise to f32 (before, `VIC_AX_F16=0`) | 1252 | 460 | 145.3 MiB |
| direct f16 kernels | **1469** | **688** | **70.8 MiB** |

That is **1.17x prefill, 1.50x decode, 2.05x less memory** on the same file.
Against the f32 container the direct path is 1.52x decode at half the bytes:

| scheme | file | prefill tok/s | decode tok/s | peak RSS |
|--------|-----:|--------------:|-------------:|---------:|
| f32  | 78 MiB | 1357 | 454 | 182.6 MiB |
| f16  | 39 MiB | 1469 | 688 |  70.8 MiB |
| q8   | 21 MiB | 1636 | 711 |  54.2 MiB |
| q4   | 11 MiB | 1550 | 667 |  45.0 MiB |

f16 is now within ~5% of q8's decode speed at twice the bytes, and it is the
scheme that reproduces fp32 logits to `4.7e-5` (see the quality table in the
README). Before this change f16 was the *slowest* scheme on a model that does not
fit the cache, because every forward re-dequantised the whole file.

`VIC_AX_F16=0` restores the old dequantise-to-f32 behaviour for comparison.

### MoE prefill groups tokens per expert

Prefilling a sparse model used to run each token through its own experts: with
top-2 routing and 8 experts, every expert's three matrices were unpacked once per
token that selected it. Prefill now sorts the batch by expert and runs one GEMM
per (expert, batch of its tokens), so the weights are unpacked once per expert per
chunk. The per-token path stays for decode (one token: batching would only add
gather/scatter), and the results are summed in router-rank order, which keeps the
arithmetic identical to decoding the same tokens one at a time.

Sparse demo (8 experts, top-2, hidden 512, 6 layers, 24 MiB):

| prompt | per-token (before, `VIC_MOE_GROUPED=0`) | grouped |
|-------:|---------------------------------------:|--------:|
| 64     | 1494 tok/s | **1810 tok/s** (1.21x) |
| 256    | 1234 tok/s | **1914 tok/s** (1.55x) |

The gain grows with the prompt because the gather cost is amortised over more
tokens while the weight traffic does not grow at all.

### Microbenchmark

`vic ax --bench`, 1024x1024, best of 20, this host (`avx512-vnni`), GMAC/s:

| kernel | scalar | avx2 | avx512 | avx512-vnni |
|--------|-------:|-----:|-------:|------------:|
| f32 GEMV (decode)      | 5.0 | 30.2 | 32.1 | 32.4 |
| q8 GEMV, fp32 act      | 1.4 | 19.5 | 19.6 | 19.5 |
| q8 GEMV, int8 act      | 6.2 | 31.1 | -    | 32.0 |
| q4 GEMV, fp32 act      | 1.3 | 22.4 | 22.3 | 22.3 |
| q4 GEMV, int8 act      | 2.6 | 18.5 | -    | 26.8 |
| f16 GEMV (decode)      | 0.8 | 35.2 | 47.3 | 47.4 |
| f16 GEMM, 8 tokens     | 0.8 | 35.5 | **73.5** | 72.8 |
| f32 GEMM-blocked, 8 tk | 5.0 | 51.0 | 51.7 | 51.9 |
| q8 GEMM-wide, 8 tokens | -   | 56.6 | -    | 56.8 |
| q4 GEMM-wide, 8 tokens | -   | 30.0 | -    | 50.5 |

Half weights are the fastest thing to multiply on this machine: fewer bytes to
load and no unpacking arithmetic beyond one convert instruction, and the f16
GEMM beats the int8 kernels despite int8 being four times smaller. Every row
matches its scalar reference to <=3e-6.

Two things to read carefully. The int8 rows win over fp32 activations by 1.6x
(q8) to 1.2x (q4) even though the weight traffic halves or quarters, because
unpacking int8 to float costs more than the bytes save - the W8A8 path is worth
it, W8A32 barely is. And these numbers move by up to 2x run to run: this
container has a cfs quota and shares the cores, so take a row as "around this"
rather than as a figure to hold CI to.

(While adding these rows the microbenchmark turned out to be comparing each row
against a reference buffer that the previous row had overwritten, which is why
`vic ax --bench` used to print `MISMATCH` next to correct q4 kernels. Each
kernel family now keeps its own reference.)

## Device offload: correctness, and a speed gate

There is no GPU in this container, but OpenCL has a portable software
implementation, so the offload path can be *exercised* even when it cannot be
made fast:

```
apt-get install -y pocl-opencl-icd ocl-icd-libopencl1
make -j ARCH= BUILD=build-gpu AX_GPU=1
VIC_AX_GPU=1 ./build-gpu/tests gpu            # 65/65 checks
VIC_AX_GPU=1 ./build-gpu/tests forward        # 333/333
VIC_AX_GPU=1 ./build-gpu/tests architectures  # 87/87
```

With `VIC_AX_GPU=1` every q4/q8 matmul of every test model goes through the
OpenCL kernels, and the results match the CPU `--precision fp32` path to
`7.7e-7` on logits whose magnitude is 1.7 - that is fp32 summation order, not
drift. Before this, the offload path had never run in CI at all.

POCL is a CPU implementation, and it is *slow*: one 512x2048 q8 GEMV takes
0.44 ms against 0.08 ms for the AVX-512 kernels (0.18x), and a 128-token prompt
prefill drops from 2115 to 188 tok/s. That would have been the default on any
machine with a CPU OpenCL runtime installed (POCL ships with many distros,
Intel's CPU runtime with its drivers), because the self-test only checked
*correctness*.

So the backend is now timed before it is trusted. At init it runs one
512x2048 q8 GEMV on the backend and on the selected CPU kernel, and keeps the
backend only if it is at least 10% faster:

```
gpu : opencl - slower than the cpu kernels: 0.18x the cpu gemv (0.442 ms vs 0.081 ms); not used (VIC_AX_GPU=1 forces it)
```

`VIC_AX_GPU=1` forces it on (driver bring-up, and the test run above),
`VIC_AX_GPU=0` turns the backend off. With the gate in place a build with
OpenCL and a slow driver benchmarks exactly like the CPU build (2122 vs 2115
tok/s prefill on the q8 demo) and produces bit-identical logits.

### A CPU cblas is not an accelerator

`--device blas` (and the `cuda` / `rocm` paths behind it) offloads fp32 matmuls
through cblas. Two things came out of running it against OpenBLAS 0.3.29 here:

*Loading it is not free.* The library sizes its pool from the host's CPU count,
not from the container's quota: four spinning threads on a two-core cfs budget
turned 60 us GEMVs into 1-4 ms ones. On the f16 demo that is **29 tok/s, against
937 for the built-in kernels** - and the damage outlived `dlclose`, so even
`--device auto` (which then tried BLAS) lost 20x. The fix is to set
`OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` / `BLIS_NUM_THREADS` /
`VECLIB_MAXIMUM_THREADS` from `threads()` before the library loads, and call
`openblas_set_num_threads` afterwards. Same command after the fix: **342 tok/s**.

*It is still slower than the compiled kernels*, on both shapes:

| f16 demo, 128-token prompt, 64 generated | prefill tok/s | decode tok/s |
|------------------------------------------|--------------:|-------------:|
| CPU kernels (avx512-vnni)                | 2290 | 840-877 |
| `--device blas` (OpenBLAS, pinned)       | 1233-3302 | 306-349 |

Prefill through cblas is a coin flip (it wins the GEMM, loses the transfer of
control and the small-matrix overhead), decode loses 2.5x. So `auto` no longer
considers a CPU cblas at all: it is only a candidate if the user names it, and
`auto` reserves itself for CUDA and ROCm, where the same timing check
(`faster_than_cpu`: one 512x512 GEMV *and* one 512x512x8 GEMM, both 10% faster)
decides.

## Correctness of the CPU changes

- `vic-ax wide/blocked prefill kernels` checks `gemv_f16` and `gemm_f16` against
  the scalar reference on every tier the host supports (scalar, AVX2, AVX-512,
  VNNI, NEON), for one token and for a five-token batch.
- `architectures` runs a 6-token prefill through mixtral and qwen3_moe and
  compares it with decoding the same six tokens one at a time: the grouped path
  must agree to `1e-3`.
- Full suite: 9852/9852 checks on x86, 4109/4109 under `qemu-aarch64-static`
  (NEON), and 9909/9909 with `AX_GPU=1` under POCL (whose accumulation order
  needs a 2.5e-2 bar on the chunked-vs-single-pass kv comparison, not 1e-2).

## Where the remaining time goes

`vic ax` on this host reports `npu: none (2 validated of 2 discovered)`: there is
no NPU here, so the plugin ABI is validated (both built-in backends, against the
scalar oracle) but unmeasured. The CPU numbers above are bandwidth bound - decode reads the whole weight file once per token (39 MiB
at 688 tok/s is ~27 GB/s of effective traffic on two cores), which is why the
f16 change helped and why q4 stays fastest per token when the model is large.
