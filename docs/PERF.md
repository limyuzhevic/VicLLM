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
| f16 GEMV (decode)      | 0.7 | 33.1 | 36.7 | 37.8 |
| q4 GEMV (decode)       | 1.3 | 21.9 | 22.1 | 22.3 |
| q4 GEMV int8           | 2.4 | 18.8 | -    | 26.7 |
| f16 GEMM, 8 tokens     | 0.8 | 35.0 | **72.4** | **73.0** |
| q8 GEMM-wide, 8 tokens | -   | 50.6 | -    | 56.1 |
| q4 GEMM-wide, 8 tokens | -   | 30.0 | -    | 49.4 |
| f32 GEMM-blocked, 8 tk | 5.0 | 50.4 | 52.7 | 52.4 |

Half weights are the fastest thing to multiply on this machine: fewer bytes to
load and no unpacking arithmetic beyond one convert instruction, and the f16
GEMM beats the int8 kernels despite int8 being four times smaller. Every row
matches its scalar reference to <=3e-6.

(While adding these rows the microbenchmark turned out to be comparing each row
against a reference buffer that the previous row had overwritten, which is why
`vic ax --bench` used to print `MISMATCH` next to correct q4 kernels. Each
kernel family now keeps its own reference.)

## Correctness of both changes

- `vic-ax wide/blocked prefill kernels` checks `gemv_f16` and `gemm_f16` against
  the scalar reference on every tier the host supports (scalar, AVX2, AVX-512,
  VNNI, NEON), for one token and for a five-token batch.
- `architectures` runs a 6-token prefill through mixtral and qwen3_moe and
  compares it with decoding the same six tokens one at a time: the grouped path
  must agree to `1e-3`.
- Full suite: 9844/9844 checks on x86, 4109/4109 under `qemu-aarch64-static`
  (NEON).

## Where the remaining time goes

`vic ax` on this host reports `gpu: none - not built` and
`npu: none (2 validated of 2 discovered)`: there is no GPU or NPU here, so the
device backends are validated but unmeasured in this log. The CPU numbers above
are bandwidth bound - decode reads the whole weight file once per token (39 MiB
at 688 tok/s is ~27 GB/s of effective traffic on two cores), which is why the
f16 change helped and why q4 stays fastest per token when the model is large.
