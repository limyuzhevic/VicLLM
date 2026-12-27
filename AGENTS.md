# AGENTS.md

Repository memory for VicLLM: the `.vic` model container and the Vic Runtime.

## What this is

Pure C++17, zero dependencies. A model file (`.vic`) carries weights + config +
tokenizer + execution policy. The runtime only executes `.vic` files it can
verify. Do not introduce third-party libraries; `src/json.*`, `src/sha256.*` and
the tokenizer are deliberately hand-written.

## Build and test

```bash
make            # build/vic, -O3 -march=native -fopenmp
make ARCH=      # portable binary
make test       # build/tests, must stay green (8426 checks)
make clean
```

Tests live in `tests/tests.cpp` and exercise real code paths (no mocks): fp16
round-trip, quantiser error bounds, container round-trip, suffix/magic/ABI/
capability refusals, CRC and digest corruption, signatures, tokenizer behaviour,
causal masking against truncated runs, fused GEMV vs reference matmul, sampling
determinism, context overflow.

## Layout

| file | role |
|------|------|
| `src/json.*` | JSON parser/serialiser; compact dump is the canonical form used for hashing and signatures |
| `src/sha256.*` | SHA-256, HMAC-SHA256, CRC32 |
| `src/vic.*` | preamble/dir codec, writer, mmap reader, quantiser, weight cache, fused GEMV |
| `src/tokenizer.*` | byte tokenizer + GPT-2 byte-level BPE from embedded `tokenizer.json` |
| `src/model.*` | LLaMA forward: RMSNorm, RoPE, GQA, KV cache, sampling |
| `src/convert.*` | safetensors reader/parser, HF -> `.vic`, random demo model |
| `src/ax/ax.*` | Vic-AX scheduler: CPU detection, tier validation, precision, threads, microbench |
| `src/ax/kernels.cpp` | scalar / AVX2 / AVX-512 / VNNI kernels (GCC target attributes) |
| `src/ax/ax_gpu.cpp` | OpenCL GPU backend behind `AX_GPU=1`, dlopen + self-test |
| `src/ax/ax_npu.cpp` | NPU plugin ABI v1/v2 (`vic_npu_query`, `vic_npu_query_v2`), loader, fp64 validation gate, built-in `cpu-reference`/`cpu-vector` backends |
| `src/main.cpp` | `vic` CLI |
| `docs/FORMAT.md` | frozen v1 byte layout |
| `docs/AX_PHASE2.md` | prefill/blocked-GEMM/KV-quant/NPU measurements and methodology |
| `docs/AX_PHASE3.md` | KV read path, AVX2 int8, NPU ABI v2, KV perplexity sweep |
| `bench/run_phase2.sh` | prefill matrix, cross-tier and KV sweeps -> `bench/results/` |
| `bench/run_kv_quality.sh` | KV mode/group perplexity sweep on a fixed corpus |
| `bench/run_arch_matrix.sh` | builds+tests portable / x86-64-v2 / v3 / native binaries |

## Invariants that are easy to break

* **Header canonicalisation**: the digest is `sha256(json::dump(header, -1))` and
  the HMAC covers `dump(header_without_signature, -1) || directory_bytes`.
  Changing key order, number formatting or adding whitespace in `json::dump`
  invalidates every existing `.vic` file. Treat the compact dump as a wire format.
* **Quantised rows must be group-aligned** (`cols % group == 0`): the runtime
  decodes arbitrary row ranges. `quantize_tensor` throws otherwise; the converter
  falls back to f16.
* **Preamble ABI is the writer's `kRuntimeAbi`**; `header.runtime.min_abi` is the
  forward-compat gate the reader enforces.
* **Suffix + magic are both checked** (`OpenOptions.require_dot_vic`). Do not
  weaken this to "sniff and continue".
* **`vic model` tensors are named like HF** (`model.layers.N.self_attn.q_proj.weight`)
  so conversion stays mechanical and `vic compare`/`vic logits` line up with
  `transformers`.
* **fused GEMV applies the q4 bias once per group** using `sum(x)` per group;
  keep that identity if you touch the kernel.
* **Weight cache is bounded and evicts**; with a budget smaller than the model it
  will thrash. The default budget is derived from `param_count * 4` (auto mode).
* **Vic-AX validates before it trusts**: `select_isa`/`init_once` run each tier
  on synthetic q4/q8/f32/RMSNorm data and compare with the scalar kernel. Never
  select a tier without validation; a kernel bug must degrade to scalar, not to
  wrong numbers.
* **int8 kernels assume `group == 32`** and `in_dim % 32 == 0`. `VicModel::linear`
  checks this and falls back to the scalar kernel for other group sizes. The
  512-bit VNNI path also assumes two groups per iteration (the tail uses 256-bit).
* **Activation scratch is `thread_local`**: quantise on the calling thread, then
  pass `q/scale/sum` pointers into the OpenMP region. Reading `g_act` inside the
  loop gives every worker an empty buffer (this was a real crash).
* **Per-lane bias**: the 512-bit dpbusd result has 8 int32 lanes per 32-value
  group, so the q4 `-8*sum(qx)` bias and the q8 `-128*sum(qx)` bias are divided
  across lanes (`s*sum` and `16*s*sum` respectively) before the final reduction.
* **CLI parsing**: `Args::has()` only sees boolean flags; value options such as
  `--isa`, `--precision`, `--threads` must be read with `get(...).empty()`.
* **KV cache reads go through the tier**: `KvStore::read_row` calls
  `dequant_f16/q8/q4` and `LlamaRuntime::attention` uses `dot_f32`/`axpy_f32`,
  dequantising each K/V row once per KV head. Keep the "one dequant per KV head"
  property: dequantising per query head is a 3x regression on 9/3 GQA models.
* **`vic kv` accuracy columns**: the single-prompt `cos` column is noisy once a
  mode diverges; judge KV quality with `top1/pos` or `bench/run_kv_quality.sh`
  (perplexity), not with the last-position cosine.
* **AVX2 int8 keeps group sums in vector lanes** and scales them into an f32
  accumulator; a per-group `hsum` makes the kernel slower than fp32.
* **NPU ABI**: a backend declaring `NpuCapQ8Weights` must implement `gemm_q8`,
  and the entry point is validated against an fp64 reference (2% tolerance
  because W8A8 quantises activations; q4 stays at 0.2%). v1 plugins still load.
* **Default threads = physical cores** (bounded by the cgroup quota), not
  `nproc`: SMT siblings make these small GEMVs slower. `VIC_AX_THREADS` wins.
* **Tokenizer scope**: byte-level BPE with `ByteLevel` (optionally after
  `Digits`) pre-tokenisation. Metaspace/SentencePiece pre-tokenisers are not
  implemented; unknown tokenizer models must throw, not guess. Parity was
  validated against HF `tokenizers` 0.21 on 150 randomised strings and must be
  re-checked if `pretokenize`/`bpe_piece` change.

## Quality and performance measurement

```bash
./build/vic ax --bench
./build/vic bench /tmp/q8.vic -n 32 --runs 3 --isa vnni --precision int8
./build/vic convert .models/smollm -o /tmp/q4.vic --quant q4
./build/vic convert .models/smollm -o /tmp/f16.vic --quant f16 --embed-quant f16
./build/vic perplex /tmp/q4.vic --file tests/data/sample.txt
./build/vic compare /tmp/q4.vic /tmp/f16.vic --prompt "The capital of France is"
./build/vic bench   /tmp/q4.vic -n 32 --runs 3
./build/vic logits  /tmp/f16.vic --prompt "The capital of France is" --out /tmp/l.f32
```

Reference numbers on this container (2 physical cores / 4 threads): q4 87.3 MiB
/ q8 137.9 MiB / f16 258.1 MiB for SmolLM-135M; perplexity 35.69 / 28.96 / 28.99
with fp32 precision, +0.09 (q8) / +0.16 (q4) with the default int8 W8A8 path.
Decode is 117-156 tok/s (q4/q8) and prefill 285-394 tok/s after Vic-AX phase 3,
versus 21.5 / 35 before. KV cache: q8/group 32 is 4x smaller than f32, decodes
faster than f32, and costs <=0.1% perplexity; q4/group 16 costs 2.4% and
q4/group 64 costs 8.5%. f16 logits match `transformers` to 4.7e-5; fp32 fused logits
match the dequantised cache path to 7e-6. q4 on a 135M model visibly degrades
greedy chat; q8 is the CLI default for that reason. Update the README table if
these change materially.

## Style

* C++17, 4-space indent, `std::` qualified types, `snake_case` functions,
  `PascalCase` types, `kConstant` constants.
* Comments explain non-obvious invariants only; no change logs.
* Prefer `VIC_PARALLEL_FOR` / `VIC_PARALLEL` macros (OpenMP optional builds).
* Kernels live in `src/ax/kernels.cpp` inside `namespace {}` blocks with GCC
  target attributes; do **not** use lambdas that capture vector types there
  (GCC warns about ABI changes for non-target-attributed lambda bodies) and keep
  every new slot validated against `scalar_kernels()` in `ax.cpp`.
* Any new accelerated path (CPU tier, GPU, NPU plugin) must be validated before
  use and must fall back rather than return wrong numbers.
* Error taxonomy: `NotAVicModelError`, `UnsupportedModelError`,
  `CorruptModelError`, `RuntimeLockError`, base `VicError`. CLI exit codes:
  2 not-a-vic, 3 runtime lock, 4 unsupported, 5 corrupt, 1 other.
