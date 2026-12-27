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
make test       # build/tests, must stay green (401 checks)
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
| `src/main.cpp` | `vic` CLI |
| `docs/FORMAT.md` | frozen v1 byte layout |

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
* **Tokenizer scope**: byte-level BPE with `ByteLevel` (optionally after
  `Digits`) pre-tokenisation. Metaspace/SentencePiece pre-tokenisers are not
  implemented; unknown tokenizer models must throw, not guess. Parity was
  validated against HF `tokenizers` 0.21 on 150 randomised strings and must be
  re-checked if `pretokenize`/`bpe_piece` change.

## Quality and performance measurement

```bash
./build/vic convert .models/smollm -o /tmp/q4.vic --quant q4
./build/vic convert .models/smollm -o /tmp/f16.vic --quant f16 --embed-quant f16
./build/vic perplex /tmp/q4.vic --file tests/data/sample.txt
./build/vic compare /tmp/q4.vic /tmp/f16.vic --prompt "The capital of France is"
./build/vic bench   /tmp/q4.vic -n 32 --runs 3
./build/vic logits  /tmp/f16.vic --prompt "The capital of France is" --out /tmp/l.f32
```

Reference numbers on a 4 vCPU container: q4 87.3 MiB / q8 137.9 MiB / f16 258.1
MiB for SmolLM-135M; perplexity 35.69 / 28.96 / 28.99 on `tests/data/sample.txt`;
decode 21-27 tok/s. f16 logits match `transformers` to 4.7e-5 and f16 greedy chat
matches the reference string exactly. q4 on a 135M model visibly degrades greedy
chat; q8 is the CLI default for that reason. Update the README table if these
change materially.

## Style

* C++17, 4-space indent, `std::` qualified types, `snake_case` functions,
  `PascalCase` types, `kConstant` constants.
* Comments explain non-obvious invariants only; no change logs.
* Prefer `VIC_PARALLEL_FOR` / `VIC_PARALLEL` macros (OpenMP optional builds).
* Error taxonomy: `NotAVicModelError`, `UnsupportedModelError`,
  `CorruptModelError`, `RuntimeLockError`, base `VicError`. CLI exit codes:
  2 not-a-vic, 3 runtime lock, 4 unsupported, 5 corrupt, 1 other.
