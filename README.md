# VicLLM

**VicLLM** is a single-file model container (`.vic`) and a runtime that executes it.
It is written from scratch in C++17 with no dependencies: no PyTorch, no BLAS, no
GGUF library, no tokenizer package.

The point of `.vic` is that a model file becomes a self-contained, verified,
executable artifact: weights, config, tokenizer and execution policy in one
memory-mappable file that only a VicLLM runtime will execute. Quantisation keeps
the file small without needing the original checkpoint at run time.

```
$ ./build/vic convert ~/models/SmolLM-135M-Instruct -o smollm.vic          # q8 by default
$ ./build/vic run smollm.vic --chat --prompt "Explain KV caching in one paragraph" -n 80
```

## Quick start

```bash
make                 # builds ./build/vic  (needs g++ with OpenMP)
./build/vic demo -o demo.vic
./build/vic info demo.vic
./build/vic run demo.vic --prompt "hello" -n 16 --stream
make test            # 401 checks: format, integrity, quantiser, causality, sampling
```

Convert a real Hugging Face model (any LLaMA-family folder with
`config.json`, `tokenizer.json` and `*.safetensors`):

```bash
pip install -U huggingface_hub
huggingface-cli download HuggingFaceTB/SmolLM-135M-Instruct --local-dir .models/smollm

./build/vic convert .models/smollm -o smollm-135m-q8.vic            # default q8
./build/vic convert .models/smollm -o smollm-135m-q4.vic --quant q4  # ~3x smaller
./build/vic run    smollm-135m-q4.vic --prompt "The capital of France is" -n 32 --stats
./build/vic bench  smollm-135m-q4.vic -n 32
./build/vic perplex smollm-135m-q4.vic --file tests/data/sample.txt
```

## What is actually in the format

```
[ 64-byte preamble ][ JSON header ][ 128-byte tensor directory ][ 64-byte aligned payloads ]
```

* **Magic `VICLLM01`**, container version, runtime ABI, flags, size table.
* **SHA-256 of the metadata** pinned in the preamble: any edit to the header is
  detected before parsing.
* **CRC32 per tensor**: damaged or swapped payloads are rejected at load.
* **Optional HMAC-SHA256 signature** over header + directory. A signed model only
  runs when the matching key is present (`VIC_SIGNING_KEY`, `vic convert --sign`).
* **Capability lock**: `runtime.capabilities` must contain `exec`, and
  `runtime.min_abi` must be satisfied, so a file can be inspectable-only or
  require a newer runtime. The runtime also refuses anything whose name does not
  end in `.vic` and whose first bytes are not the VICLLM magic.
* **Everything embedded**: config, tokenizer (full `tokenizer.json`), EOS ids,
  generation defaults, provenance and size statistics.

The full byte layout, quantiser equations and compatibility rules are in
[`docs/FORMAT.md`](docs/FORMAT.md).

## Compression and quality

SmolLM-135M-Instruct (134.5M params, bf16 source), converted and measured with
the commands in this repository:

| scheme | file size | bits/weight | perplexity* | logits vs fp32 |
|--------|-----------|-------------|-------------|----------------|
| f16    | 258.1 MiB | 16.00       | 28.99       | max abs diff 4.7e-5, cosine 1.000000 |
| q8     | 137.9 MiB | 8.05        | 28.96       | cosine 0.999974 vs f16 |
| q4     | 87.3 MiB  | 5.34        | 35.69       | cosine 0.9939 vs f16, same top-1 |

\* 598-token public-domain passage, 256-token windows (`tests/data/sample.txt`).

So: **~1.9x smaller than fp16 at q8 with no measurable perplexity loss**, and
**2.96x smaller at q4** with a real loss on a 135M model. Greedy chat on f16
reproduces the Hugging Face answer exactly (`Hello! How can I help you today?`),
q8 stays close, q4 can drift into repeating the prompt. That is why `--quant q8`
is the default and q4 is the "maximum compression" dial; larger models tolerate
q4 far better than a 135M one.

Correctness was checked against Hugging Face `transformers` on the same weights:
the f16 runtime reproduces the reference last-token logits to `4.7e-5`
(cosine `1.000000`), and the C++ tokenizer reproduces `tokenizers` ids exactly on
150 randomised strings (Unicode, double spaces, contractions, special tokens).

## Speed, honestly

Decode throughput, 4 vCPU container, `-O3 -march=native -fopenmp`, greedy, 32
generated tokens after an 11-token prompt:

| model | decode |
|-------|--------|
| q4, weight cache (default) | 22.1 tok/s |
| q4, `--cache-mb 64` (87 MiB resident) | 21.4 tok/s |
| q8 | 21.5 tok/s |
| f16 | 27.4 tok/s |

Prefill runs at 15-35 tok/s depending on scheme. Conversion of the 269 MB
safetensors checkpoint takes about 1.1 s.

This is a reference implementation, not a tuned inference engine: llama.cpp with
hand-written AVX-512 kernels is still faster on the same CPU. What VicLLM v1
delivers is the container and a runtime that is correct, dependency-free,
memory-mapped, quantised, self-contained and tamper-evident. The decode path is
already structured for speed: fused dequantise+dot kernels that never materialise
fp32 weights, a bounded weight cache with eviction, and OpenMP-parallel matvecs.
The next big win is INT8 tensor-core style dot products (AVX-512 VNNI,
`vpdpbusd`) with per-group activation scaling, followed by KV-cache quantisation
and a blocked GEMM for prefill - see the roadmap.

Memory behaviour:

* `q4` file with `--cache-mb 64`: ~90 MiB of weights touched per token, no large
  allocation.
* Default cache budget is chosen from the model size (up to 8 GiB); when the
  dequantised model fits it is cached as fp32, which is the fastest mode.

## Commands

```
vic info     FILE [--tensors] [--json]     metadata, quantiser mix, size, tensors
vic verify   FILE [--deep]                 magic, digest, CRC, signature, full decode
vic run      FILE --prompt T [--chat]      generate text (see options below)
vic bench    FILE [-n N]                   prefill/decode throughput
vic compare  A.vic B.vic                   logit cosine, top-k overlap, greedy match
vic perplex  FILE --file TEXT              cross-entropy and perplexity
vic tokenize FILE --text T                 token ids and round-trip text
vic logits   FILE --prompt T [--out F]     top-k logits, optional raw fp32 dump
vic convert  DIR -o OUT.vic                Hugging Face safetensors -> .vic
vic demo     -o OUT.vic                    tiny random model for smoke tests
```

`run` options: `-n`, `--temp` (0 = greedy), `--top-k`, `--top-p`, `--rep`,
`--seed`, `--ctx`, `--cache-mb`, `--chat`, `--stream`, `--stats`.
`convert` options: `--quant q4|q8|f16` (default q8), `--embed-quant`, `--group`,
`--name`, `--sign`, `--quiet`. `run --chat` uses the ChatML template stored in the
file when present; `--system` adds a system message, `--template` overrides.

## Security model

`VicLLM` executes only files it recognises as `.vic`: the suffix, the magic,
the container version, the required ABI, the `exec` capability, the metadata
digest, every tensor CRC and (when signed) the HMAC all have to pass. This
prevents renamed-file confusion, silent metadata edits, truncated downloads and
model substitution between parties sharing a signing key.

It is **not** DRM. HMAC is symmetric, files are not encrypted, and anyone who can
read the file can write a loader for it. If you need confidentiality or
non-repudiation, that is a future format layer (encryption + public-key
signatures), not something v1 pretends to give you.

## Build

```bash
make                # -O3 -march=native, tunes for this machine
make ARCH=          # portable binary (no -march)
make test
```

Requirements: a C++17 compiler, OpenMP runtime (`libgomp`), POSIX. No third
party libraries.

## Project layout

```
src/json.*         minimal JSON parser/serialiser
src/sha256.*       SHA-256, HMAC-SHA256, CRC32
src/vic.*          container writer/reader, quantiser, fused GEMV
src/tokenizer.*    byte-level + GPT-2/SmolLM-style BPE, embedded tokenizer.json
src/model.*        LLaMA runtime: RMSNorm, RoPE, GQA, KV cache, sampling
src/convert.*      safetensors -> .vic, random demo model
src/main.cpp       the `vic` CLI
tests/tests.cpp    test suite (make test)
docs/FORMAT.md     byte-level specification
```

## Roadmap

1. **INT8 kernels**: AVX-512 VNNI dot products with per-group activation
   quantisation (W8A8), 2-4x decode throughput on the same hardware.
2. **KV-cache quantisation** (q8) and paged cache: longer context, less RAM.
3. **Blocked GEMM + batched prefill** so prompts process at near peak FLOPs.
4. **Sharded `.vic`** and streaming conversion for 7B+ checkpoints.
5. **More architectures**: Qwen2 biases, MoE, sliding-window attention.
6. **Public-key signatures and optional encryption** for distribution.
7. **Backends**: Metal/CUDA/Vulkan kernels behind the same runtime API.

## License

MIT, see [LICENSE](LICENSE).
