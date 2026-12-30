# VicLLM

**VicLLM** is a single-file model container (`.vic`) and a runtime that executes it.
It is written from scratch in C++17 with no dependencies: no PyTorch, no BLAS, no
GGUF library, no tokenizer package.

The point of `.vic` is that a model file becomes a self-contained, verified,
executable artifact: weights, config, tokenizer and execution policy in one
memory-mappable file that only a VicLLM runtime will execute. Quantisation keeps
the file small without needing the original checkpoint at run time.

![Vic Studio](docs/ui/crew.png)

*Vic Studio: a crew of agents with their own workspace and container, a command
waiting for your approval, and the loaded model in the corner.*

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
make test            # 9200+ checks: format, integrity, quantiser, causality, sampling, studio, agents
```

Convert a real model. `vic convert` reads a Hugging Face folder
(`config.json`, `tokenizer.json` and `*.safetensors` or PyTorch
`*.bin`/`*.pt`/`*.pth`), or a single `.gguf` file, which carries its own
metadata, tokenizer and weights.

### Download a model — all four formats work

Anything you can download is convertible. Pick whichever link suits you; each
one gives the same model, and `vic convert` reads all of them.

| Format | Where to download | Convert |
| --- | --- | --- |
| `.gguf` | [Qwen2.5-0.5B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF) · [SmolLM2-135M-GGUF](https://huggingface.co/QuantFactory/SmolLM2-135M-Instruct-GGUF) · [Llama-3.2-1B-GGUF](https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF) · any [Ollama](https://ollama.com/library) blob | `vic convert FILE.gguf -o m.vic` |
| `.safetensors` | [SmolLM-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM-135M-Instruct) · [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) · [TinyLlama-1.1B](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) | `vic convert DIR -o m.vic` |
| `.bin` (PyTorch) | [GPT-2](https://huggingface.co/openai-community/gpt2) · [GPT-2 large](https://huggingface.co/openai-community/gpt2-large) · older LLaMA mirrors | `vic convert DIR -o m.vic` |
| `.pt` / `.pth` (PyTorch) | [DialoGPT-small](https://huggingface.co/microsoft/DialoGPT-small) · [DistilGPT-2](https://huggingface.co/distilbert/distilgpt2) · most "pytorch_model.pt" uploads | `vic convert DIR -o m.vic` |
| `.vic` (ready to run) | `vic convert` writes these; `vic demo -o demo.vic` makes one from nothing | `vic run m.vic` |

```bash
# GGUF: one file, no config, no tokenizer to hunt down
curl -L -o qwen.gguf \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf
./build/vic convert qwen.gguf -o qwen2.5-0.5b.vic

# safetensors, .bin or .pt: download the whole folder, convert the folder
huggingface-cli download HuggingFaceTB/SmolLM-135M-Instruct --local-dir .models/smollm
./build/vic convert .models/smollm -o smollm-135m-q4.vic --quant q4
```

GGUF quantisation is read directly: `F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`,
`Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`. The newer
`IQ*`/`TQ*` types and mixture-of-experts GGUF files are refused by name rather
than half-converted, and a sentencepiece GGUF needs the model's
`tokenizer.json` beside it.

`.vic` stores q4/q8/f16, not the llama.cpp K-quant blocks, so converting an
already-quantised `.gguf` re-encodes every weight: a Q4_K_M file comes out about
1.4x larger at the default q8. `vic convert` prints the source scheme and the
growth when that happens; `--quant q4` keeps it near the source size. The
reader also undoes the q/k row permutation llama.cpp's converter applies for
llama-family models, so the `.vic` holds HF-order projections.

```bash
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
* **Tokenizer coverage is explicit**: `convert` implements ByteLevel BPE and
  accepts only the components it actually reproduces (`ByteLevel`, `Digits` and
  `Sequence` pre-tokenizers; `ByteLevel`, `Fuse` and `Sequence` decoders; no
  normalizer; no `byte_fallback`). Anything else — WordPiece/Metaspace/unigram
  models, `TemplateProcessing`, other normalisers — is **refused at convert time**
  with `UnsupportedModelError` naming the component, instead of producing
  plausible-looking but wrong token ids.
* **RoPE scaling actually applied**: `linear`, `llama3`, `yarn` and `dynamic`
  (NTK-aware) `rope_scaling` blocks are implemented in the rope table builder, and
  `vic info` prints the variant in force. An unknown or malformed `rope_scaling`
  block is an error, not silently ignored. `yarn` uses the standard correction
  ramp plus the `mscale` attention factor.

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

## vic-AX: the acceleration engine

The runtime does not pick a single code path at build time. Every kernel is
compiled several times and **Vic-AX**, the VIC Acceleration Engine, chooses the
fastest implementation this machine can actually run:

```
                       +---------------------------+
   .vic  ->  runtime   |      VIC Acceleration     |
                       |          Engine           |
                       +------------+--------------+
                                    |
             +----------------------+----------------------+
             |                      |                      |
      C++ kernels            assembly kernels        GPU backend
    portable fallback       CPU-specific paths     parallel compute
             |                      |                      |
             |              AVX2 / AVX-512 / VNNI          |
             |              vector operations              |
             +----------------------+----------------------+
                                    |
                        validate against scalar,
                        pick the fastest tier that
                        reproduces it exactly
```

Tiers, from slowest to fastest:

| tier | what it does |
|------|--------------|
| `scalar` | portable C++ reference; also the correctness oracle |
| `avx2` | 8-wide FMA f32 GEMV/GEMM, `vpmaddubsw` q4 int8 dot, vectorised RMSNorm |
| `avx512` | 16-wide FMA f32 GEMV/GEMM, vectorised RMSNorm |
| `avx512-vnni` | 512-bit `vpdpbusd` int8 dot products, two quantisation groups per instruction |
| `neon` | AArch64 baseline: 4-wide FMA f32 GEMV/GEMM, `vmull`/`vmlal` int8 dots, vectorised RMSNorm and KV dequant |

Decode kernels are parallelised by a plain row driver that calls an
ISA-attributed row kernel, which is the only form clang accepts (its OpenMP
outlining drops the target attribute). On clang x86 builds — Intel Macs — the
decode GEMVs are threaded but the prefill GEMMs run on one core; GCC builds and
every arm64 build thread both.

The engine detects CPU features with `__builtin_cpu_supports`, then **runs each
candidate tier on synthetic data and compares it with the scalar reference
before trusting it**. A mis-detected CPU, a broken kernel or a bad driver makes
the engine fall back instead of returning wrong numbers. The GPU backend goes
through the same gate.

Decode uses W8A8: activations are quantised to int8 per 32-value group at run
time, weights stay 4/8-bit in the file, and the integer dot products accumulate
in int32 with one fp32 scale per group. Prefill uses the batched form of the
same kernel, so prompts no longer dequantise whole matrices.

```bash
./build/vic ax                 # detected features, selected tier, GPU status
./build/vic ax --bench         # per-tier GMAC/s and error vs scalar
./build/vic run model.vic --isa vnni --precision int8 --threads 2 --prompt ...
```

Prefill got a second pass: the q4 kernel now unpacks **two** quantisation
groups (64 values) per `vpdpbusd` and reuses each weight unpack for four prompt
tokens, and float GEMM blocks four tokens per weight load. Measured on the q8
model with a 128-token prompt: **prefill 117 -> 225 tok/s (+92%), decode
unchanged**. The KV cache can also be stored at f16/q8/q4 with a configurable
group size, and an NPU plugin interface (validated before use) is in place.

```bash
./build/vic bench model.vic --prompt-len 128 -n 32   # prefill/decode, peak RSS
./build/vic bench model.vic --json                   # machine-readable results
./build/vic ax model.vic --prompt-len 128            # per-tier accuracy + speed
./build/vic kv model.vic --prompt-len 256            # KV precision/group sweep
bench/run_kv_quality.sh model.vic                    # KV perplexity sweep
./build/vic bench model.vic --kv-quant q8 --kv-group 64
VIC_AX_WIDE=0 ./build/vic bench model.vic            # A/B against phase-1 kernels
```

`VIC_AX`, `VIC_AX_PRECISION`, `VIC_AX_THREADS`, `VIC_AX_WIDE`, `VIC_AX_F16`,
`VIC_MOE_GROUPED`, `VIC_AX_GPU` and `VIC_NPU_PLUGIN` do the same through the
environment. The default worker count is the number of physical cores (SMT
siblings make these small GEMVs slower), bounded by any cgroup CPU quota.

The GPU backend has four providers behind one interface, all reached with
`dlopen` so the default build still links nothing but libdl:

| provider | built when | how |
|----------|------------|-----|
| CUDA | always | `libcuda.so.1` (driver API) + `libnvrtc.so` (kernels compiled on first use) |
| ROCm | always | `libamdhip64.so` (HIP) + `libhiprtc.so` |
| Metal | macOS builds | system frameworks, `src/ax/ax_metal.mm` |
| OpenCL | `make AX_GPU=1` | `libOpenCL.so.1` |

So `make && ./build/vic ax` on an NVIDIA or AMD box reports the card, and the
quantised matmuls run on it without a rebuild, a toolkit at build time or a
single CUDA header: the kernel source (`src/ax/gpu_kernels.inc`) is plain device
C++ and is compiled for the device that is actually present. Weights stay
resident (`gemv_q4` / `gemv_q8` / `gemv_f32` for decode, `gemm_q4` / `gemm_q8`
for prefill).

The kernels are one warp per output row, a group of 32 weights per lane, summed
with a warp shuffle, so consecutive lanes read consecutive 16-byte chunks
instead of striding by a whole row. Prefill loads a weight chunk once and
multiplies it by up to eight token rows before moving on, the same amortisation
the CPU wide GEMM uses. `src/ax/gpu_kernels.inc` is also compiled by the host
compiler in `make test`, with one thread per GPU thread and shuffles emulated by
a barrier, which is how the arithmetic is checked on machines with no GPU.

Both providers are gated the same way: on first use they run every kernel
against the scalar CPU reference, and a mismatch, a failed kernel build or a
missing device simply leaves the CPU kernels in charge. They are also **timed**:
one 512x2048 q8 GEMV on the device and on the CPU, and the device is kept only
if it is at least 10% faster. Correctness alone is not a reason to offload -
POCL and Intel's CPU OpenCL runtime pass the self-test and then run five to ten
times slower than the AVX kernels, which used to make any machine with a CPU
OpenCL driver installed slower by default. `vic ax` prints the ratio:

```
gpu       : metal - ready, <ratio>x the cpu gemv (<ms> vs <ms>)
gpu       : opencl - slower than the cpu kernels: 0.18x the cpu gemv (0.442 ms vs 0.081 ms); not used
```

`VIC_AX_GPU=1` forces a provider on (driver bring-up, or `VIC_AX_GPU=1
./build/tests gpu` to validate one), `VIC_AX_GPU=0` turns it off, and
`VIC_AX_GPU=cuda|hip|metal|opencl` pins one provider (its self-test still
applies, the speed gate does not). `vic ax` lists every provider and why it is
not in use:

```
gpu providers:
  cuda                                  NVIDIA GeForce RTX 4090
  hip                                   libamdhip64.so not found
  metal                                 not built (macOS only)
  opencl                                not built (make AX_GPU=1)
```

`--device auto` only considers CUDA and ROCm, and only after timing them: a
correct device that is slower than the compiled kernels is not selected (one
512x512 GEMV and one 512x512x8 GEMM must both win by 10%). A CPU cblas is never
a candidate - loading one is not free either, so the runtime pins
`OPENBLAS_NUM_THREADS` and friends to its own thread count before the library
loads; without that, OpenBLAS's host-sized thread pool costs a container 20x
throughput on the kernels it was meant to speed up. `--device blas` still works
if you ask for it. Numbers: [docs/PERF.md](docs/PERF.md).

There is **no Vulkan, SYCL or DirectML backend**. `--device cuda`,
`--device rocm`, `--device vulkan`, `--device opencl` and `--device metal` are
matched against the providers that are actually present; asking for one that is
not is an error (`no usable device 'cuda'`), never a silent fallback. Decode
sends q4 **and** q8 GEMVs to the GPU; prefill offloads batches of 8 tokens or
more, where the transfer is amortised. `vic ax` reports which provider is live:

```
gpu       : cuda - ready (NVIDIA GeForce RTX 4090)
gpu       : metal - ready (Apple M3 Pro), gemv+gemm
gpu       : opencl - ready (Intel Arc A770), gemv+gemm
gpu       : none - cuda: libcuda.so.1 not found; hip: libamdhip64.so not found
```

## Speed

Decode throughput, 4 vCPU container (2 physical cores), `-O3 -march=native
-fopenmp`, greedy, 64 generated tokens after an 11-token prompt:

| model | decode before vic-AX | decode now | prefill now |
|-------|---------------------:|-----------:|------------:|
| q8 (default) | 21.5 tok/s | **160 tok/s** | 285 tok/s |
| q4 | 22.1 tok/s | **152 tok/s** | 267 tok/s |
| f16 | 27.4 tok/s | **63 tok/s** | 24 tok/s |

Per-tier decode on the q8 model: `scalar` 53, `avx2` 154, `avx512-vnni` 152
tok/s. That is roughly **7.4x decode and 8x prefill** over the first version of
the runtime, from dispatch + W8A8 + batched prefill + thread sizing, without
changing the file format.

Phase 2 pushed prefill further: 128-token prompts now run at 225 tok/s (was
117), 512-token prompts at 157 tok/s (was 83). Full methodology, per-length
tables, cross-tier numerics and the NPU plugin ABI are in
[docs/AX_PHASE2.md](docs/AX_PHASE2.md).

Phase 3 made the KV cache cheap to *read*: vectorised dequantisation plus one
dequantisation per KV head instead of one per query head. f16 KV went from 44 to
129 tok/s decode, q8/group 32 from 78 to 121, q4 from 58 to 127, and prefill rose
with it (f16 119 -> 330 tok/s). A quantised cache is now *faster* than an fp32
cache as well as smaller, so `--kv-quant q8 --kv-group 32` (3.8x smaller than
f32) is the recommended default: it costs <=0.1% perplexity, while q4 costs
2.4-8.5%. AVX2 also gained int8 kernels for q8 weights (decode 110 -> 155 tok/s
on that tier) and the NPU ABI reached v2 with int8 weights. See
[docs/AX_PHASE3.md](docs/AX_PHASE3.md).

Phase 4 removed the last two places where the runtime read the same weights more
than once per pass. **`f16` matrices are streamed straight from the mapping**
(`gemv_f16` / token-blocked `gemm_f16`) instead of being dequantised into a f32
copy, which on a 39 MiB model took decode from 460 to **688 tok/s** and peak RSS
from 145 to **71 MiB**; f16 is now within ~5% of q8's decode speed at twice the
bytes, and 1.52x faster than the same weights stored as f32. **MoE prefill groups
tokens per expert**, so each expert's matrices are unpacked once per chunk
instead of once per token: 1234 -> **1914 tok/s** on a 256-token prompt with 8
experts and top-2 routing (1.55x). Numbers, reproduction commands and the
equivalence tests are in [docs/PERF.md](docs/PERF.md).

Quality cost of W8A8 is small and measured: on the 598-token passage, q8 goes
from 28.96 to 29.05 perplexity and q4 from 35.69 to 35.85 when int8 activations
are enabled. `--precision fp32` reproduces the dequantised reference logits to
`7e-6`; int8 is the default because it is faster and the loss is below the
quantisation noise of the weights themselves.

Memory behaviour is unchanged: decode still touches only the quantised weights
(~138 MiB/token for q8, ~87 MiB for q4). The optional fp32 weight cache is now
only used for explicit `--no-fused` runs and for device offload, because `f16`
weights are converted inside the dot product instead of being copied to f32 (see
below). That cache is capped at 256 MiB by default (`--cache-mb N` to raise it):
it exists to keep a few hot tensors dequantised, not to copy the model into RAM
and undo the mmap.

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
vic convert  SRC -o OUT.vic                HF folder (safetensors/.bin/.pt) or .gguf -> .vic
vic demo     -o OUT.vic [--scheme S] [--experts N]
                                            tiny random model for smoke tests
vic ax [FILE] [--bench]                    Vic-AX features, tiers, microbenchmark;
                                            with FILE: per-tier accuracy and speed
vic kv       FILE [--prompt-len N]         KV-cache precision/group sweep
vic ui [--port N] [--open]                 Vic Studio, the local UI
vic box build|import|run|images|ps|rm ...  containers for agents (docs/BOX.md)
vic mcp                                    MCP server on stdio: your models for any agent (docs/MCP.md)
```

Global options: `--isa scalar|avx2|avx512|vnni|neon|auto`, `--precision int8|fp32|auto`,
`--threads N`, `--npu NAME`, `--kv-quant f32|f16|q8|q4`, `--kv-group N`,
`--cache-mb N`, `--key`, `--require-signed`, `--no-crc`.

`run` options: `-n`, `--temp` (0 = greedy), `--top-k`, `--top-p`, `--rep`,
`--seed`, `--ctx`, `--cache-mb`, `--chat`, `--stream`, `--stats`.
`convert` options: `--quant q4|q8|f16` (default q8), `--embed-quant`, `--group`,
`--name`, `--sign`, `--quiet`. `demo` options: `--scheme q4|q8|f16|f32`,
`--experts N` (builds a mixtral-layout MoE), `--experts-per-tok N`. `run --chat` uses the ChatML template stored in the
file when present; `--system` adds a system message, `--template` overrides.

## Vic Studio (the UI)

`vic ui` serves a local UI out of the binary itself: the HTML, CSS and JS are
embedded at build time, so there is no Node, no CDN and no network traffic. It
gives you a sidebar of chats, streaming answers from the loaded model, and a
models page that converts and runs `.vic` files.

```
$ ./build/vic ui --open                  # http://127.0.0.1:12000
```

![Vic Studio](docs/ui/agent.png)

Same HTTP API, no framework, cross-platform sockets: see [docs/UI.md](docs/UI.md)
for the endpoints, the state layout in `~/.vic/studio`, the options and the
notes on Windows/macOS.

The rail is the workspace: **New chat** at the top, then Agents, Models, MCP
Servers, API Keys and Sandbox, then your recent chats, and a moon/sun switch that flips the
studio between the light and dark palette (remembered per browser). A thin bar
over every page shows where you are and the title of the open chat.

The **Agents** tab is the other half of the studio, and the page the studio
opens on: chat, or start a new chat from the top, or pick one of the agents —
each with a persona, a private workspace and — once you allow it — their own
`vic box` container. A
command they ask for shows up as a card with **Allow** / **Deny**; nothing runs
without your click, and every decision lands in an audit log.

The **Models** tab lists a gallery of real Hub checkpoints this build can run:
press `Import` on SmolLM2, Qwen2.5 or TinyLlama and the studio downloads it from
huggingface.co, converts it to `.vic` in a background job and hands you a model
card. Gated repos read `HF_TOKEN` from the environment; nothing is re-hosted.

![Gallery](docs/ui/gallery.png)

The **API** tab (or the key button next to the logo) turns the loaded model into
an OpenAI-compatible endpoint: create a key, copy the base URL, and point any
OpenAI client at `http://127.0.0.1:12000/v1`. Keys are shown once and stored as
SHA-256 hashes; they can be renamed, disabled and revoked from the same page.
Details: [docs/API.md](docs/API.md).

![API](docs/ui/api.png)

The **MCP Servers** tab is the other way round: it hands *your* models to an
agent you already run. `vic mcp` is a Model Context Protocol server on stdio -
one command, no port, no key - exposing `vic_models`, `vic_chat` and
`vic_convert`. The page shows the absolute command to paste into Claude Desktop
or Claude Code, keeps a registry of the other MCP servers on this machine, and
**Test** starts a server and asks it for its tools. Details:
[docs/MCP.md](docs/MCP.md).

![MCP](docs/ui/mcp.png)

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:12000/v1", api_key="sk-vic-...")
client.chat.completions.create(model="vic", messages=[{"role": "user", "content": "hi"}])
```

## vic box (the container engine)

`vic box` is a small container runtime in the same binary: namespaces,
`pivot_root`, a tmpfs writable layer, cgroup v2 limits and a seccomp filter,
with no daemon and no third-party code. It is what lets an agent run commands,
build things and reach the network in an isolated tree instead of on your
home directory.

```bash
sudo vic box import base /srv/debian-rootfs
sudo vic box run --memory-mb 256 --timeout 30 base -- /bin/sh -c 'uname -sr; ls /'
sudo vic box build ./ctx -t mybox        # ./ctx/CONTAINERFILE
```

![Sandbox](docs/ui/sandbox.png)

The Studio adds a Sandbox page and the API an agent calls
(`POST /api/box/run` streams output, `POST /api/tools/fetch` reads a URL as
text). Details, options and limits: [docs/BOX.md](docs/BOX.md).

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

## Install

Prebuilt binaries are attached to every release: Linux x86-64, Linux arm64,
macOS arm64, macOS x86-64 and Windows x86-64. Nothing to install, no runtime to
download: unpack and run `vic`.

```bash
tar -xzf vic-0.1.0-linux-x86_64.tar.gz && ./vic-0.1.0-linux-x86_64/vic
```

## Build

```bash
make                # -O3 -march=native, tunes for this machine
make ARCH=          # portable binary (no -march)
make test
```

Requirements: a C++17 compiler, an OpenMP runtime (`libgomp`, or `libomp` on
macOS) and the system C library. No third party libraries.

Platforms: Linux (x86-64, arm64), macOS (arm64, x86-64) and Windows (x86-64,
MinGW-w64). The AVX2/AVX-512/VNNI tiers are x86-only; arm64 gets the `neon` tier
instead (ASIMD is baseline there, so a portable arm64 binary uses it) plus Metal
on macOS. `vic box` (namespaces, cgroups, seccomp) works on Linux only; elsewhere
it reports that it needs Linux instead of half-running. On Windows the OpenCL
backend is not built.

```bash
make OPENMP=0                          # no libomp on this machine
make CXX=x86_64-w64-mingw32-g++ ARCH=  # Windows cross build -> build/vic.exe
make CXX=aarch64-linux-gnu-g++ ARCH= EXTRA_LDFLAGS=-static BUILD=build-arm64
```

## Project layout

```
src/plat.*         the OS services we need: mmap, dlopen, subprocess, UTC time
src/json.*         minimal JSON parser/serialiser
src/sha256.*       SHA-256, HMAC-SHA256, CRC32
src/vic.*          container writer/reader, quantiser, fused GEMV
src/tokenizer.*    byte-level + GPT-2/SmolLM-style BPE, embedded tokenizer.json
src/model.*        LLaMA runtime: RMSNorm, RoPE, GQA, KV cache, sampling
src/convert.*      checkpoint -> .vic (dispatch on format), random demo
src/gguf.*         GGUF reader: metadata, tokenizer, Q4_0..Q6_K dequantisers
src/torch.*        PyTorch .bin/.pt: zip, inflate, pickle, storage gather
src/tensors.hpp    the (name, shape, floats) interface every reader implements
src/http.*         minimal socket HTTP/1.1 server and client
src/studio.*       Vic Studio API: models, chats, conversion jobs, SSE chat,
                   OpenAI-compatible /v1 routes
src/apikeys.*      API keys: creation, hashed storage, verification
src/box/           container engine: images, namespaces, cgroups, seccomp
src/ui_assets.cpp  web/* embedded by tools/embed_assets.py (make assets)
web/               index.html, app.css, app.js, logo.svg - the UI sources
src/main.cpp       the `vic` CLI
tests/tests.cpp    test suite (make test)
docs/FORMAT.md     byte-level specification
docs/UI.md         the UI, its API and how assets are embedded
docs/BOX.md        the container engine, its CLI and the agent API
docs/API.md        the OpenAI-compatible API and its keys
docs/PERF.md       measured performance, and what each change bought
```

## Roadmap

1. ~~**INT8 kernels**: AVX-512 VNNI dot products with per-group activation
   quantisation (W8A8)~~ - done, see `vic ax`.
2. **GPU tuning**: both providers self-test and cover decode and prefill, but
   their kernels are a baseline; local-memory reduction and threadgroup tiling
   are next.
3. ~~**KV-cache quantisation** (f16/q8/q4, configurable group)~~ - done, and the
   read path is now vectorised with one dequantisation per KV head
   (`docs/AX_PHASE3.md`). Paged cache and a vectorised write path still open.
4. ~~**Blocked GEMM for prefill**~~ - done (four tokens per weight load), see
   `docs/AX_PHASE2.md`; next is wider batches and cache blocking for 1k+ prompts.
   Half weights are streamed from the mapping and MoE prefill is grouped per
   expert (`docs/PERF.md`).
5. **Sharded `.vic`** and streaming conversion for 7B+ checkpoints.
6. ~~**More architectures**: Qwen2 biases, MoE, sliding-window attention~~ -
   done for llama/qwen2/qwen3/gemma/gemma2/gemma3/phi3/mixtral/qwen2_moe/
   qwen3_moe, each checked against a double-precision reference.
7. **Public-key signatures and optional encryption** for distribution.
8. ~~**A Windows build**~~ - done: `src/plat.*` carries the `mmap`/`dlopen`
   (`MapViewOfFile`/`LoadLibrary`) shims and `vic box` reports that it needs
   Linux. Released binaries are built by `.github/workflows/release.yml`.
9. **Backends**: CUDA/Vulkan/ROCm providers behind the same Vic-AX interface
   (Metal and OpenCL are in place). The
   NPU plugin ABI v2 (`vic-npu-*.so`, int8 weights, capability mask, validated
   before use) is ready for hardware; an async queue is the next ABI step.

## License

MIT, see [LICENSE](LICENSE).
