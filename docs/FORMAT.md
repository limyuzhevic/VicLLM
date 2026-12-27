# The `.vic` container, version 1

A `.vic` file is a single-file, memory-mappable model container. It carries the
weights, the model configuration, the tokenizer and the execution policy in one
file, so the runtime needs nothing else to load and run the model.

Everything is little-endian. All offsets are absolute unless they are documented
as relative to the data region.

```
+----------------------------+ 0
| preamble (64 bytes)        |
+----------------------------+ 64
| header JSON (header_len)   |
+----------------------------+ 64 + header_len
| tensor directory (n * 128) |
+----------------------------+ data_off (64-byte aligned)
| tensor payloads, 64-aligned |
+----------------------------+ file_size
```

The region between the directory and `data_off` is zero padding, and the file is
padded to a 64-byte multiple. Sparse holes are fine and read back as zeros.

## Preamble

| Offset | Size | Type   | Field                                             |
|-------:|-----:|--------|---------------------------------------------------|
| 0      | 8    | char[] | magic `VICLLM01`                                  |
| 8      | 2    | u16    | container version (1)                             |
| 10     | 2    | u16    | runtime ABI required by this file                 |
| 12     | 4    | u32    | flags (bit 0 = HMAC-SHA256 signature present)     |
| 16     | 4    | u32    | header JSON length                                 |
| 20     | 4    | u32    | tensor directory length (`n * 128`)                |
| 24     | 4    | u32    | number of tensors                                 |
| 28     | 8    | u64    | absolute offset of the data region                |
| 36     | 8    | u64    | total file size                                   |
| 44     | 16   | bytes  | first 16 bytes of SHA-256(header JSON)            |
| 60     | 4    | u32    | reserved, must be zero                            |

The magic is deliberately different from GGUF so a VicLLM build cannot silently
load a foreign container, and foreign runtimes cannot mistake a `.vic` file for
one of theirs.

## Header JSON

The header is UTF-8 JSON kept in insertion order. The first 16 bytes of its
SHA-256 are in the preamble, so any edit to the metadata is detected before it is
parsed. Fields written by `vic convert` / `vic demo`:

| Key              | Meaning                                                              |
|------------------|----------------------------------------------------------------------|
| `format`         | `"vic"`                                                              |
| `format_version` | `1`                                                                  |
| `name`           | human readable model name                                            |
| `arch`           | `"llama"` (v1 supports LLaMA-family: Llama, Mistral, SmolLM, Qwen2-shaped Llama) |
| `config`         | the original HF config object (hidden size, layers, heads, kv heads, rope theta, eps, vocab, ctx, tie flags) |
| `tokenizer`      | `{kind, vocab_size, eos_token_ids, json}`; `json` is the embedded `tokenizer.json` for `kind="hf"` |
| `quant`          | `{scheme, group, policy, tensor_counts}`                             |
| `runtime`        | `{min_abi, requires, capabilities}` - the execution policy            |
| `stats`          | `{tensor_count, params, storage_bytes, fp16_bytes, bits_per_weight, compression_vs_fp16}` |
| `integrity`      | `{hmac_sha256}` when the file is signed                              |
| `source` / `demo`| provenance: `safetensors` file count, or synthetic random weights     |
| `created`        | ISO-8601 UTC creation time                                           |
| `producer`       | e.g. `vicc 0.1.0`                                                    |

Embedding the tokenizer makes the file self-contained: no sidecar
`tokenizer.json`, no vocabulary drift between the model and the runtime.

## Tensor directory

`n` entries of exactly 128 bytes, in the same order the payloads were written.

| Offset | Size | Type   | Field                                        |
|-------:|-----:|--------|----------------------------------------------|
| 0      | 64   | char[] | UTF-8 name, NUL padded (max 63 bytes)         |
| 64     | 1    | u8     | dtype: 0=f32, 1=f16, 2=q8, 3=q4              |
| 65     | 1    | u8     | rank (0-4)                                    |
| 66     | 2    | u16    | quantisation group size (0 for f32/f16)       |
| 68     | 16   | u32[4] | dimensions; unused slots are 0                |
| 84     | 8    | u64    | payload offset relative to `data_off`         |
| 92     | 8    | u64    | payload size: packed weights + scales         |
| 100    | 4    | u32    | CRC32 (zlib polynomial) of the whole payload  |
| 104    | 4    | u32    | size of the scale section at the end of the payload |
| 108    | 16   | bytes  | reserved, zero                                |
| 124    | 4    | bytes  | padding                                       |

Tensor names follow the Hugging Face convention (`model.layers.0.self_attn.q_proj.weight`, ...),
which keeps conversion mechanical and makes debugging against `transformers`
straightforward. When `lm_head.weight` is absent the runtime ties it to
`model.embed_tokens.weight`.

## Payload encoding

Weights are laid out row-major, exactly as the reference implementation stores
them. The packed weights come first, then the scale section.

`f32` and `f16` payloads are a straight dump of the flattened tensor.

`q8` (8.5 bits/weight at group 32):

```
scale[g] = fp16(absmax(block_g) / 127)
q[i]     = clamp(round(x[i] / scale[g]), -127, 127)     # int8
payload  = int8[n] ++ fp16[n_groups]                    # n_groups = ceil(n / 32)
```

`q4` (4.5 bits/weight at group 32):

```
scale[g] = fp16(absmax(block_g) / 7)
q[i]     = clamp(round(x[i] / scale[g]), -8, 7)
pair     = (q[2j] + 8) | ((q[2j+1] + 8) << 4)           # low nibble first
payload  = uint8[ceil(n_groups * 32 / 2)] ++ fp16[n_groups]
```

The +8 bias keeps nibbles unsigned. Quantisation uses the *rounded* fp16 scale,
so dequantisation reproduces exactly the scale that was used to quantise; the
error per element is at most half a step.

Groups never cross a row boundary: `rows` are required to be a multiple of the
group size when a tensor is quantised, which lets the runtime decode any row
range without touching its neighbours. This is what enables chunked
decode-on-the-fly for models that do not fit in the weight cache.

Norms, biases and other 1-D tensors are stored as `f16`; embeddings and
`lm_head` default to `q8` because they sit directly on the input/output path and
are the most quality-sensitive tensors in a small model.

## Integrity

1. The preamble magic, version, ABI and sizes are checked first.
2. `file_size` must match the real file size, and the directory must lie inside
   the header region.
3. SHA-256 of the header bytes must match bytes 44-59 of the preamble.
4. Every directory entry must point inside the data region.
5. Every payload is CRC32-checked on load (skip with `--no-crc` in the API,
   `verify_crc=false`).

## Signature and execution policy

A model can be signed with `--sign` and `VIC_SIGNING_KEY=<key>`:

```
signature = HMAC-SHA256(key, "vic-sig-v1\0" || canonical_header_without_signature || directory_bytes)
```

The signature is stored in `header.integrity.hmac_sha256`. The runtime refuses a
signed file unless the same key is supplied; `--require-signed` refuses unsigned
files too.

`header.runtime.capabilities` must contain `"exec"`, and
`header.runtime.min_abi` must not exceed the runtime's ABI. A file can therefore
be produced that is inspectable (no `exec`) or that requires a newer runtime.

This is an interoperability and tamper gate, not copy protection: HMAC is
symmetric, so anyone holding the key can sign anything, and an attacker can
always write their own loader for an unencrypted file. It stops accidental
execution of renamed files, silent metadata edits, damaged downloads and
unapproved model swaps between parties that share a key.

## Compression summary

For SmolLM-135M-Instruct (bf16 source, 134.5M parameters):

| scheme              | file size | bits/weight | perplexity* |
|---------------------|-----------|-------------|-------------|
| f16                 | 258 MiB   | 16.00       | 28.99       |
| q8                  | 138 MiB   | 8.05        | 28.96       |
| q4                  | 87 MiB    | 5.34        | 35.69       |

\* 598-token public-domain passage, 256-token windows, see
`tests/data/sample.txt`. Reproduce with `vic perplex`.

## Versioning rules

* Container version 1 is frozen. New optional header fields may be added without
  a version bump; readers ignore keys they do not know.
* Changing the preamble, directory entry or payload layout requires version 2.
* Increasing `kRuntimeAbi` means older runtimes must refuse the file; it is set
  in the preamble and in `header.runtime.min_abi`.
* A runtime must never guess: unknown magic, version, dtype or capability means
  refuse, not "best effort".

## Limits in v1

* LLaMA-family architectures only (no MoE, no sliding-window attention, no
  `q_proj` biases).
* Tokenizers: byte-level BPE from `tokenizer.json`, or raw bytes. SentencePiece
  metaspace pre-tokenisers are not yet implemented.
* No encryption at rest. Signing covers integrity, not confidentiality.
* One file per model; sharded `.vic` is future work.
