# Lossless weight codecs: BF16X and DF11

`.vic` stores weights either as a plain image (`f32`, `f16`, `bf16`) or as
grouped integers (`q8`, `q4`). Both are fixed-width: a bf16 weight costs 16
bits whether or not its exponent is one the model actually uses. Two more
schemes re-encode the same bf16 values in fewer bits **without losing a single
bit of the original**, so accuracy is identical to bf16 by construction rather
than by measurement.

```
vic compress model.vic                  # what each codec would cost
vic compress model.vic --to df11 -o small.vic
vic convert hf_dir -o model.vic --quant bf16x
```

| scheme | bits/weight | vs bf16 | lossless | decode cost (batch 1) |
| ------ | ----------: | ------: | -------- | --------------------- |
| `bf16` | 16.00 | 1.00x | (reference) | 1.0x |
| `f16`  | 16.00 | 1.00x | for in-range weights | 1.0x |
| `bf16x`| 11.70 | 1.37x | yes, bit-exact | ~11x |
| `df11` | 10.91 | 1.47x | yes, bit-exact | ~30x |
| `q8`   | 8.50 | 1.88x | no (lossy) | 0.6x |
| `q4`   | 4.60 | 3.49x | no (lossy) | 0.7x |

Measured on Qwen2.5-0.5B-Instruct (494M parameters) with `vic compress` and
`vic perplex --file` on 8846 tokens of *The Time Machine*. Decode cost is
`vic bench` end to end on the 2-core container, so it includes attention and
norm layers that the codecs do not touch.

## What the bits are

bf16 is one sign bit, eight exponent bits, seven mantissa bits. In a trained
transformer the sign and mantissa are close to uniform, but the exponent is
not: it concentrates on a handful of values. `vic compress` measures that
concentration directly and prints it as `h(exponent)`; on Qwen2.5-0.5B it is
**2.91 bits per weight**, which is the floor for any scheme that keeps sign and
mantissa intact (8 + 2.91 = 10.91, exactly the DF11 result).

### BF16X (11.5 bits/weight, plus escapes)

Sixteen consecutive weights share one 8-bit exponent ceiling (`emax`). Each
weight keeps its sign (1 bit), mantissa (7 bits) and the distance of its
exponent below `emax` (3 bits). 8 + 16 + 112 + 48 = 184 bits per 16 weights.

A group record is exactly 23 bytes and never straddles a byte boundary:

```
byte  0      emax
bytes 1-2    sign bits, one per weight
bytes 3-16   mantissas, 7 bits each, least significant bit first
bytes 17-22  exponent deltas, 3 bits each
```

A delta of 7 is a sentinel: the real delta (8..15) and the position travel in
one byte at the end of the row's escape area. A group whose exponents span more
than 15, or that contains inf/NaN, is stored raw: `emax = 0xFF` followed by the
16 literal bf16 values. That makes the codec total: every 16-bit pattern
survives, including subnormals and NaN payloads.

Measured 11.70 bits/weight on the real model: 11.5 plus 0.2 for escapes
(2.5% of values) and the per-row frame.

### DF11 (DFloat11)

The exponent is Huffman-coded per tensor and the sign and mantissa travel as
one literal byte per weight. The code is canonical with lengths capped at 12
bits so decoding is a single lookup in a 4096-entry table. Rows are byte
aligned and indexed by an offset table, so decoding can start anywhere and rows
decode in parallel.

Measured 10.91 bits/weight, of which 8 are literal and 2.91 are the measured
exponent entropy: within 0.01 bits of the entropy bound for this decomposition.

## Layout in the container

Both codecs reuse the existing `.vic` fields: the row stream is the tensor
payload and the frame is the side blob that `q8`/`q4` use for scales.

```
BF16X  data : row 0 | row 1 | ...            (row_off bounds each row)
       side : SideHeader | row_off[rows+1]

DF11   data : literal plane (rows*cols) | Huffman stream (+4 pad bytes)
       side : SideHeader | code lengths[256] | row_off[rows+1]
```

`SideHeader` carries a magic tag plus the row and column count, and the reader
checks both against the directory entry, so a spliced or truncated payload is
rejected instead of decoded into nonsense. Cost is 4 bytes per row plus 16, and
1 KiB more for a DF11 table: 0.1% of a 896-row matrix, less for wider ones.

## Decoding

Decoding is fused into the dot product. A weight is read once per token, so
decompressing to a buffer first would only double the bytes that move. Three
implementations exist and are cross-checked against each other in the tests:

- **AVX-512, batch 1** (`bf16x_row_dot_avx512`, `df11_row_dot_avx512`): a group
  becomes f32 lanes directly. For BF16X the bf16 pattern shifted left by 16
  *is* the f32 pattern, so a group is one integer expression:
  `(sign << 31) | ((emax - delta) << 23) | (mant << 16)`. Escapes patch their
  lane in place instead of sending the group down a scalar path.
- **Decode to a row buffer** (`gemm_bf16x`, `gemm_df11`): for prefill, one row
  decode feeds every token, so the buffer is the right shape and the cost
  amortises.
- **Portable scalar**: the reference the other tiers are validated against.

## Measurements

Qwen2.5-0.5B-Instruct, 2 physical cores, `avx512-vnni`, batch 1:

```
scheme   size      bits/w   perplexity   prefill    decode
bf16     947 MiB   16.00    35.49        87 tok/s   34 tok/s
bf16x    694 MiB   11.70    35.49        7.4 tok/s  2.9 tok/s
df11     647 MiB   10.91    35.49        4.0 tok/s  1.1 tok/s
q8       505 MiB    8.50    35.65       110 tok/s   55 tok/s
q4       270 MiB    4.60    45.00       117 tok/s   51 tok/s
```

The perplexity column is the point: `bf16x` and `df11` reproduce the bf16
number to the digit (3.5692 nats/token), because they are bit-exact, while `q8`
and `q4` trade accuracy for size.

Prefill amortises the decode: a single 896x4864 GEMV costs 2.9x more for
`bf16x`, but the same matrix at 32 tokens costs only 1.5x, and `df11` drops from
10x to 3.2x. Batch-1 decode is the worst case for any entropy codec and the
numbers above are that case.

## Where the time goes

`bf16x` batch-1 decode is dominated by *escapes*, not by bytes: on a synthetic
matrix whose exponents span 6 values the decode is 2.9x a bf16 GEMV, but on one
spanning 12 values (closer to real weights) it is 8x. Each escape needs a
scalar fixup in a vector loop.

Three ways to close that gap, in order of expected payoff:

1. **Signed deltas around the group mode.** Encode `e - mode` in 3 bits
   (-4..+3) instead of `emax - e` in 3 bits (0..7). Real weight exponents
   cluster, so most groups would have zero escapes and the fixup would vanish
   from the hot path.
2. **A 4-bit delta variant** (12.5 bits/weight, 1.28x): no escapes at all, no
   branch, one nibble unpack. Trades 7% ratio for a branch-free decode.
3. **Two-symbol Huffman decoding for DF11** with a 16-bit table, which halves
   the serial dependency chain.

None of the three changes the format's correctness story, so they are tracked
here rather than guessed at.

A fourth idea was tried and did not land: interleaving several rows in the
batch-1 DF11 kernel, since each row's Huffman state is a serial chain and one
row at a time leaves the core waiting on a dependent load. A prototype that
decoded 4 rows in lockstep measured 2.09 tok/s against 1.14 for one row (1.84x,
format unchanged), but it disagreed with the reference dot product, so it is
not in the tree. The direction is sound — the win is real if the desync is
found — but it needs a bit-exact test before it can ship, and the current
`gemv_df11_tier` tests would have caught it, which is exactly why they exist.

## Shared payloads (ALIAS)

Tied embeddings and repeated blocks ship byte-identical tensors. The writer
hashes each payload and, when it has already written those bytes, stores the
second tensor as a directory entry with `dtype = ALIAS` and no payload; the
reader resolves it into a second pointer at the same bytes before anything
downstream looks at it, so the runtime, `verify` and the fused kernels never
see the alias. `vic info` reports how many tensors are shared and how many
bytes that saved.

Qwen2.5-0.5B does not benefit: its checkpoint carries only
`model.embed_tokens.weight` and the runtime already reuses it for `lm_head`, so
there is nothing to deduplicate. The mechanism matters for checkpoints that do
ship both (Llama 3.2 1B, Phi, Mistral), where it removes a full copy of the
embedding matrix — 27% of the file on a small model.

## Best of the lossless codings

`vic compress --to best` codes each tensor with bf16x, df11 and plain bf16 and
keeps whichever is smallest, which is never worse than any single scheme. On
qwen05 the win over df11 alone is 0.1 MiB: DF11 wins on every large matrix and
bf16x only wins on the small 1-D tensors, where DF11's 256-entry Huffman table
costs more than it saves.

The reason the gain is so small is that DF11 is already at the floor. It stores
sign and mantissa as 8 literal bits and codes only the exponent, and the
measured exponent entropy of this model is 2.911 bits/weight: 8 + 2.911 =
10.911 bits/weight, which is exactly what the file measures. A lossless bf16
container cannot go much below that without modelling mantissa bits that are
statistically uniform. Further size reduction has to come from the lossy side
(q8 at 8.50 bpw and +0.45% perplexity, q4 at 4.60 bpw and +27%).

## What this is not

The 27B model the compression work was aimed at (Qwen3-27B, 54 GB of bf16)
cannot be held in this container: 15 GB of RAM. Everything here is
size-agnostic: `vic compress` codes each tensor independently, in chunks, so its
cost estimate works on any model, and the codecs are per-tensor so a 27B model
would use exactly the same code paths. The demonstration uses the largest Qwen
that fits.

## Tests

`tests/tests.cpp` covers the codecs directly, without a model:

- round trip of 24x96 matrices at four exponent spreads, compared bit for bit;
- inf, NaN, subnormals, and groups whose exponents span 200 values;
- column counts that are not a multiple of 16 (1, 7, 17, 40), with a canary
  after the output buffer to prove the decoder never writes past `cols`;
- Huffman lengths: prefix-free, inside the 12-bit table width;
- every tier (scalar, AVX2, AVX-512) against a float64 reference for GEMV and
  for a 4-token prefill;
- the same tensors through a real `.vic` container, including the fused
  `linear()` path and a spliced frame that must be rejected.
