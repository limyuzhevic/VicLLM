#!/usr/bin/env bash
# Vic-AX KV-cache quality sweep: perplexity per KV mode/group on a fixed corpus.
#
# The `vic kv` table reports a speed/key-size trade-off, but its accuracy columns
# compare logits on one prompt, which is noisy once a mode diverges. Perplexity
# over a fixed corpus is the honest check that a smaller cache still predicts the
# same text.
#
#   bench/run_kv_quality.sh [model ...]
#   CORPUS_BYTES=60000 CTX=512 bench/run_kv_quality.sh .models/smollm-135m-q8.vic
set -u
cd "$(dirname "$0")/.."
VIC=${VIC:-./build/vic}
OUT=${OUT:-bench/results}
CTX=${CTX:-512}
CORPUS_BYTES=${CORPUS_BYTES:-60000}
mkdir -p "$OUT"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
summary="$OUT/kv-quality-$stamp.txt"

models=("$@")
if [ ${#models[@]} -eq 0 ]; then
  models=(.models/smollm-135m-q4.vic .models/smollm-135m-q8.vic .models/smollm-135m-f16.vic)
fi

corpus=$(mktemp)
trap 'rm -f "$corpus"' EXIT
cat README.md docs/AX.md docs/AX_PHASE2.md tests/data/sample.txt | head -c "$CORPUS_BYTES" > "$corpus"

{
  echo "== Vic-AX KV quality =="
  echo "date (UTC) : $stamp"
  echo "cpu        : $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
  echo "corpus     : ${CORPUS_BYTES} bytes of README + docs, window ${CTX} tokens"
  echo "git commit : $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo
  printf '%-28s %-6s %6s %12s\n' model kv group perplexity
  for model in "${models[@]}"; do
    for cfg in "f32 0" "f16 0" "q8 16" "q8 32" "q8 64" "q4 16" "q4 32" "q4 64"; do
      set -- $cfg
      mode=$1
      group=$2
      ppl=$("$VIC" perplex "$model" --file "$corpus" --ctx "$CTX" --kv-quant "$mode" --kv-group "$group" 2>/dev/null |
        awk '/^perplexity:/ {print $2}')
      printf '%-28s %-6s %6s %12s\n' "$(basename "$model")" "$mode" "$group" "${ppl:-failed}"
    done
  done
} | tee "$summary"
