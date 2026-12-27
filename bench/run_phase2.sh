#!/usr/bin/env bash
# Vic-AX phase-2 measurements: prefill matrix, KV quantisation sweep, cross-tier
# accuracy/speed, kernel microbenchmark. Writes JSON lines plus a text summary.
#
#   bench/run_phase2.sh [model ...]        (default: q4, q8 and f16 SmolLM-135M)
set -u
cd "$(dirname "$0")/.."
VIC=${VIC:-./build/vic}
OUT=${OUT:-bench/results}
mkdir -p "$OUT"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
jsonl="$OUT/phase2-$stamp.jsonl"
summary="$OUT/phase2-$stamp-summary.txt"
models=("$@")
if [ ${#models[@]} -eq 0 ]; then
  models=(.models/smollm-135m-q4.vic .models/smollm-135m-q8.vic .models/smollm-135m-f16.vic)
fi
: > "$jsonl"

{
  echo "== Vic-AX phase 2 =="
  echo "date (UTC)    : $stamp"
  echo "kernel        : $(uname -srmo)"
  echo "cpu           : $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //')"
  echo "cpus online   : $(nproc)"
  echo "compiler      : $(g++ --version | head -1)"
  echo "git commit    : $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "vic binary    : $VIC"
} | tee "$summary"

"$VIC" ax | tee -a "$summary"
"$VIC" ax --bench --out 256 --in 256 --runs 20 | tee -a "$summary"

echo "" | tee -a "$summary"
echo "-- prefill/decode matrix (json -> $jsonl)" | tee -a "$summary"
for model in "${models[@]}"; do
  [ -f "$model" ] || continue
  for plen in 16 64 128 256 512; do
    for wide in 1 0; do
      for gen in 1 32; do
        VIC_AX_WIDE=$wide "$VIC" bench "$model" --prompt-len "$plen" -n "$gen" --runs 1 --json >> "$jsonl"
      done
    done
  done
done

echo "" | tee -a "$summary"
echo "-- cross-tier accuracy and speed (int8 vs scalar/fp32 reference)" | tee -a "$summary"
for model in "${models[@]}"; do
  [ -f "$model" ] || continue
  echo "" | tee -a "$summary"
  echo "model: $model" | tee -a "$summary"
  "$VIC" ax "$model" --prompt-len 128 -n 16 | tee -a "$summary"
done

echo "" | tee -a "$summary"
echo "-- kv-cache quantisation sweep" | tee -a "$summary"
for model in "${models[@]}"; do
  [ -f "$model" ] || continue
  echo "" | tee -a "$summary"
  echo "model: $model" | tee -a "$summary"
  "$VIC" kv "$model" --prompt-len 256 -n 16 --modes f32,f16,q8,q4 --groups 8,16,32,64 | tee -a "$summary"
done

echo "" | tee -a "$summary"
echo "done: $summary"
