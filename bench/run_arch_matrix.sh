#!/usr/bin/env bash
# Builds and tests Vic against several x86-64 ISA baselines and records which
# tiers each build can select and how fast they run. Portable targets exercise
# the "no AVX-512 on this CPU" fallback path; Arm/NPU hardware is not available
# in this environment - see docs/AX_PHASE2.md.
set -u
cd "$(dirname "$0")/.."
OUT=${OUT:-bench/results}
mkdir -p "$OUT"
stamp=$(date -u +%Y%m%dT%H%M%SZ)
report="$OUT/arch-$stamp.txt"
: > "$report"

i=0
for arch in "" "-march=x86-64" "-march=x86-64-v2" "-march=x86-64-v3" "-march=native"; do
  i=$((i + 1))
  dir="build/arch$i"
  label=${arch:-portable}
  echo "=== ARCH='$label' (BUILD=$dir) ===" | tee -a "$report"
  make -s BUILD="$dir" ARCH="$arch" "$dir/vic" "$dir/tests" >/dev/null 2>&1 || {
    echo "build failed" | tee -a "$report"; continue; }
  ("$dir/tests" | tail -1) | tee -a "$report"
  "$dir/vic" ax | grep -E "build|selected|precision|npu|avx|scalar" | tee -a "$report"
  "$dir/vic" ax --bench --out 256 --in 256 --runs 10 | grep -E "gemm t8|gemm-wide|blocked" | tee -a "$report"
  echo "" | tee -a "$report"
done
echo "report: $report"
