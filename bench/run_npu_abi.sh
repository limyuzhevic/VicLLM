#!/usr/bin/env bash
# Vic-AX NPU plugin ABI check: builds the sample and broken plugins and asserts
# that the loader picks v2, that v1 still loads, and that both validation gates
# reject a backend that returns wrong numbers.
#
#   bench/run_npu_abi.sh
set -u
cd "$(dirname "$0")/.."
VIC=${VIC:-./build/vic}
CC=${CC:-cc}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

"$CC" -O2 -shared -fPIC -o "$tmp/vic-npu-sample.so" plugins/npu_sample.c || exit 1
"$CC" -O2 -shared -fPIC -o "$tmp/vic-npu-broken.so" plugins/npu_broken.c || exit 1
"$CC" -O2 -shared -fPIC -o "$tmp/vic-npu-broken-q8.so" plugins/npu_broken_q8.c || exit 1

fail=0
check() {
  local name=$1 expect=$2 path=$3
  local out
  out=$(VIC_NPU_PLUGIN="$path" "$VIC" ax 2>&1 | grep -F "$name" || true)
  if printf '%s' "$out" | grep -qF "$expect"; then
    printf 'ok   %-12s %s\n' "$name" "$expect"
  else
    printf 'FAIL %-12s want "%s", got "%s"\n' "$name" "$expect" "$out"
    fail=1
  fi
}

check sample-cpu "abi v2" "$tmp/vic-npu-sample.so"
check sample-cpu "validated" "$tmp/vic-npu-sample.so"
check broken-demo "abi v1" "$tmp/vic-npu-broken.so"
check broken-demo "rejected: q4 backend gemm mismatch" "$tmp/vic-npu-broken.so"
check broken-q8 "abi v2" "$tmp/vic-npu-broken-q8.so"
check broken-q8 "rejected: q8 backend gemm mismatch" "$tmp/vic-npu-broken-q8.so"

# A selected v2 backend must produce the same logits as the CPU path. Both sides
# run with fp32 precision so only the GEMM implementation differs; with int8
# activations the two sides quantise independently and the comparison blurs.
model=${1:-.models/smollm-135m-q8.vic}
if [ -f "$model" ]; then
  "$VIC" logits "$model" --prompt "The quick brown fox" --precision fp32 --out "$tmp/cpu.f32" >/dev/null
  VIC_NPU_PLUGIN="$tmp/vic-npu-sample.so" "$VIC" logits "$model" --prompt "The quick brown fox" \
    --precision fp32 --npu sample-cpu --out "$tmp/npu.f32" >/dev/null
  if ! python3 - "$tmp/cpu.f32" "$tmp/npu.f32" <<'EOF'
import struct, sys
def load(p):
    d = open(p, 'rb').read()
    return struct.unpack('%df' % (len(d) // 4), d)
a, b = load(sys.argv[1]), load(sys.argv[2])
dot = sum(x * y for x, y in zip(a, b))
na = sum(x * x for x in a)
nb = sum(y * y for y in b)
cos = dot / (na * nb) ** 0.5
print('ok   npu forward  cosine %.8f vs cpu' % cos)
sys.exit(0 if cos > 0.9999 else 1)
EOF
  then
    fail=1
  fi
else
  echo "skip npu forward: $model not present"
fi

exit $fail
