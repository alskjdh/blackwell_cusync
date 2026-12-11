#!/usr/bin/env bash
# Build and run the NVFP4 MLP on GB10 (sm_121a).
# Usage:  bash build_and_run.sh            # build, verify a small shape, then sweep
#         CUTLASS_DIR=~/cutlass-new bash build_and_run.sh
set -euo pipefail

CUTLASS_DIR="${CUTLASS_DIR:-$HOME/cutlass-new}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/results/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"

test -f "$CUTLASS_DIR/include/cutlass/cutlass.h" || { echo "CUTLASS not found at $CUTLASS_DIR" >&2; exit 1; }
test -f "$CUTLASS_DIR/examples/common/helper.h"  || { echo "examples/common/helper.h missing in $CUTLASS_DIR" >&2; exit 1; }

# Refuse to benchmark while someone else is using the GPU (shared machine).
others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$others" -gt 0 ]; then
  echo "Another process is using the GPU:" >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >&2
  echo "Set FORCE=1 to run anyway." >&2
  [ "${FORCE:-0}" = 1 ] || exit 1
fi

nvcc --version | tee "$OUT/cuda.txt"
nvidia-smi -q > "$OUT/gpu.txt"
git -C "$HERE" rev-parse HEAD > "$OUT/commit.txt" 2>/dev/null || true

# The trailing 'a' in sm_121a is required: without it the block-scaled FP4 MMA is not emitted.
nvcc -std=c++17 -O3 --expt-relaxed-constexpr -Xcompiler -fopenmp \
  -gencode arch=compute_121a,code=sm_121a \
  -I"$CUTLASS_DIR/include" -I"$CUTLASS_DIR/tools/util/include" -I"$CUTLASS_DIR/examples/common" \
  "$HERE/mlp_nvfp4.cu" -o "$HERE/mlp_nvfp4" 2>&1 | tee "$OUT/build.log" | grep -E "error" || true
test -x "$HERE/mlp_nvfp4" || { echo "Build failed, see $OUT/build.log" >&2; exit 1; }

# 1) Correctness on a small shape (host reference). Must print 'Disposition: Passed'.
"$HERE/mlp_nvfp4" --m=256 --h=1024 --f=4096 | tee "$OUT/verify.txt"
grep -q "Disposition: Passed" "$OUT/verify.txt" || { echo "Verification failed" >&2; exit 1; }

# 2) Timing sweep on the GPT-3 8-way tensor-parallel MLP slice (H=12288, F=6144),
#    same batch sizes as the BF16 cuSync runs. No host verification at this size.
nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu --format=csv -lms 200 > "$OUT/clocks.csv" &
smi=$!
for m in 128 256 512 1024 2048 4096; do
  for rep in 1 2 3; do
    "$HERE/mlp_nvfp4" --m=$m --h=12288 --f=6144 --verify=0 > "$OUT/gpt3-m$m-r$rep.txt"
    grep '^CSV,[0-9]' "$OUT/gpt3-m$m-r$rep.txt" | sed "s/\$/,$rep/" >> "$OUT/sweep.csv"
  done
done
kill $smi
sed -i '1i CSV,tile_n,tile_k,coop,m,h,f,gemm1_us,gemm2_us,forward_us,rep' "$OUT/sweep.csv"
echo "Results in $OUT"
cat "$OUT/sweep.csv"
