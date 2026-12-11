#!/usr/bin/env bash
# Tile / schedule sweep for the NVFP4 MLP on GB10.
# Builds one binary per configuration, verifies each on a small shape, then times
#   (a) the shape public GB10 NVFP4 results use: GEMM 1 = 4096 x 14336 x 4096
#   (b) the GPT-3 8-way slice (H=12288, F=6144) at M = 1024 and 4096.
# Usage: bash tile_sweep.sh        (CUTLASS_DIR defaults to ~/cutlass-new)
set -uo pipefail

CUTLASS_DIR="${CUTLASS_DIR:-$HOME/cutlass-new}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/results/tiles-$(date +%Y%m%d-%H%M%S)"
BIN="$HERE/bin"
mkdir -p "$OUT" "$BIN"

others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$others" -gt 0 ] && [ "${FORCE:-0}" != 1 ]; then
  echo "Another process is using the GPU; set FORCE=1 to run anyway." >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >&2
  exit 1
fi

# tile_n tile_k cooperative
CONFIGS=(
  "128 128 0"   # 79a/79b default
  "128 128 1"
  "128 256 0"
  "128 256 1"   # most common configuration in CUTLASS's SM120 block-scaled unit tests
  "256 128 0"
  "256 128 1"
)

build() {
  local n=$1 k=$2 c=$3 exe="$BIN/mlp_nvfp4_${1}_${2}_${3}"
  nvcc -std=c++17 -O3 --expt-relaxed-constexpr -Xcompiler -fopenmp \
    -gencode arch=compute_121a,code=sm_121a \
    -DMLP_TILE_N=$n -DMLP_TILE_K=$k -DMLP_COOPERATIVE=$c \
    -I"$CUTLASS_DIR/include" -I"$CUTLASS_DIR/tools/util/include" -I"$CUTLASS_DIR/examples/common" \
    "$HERE/mlp_nvfp4.cu" -o "$exe" > "$OUT/build_${n}_${k}_${c}.log" 2>&1 \
    && echo "built   $n $k $c" || echo "FAILED  $n $k $c (see build_${n}_${k}_${c}.log)"
}

# Build three at a time (each nvcc needs several GB of RAM).
echo "Building ${#CONFIGS[@]} configurations..."
i=0
for cfg in "${CONFIGS[@]}"; do
  build $cfg &
  i=$((i+1)); if [ $((i % 3)) -eq 0 ]; then wait; fi
done
wait

nvidia-smi --query-gpu=clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu --format=csv -lms 200 > "$OUT/clocks.csv" &
smi=$!

echo "CSV,tile_n,tile_k,coop,m,h,f,gemm1_us,gemm2_us,forward_us" > "$OUT/sweep.csv"
for cfg in "${CONFIGS[@]}"; do
  set -- $cfg
  exe="$BIN/mlp_nvfp4_${1}_${2}_${3}"
  [ -x "$exe" ] || continue
  tag="${1}_${2}_${3}"
  if ! "$exe" --m=256 --h=1024 --f=4096 --iterations=5 > "$OUT/verify_$tag.txt" 2>&1 \
     || ! grep -q "Disposition: Passed" "$OUT/verify_$tag.txt"; then
    echo "verify FAILED for $tag (see verify_$tag.txt)"
    continue
  fi
  for shape in "--m=4096 --h=4096 --f=14336" "--m=1024 --h=12288 --f=6144" "--m=4096 --h=12288 --f=6144"; do
    "$exe" $shape --verify=0 --iterations=30 > "$OUT/run_$tag.txt" 2>&1
    grep '^CSV,[0-9]' "$OUT/run_$tag.txt" >> "$OUT/sweep.csv"
  done
  echo "done    $tag"
done
kill $smi 2>/dev/null

echo
echo "Results in $OUT"
cat "$OUT/sweep.csv"
echo
echo "SM clock / power during the runs (min, max):"
awk -F', ' 'NR>1 {gsub(/ MHz| W/,"",$1); gsub(/ MHz| W/,"",$3); if(min==""||$1<min)min=$1; if($1>max)max=$1; if($3>pmax)pmax=$3}
            END {print "  SM clock MHz: " min " - " max ";  max power W: " pmax}' "$OUT/clocks.csv"
