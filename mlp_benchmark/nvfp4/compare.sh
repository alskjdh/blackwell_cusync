#!/usr/bin/env bash
# FP4 vs BF16 on the same MLP shapes.
#   BF16 : cuBLASLt, GELU+bias fused in GEMM 1        (mlp_bf16.cu)
#   NVFP4: CUTLASS SM120, GELU+bias+quantize fused     (mlp_nvfp4.cu)
# Usage: bash compare.sh
#   FP4_TILE="128 256 1" bash compare.sh   # pick the best config from tile_sweep.sh (tile_n tile_k coop)
set -uo pipefail

CUTLASS_DIR="${CUTLASS_DIR:-$HOME/cutlass-new}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/results/compare-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT" "$HERE/bin"
read -r TN TK TC <<< "${FP4_TILE:-128 128 0}"

others=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
if [ "$others" -gt 0 ] && [ "${FORCE:-0}" != 1 ]; then
  echo "Another process is using the GPU; set FORCE=1 to run anyway." >&2; exit 1
fi

nvcc -std=c++17 -O3 -gencode arch=compute_121,code=sm_121 "$HERE/mlp_bf16.cu" -lcublasLt \
  -o "$HERE/bin/mlp_bf16" > "$OUT/build_bf16.log" 2>&1 || { echo "BF16 build failed, see $OUT/build_bf16.log" >&2; exit 1; }
FP4="$HERE/bin/mlp_nvfp4_${TN}_${TK}_${TC}"
if [ ! -x "$FP4" ]; then
  nvcc -std=c++17 -O3 --expt-relaxed-constexpr -Xcompiler -fopenmp -gencode arch=compute_121a,code=sm_121a \
    -DMLP_TILE_N=$TN -DMLP_TILE_K=$TK -DMLP_COOPERATIVE=$TC \
    -I"$CUTLASS_DIR/include" -I"$CUTLASS_DIR/tools/util/include" -I"$CUTLASS_DIR/examples/common" \
    "$HERE/mlp_nvfp4.cu" -o "$FP4" > "$OUT/build_fp4.log" 2>&1 || { echo "FP4 build failed, see $OUT/build_fp4.log" >&2; exit 1; }
fi

nvidia-smi --query-gpu=clocks.sm,power.draw --format=csv -lms 200 > "$OUT/clocks.csv" &
smi=$!

: > "$OUT/raw.csv"
SHAPES=("128 12288 6144" "256 12288 6144" "512 12288 6144" "1024 12288 6144" "2048 12288 6144" "4096 12288 6144" "4096 4096 14336")
for s in "${SHAPES[@]}"; do
  read -r m h f <<< "$s"
  for rep in 1 2 3; do
    "$HERE/bin/mlp_bf16" --m=$m --h=$h --f=$f > "$OUT/bf16-$m-$h-$f-$rep.txt" 2>&1
    grep '^CSV,bf16' "$OUT/bf16-$m-$h-$f-$rep.txt" | awk -F, -v r=$rep '{print "bf16,"$3","$4","$5","$6","$7","$8","r}' >> "$OUT/raw.csv"
    "$FP4" --m=$m --h=$h --f=$f --verify=0 > "$OUT/fp4-$m-$h-$f-$rep.txt" 2>&1
    grep '^CSV,[0-9]' "$OUT/fp4-$m-$h-$f-$rep.txt" | awk -F, -v r=$rep '{print "fp4,"$5","$6","$7","$8","$9","$10","r}' >> "$OUT/raw.csv"
  done
  echo "done $m x $h x $f"
done
kill $smi 2>/dev/null

# Median of 3 reps per (precision, shape); then join BF16 and FP4 side by side.
echo
echo "Median of 3 runs (us). FP4 config: tile 128x${TN}x${TK}, coop=${TC}"
awk -F, '
  function md(x,y,z,c){ if (c<3) return (c==1)?x:(x+y)/2; return x+y+z-(x<y?(x<z?x:z):(y<z?y:z))-(x>y?(x>z?x:z):(y>z?y:z)) }
  { k=$1","$2","$3","$4; c=++n[k]; v1[k,c]=$5; v2[k,c]=$6; v3[k,c]=$7 }
  END { for (k in n) { c=n[k]
          print k "," md(v1[k,1],v1[k,2],v1[k,3],c) "," md(v2[k,1],v2[k,2],v2[k,3],c) "," md(v3[k,1],v3[k,2],v3[k,3],c) } }
  ' "$OUT/raw.csv" | sort -t, -k2,2n -k3,3n -k4,4n > "$OUT/median.csv"

awk -F, '
  { shape=$2"x"$3"x"$4; if ($1=="bf16") { b1[shape]=$5; b2[shape]=$6; bf[shape]=$7; order[++n]=shape }
    else { f1[shape]=$5; f2[shape]=$6; ff[shape]=$7 } }
  END {
    printf "%-18s %12s %12s %9s %10s %10s\n", "M x H x F", "BF16 fwd", "FP4 fwd", "speedup", "GEMM1 x", "GEMM2 x"
    for (i=1;i<=n;i++) { s=order[i]
      printf "%-18s %12.1f %12.1f %8.2fx %9.2fx %9.2fx\n", s, bf[s], ff[s], bf[s]/ff[s], b1[s]/f1[s], b2[s]/f2[s] }
  }' "$OUT/median.csv" | tee "$OUT/summary.txt"
echo
echo "Results in $OUT"
