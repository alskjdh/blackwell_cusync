#!/bin/bash
#SBATCH --job-name=cusync-ampere-bisect
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=cusync-bisect-%j.out
#SBATCH --error=cusync-bisect-%j.err

# Submit from the repository root:
# sbatch --account=YOUR_DELTA_ACCOUNT scripts/cusync-ampere-bisect.slurm
# Narrows down the intermittent TileSync "illegal memory access" by rebuilding
# the failing configuration (GPT-3 MLP, batch 3072, 256x128x32 tiles, 3 stages)
# with one setting changed at a time and counting failures per variant.
# It starts from build/mlp-eval-tilesync.cu, which cusync-ampere-tuned.slurm
# generates, so run that job first. Variants are written to build/ only; no
# tracked source file is modified.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script from the repository root}"

repo_root="$PWD"
SIF="${SIF:-$(dirname "$repo_root")/cusync.sif}"
test -f "$SIF" || {
  echo "Container image not found: $SIF" >&2
  exit 1
}

export CUDA_MODULE_LOADING=EAGER
export MAKEFLAGS='ARCH_FLAGS=-gencode=arch=compute_80,code=[sm_80,compute_80]'
runs="${RUNS:-100}"
batch="${BATCH:-3072}"

in_container() {
  apptainer exec --nv --bind "$repo_root" --pwd "$PWD" "$SIF" "$@"
}

results_dir="$PWD/results/slurm-${SLURM_JOB_ID}"
mkdir -p "$results_dir"
nvidia-smi -q > "$results_dir/gpu.txt"
git rev-parse HEAD > "$results_dir/commit.txt"

cd src/ml-bench/transformer
base_src="build/mlp-eval-tilesync.cu"
test -f "$base_src" || {
  echo "$base_src is missing; run cusync-ampere-tuned.slurm first." >&2
  exit 1
}
grep -q '^const uint NumStages1 = 3;' "$base_src" && grep -q '^#define TILESYNC' "$base_src" || {
  echo "$base_src is not the 3-stage TileSync configuration this script expects." >&2
  exit 1
}

# The Makefile's own compile command for the eval binary, reused per variant.
build_cmd="$(in_container make -n -B build/mlp-eval-tilesync | grep nvcc)"

# Each variant is the failing source with extra lines inserted just before the
# CuSync include, where they override the settings TILESYNC forces on.
#   base      : unchanged (NoAtomicAdd + ReorderTileLoads, 3 stages)
#   atomic    : NoAtomicAdd off, so tiles are posted with atomicAdd
#   noreorder : ReorderTileLoads off
#   neither   : both off
#   stages5   : unchanged flags, 5 pipeline stages instead of 3
make_variant() {
  local name="$1" undefs="$2" stages="$3"
  local src="build/mlp-crash-${name}.cu"
  sed -e "s|^#include<cusync/cusync.h>|${undefs}\n&|" \
      -e "s|^const uint NumStages\([12]\) = 3;|const uint NumStages\1 = ${stages};|" \
      "$base_src" > "$src"
  cp "$src" "$results_dir/"
  in_container sh -c "${build_cmd//mlp-eval-tilesync/mlp-crash-${name}}" \
    > "$results_dir/build-${name}.log" 2>&1 || {
    echo "Build failed for $name; see $results_dir/build-${name}.log" >&2
    exit 1
  }
}

make_variant base      ''                                                    3
make_variant atomic    '#undef NO_ATOMIC_ADD'                                3
make_variant noreorder '#undef REORDER_TILE_LOADS'                           3
make_variant neither   '#undef NO_ATOMIC_ADD\n#undef REORDER_TILE_LOADS'     3
make_variant stages5   ''                                                    5

# Runs one variant repeatedly, keeping the output of failing runs only.
stress() {
  local name="$1" failures=0 run log
  for run in $(seq 1 "$runs"); do
    log="$results_dir/${name}-run${run}.log"
    if srun --ntasks=1 apptainer exec --nv --bind "$repo_root" --pwd "$PWD" "$SIF" \
        "build/mlp-crash-${name}" --model gpt3 --batch "$batch" --check false \
        --split-k1 1 --split-k2 1 --policy cusync > "$log" 2>&1 \
        && grep -q "Average time" "$log"; then
      rm -f "$log"
    else
      failures=$((failures + 1))
    fi
  done
  echo "$name: $failures failures in $runs runs" | tee -a "$results_dir/summary.txt"
}

for name in base atomic noreorder neither stages5; do
  stress "$name"
done

echo "Results: $results_dir"
