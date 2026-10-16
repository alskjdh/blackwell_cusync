#!/bin/bash
#SBATCH --job-name=cusync-ampere-crash
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=cusync-crash-%j.out
#SBATCH --error=cusync-crash-%j.err

# Submit from the repository root:
# sbatch --account=YOUR_DELTA_ACCOUNT scripts/cusync-ampere-crash.slurm
# Reproduces the intermittent "illegal memory access" seen with TileSync at
# large batch sizes. It reruns the binaries that cusync-ampere-tuned.slurm left
# in src/ml-bench/transformer/build (256x128x32 tiles, 3 stages), so run that
# job first. Nothing is rebuilt.
# The first few failures also write a CUDA core dump, which names the faulting
# kernel and address when opened with cuda-gdb.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script from the repository root}"

repo_root="$PWD"
SIF="${SIF:-$(dirname "$repo_root")/cusync.sif}"
test -f "$SIF" || {
  echo "Container image not found: $SIF" >&2
  exit 1
}

export CUDA_MODULE_LOADING=EAGER
runs="${RUNS:-100}"
max_dumps=3

results_dir="$PWD/results/slurm-${SLURM_JOB_ID}"
mkdir -p "$results_dir"
nvidia-smi -q > "$results_dir/gpu.txt"
git rev-parse HEAD > "$results_dir/commit.txt"

cd src/ml-bench/transformer
for variant in rowsync tilesync; do
  test -x "build/mlp-eval-${variant}" || {
    echo "build/mlp-eval-${variant} is missing; run cusync-ampere-tuned.slurm first." >&2
    exit 1
  }
  cp "build/mlp-eval-${variant}.cu" "$results_dir/"
done

# Runs one configuration repeatedly and records every failing run's output.
# The 1024 and rowsync cases are controls for "large batch only" and
# "TileSync only".
stress() {
  local variant="$1" batch="$2"
  local name="${variant}-${batch}" failures=0 run log
  for run in $(seq 1 "$runs"); do
    log="$results_dir/${name}-run${run}.log"
    if [ "$(find "$results_dir" -name 'core-*' | wc -l)" -lt "$max_dumps" ]; then
      export CUDA_ENABLE_COREDUMP_ON_EXCEPTION=1
      export CUDA_COREDUMP_FILE="$results_dir/core-${name}-run${run}"
      export CUDA_COREDUMP_GENERATION_FLAGS=skip_global_memory
    else
      unset CUDA_ENABLE_COREDUMP_ON_EXCEPTION CUDA_COREDUMP_FILE CUDA_COREDUMP_GENERATION_FLAGS
    fi
    if srun --ntasks=1 apptainer exec --nv --bind "$repo_root" --pwd "$PWD" "$SIF" \
        "build/mlp-eval-${variant}" --model gpt3 --batch "$batch" --check false \
        --split-k1 1 --split-k2 1 --policy cusync > "$log" 2>&1 \
        && grep -q "Average time" "$log"; then
      rm -f "$log"
    else
      failures=$((failures + 1))
    fi
  done
  echo "$name: $failures failures in $runs runs" | tee -a "$results_dir/summary.txt"
}

stress tilesync 3072
stress tilesync 2816
stress tilesync 1024
stress rowsync 3072

echo "Results: $results_dir"
