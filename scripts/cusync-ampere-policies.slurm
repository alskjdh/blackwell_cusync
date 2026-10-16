#!/bin/bash
#SBATCH --job-name=cusync-policies
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=cusync-%j.out
#SBATCH --error=cusync-%j.err

# Submit from the repository root:
# sbatch --account=YOUR_DELTA_ACCOUNT scripts/cusync-ampere-policies.slurm
# Compares the experimental policies in policies.h with RowSync and TileSync.
# Policy parameters can be set at submit time, e.g.
# POLICY_PARAMS='-DFIRST_ROWS=2 -DTILE_BATCH=4' sbatch ...
# The CUDA toolchain comes from the Apptainer image ../cusync.sif (one
# directory above the repository root); override with SIF=/path/to/image.sif.
# Submodules must already be initialized.
# This benchmarks the existing SM80 backend, not a native Hopper/Blackwell port.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script from the repository root}"
test -f src/ml-bench/transformer/mlp.cu

repo_root="$PWD"
SIF="${SIF:-$(dirname "$repo_root")/cusync.sif}"
test -f "$SIF" || {
  echo "Container image not found: $SIF" >&2
  exit 1
}
command -v apptainer >/dev/null || {
  echo "apptainer is unavailable on this node." >&2
  exit 1
}

export CUDA_MODULE_LOADING=EAGER
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

# Runs a command inside the image in the current directory. The repository is
# bind-mounted at its host path, so builds and results land on the host.
in_container() {
  apptainer exec --nv --bind "$repo_root" --pwd "$PWD" "$SIF" "$@"
}

in_container sh -c 'command -v nvcc >/dev/null' || {
  echo "nvcc is unavailable inside $SIF." >&2
  exit 1
}

hostname
nvidia-smi
in_container nvcc --version

results_dir="$PWD/results/slurm-${SLURM_JOB_ID}"
mkdir -p "$results_dir"
nvidia-smi -q > "$results_dir/gpu.txt"
in_container nvcc --version > "$results_dir/cuda.txt"
git rev-parse HEAD > "$results_dir/commit.txt"
echo "$SIF" > "$results_dir/container.txt"

# A unique build directory avoids collisions with concurrent jobs.
cd src/ml-bench/transformer
build_dir="build/slurm-${SLURM_JOB_ID}"
mkdir -p "$build_dir"

# Each policy is a separate binary, so the baseline is timed per binary as well.
variants="${VARIANTS:-rowsync tilesync batchedrowsync batchedrowsync2 tilefirstrowsync}"
policy_params="${POLICY_PARAMS:-}"
echo "$policy_params" > "$results_dir/policy-params.txt"
for variant in $variants; do
  in_container make -B "$build_dir/mlp-gpt3-${variant}" \
    BUILD="$build_dir" \
    NVCC='nvcc -std=c++17' \
    ARCH_FLAGS='-gencode=arch=compute_80,code=[sm_80,compute_80]' \
    POLICY_PARAMS="$policy_params" \
    > "$results_dir/build-${variant}.log" 2>&1 || {
    echo "Build failed for $variant; see $results_dir/build-${variant}.log" >&2
    exit 1
  }
done

# srun stays on the host; the image has no Slurm client.
run_benchmark() {
  local variant="$1"
  shift
  srun --ntasks=1 apptainer exec --nv --bind "$repo_root" --pwd "$PWD" "$SIF" \
    "$build_dir/mlp-gpt3-${variant}" --model gpt3 --split-k1 1 --split-k2 1 "$@"
}

for variant in $variants; do
  for policy in baseline cusync; do
    run_benchmark "$variant" --batch 256 --check true --policy "$policy" \
      > "$results_dir/check-${variant}-${policy}.log" 2>&1
  done
done

for batch in 128 256 512 1024 2048 4096 8192; do
  for repeat in 1 2 3; do
    for variant in $variants; do
      for policy in baseline cusync; do
        run_benchmark "$variant" --batch "$batch" --check false --policy "$policy" \
          > "$results_dir/gpt3-${variant}-${batch}-${policy}-${repeat}.log" 2>&1
      done
    done
  done
done

echo "Results: $results_dir"
