#!/bin/bash
#SBATCH --job-name=cusync-ampere-tuned
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=cusync-tuned-%j.out
#SBATCH --error=cusync-tuned-%j.err

# Submit from the repository root:
# sbatch --account=YOUR_DELTA_ACCOUNT scripts/cusync-ampere-tuned.slurm
# Runs the repository's own tuned GPT-3 MLP evaluation (eval_mlp.py), which
# rebuilds every binary with the per-batch tile sizes, stage counts and split-k
# values from tile_sizes_db.py. cusync-ampere.slurm measures the untuned
# defaults instead.
# The toolchain, Python and PyTorch come from the Apptainer image ../cusync.sif
# (one directory above the repository root); override with SIF=/path/to/image.sif.
# Submodules must already be initialized.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script from the repository root}"
test -f src/ml-bench/transformer/eval_mlp.py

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
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
# eval_mlp.py invokes make itself. The Makefile's default ARCH_FLAGS targets
# SM70 and SM80 together, which the benchmark sources reject, so restrict its
# builds to SM80 through the environment.
export MAKEFLAGS='ARCH_FLAGS=-gencode=arch=compute_80,code=[sm_80,compute_80]'

# Runs a command inside the image in the current directory. The repository is
# bind-mounted at its host path, so builds and results land on the host.
in_container() {
  apptainer exec --nv --bind "$repo_root" --pwd "$PWD" "$SIF" "$@"
}

in_container sh -c 'command -v nvcc >/dev/null && python3 -c "import torch"' || {
  echo "nvcc or PyTorch is unavailable inside $SIF." >&2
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

cd src/ml-bench/transformer

# eval_mlp.py overwrites this tracked file, which holds the authors' recorded
# A100 numbers. Keep a copy as the reference and put it back afterwards.
eval_csv="results/mlp-gpt3-a100.csv"
reference_csv="$results_dir/reference-mlp-gpt3-a100.csv"
cp "$eval_csv" "$reference_csv"

# srun stays on the host; the image has no Slurm client. The evaluation builds
# and runs every binary itself, so the whole script runs inside the image.
status=0
srun --ntasks=1 apptainer exec --nv --bind "$repo_root" --pwd "$PWD" "$SIF" \
  python3 eval_mlp.py mlp gpt3 a100 > "$results_dir/eval.log" 2>&1 || status=$?

# eval_mlp.py exits 0 even when a build fails, so judge success by whether it
# wrote a new CSV.
if cmp -s "$eval_csv" "$reference_csv"; then
  echo "eval_mlp.py did not write new results (exit $status); see $results_dir/eval.log" >&2
  exit 1
fi
mv "$eval_csv" "$results_dir/mlp-gpt3-a100.csv"
cp "$reference_csv" "$eval_csv"

echo "Results: $results_dir"
