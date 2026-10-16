#!/bin/bash
#SBATCH --job-name=cusync-ampere-profile
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=cusync-profile-%j.out
#SBATCH --error=cusync-profile-%j.err

# Submit from the repository root:
# sbatch --account=YOUR_DELTA_ACCOUNT scripts/cusync-ampere-profile.slurm
# Profiles the GPT-3 MLP baseline, RowSync and TileSync binaries at one batch
# size with Nsight Systems, to see how far the two GeMM kernels really overlap
# and how long each one runs compared with the baseline. The batch size
# defaults to 1792, where the measured improvement falls furthest short of the
# authors' recorded numbers; override with BATCH=n.
# Each binary is built with the tile sizes, stage counts and split-k values
# that eval_mlp.py would use for that batch, into build/prof, so the binaries
# the other cusync-ampere-*.slurm scripts leave in build/ are not touched.
# Every binary runs twice: once plainly and once under nsys, so the summary
# shows whether profiling itself changed the timings.
# The job only collects the .nsys-rep reports. They are analysed afterwards
# with the Nsight Systems skill (SKILL.md in the repository root), which works
# on the reports directly, so nothing is exported with "nsys stats" here.
# nsys is the node's own Nsight Systems install, bound into the Apptainer
# image, because it matches the node's driver and the skill's release; the
# image's older nsys is used when the node has none. NSYS_HOST= forces the
# image's.

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:?Submit this script from the repository root}"
test -f src/ml-bench/transformer/eval_mlp.py

repo_root="$PWD"
SIF="${SIF:-$(dirname "$repo_root")/cusync.sif}"
test -f "$SIF" || {
  echo "Container image not found: $SIF" >&2
  exit 1
}

export CUDA_MODULE_LOADING=EAGER
batch="${BATCH:-1792}"
arch_flags='ARCH_FLAGS=-gencode=arch=compute_80,code=[sm_80,compute_80]'
policies="baseline rowsync tilesync"

# The node's nsys, with symlinks resolved so its whole install can be bound.
NSYS_HOST="${NSYS_HOST-$(command -v nsys || true)}"
binds="$repo_root"
nsys=nsys
if [ -n "$NSYS_HOST" ]; then
  nsys="$(readlink -f "$NSYS_HOST")"
  binds="$binds,$(dirname "$(dirname "$nsys")")"
fi

in_container() {
  apptainer exec --nv --bind "$binds" --pwd "$PWD" "$SIF" "$@"
}

in_container "$nsys" --version >/dev/null || {
  echo "nsys ($nsys) does not run inside $SIF." >&2
  exit 1
}

results_dir="$PWD/results/slurm-${SLURM_JOB_ID}"
mkdir -p "$results_dir"
nvidia-smi -q > "$results_dir/gpu.txt"
git rev-parse HEAD > "$results_dir/commit.txt"
git diff > "$results_dir/uncommitted.diff"
{ echo "$nsys"; in_container "$nsys" --version; } > "$results_dir/nsys.txt"

cd src/ml-bench/transformer

# eval_mlp.py has no entry point for a single batch size, so run only its
# definitions (everything before it starts deleting and rebuilding binaries)
# and call its own genFiles for this batch, redirected to build/prof.
# It also writes the split-k values each binary must be run with.
in_container python3 - "$batch" <<'PY'
import os
import sys

batch = int(sys.argv[1])
sys.argv = ["eval_mlp.py", "mlp", "gpt3", "a100"]
source = open("eval_mlp.py").read()
marker = "\ndeleteFiles(policies"
assert marker in source, "eval_mlp.py no longer has the expected layout"
ns = {}
exec(compile(source[:source.index(marker)], "eval_mlp.py", "exec"), ns)

os.makedirs("build/prof", exist_ok=True)
ns["buildDir"] = lambda f: "build/prof/" + f
tiles = ns["tiles"]
caseTiles = tiles[4096] if batch > 2048 else tiles[batch]
with open("build/prof/split_ks.txt", "w") as out:
  for policy in ["baseline", "rowsync", "tilesync"]:
    ns["genFiles"](caseTiles, policy, "mlp")
    k1, k2 = caseTiles[policy]["split_ks"]
    out.write(f"{policy} {k1} {k2}\n")
PY

targets=""
for policy in $policies; do
  cp "build/prof/mlp-eval-${policy}.cu" "$results_dir/"
  targets="$targets build/prof/mlp-eval-${policy}"
done
cp build/prof/split_ks.txt "$results_dir/"

# -B because the Makefile does not track the CuSync headers as dependencies.
in_container make -B -j3 BUILD=build/prof "$arch_flags" $targets \
  > "$results_dir/build.log" 2>&1 || {
  echo "Build failed; see $results_dir/build.log" >&2
  exit 1
}

# Prints the binary's own "Average time" line, or "failed" if it has none.
average_time() {
  sed -n 's/^Average time \([0-9.]*\) microseconds$/\1/p' "$1" | grep . || echo failed
}

echo "batch $batch, average time per iteration in microseconds" > "$results_dir/summary.txt"
for policy in $policies; do
  read -r _ split_k1 split_k2 < <(grep "^${policy} " build/prof/split_ks.txt)
  run_policy=cusync
  [ "$policy" = baseline ] && run_policy=baseline
  args="--model gpt3 --batch $batch --check false --split-k1 $split_k1 --split-k2 $split_k2 --policy $run_policy"

  srun --ntasks=1 apptainer exec --nv --bind "$binds" --pwd "$PWD" "$SIF" \
    "build/prof/mlp-eval-${policy}" $args > "$results_dir/${policy}-plain.log" 2>&1 || true

  # CUDA tracing only: CPU sampling needs perf access the compute nodes do not
  # grant, and it is not needed to see kernel timing.
  srun --ntasks=1 apptainer exec --nv --bind "$binds" --pwd "$PWD" "$SIF" \
    "$nsys" profile --trace=cuda --sample=none --cpuctxsw=none --force-overwrite=true \
    --output "$results_dir/${policy}" \
    "build/prof/mlp-eval-${policy}" $args > "$results_dir/${policy}-nsys.log" 2>&1 || true

  test -f "$results_dir/${policy}.nsys-rep" \
    || echo "nsys wrote no report for $policy; see $results_dir/${policy}-nsys.log" >&2

  echo "$policy: plain $(average_time "$results_dir/${policy}-plain.log")," \
    "under nsys $(average_time "$results_dir/${policy}-nsys.log")" | tee -a "$results_dir/summary.txt"
done

echo "Results: $results_dir"
