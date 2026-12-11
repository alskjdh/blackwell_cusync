# MLP GEMM comparison

All three backends compute `Y = GELU(X * W1) * W2` using row-major FP32
matrices, identical deterministic inputs, and the same separate GELU kernel.

| File | Purpose |
| --- | --- |
| `mlp.cu` | Naive kernels, shared GELU, CPU reference, validation, warmup, timing |
| `mlp_common.h` | Shared shape and GELU declaration |
| `mlp_cublas.h`, `mlp_cublas.cu` | cuBLAS resource owner and backend |
| `mlp_cutlass.h`, `mlp_cutlass.cu` | CUTLASS setup and backend |

## Build on the GPU server

Point `CUTLASS_DIR` at a complete CUTLASS source tree. The implementation was
checked against the classic `gemm::device::Gemm` API in this repository's
`src/include/cutlass/nvidia-cutlass` tree. No CUTLASS utility headers are needed.
For a checkout at `~/cusync`:

```bash
cd ~/cusync/mlp_benchmark
export CUTLASS_DIR="$HOME/cusync/src/include/cutlass/nvidia-cutlass"

nvcc -O3 -std=c++17 -arch=native \
  -I"$CUTLASS_DIR/include" \
  mlp.cu mlp_cublas.cu mlp_cutlass.cu \
  -lcublas -o mlp
```

If your benchmark is at `~/mlp_benchmark`, change only the `cd` path. If CUTLASS
is at `~/cutlass`, set `CUTLASS_DIR="$HOME/cutlass"`. Check the path with:

```bash
test -f "$CUTLASS_DIR/include/cutlass/gemm/device/gemm.h" && echo "CUTLASS headers found"
```

`-arch=native` targets the GPU visible on the compilation host. Build on GB10
with a CUDA toolkit supporting that GPU. The CUTLASS `Sm50` template tag selects
a portable SIMT implementation; it does not override nvcc's GPU target or ask
you to compile an sm_50 binary.

## Run

```bash
./mlp custom
./mlp cublas
./mlp cutlass
```

Each run validates against the CPU reference before timing. Default dimensions
are M=128, H=256, F=512. There are 10 warmups and 100 measured forward passes.
Allocations, transfers, backend setup and correctness checks are outside timing.
Report speedups from unprofiled runs and repeat runs to assess variability.

The CUTLASS baseline uses FP32 scalar FMA, a 64x64x8 CTA tile, a 32x32x8 warp
tile, two pipeline stages, scalar alignment, and no split-K. Both GEMM operators
are initialized once before validation/warmup; each forward only launches the
two GEMMs and the shared GELU. Row-major layouts are explicit, so no cuBLAS-style
operand swap is needed. This is a starting configuration, not autotuned and not
a Blackwell Tensor Core/FP4 kernel. A slower result than cuBLAS is possible.

For a bounds/layout check, temporarily change `const Shape s;` in `mlp.cu` to
`const Shape s{129, 257, 513};`, rebuild, and validate all three backends. Restore
the default shape before comparing with earlier measurements. Change the CTA
and warp tile types in `mlp_cutlass.cu` only together with their compatibility
constraints; retain the FP32 numerical mode during initial tile experiments.

## Validation status

Source/API checks were performed locally. CUDA compilation, GPU correctness,
and performance are not yet verified: the local editing machine has no nvcc
or NVIDIA GPU. Run all three backends on GB10 and require zero mismatches.
