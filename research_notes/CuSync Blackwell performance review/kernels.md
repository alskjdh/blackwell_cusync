# Benchmark kernels, CUTLASS integration, builds and measurement

## Will the current kernels exploit Blackwell?

### Takeaway
The current compute kernels implement Volta/Ampere Tensor Core pipelines, not native Blackwell pipelines. Existing PTX can provide a compatibility route, but meaningful Blackwell optimization requires a new CUTLASS collective integration and retuning rather than just changing an architecture tag.

### Cited Findings
- Vendored CUTLASS declares version 3.1.0. — [CMakeLists.txt](/Users/root1/cusync/src/include/cutlass/nvidia-cutlass/CMakeLists.txt:43)
- Transformer build emits compute_70 and compute_80 PTX plus their cubins. Root test build emits only sm_70/sm_80 cubins. — [Transformer Makefile](/Users/root1/cusync/src/ml-bench/transformer/Makefile:3); [common.mk](/Users/root1/cusync/common.mk:1)
- `mlp.cu` selects Sm70/Sm80 by equality checks on `__CUDA_ARCH_LIST__` and errors for anything else. This also conflicts with the checked-in multi-target command because that macro is a list of virtual targets; verify by building, do not assert observed compilation failure without CUDA. — [mlp.cu](/Users/root1/cusync/src/ml-bench/transformer/mlp.cu:65)
- Default MLP uses FP16 inputs/output, FP32 accumulators, half epilogue compute and 256x128x32 CTA tiles, 64x64x32 warp tiles, five stages. — [mlp.cu](/Users/root1/cusync/src/ml-bench/transformer/mlp.cu:46); [types](/Users/root1/cusync/src/ml-bench/transformer/mlp.cu:121)
- Custom multistage implementation explicitly identifies minimum Sm80 and uses cp.async operations, not tcgen05/TMEM. — [cusyncmma_multistage.h](/Users/root1/cusync/src/include/cutlass/cusync-cutlass/include/cutlass/gemm/threadblock/cusyncmma_multistage.h:125); [loads](/Users/root1/cusync/src/include/cutlass/cusync-cutlass/include/cutlass/gemm/threadblock/cusyncmma_multistage.h:311)
- Native SM100 CUTLASS uses tcgen05 MMA, TMA schedules and supports FP16/BF16 as well as narrow types; SM120 has separate policies. — [NVIDIA CUTLASS Blackwell functionality](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)
- Cubins do not cross major compute capability; generic PTX is forward compatible. CUDA_FORCE_PTX_JIT=1 checks embedded PTX compatibility. CUDA 12.8 can generate native SM100; architecture-specific 100a PTX is not generally forward/backward compatible. — [NVIDIA compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html)

### Inferences
- Blackwell likely improves absolute latency for compatible legacy kernels, but these kernels cannot be assumed to reach native Blackwell GEMM throughput. No numeric speedup can be justified from source alone.
- Fix build selection first. Use an explicit host-visible kernel-family macro/tag so selecting legacy Sm80 fallback does not depend on the nvcc list macro. Build one known fallback target plus PTX, then a distinct native Blackwell kernel family.
- Port producer publication after the Blackwell epilogue/global store completion; port consumer waits before issuing dependent TMA loads. Restrict waits to the producer warp and communicate readiness through the collective pipeline, avoiding blocking unrelated MMA warps.
- Start with a 1-SM native FP16 kernel and existing semantic synchronization; evaluate 2-SM/cluster kernels only after validating readiness granularity and resident-resource requirements. Changing the template tag to Sm100 in the legacy class does not redesign the pipeline.

### Gaps
- No CUDA GPU performance measurement available in this macOS workspace; actual compilation and latency were not tested.
- Exact GPU model is unspecified; SM100 B200, SM103 B300 and SM120 RTX require distinct choices.

## Are the current benchmarks reliable for Blackwell decisions?

### Takeaway
The MLP GPU timing is more suitable than the attention benchmark, but neither supports a trustworthy Blackwell performance claim unchanged. Attention comparison includes different host synchronization overhead; LLaMA paths omit the required activation computation.

### Cited Findings
- Attention baseline uses CPU wall clock and synchronizes after each of four GEMMs; CuSync launches four then performs only one final device synchronization. — [baseline](/Users/root1/cusync/src/ml-bench/transformer/attention.cu:642); [CuSync](/Users/root1/cusync/src/ml-bench/transformer/attention.cu:791)
- MLP baseline times same-stream GPU events; CuSync records start on producer stream, end on consumer stream and synchronizes end. The wait kernel is inside the interval. — [baseline](/Users/root1/cusync/src/ml-bench/transformer/mlp.cu:457); [CuSync](/Users/root1/cusync/src/ml-bench/transformer/mlp.cu:687)
- Benchmark initialization/workspaces are before timed loops. Generation increments occur after end timing; counter allocations and memsets are constructor setup. Thus reported latency excludes startup/reset initialization and host generation bookkeeping. — [loop](/Users/root1/cusync/src/ml-bench/transformer/mlp.cu:692); [stage allocation](/Users/root1/cusync/src/include/cusync/cusync.h:129)
- LLaMA baseline SwiGLU launch is commented out and second GEMM consumes `glu`; CuSync activation launch is also commented and second GEMM consumes `xvw1` directly. These paths do not compute the same complete MLP. Reference checker explicitly returns success with 'check not supported in llama'. — [baseline](/Users/root1/cusync/src/ml-bench/transformer/mlp.cu:559); [CuSync](/Users/root1/cusync/src/ml-bench/transformer/mlp.cu:786); [checker](/Users/root1/cusync/src/ml-bench/transformer/mlp.cu:344)
- PyTorch GPT3 benchmark uses plain two matmuls (no GELU), while generated GPT3 CUTLASS applies GELU epilogue. PyTorch LLaMA second GEMM consumes separately initialized `XW1_`. — [PyTorch](/Users/root1/cusync/src/ml-bench/transformer/torch-baselines/torchmlp.py:34); [epilogue](/Users/root1/cusync/src/ml-bench/transformer/mlp.cu:136)
- Evaluation disables checks and sorts 20 reported samples, retaining fastest 90%, biasing averages down and obscuring tail latency. — [parser](/Users/root1/cusync/src/ml-bench/transformer/eval_mlp.py:37); [check flag](/Users/root1/cusync/src/ml-bench/transformer/eval_mlp.py:311); [sample count](/Users/root1/cusync/src/ml-bench/transformer/mlp.cu:954)
- Serial split-K publishes only after final partition; normal producer publishes after epilogue. — [cusyncgemm.h](/Users/root1/cusync/src/include/cutlass/cusync-cutlass/include/cutlass/gemm/kernel/cusyncgemm.h:369)

### Inferences
- Before tuning, restore semantically matched GPT3/LLaMA baseline and CuSync computations and validate random data, partial tiles and split-K modes. Define whether benchmark is intentionally just a GEMM chain or actual model layer.
- Use a serial baseline queued in one stream with no per-GEMM host waits and matched GPU event timing; compare both to CUDA Graph replay and current cuBLASLt/native CUTLASS. Otherwise claimed overlap gains include benchmark artifacts.
- Report median, p95 and untrimmed dispersion after warmup over enough iterations; separate GPU interval, graph replay and end-to-end host latency.
- For native async epilogues publication must await actual final stores, not merely issuance. Preserve final split-K publication semantics and avoid applying nonlinear GELU independently to partial sums.

### Gaps
- Did not prove whether this particular CUTLASS serial split-K GELU operation computes the full mathematically correct fused result; validate before endorsing split-K nonlinear epilogues.

## Which optimization work should be prioritized?

### Takeaway
Correctness and fair benchmarks come first, native GEMM pipeline second, workload-specific synchronization tuning third. Retain a serial dispatch fallback when synchronization and interference exceed the attainable overlap benefit.

### Cited Findings
- Evaluation supports only v100/a100 and draws from static per-shape dictionaries; A100 configurations vary stages and split-K but are not a Blackwell autotuner. — [eval_mlp.py](/Users/root1/cusync/src/ml-bench/transformer/eval_mlp.py:16); [database](/Users/root1/cusync/src/ml-bench/transformer/tile_sizes_db.py:869)
- Runtime calls cudaFuncSetAttribute for dynamic shared memory in each run when storage exceeds 48KiB. — [device cusyncgemm.h](/Users/root1/cusync/src/include/cutlass/cusync-cutlass/include/cutlass/gemm/device/cusyncgemm.h:532)
- Dynamic scheduling calls stage.tile before constructing mainloop and uses custom threadblock swizzle; readiness waits are embedded in consumer mainloop loads. — [kernel](/Users/root1/cusync/src/include/cutlass/cusync-cutlass/include/cutlass/gemm/kernel/cusyncgemm.h:210); [consumer wait](/Users/root1/cusync/src/include/cutlass/cusync-cutlass/include/cutlass/gemm/threadblock/cusyncmma_multistage.h:991)

### Inferences
- Ordered implementation: (1) establish correct build and benchmark; (2) introduce recent CUTLASS Blackwell collective kernel with native FP16/BF16 and a serial control; (3) integrate epilogue completion/publication and consumer TMA readiness; (4) tune CTA/cluster shape, stage count and resource budget jointly across both kernels; (5) tune row/tile readiness granularity, swizzle and split-K; (6) consider calibrated FP8/NVFP4 only with validated scaling and quality.
- Move kernel function attributes to initialization and preallocate reusable state/workspaces; evaluate CUDA Graph replay to reduce launch gaps for short chains.
- Measure standalone producer+consumer times and their serial sum against overlapped chain. Two compute-saturating GEMMs share Tensor Cores; overlap cannot grant both full device throughput. Benefits more plausibly come from filling tail waves, overlap of memory/epilogue work, and consumer starting on ready tiles.
- Sweep small M, large M, unaligned/partial tile shapes and producer-consumer imbalance. Track registers, shared memory, resident CTAs/clusters, Tensor Core activity, memory bandwidth, semaphore wait and atomics with Nsight Compute; use Nsight Systems to confirm actual concurrent intervals.
- Keep native baseline vs native CuSync separate from legacy baseline vs legacy CuSync; otherwise faster GEMM modernization and synchronization benefit cannot be distinguished.

### Gaps
- Specific optimal tile sizes, split-K factors, cluster size and expected speedup require measurements on the named target GPU.
