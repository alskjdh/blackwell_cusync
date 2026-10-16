# Official Blackwell architecture guidance for CuSync

## Which Blackwell GPU and build target?

### Takeaway
Treat SM100 datacenter Blackwell and SM120 RTX Blackwell as separate optimization targets. Compatibility builds do not automatically gain the new native GEMM pipeline.

### Cited Findings
- NVIDIA lists B200/GB200 as compute capability 10.0, B300/GB300 as 10.3, RTX 50 and RTX PRO Blackwell including Server Edition as 12.0, and DGX Spark as 12.1. Product names alone are insufficient to choose the backend. — [GPU capability table](https://developer.nvidia.com/cuda/gpus)
- Old cubins are compatible within a major compute capability, not across majors. Ordinary PTX can JIT forward; architecture conditional PTX such as compute_90a cannot run on Blackwell. CUDA 12.8 supports native SM100 compilation. CUDA_FORCE_PTX_JIT=1 tests whether a binary contains a usable PTX route; unset it afterwards. — [Compatibility guide](https://docs.nvidia.com/cuda/blackwell-compatibility-guide/index.html)
- CUTLASS advises 100a for native SM100 architecture conditional features and explicitly says those kernels are incompatible with RTX SM120. Current docs identify CUTLASS 4.8.0, September 2026. — [CUTLASS overview](https://docs.nvidia.com/cutlass/latest/overview.html)

### Inferences
- Rebuild the present compatibility kernel with CUDA 12.8+ and architecture appropriate to the actual GPU; retain an ordinary PTX fallback where supported. Do not claim merely passing sm_100a into nvcc converts an old CUTLASS MMA kernel into tcgen05.
- Native SM100 and SM120 GEMM migrations should be separate dispatch paths; add SM103/SM121 if those are the actual devices.

### Gaps
- No access to the user's target GPU/driver/toolkit or benchmark data; architecture-specific speedup percentages cannot be established.

## Which native GEMM and resource optimizations matter?

### Takeaway
Use current CUTLASS collectives as the starting point, while optimizing CuSync's overlap at the pipeline level rather than maximizing each isolated GEMM.

### Cited Findings
- SM100 has 64 resident warps/SM, SM120 has 48; both have 64K 32-bit registers/SM and at most 32 blocks/SM. Shared memory is 228KB/SM and 227KB/block on SM100 versus 128KB/SM and 99KB/block on SM120. For clusters NVIDIA recommends cudaOccupancyMaxActiveClusters. B200 can opt into a nonportable 16-block cluster; larger clusters can lower active block counts. GB200 L2 is 126MB. — [Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html)
- SM100 tcgen05 supports FP16/BF16/TF32 and narrow floating formats, with 1SM/2SM policies. SM120 narrow-format kernels use mma.sync, require TN layout in the documented narrow GEMM backend, have cluster shape 1x1x1 without multicast, and offer pingpong/cooperative schedules. — [CUTLASS native Blackwell GEMMs](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/blackwell_functionality.html)
- NVIDIA's tutorial sequence covers tcgen05 alone, TMA, multicast TMA, 2SM MMA, and TMA epilogue; it uses TMEM allocation and cluster launch support. — [NVIDIA CUTLASS tutorial](https://github.com/NVIDIA/cutlass/blob/main/examples/cute/tutorial/blackwell/03_mma_tma_multicast_sm100.cu)
- CUTLASS's release notes describe CLC dynamic persistent GEMM schedulers and stream-K, alongside recent fixes involving SM120 CLC fences and PDL. — [CUTLASS changelog](https://docs.nvidia.com/cutlass/latest/CHANGELOG.html)

### Inferences
- Start with a current standalone FP16/BF16 native backend, benchmark against cuBLASLt/current CUTLASS, then attach tile-level CuSync hooks after epilogue completion. Avoid porting every old iterator/header at once.
- Compare 1SM versus 2SM, cluster sizes, tile sizes, stages and schedule choices using end-to-end producer+consumer time. Large shared memory/TMEM footprints and persistent kernels may suppress the overlap that CuSync needs even when standalone GEMM is fastest.
- Larger L2 can improve producer-output/consumer-input locality; benefit depends on intermediate footprint and tile order. Polling itself also competes for cache and memory traffic.
- FP8/NVFP4 are optional later precision changes, requiring scale metadata, conversion overhead and accuracy testing; they are not transparent substitutions for half precision.

### Gaps
- TMEM is a separate resource requiring allocation/completion handling; do not assume a simple SM shared-memory occupancy calculation proves two kernels can coexist. No empirical coexistence measurements are available here.

## How should synchronization and scheduling evolve?

### Takeaway
Preserve explicit data publication and logical tile identity when adding Blackwell async operations or persistent scheduling. Hardware launch features supplement CuSync, not replace its tile-level dependency graph.

### Cited Findings
- PTX distinguishes acquire/release from volatile; volatile corresponds to relaxed system-scope semantics. GPU scope covers threads in different host-launched kernel grids on the same GPU. — [PTX memory consistency model](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- tcgen05 shared-memory access uses the asynchronous proxy; accesses across generic/async proxies require the corresponding proxy fence. TMEM allocation can block. — [PTX ISA 8.8](https://docs.nvidia.com/cuda/pdf/ptx_isa_8.8.pdf)
- CUTLASS exposes tcgen05 fences before/after thread synchronization, including flag-store synchronization points. — [CUTLASS primitives](https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/primitives.html)
- Programmatic Dependent Launch is available from CC9.0, launches dependent kernels early in the same stream, and requires cudaGridDependencySynchronize or another protocol to verify producer data visibility. It offers opportunistic concurrency; relying on concurrent execution can deadlock. GridDependencySynchronize waits for primary completion and global visibility. — [PDL guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/programmatic-dependent-launch.html)
- CLC is introduced at CC10.0 and steals work by cancelling unstarted blocks or clusters. Applications consume the cancelled block index; a new cancellation after observing failure is undefined. — [CLC guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cluster-launch-control.html)
- Even disjoint SM partitions through green contexts do not guarantee kernel concurrency or forward progress. — [CUDA execution contexts](https://docs.nvidia.com/cuda/archive/13.1.2/cuda-runtime-api/group__CUDART__EXECUTION__CONTEXT.html)

### Inferences
- Local inspection: src/include/cusync/device-functions.h uses ld.global.acquire.gpu in globalVolatileLoad, but globalLoad uses ld.global.cg. cusync_device_defs.h::wait starts with globalLoad and skips acquire if the first read is already ready. Audit this fast path and inline-assembly compiler memory ordering; prefer cuda::atomic_ref with device-scope release/acquire and CTA barriers if applicable.
- Local inspection: post has CTA barrier, system fence and atomicAdd, or a GPU release store for NoAtomicAdd. For same-GPU data publication, a device-scope protocol can potentially remove unnecessary system-fence overhead, but only after proving visibility of all CTA writers and preserving row-policy fan-in semantics.
- When porting TMA epilogues, publish a tile only after output stores have completed to the required visibility point; __syncthreads alone does not complete every asynchronous copy or tensor operation.
- A persistent CTA handles many logical tiles. Hooks must wait/post for the logical scheduler tile, not just blockIdx or the first tile. Two-SM collaboration changes readiness units and barrier scope.
- CLC replaces/augments work distribution, not dependency checking. CLC work stealing can violate CuSync's carefully selected producer-consumer tile order; evaluate readiness-aware ordering first.
- PDL is a useful comparison for preamble/tail overlap and CUDA Graphs reduce repeated launch costs. Neither creates a per-tile semaphore equivalent. Keep a serialized fallback and avoid a producer requiring a waiting consumer to make progress.

### Gaps
- A formal proof or GPU stress test of present semaphore fast path, cross-CTA scheduling and publication ordering was not performed. These are audit findings, not demonstrated Blackwell failures.
