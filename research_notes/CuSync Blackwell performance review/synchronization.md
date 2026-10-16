# CuSync synchronization on Blackwell

## How does synchronization affect expected performance?

### Takeaway
The synchronization mechanism can carry forward to Blackwell, but faster GEMM does not imply proportionally faster end-to-end CuSync: global polling, per-tile fences/barriers, a shared scheduling atomic, and launch overhead can occupy a larger fraction of a shortened GEMM. No measured Blackwell numbers were available in this review.

### Cited Findings
- One thread polls a global semaphore, then normally executes a CTA-wide barrier. There is no backoff or timeout. [wait implementation](/Users/root1/cusync/src/include/cusync/cusync_device_defs.h:33)
- Every producer tile executes a CTA barrier, a system-scope fence, then an atomicAdd or GPU-scope release store; a warp barrier follows. [post implementation](/Users/root1/cusync/src/include/cusync/cusync_device_defs.h:55)
- Every CTA using custom ordering performs atomicAdd on one stage-global counter, loads one dim3 schedule entry, and executes a CTA barrier; the last assignment resets the counter. [tile implementation](/Users/root1/cusync/src/include/cusync/cusync_device_defs.h:77)
- The startup wait kernel is a one-block, one-thread global polling kernel. It gates consumer-stream progress until a producer block reports startup; it does not wait for producer completion. [wait kernel](/Users/root1/cusync/src/cusync.cu:12), [startup flag](/Users/root1/cusync/src/include/cusync/cusync_device_defs.h:78)
- RowSync aggregates producers at tile.x / TileM and requires atomic additions from multiple writers, whereas TileSync can map one producer output tile to one flag. isSync uses tile.z == 1 in RowSync; z is used as an integration marker, so this should not be simplistically called a grid-z bug. [policies](/Users/root1/cusync/src/include/cusync/policies.h:74), [GEMM prologue uses marker 1](/Users/root1/cusync/src/include/cutlass/cusync-cutlass/include/cutlass/gemm/threadblock/cusyncmma_multistage.h:1037)
- Blackwell CC 10.0 supports 64 resident warps/SM and 228 KB shared memory/SM; CC 12.0 supports 48 warps and 128 KB. Both have 64K 32-bit registers/SM and a maximum of 32 blocks/SM. Cluster occupancy must use cudaOccupancyMaxActiveClusters. [NVIDIA Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html#occupancy)
- NVIDIA documents __nanosleep and a backoff example. [CUDA guide](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#nanosleep-function)

### Inferences
- Highest immediate synchronization performance candidates: specialize single-writer flags with NoAtomicAdd; move to an explicit device-scope release/acquire implementation for single-GPU communication; test bounded polling backoff; reduce scheduler atomic traffic with chunked work assignment when dependency order permits.
- Fence elimination must follow a correctness proof. Replace the complete handoff protocol, not merely delete __threadfence_system. A release store/atomic after a CTA-wide producer rendezvous, plus an acquire read and consumer rendezvous, is the intended shape.
- Short polling backoff may reduce L2/issue traffic, but can increase handoff latency and does not release CTA registers/shared memory or cure deadlock.
- Tune producer and consumer shapes jointly for mixed residency. Maximizing isolated-kernel occupancy is insufficient: a consumer CTA stuck in wait still holds its allocations. CC 10.0 and 12.0 require separate tuning.
- For one-writer policies, NoAtomicAdd is already implemented, but should not be enabled for many-writer RowSync. Test flags sharing nearby cache sectors versus padded flags only if profiling reveals contention; padding universally can hurt footprint/locality.
- Native persistent CUTLASS kernels may improve GEMM but monopolize the SMs CuSync needs for consumers. A bounded fused task scheduler can avoid cross-kernel spin dependencies, but is a substantial redesign.

### Gaps
- No GPU execution or resource usage/occupancy report was available, so cannot predict percentage speedup or declare polling a measured bottleneck.
- No proof was found that arbitrary producer/consumer shape combinations maintain sufficient mixed residency.

## Are there correctness or portability risks before Blackwell tuning?

### Takeaway
The ready fast path in wait skips acquire semantics. Scheduling also relies on concurrent-kernel/block progress that CUDA does not generally guarantee; this deserves explicit qualification rather than claiming a demonstrated Blackwell hang.

### Cited Findings
- wait first reads via globalLoad (ld.global.cg), and executes ld.global.acquire.gpu only inside its while loop. If the first read sees completion, there is no acquire load at all. The helpers' inline assembly lacks a "memory" clobber. [wait](/Users/root1/cusync/src/include/cusync/cusync_device_defs.h:40), [helpers](/Users/root1/cusync/src/include/cusync/device-functions.h:15)
- post's NoAtomicAdd path uses st.global.release.gpu. Atomic path relies on a preceding system fence and legacy atomicAdd. [post](/Users/root1/cusync/src/include/cusync/cusync_device_defs.h:59)
- PTX defines acquire/release and causality rules; cache modifiers alone are not a release/acquire pair. [PTX memory consistency model](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#memory-consistency-model)
- CUDA requires ordinary blocks to be executable in arbitrary order or in series. [CUDA execution model](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#thread-hierarchy)
- NVIDIA explicitly warns concurrent-kernel dependencies can deadlock under lazy loading, and recommends eager loading or preloading kernels. [CUDA lazy loading concurrent execution](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#lazy-loading)
- Existing flags document AvoidWaitKernel as appropriate for all stages fitting one wave and AvoidCustomOrder under a wave-based condition. These are comments, not runtime guards. [optimization flags](/Users/root1/cusync/src/include/cusync/cusync.h:55)
- Example launches producer, then a startup wait kernel in consumer stream, then consumer, followed by device synchronization. [example](/Users/root1/cusync/src/examples/twoMatMuls/matrixMul.cu:210)
- kernelExecuted_ is assigned with a plain store rather than explicit release atomic/store, while waitKernel reads it with assembly loads. [flag write](/Users/root1/cusync/src/include/cusync/cusync_device_defs.h:81), [flag read](/Users/root1/cusync/src/cusync.cu:14)
- Iteration is a signed int incremented without bound; wait thresholds and tile flags are uint32_t and cumulative. [iteration](/Users/root1/cusync/src/include/cusync/cusync.h:102), [increment](/Users/root1/cusync/src/include/cusync/cusync.h:212), [threshold](/Users/root1/cusync/src/include/cusync/cusync_device_defs.h:41)

### Inferences
- Treat the absent acquire on ready path as a concrete protocol weakness and fix first. A consumer-side __syncthreads does not establish the missing cross-CTA acquire by itself. Always perform an acquire load, or poll cheaply then acquire-load and revalidate before consuming.
- Inline asm ordering deserves a compiler audit: use cuda::atomic_ref<unsigned, cuda::thread_scope_device> with explicit acquire/release where possible, or appropriate memory clobbers with hand-written PTX; inspect generated code. Do not claim the compiler definitely reordered loads without disassembly.
- Startup gate prevents consumers from running until producer block 0 reaches tile(), which helps intended scheduling, but does not prove future producer blocks can always run after consumers occupy resources. Do not present the gate as a universal deadlock guarantee.
- Eagerly preload every participating kernel before timed concurrent launch. This mitigates the documented lazy-loading hazard, but does not establish arbitrary mixed-residency safety.
- Keep AvoidWaitKernel/AvoidCustomOrder disabled until the actual launch and dependency pattern has been tested on target Blackwell, including MIG/concurrent-workload cases if relevant. Nominal one-wave capacity is not a portable scheduler guarantee.
- Harden epochs: define safe reset/quiescence, guard overflow, and specify that stage state cannot be reused by simultaneous independent invocations. tileCounter reset and cumulative flags assume non-overlapping stage epochs; CPU incrementIter alone is not completion synchronization.
- RowSync tile.z marker and TileSync ignoring z constrain generic batched use; retain semantics in port or explicitly extend policies. This is a usage-contract concern rather than evidence current GEMM benchmark is wrong.
- If redesigning async TMA/tcgen05 epilogues, wait for asynchronous output stores to complete before posting. A normal CTA barrier/release store alone cannot replace the relevant async pipeline completion/fence requirements.

### Gaps
- No Blackwell execution, SASS inspection, memory litmus test, or Compute Sanitizer validation was performed; no measured failure is claimed.
- The complete compiler/hardware proof of system-fence + atomic + barrier transitivity across all CTA producers was not established; changing it should use an explicitly specified protocol.

## What should be measured and changed first?

### Takeaway
Establish correctness and progress before tuning. Then compare CuSync overhead against a sequential native Blackwell baseline and an optimized overlapping baseline on identical math, layout, and shapes.

### Cited Findings
- CuSync GEMM publishes only after its epilogue; serial split-K publishes only from the final partition. [CuSync GEMM epilogue](/Users/root1/cusync/src/include/cutlass/cusync-cutlass/include/cutlass/gemm/kernel/cusyncgemm.h:367)
- Multistage mainloop/prologue explicitly waits before dependent operand fetching; REORDER_TILE_LOADS changes this integration. [mainloop](/Users/root1/cusync/src/include/cutlass/cusync-cutlass/include/cutlass/gemm/threadblock/cusyncmma_multistage.h:985), [prologue](/Users/root1/cusync/src/include/cutlass/cusync-cutlass/include/cutlass/gemm/threadblock/cusyncmma_multistage.h:1032)
- Blackwell CC 10.0 introduces Cluster Launch Control cancellation/work stealing; this is within a kernel, and is not a drop-in cross-kernel completion semaphore. [CUDA CLC guide](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html#cluster-launch-control)

### Inferences
1. Correct ready-fast-path acquire; modernize handoff helpers; preload kernels; test delayed producer and already-ready producer paths, multi-CTA writes, many iterations, and uneven edge tiles.
2. Measure sequential kernels versus CuSync with per-tile time, total critical-path time, producer/consumer overlap, resource occupancy, scheduler atomic traffic, and flag polling traffic. Use Nsight Systems for launch/overlap and Nsight Compute for resource and memory stalls; avoid interpreting profiler-induced serialization as normal behavior.
3. Sweep tile M/N/K and stages jointly, report producer and consumer resident CTA resource allocations, and test tiny/medium/large grids. Include shapes just above residency-wave boundaries.
4. Run ablations for atomicAdd vs single-writer release flag, system vs device-scope protocol, polling backoff, custom scheduling, and reordered independent-input prefetch.
5. Consider cluster/fused shared-memory pipelines or bounded task scheduling only after native GEMM integration and low-level fixes. CLC can inform a work queue redesign but cannot magically preserve an arbitrary predetermined dependency order or coordinate separate kernels.

### Gaps
- Hardware SKU, toolkit, workload shapes, precision, and target latency/throughput remain necessary to produce concrete launch configurations or expected gain percentages.

