# 14. Hardware Guide: V100 Volta + EPYC Rome

Detailed optimization guide for the kimi-engine target hardware.

## V100 Volta (SM70) — GPU0 + GPU1

### Specs at a glance

| Spec | V100 16GB (GPU0) | V100 32GB (GPU1) |
|------|-----------------|-----------------|
| SMs | 80 | 80 |
| CUDA cores | 5120 | 5120 |
| Tensor Cores | 640 | 640 |
| FP32 throughput | 15.7 TFLOPS | 15.7 TFLOPS |
| FP16 Tensor Core | 125 TFLOPS | 125 TFLOPS |
| HBM2 bandwidth | 900 GB/s | 900 GB/s |
| VRAM | 16 GB | 32 GB |
| L1/shared per SM | 128 KB configurable | 128 KB configurable |
| L2 cache | 6 MB | 6 MB |
| Max warps/SM | 64 | 64 |
| Max registers/thread | 255 | 255 |
| Register file/SM | 256 KB (64K x 32-bit) | 256 KB |
| PCIe | Gen3 x16 (32 GB/s bidir) | Gen3 x16 |
| Compute capability | 7.0 | 7.0 |

### What to leverage

**1. HBM2 bandwidth (900 GB/s)**
The V100's main advantage for inference is raw memory bandwidth. Decode is
memory-bound (loading weights once per token), and 900 GB/s is excellent.
For our ~8 GiB non-expert model on GPU1, one weight pass takes ~8.9 ms —
this is the theoretical decode floor.

**2. Tensor Cores (FP16, 125 TFLOPS)**
Tensor Cores operate on 4x4 FP16 matrices with FP32 accumulation. For
flash attention and matmuls, Tensor Cores give ~8x over FP32 CUDA cores.
Requirements:
- Matrix dimensions (M, N, K) must be multiples of 8
- Input data in FP16 or BF16 (SM70 does NOT support BF16 natively in
  tensor cores — only FP16. BF16 tensor core support starts at SM80)
- Use WMMA API or cuBLAS with math type CUBLAS_TENSOR_OP_MATH

**3. Unified L1/shared memory (128 KB per SM)**
Configurable between 0-96 KB shared memory. For our attention kernels:
- Use 96 KB shared for flash attention tiles (maximizes tile size)
- For matmul kernels, 64 KB shared is usually sufficient
- Set via cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, ratio)

**4. Independent integer + FP execution**
Volta has dedicated INT32 cores that run in parallel with FP32 cores.
Pointer arithmetic and index calculations are free during FP compute.
This is useful for quantized matmuls where dequantization (integer) and
accumulation (float) can overlap.

**5. Low FMA latency (4 cycles)**
Volta reduced dependent FMA latency from 6 cycles (Pascal) to 4 cycles.
Only 4 warps needed to hide math latency (assuming 4-way ILP per warp).

### What to avoid

**1. BF16 on Tensor Cores — NOT SUPPORTED on SM70**
V100 Tensor Cores only support FP16 input with FP32 accumulation.
BF16 tensor core support was added in SM80 (A100). Use FP16 for all
tensor core paths. BF16 can be used for storage/transport but must be
converted to FP16 before tensor core operations.

**2. INT8/INT4 Tensor Cores — NOT AVAILABLE on SM70**
V100 does not have integer tensor cores. INT8 quantized matmul must use
DP4A instructions on CUDA cores, not tensor cores. This is significantly
slower than A100/H100 INT8 tensor paths.

**3. Mining card Tensor Core throttling**
Some ex-mining V100 cards (CMP 100-210) have HMMA latency stretched
64x (8 -> 512 cycles), reducing tensor core throughput to ~5 TFLOPS.
Verify with a tensor core benchmark before relying on WMMA performance.
Our V100s should not have this issue if they are Tesla/SXM2 variants.

**4. Flash Attention 2 — requires SM80+**
FlashAttention-2 (Dao et al.) requires SM80 or higher. For V100, use
the project's CUDA Fortran/PTX SM70 attention kernels and tune them for
Volta's shared-memory and Tensor Core limits. Do not introduce a ggml or
libllama runtime dependency to recover FA2-style kernels.

**5. PCIe Gen3 bottleneck for GPU-to-GPU transfers**
Our V100s communicate via PCIe Gen3 x16 (not NVLink). Bidirectional
bandwidth is 32 GB/s (~12 GB/s effective unidirectional with overhead).
This limits:
- GPU0 <-> GPU1 transfers: ~12 GB/s (e.g., lm_head projection, feature
  capture). For 28 KiB per transfer, latency is ~2 us. Acceptable.
- Host <-> GPU transfers: ~12 GB/s. KV cache restore from host RAM at
  480 MiB takes ~40 ms. Not a hot path issue.

NVLink V100 would give 300 GB/s bidirectional (6x links), but we don't
have NVLink. The impact is minimal for our use case since GPU0<->GPU1
transfers are small (kilobytes, not megabytes).

**6. warp intrinsics require _sync variants**
Volta's independent thread scheduling means __shfl, __any, __all,
__ballot must be replaced with __shfl_sync, __any_sync, etc. with
explicit thread masks. Code ported from Pascal may have subtle bugs
without this change.

### V100 flash attention strategy

For the MLA attention on GPU1:
- Use CUDA Fortran/PTX kernels specialized for SM70 and Kimi MLA
- Ensure KV cache tensors are FP16 (for tensor core compatibility)
- TQ3_0 KV cache must be dequantized to FP16 before attention
- Tile sizes should be tuned for 96 KB shared memory per SM

For the DFlash draft on GPU0:
- Same CUDA Fortran/PTX attention strategy, smaller dimensions
  (head_dim=128)
- Draft uses F32 (not tensor cores) since the ring buffer is F32

### Shared memory carveout recommendations

| Kernel | Shared mem | L1 cache | Rationale |
|--------|-----------|----------|-----------|
| Flash attention (MLA) | 96 KB | 32 KB | Max tile size for attention |
| Q4_0/Q8_0 dequant matmul | 64 KB | 64 KB | Balance dequant + accumulate |
| RMSNorm | 0 KB | 128 KB | Pure reduction, no shared needed |
| Embedding lookup | 0 KB | 128 KB | Streaming access pattern |

---

## AMD EPYC 7402 Rome (Zen2) — CPU Workers

### Specs at a glance

| Spec | Per socket | Per node (2S, workers) |
|------|-----------|----------------------|
| Cores | 24 | 48 |
| Threads (SMT) | 24 (SMT off on gpu-5) | 48 or 96 |
| Base clock | 2.8 GHz | |
| Boost clock | 3.35 GHz | |
| TDP | 180 W | 360 W |
| L1D cache | 32 KB/core, 8-way, 64B line | |
| L1I cache | 32 KB/core, 8-way, 64B line | |
| L2 cache | 512 KB/core, 8-way, 64B line | |
| L3 cache | 128 MB (8 CCXs x 16 MB), 16-way, 64B line | 256 MB |
| L3 per core | 5.33 MB (16 MB shared by 3 cores) | |
| CCDs active | 4 (out of 8 slots) | 8 total |
| CCXs active | 8 (2 per CCD) | 16 total |
| Cores per CCX | 3 (1 disabled from 4-core design) | |
| Memory channels | 8x DDR4-3200 | 16 |
| Memory BW (theoretical) | ~204 GB/s | ~408 GB/s |
| Memory BW (measured STREAM triad) | ~91 GB/s | ~182 GB/s |
| Memory BW (measured read-only) | ~60 GB/s | ~120 GB/s |
| AVX2 FMA units | 2x 256-bit per core | |
| AVX-512 | NOT SUPPORTED | |
| Architecture | Zen2, 7 nm | |

Note: gpu-5 has the single-socket EPYC 7402P variant (SMT off, 24 logical CPUs).
Workers (h262-*) have the dual-socket EPYC 7402 with SMT on (96 logical CPUs).

### Worker node topology (verified on h262-4, 10.10.10.74)

```
2x EPYC 7402, 48 physical cores, 96 logical (SMT on)

Socket 0 (NUMA node 0):                    Socket 1 (NUMA node 1):
  CPUs 0-23 + 48-71 (SMT siblings)           CPUs 24-47 + 72-95 (SMT siblings)
  126 GiB RAM (8x DDR4-3200)                 126 GiB RAM (8x DDR4-3200)
  128 MB L3 (8 CCXs x 16 MB)                128 MB L3 (8 CCXs x 16 MB)
  IB NIC: Mellanox Connect-IB [HERE]         (no NIC on this socket)

NUMA distances:
       Node 0  Node 1
  0:     10      32      <- 3.2x cross-socket penalty!
  1:     32      10
```

Critical finding: **the InfiniBand NIC is on NUMA node 0 only**. Worker 1
(socket 1) pays a 3.2x NUMA penalty on every OpenSHMEM/UCX network
operation. This adds ~200 ns from socket 1.

Memory imbalance observed: node 0 has 14 GiB free vs node 1 has 50 GiB
free, suggesting expert weights are disproportionately loaded on node 0
(likely first-touch policy from mmap without explicit membind).

### CCD/CCX topology (verified from lscpu on gpu-5)

```
EPYC 7402 (1 socket, 24 cores = 8 CCXs x 3 cores):

  I/O Die (14nm, central)
  +-- CCD 0:  CCX 0 (CPUs 0-2,   16 MB L3)  -- 3 cores, 4th disabled
  |           CCX 1 (CPUs 3-5,   16 MB L3)  -- 3 cores, 4th disabled
  +-- CCD 1:  CCX 2 (CPUs 6-8,   16 MB L3)
  |           CCX 3 (CPUs 9-11,  16 MB L3)
  +-- CCD 2:  CCX 4 (CPUs 12-14, 16 MB L3)
  |           CCX 5 (CPUs 15-17, 16 MB L3)
  +-- CCD 3:  CCX 6 (CPUs 18-20, 16 MB L3)
  |           CCX 7 (CPUs 21-23, 16 MB L3)
  +-- (CCDs 4-7: absent on 24-core SKU)

  Each CCD: 2 CCXs, 6 active cores, 32 MB L3, 2 memory channels
  Memory: 8 channels total, 2 per CCD quadrant
  PCIe: Root complexes on I/O die, 128 PCIe 4.0 lanes
  xGMI: Socket-to-socket interconnect on I/O die
```

The 24-core SKU disables 1 core per CCX (4-core CCX -> 3 active cores)
across all 8 CCXs. This is visible in lscpu: the L1d/L2 cache IDs
skip every 4th entry (e.g., IDs 0,1,2 present, 3 absent; 4,5,6
present, 7 absent).

### What to leverage

**1. Measured memory bandwidth (~91 GB/s STREAM triad per socket)**
All 8 DDR4-3200 channels are populated (8 × 16 GB = 128 GB per socket).
Theoretical BW is 204 GB/s per socket, but measured STREAM triad with
1.5 GB arrays and socket binding is ~91 GB/s (44% efficiency — typical
for EPYC Rome NPS1 without BIOS tuning). Read-only BW is ~60 GB/s.
With 8 workers across 4 nodes (8 sockets), aggregate read BW is ~480 GB/s.
Our Q4_0 SwiGLU kernel achieves 53 GB/s read per socket = 88% of STREAM.

**2. Large L3 cache (128 MB per socket, but fragmented)**
Each CCX has 16 MB L3 shared by only 3 cores (5.33 MB/core effective).
A single K2.6 Q4_0 routed expert (~22 MB) does NOT fit in one CCX's L3 (16 MB) but
DOES fit in one CCD's combined L3 (32 MB across 2 CCXs). The full
socket's 128 MB L3 can cache ~5 complete experts.

However, L3 is NOT a unified 128 MB pool — it is 8 separate 16 MB
slices. Cross-CCX L3 access within a socket costs ~10 ns extra.
Cross-CCD access is slightly worse. For expert compute, the
working set (22 MB) spans 2 CCX L3 domains within the same CCD.

Strategy: pin each worker to a full socket (24 cores) so all CCXs
contribute their L3. For expert compute threads, prefer pinning to
one CCD (6 cores, 32 MB L3) if the expert fits.

```bash
# Worker 0: socket 0, all 24 cores
numactl --cpunodebind=0 --membind=0 ./kimi-worker ...

# Or finer: worker 0 on CCD 0 (cores 0-5, 32 MB L3)
numactl --physcpubind=0-5 --membind=0 ./kimi-worker ...
```

**3. 251 GiB RAM per node**
Plenty for the deployed expert slices. Kimi K2.6 has 384 routed
experts, top-k 8, and 60 MoE layers; the current worker cache stores
the worker's primary experts plus validated replicas rather than every
expert on every node. The default 8-worker placement stores 86 routed
experts per worker cache, about 119 GiB per socket.

With a future Q2_K-style representation, the same placement would reduce
the per-worker cache pressure substantially, but quality impact must be
measured before treating it as a production path.

**4. Dual 256-bit FMA units per core**
Peak FP32 throughput per core: 2 * 8 * 2 (FMA) * 2.8 GHz = 89.6 GFLOPS.
Per socket: 89.6 * 24 = 2150 GFLOPS. This is enough for the actual
matmul compute (which is only 2% of MoE time). The bottleneck is memory
bandwidth and overhead, not FPU throughput.

**5. No AVX2 frequency throttling**
Unlike Intel CPUs, AMD EPYC Rome does NOT have a predefined frequency
reduction for AVX2 workloads. Frequency may drop slightly due to thermal
management, but there is no AVX offset penalty. This means AVX2 matmul
kernels run at full clock speed — a significant advantage over Intel
Skylake/Cascade Lake where AVX-512 causes 10-20% clock reduction.

### What to avoid

**1. Cross-socket memory access (3.2x penalty, verified)**
NUMA distance is 32 (cross-socket) vs 10 (local), measured on h262-4.
This is a 3.2x penalty, worse than the typical 2.3x quoted in docs.
Each worker MUST be pinned to a single socket with local memory.

```bash
# Worker 0: socket 0 (has NIC affinity — preferred for network polling)
numactl --cpunodebind=0 --membind=0 ./kimi-worker ...

# Worker 1: socket 1 (cross-NUMA NIC penalty, but local memory)
numactl --cpunodebind=1 --membind=1 ./kimi-worker ...
```

Never let the OS scheduler migrate a worker between sockets.

**Important**: The IB NIC (Mellanox Connect-IB) is on NUMA node 0 only.
Worker 1 on socket 1 pays +200 ns per OpenSHMEM/UCX network operation
(cross-NUMA NIC access). Mitigations:
- Make worker 0 handle more experts (it has faster network)
- Or: keep network polling on node 0 even for worker 1, with a
  shared-memory handoff to the compute threads on node 1
- Or: accept the penalty (200 ns is small vs 1.1 ms overhead)

Also: use explicit `--membind` to prevent first-touch allocation from
loading all expert weights on node 0. Each worker should mmap its own
experts into its own NUMA node's memory.

**2. Cross-CCX L3 access**
Within a socket, accessing L3 from a different CCX costs ~40 ns extra
(vs ~10 ns local CCX L3). For expert weights that span 22 MB (>16 MB
L3), the data will be distributed across CCXs anyway. But for hot data
(activation buffers, routing tables), pin to one CCX.

**3. SMT for compute-bound work**
SMT (2 threads per core) shares the FPU. For memory-bound quantized
matmuls, SMT provides marginal benefit (~5-10%). For compute-bound work,
it can reduce throughput by 20-30% due to FPU contention. Our expert
matmuls are memory-bound, so SMT is acceptable but not beneficial.

Recommendation: run 1 worker per socket (24 physical cores), not 2
workers per socket (12 cores each). The full 128 MB L3 is shared, and
all 8 memory channels are utilized.

However, if overhead (graph building, protocol decode) is significant
relative to compute, 2 workers per socket with 12 cores each may give
better latency by allowing one worker to decode while another computes.
Benchmark both configurations.

**4. Excessive loop unrolling**
Zen2's micro-op cache is 4K entries. Over-unrolling loops beyond 4-8
iterations can overflow the uop cache and degrade performance. Keep
quantized matmul inner loops tight.

**5. NUMA NPS setting mismatch**
Default is NPS1 (1 NUMA node per socket). For our use case:
- NPS1 is fine for workers pinned to sockets
- NPS2 provides ~5% better bandwidth but doubles NUMA complexity
- NPS4 provides ~13% better bandwidth but quadruples complexity

Recommendation: NPS1 for simplicity. The ~5-13% bandwidth gain from
NPS2/NPS4 is marginal compared to the overhead reduction gains.

### CPU frequency and governor

The schedutil governor (default, no sudo to change) keeps cores at
1.5 GHz when idle and ramps to 2.8-3.35 GHz under load. This is
fine for sustained workloads (STREAM, expert compute) but adds ~1 ms
ramp-up latency for bursty work. No AVX2 frequency throttling on Zen2.

### Compilation flags

```bash
# gfortran fast-dev CPU builds
FFLAGS="-O2 -march=znver2 -mprefer-vector-width=256 -mfma"

# nvfortran production CPU code
FFLAGS="-O2 -tp=zen2"
```

Key flags:
- `-march=znver2` / `-tp=zen2`: enable Zen2-specific instruction selection
- `-mprefer-vector-width=256`: optimal for AVX2 in GCC builds
- `-mfma`: enable fused multiply-add in GCC builds

### Data layout optimization

NOTE: the "22x speedup" below was from a generic BLAS context, NOT from
our Q4_0 expert compute. Our measured SwiGLU kernel achieves 88% of
STREAM read BW. Tested and rejected: contiguous gate+up+down packing
(+36% worse due to wider stride), hugepages (THP already always-on),
Q8_0 conversion (+16% worse on cluster due to BW saturation),
schedule(dynamic/guided) (+28-33% worse), 4-accumulator FMA unrolling
(+47% worse — FMA latency already hidden in AVX2 loop body).

For expert compute with Q4_0 on Zen2:
- Pack expert weights contiguously per expert (gate, up, down together)
  — TESTED: counter-productive, makes it worse
- Align to 64-byte cache lines — already done by allocator
- Prefetch next expert weights while computing current expert
  — TESTED: negligible effect (THP handles this)
- Use madvise(MADV_HUGEPAGE) for weight buffers
  — TESTED: THP is already always-on, madvise has no effect

---

## InfiniBand FDR + OpenSHMEM/UCX

### Specs

| Spec | Value |
|------|-------|
| Bandwidth | 40 Gb/s (5 GB/s) unidirectional |
| Latency (wire) | ~1-2 us |
| Latency (UCX stack) | ~10-50 us |
| Protocol | OpenSHMEM via Open MPI 5.0.7 OSHMEM over UCX |

### NIC NUMA affinity

The InfiniBand HCA must be on the same NUMA node as the worker thread.
Check with:
```bash
cat /sys/class/infiniband/mlx5_0/device/numa_node
```

If the NIC is on NUMA node 0, keep the OSHMEM process and its hot
network polling path on node 0 when possible. Cross-NUMA NIC access adds
~100-200 ns latency per message.

### GPUDirect RDMA (blocked)

GPUDirect RDMA would allow the NIC to read/write GPU memory directly,
bypassing the CPU for GPU<->network transfers. This is blocked on our
setup because nvidia-peermem won't load (needs MOK signing or kernel
rebuild).

Impact: moderate for prefill (weight transfers could go NIC->GPU
directly), negligible for decode (transfers are small, go through host).

If unblocked in the future: ensure GPU and NIC are on the same PCIe
switch for optimal GPUDirect bandwidth.

### OpenSHMEM/UCX optimization for EPYC Rome

From the HPC Advisory Council tuning guide:
- Enable NPS2 to allocate memory locally to NIC's NUMA node
- Set preferred I/O to the PCIe slot with the HCA
- Use `UCX_NET_DEVICES` to pin UCX to the correct NIC port
- Use UCX reliable connected transports when supported by the OpenSHMEM
  stack

---

## PCIe Topology (gpu-5)

```
Socket 0 ─── PCIe Root ─── GPU0 (V100 16GB)
         |               ├── NIC (InfiniBand)
         |               └── other devices
         |
         └── xGMI ─── Socket 1 ─── PCIe Root ─── GPU1 (V100 32GB)
                                                └── other devices
```

Verify actual topology with:
```bash
nvidia-smi topo -m
lstopo --of txt
```

If GPU0 and GPU1 are on different sockets (likely), GPU0<->GPU1 transfers
traverse the xGMI inter-socket link, adding ~200 ns latency. For our
use case (28 KiB transfers for lm_head projection), this adds <5 us
total — negligible.

If the NIC and GPU1 are on different sockets, host staging buffers for
GPU1 transfers should use pinned memory on GPU1's socket to avoid
cross-socket copies.

---

## Summary: hardware-aware design decisions

| Decision | Rationale |
|----------|-----------|
| KV cache on GPU1, not host | 900 GB/s HBM2 vs 12 GB/s PCIe. 750x faster |
| FP16 for tensor core paths | SM70 tensor cores only support FP16, not BF16/INT8 |
| F32 for MoE activations | No BF16/F32 conversion overhead; IB has headroom |
| Workers pinned per socket | Avoid 3.2x cross-socket latency penalty |
| 1 worker per socket | Full 128 MB L3 + 8 memory channels |
| OMP_NUM_THREADS=16 | Saturates DRAM BW; 24 threads no better (measured) |
| Q4_0 not Q8_0 for experts | Q8_0 is 1.89× more data; slower on BW-saturated cluster |
| schedule(static) for OMP | dynamic/guided add overhead without benefit (measured) |
| NPS1 BIOS setting | NPS2/4 may help but requires BIOS access (no sudo) |
| No AVX-512 dependency | EPYC Rome doesn't have it; AVX2 runs at full clock |
| THP always-on | madvise(MADV_HUGEPAGE) has no effect; already enabled |
| Pre-allocate all GPU buffers | Avoid CUDA malloc during inference |
| CUDA Fortran/PTX flash attention (not FA2) | FA2 requires SM80+; runtime stays ggml-free |
| Kernel at 88% of STREAM BW | Remaining 12% gap from Q4_0 stride + OMP overhead |

Sources:
- [Volta Tuning Guide](https://docs.nvidia.com/cuda/volta-tuning-guide/index.html)
- [V100 Architecture Whitepaper](https://images.nvidia.com/content/volta-architecture/pdf/volta-architecture-whitepaper.pdf)
- [CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
- [AMD Zen2 Optimization Guide (Discoverer)](https://docs.discoverer.bg/zen2.html)
- [AMD EPYC 2nd Gen InfiniBand Tuning Guide](https://hpcadvisorycouncil.atlassian.net/wiki/spaces/HPCWORKS/pages/1280442391/AMD+2nd+Gen+EPYC+CPU+Tuning+Guide+for+InfiniBand+HPC)
- [PRACE Best Practice Guide AMD EPYC](https://prace-ri.eu/wp-content/uploads/Best-Practice-Guide_AMD.pdf)
- [SUSE Tuning Guide for EPYC 7002](https://documentation.suse.com/sbp/tuning-performance/pdf/SBP-AMD-EPYC-2-SLES15SP1_en.pdf)
- [Dell AMD Rome HPC Performance](https://www.dell.com/support/kbdoc/en-us/000137696/amd-rome-is-it-for-real-architecture-and-initial-hpc-performance)
- [Microway EPYC Rome Detailed Specs](https://www.microway.com/knowledge-center-articles/detailed-specifications-of-the-amd-epyc-rome-cpus/)
- [EPYC Rome Memory Performance (SPEC)](https://arxiv.org/pdf/2204.03290)
- [NUMA Configuration for EPYC 2nd Gen (Dell)](https://dl.dell.com/manuals/common/dell-emc-dfd-numa-amd-epyc-2ndgen.pdf)
