# Technical Learnings

Verified by measurement. Complements `docs/15-simd-fortran.md`
(detailed SIMD analysis) with operational findings.

## Q4_0 dot product: 3 paths, measured

On h262-4 EPYC 7402, nvfortran 26.3 -tp=zen2, one K2.6 expert
(ffn_down_exps 2048×7168, 7.87 MB Q4_0, shard 00002):

| Path | us/expert | GB/s | Speedup | 8 experts |
|------|----------|------|---------|-----------|
| F32 baseline (q4_0 × f32 activation) | 3870 | 2.1 | 1.0x | 31 ms |
| Int accum Fortran (q4_0 × q8_0, hw fp16) | 2120 | 3.9 | 1.83x | 17 ms |
| ASM vpmaddubsw (quant_avx2.S) | 856 | 9.6 | 4.5x | 6.9 ms |
| Theoretical DRAM floor (1 core) | 520 | 15 | 7.4x | 4.2 ms |

ASM reaches 64% of single-core DRAM floor.

Measured DRAM BW per socket: 91 GB/s STREAM triad, ~60 GB/s read-only.
All 8 DDR4-3200 channels populated (8 × 16 GB = 128 GB/socket).
Doc originally said "150 GB/s practical" — wrong; 91 GB/s is the real
number (44% of 204 GB/s theoretical, typical EPYC Rome NPS1).
SwiGLU kernel achieves 53 GB/s read = 88% of STREAM read BW.
Remaining 12%: Q4_0 18-byte stride + OMP fork/join + serial quantize.
THP already always-on; madvise has no effect. Hugepages not a lever.

## The algorithmic change is the first lever

Switching from F32 to Q8_0 activation + integer accumulation:
- Pre-quantize activation to Q8_0 (int8 + scale per 32-element block).
- Accumulate in integer(int32), scale 1x/block instead of 1x/element.
- Use `fp16_to_f32_row` (vcvtph2ps hardware) to batch-decode Q4_0
  scales — removes the `fp16_to_real32_bits` software bottleneck.

Without hw FP16 helper: 1.2x. With: 1.83x. The software FP16 decode
was the real bottleneck in the block loop, not the accumulation.

## nvfortran -mp destroys single-thread performance

With `-mp` (OpenMP): F32 baseline goes from 3.9 ms to **25 ms**
(6.4x slower). OpenMP runtime overhead (thread init, barriers)
destroys single-thread perf even without any `!$omp parallel`
directives.

Rule: do not put `-mp` in global FFLAGS. Reserve for files that do
real multi-threading. `!$omp simd` is not worth the `-mp` cost since
nvfortran already auto-vectorizes without it.

## No compiler auto-generates vpmaddubsw

Tested on three compilers, two languages:
- nvfortran 26.3 (Fortran) → vpmovsxbw + vpmaddwd (16 elem/pass)
- GCC 14 (C, uint8_t × int8_t) → vpmovsxbw + vpmaddwd (16 elem/pass)
- clang 19 (C, uint8_t × int8_t) → vpmovzxbw + vpmaddwd (8 elem/pass)

This is not a Fortran limitation. It is a limitation of all
auto-vectorizers. `vpmaddubsw` requires unsigned × signed with
saturation — no compiler discovers the abs/sign pattern from scalar
code.

nvfortran outperforms clang on this pattern (256-bit vs 128-bit).

## The solution: one ~100-line .S file

`src/quant_avx2.S` contains two functions:
- `q4_0_dot_q8_0_avx2`: full per-row dot product, reads raw Q4_0
  blocks (vcvtph2ps + vpsignb + vpmaddubsw + vpmaddwd + vfmadd).
- `fp16_to_f32_row`: batch decode FP16 scales at stride 18, unblocks
  the Fortran int-accum path.

Assembled by `gcc -c`, links with both gfortran and nvfortran. Zero
C dependency. Fortran calls via `bind(C, name="...")`.

## Numerical convergence across backends

On synthetic data (FP16 scale = 1.0, amplifies error):
- max|f32 - int| = 0.11 (Q8_0 quantization of activation)
- max|int - asm| = 3.8e-6 (same algorithm, different SIMD)

On real K2.6 weights (scale ~0.006):
- max|f32 - int| = 0.013
- max|int - asm| = negligible

int and asm are numerically equivalent. f32 differs because the
activation is not quantized to Q8_0.

## Multi-threaded: the SIMD gap vanishes

Expert compute is memory-bound. On 24 cores/socket (~150 GB/s), both
paths (ASM and Fortran int-accum) saturate DRAM bandwidth and yield
the same throughput. The per-core SIMD gap (vpmovsxbw vs vpmaddubsw)
only matters in single-threaded benchmarks.

## Compilation: two compilers, one ABI

- nvfortran -tp=zen2: prod, CUDA Fortran, best auto-vectorization
- gfortran -march=znver2: fast dev iteration, stricter warnings
- Object files are ABI-compatible (same ELF x86-64 ABI)
- `gcc -c` assembles the .S — compatible with both linkers

## SHMEM 9-PE across 5 nodes: validated

9 PEs (1 engine on gpu-5 + 8 workers on h262-1..4) works with:
```
oshrun -np 9 \
  --host 10.10.10.75:1,10.10.10.71:2,10.10.10.72:2,10.10.10.73:2,10.10.10.74:2 \
  --bind-to socket --map-by :OVERSUBSCRIBE \
  build/bench_shmem
```

Performance at 9 PEs: 28 KiB in 6.6 us (4.3 GB/s). Same as 2-PE.

**Do NOT use `--map-by ppr:1:socket`** — crashes with
`memheap_base_segment_setup() Failed` because gpu-5 has only 1 socket
but ppr:1:socket expects ≥2 sockets on every node.

## SHMEM dispatch: quiet per-layer limits pipelining

The 3a protocol calls `shmem_quiet()` per layer on each worker to
guarantee flag visibility. This costs ~1 us/layer (negligible vs
2-7 ms expert compute). However, it forces strict layer sequencing:
the engine cannot dispatch layer N+1 before ALL workers complete
layer N.

If pipelining is ever needed (overlap dispatch N+1 with compute N),
the signaling must change: either use shmem_wait_until (OpenSHMEM 1.5)
or replace quiet with a lighter fence + atomic counter scheme.
Not a problem until expert compute time drops below ~100 us.

## K2.6 router is SIGMOID, not softmax (verified 2026-05-15)

Cross-referenced against llama.cpp upstream, ktransformers, and SGLang.
All three confirm K2.6 (DeepSeek2/V3 architecture) uses:

1. logits = linear(hidden_states, gate_inp_weight)  [n_tokens, 384]
2. scores = sigmoid(logits)  — NOT softmax
3. scores_for_choice = scores + exp_probs_b  — bias for SELECTION only
4. topk_ids = top-8(scores_for_choice)  — select experts from biased
5. topk_weight = scores.gather(topk_idx)  — from ORIGINAL scores (no bias)
6. topk_weight = topk_weight / (sum(topk_weight) + 1e-20)  — L1 normalize
7. topk_weight = topk_weight * routed_scaling_factor  — from GGUF (2.827)

The exp_probs_b bias affects which experts are selected but NOT the
weights used for combining outputs. This is critical for correctness.

Shared expert output is added AFTER routing scale:
  final = scaled_moe_output + shared_expert_output

## K2.6 group selection is DISABLED (verified 2026-05-15)

GGUF metadata: `expert_group_count=1`, `expert_group_used_count=1`.
This means the group top-k phase (8 groups × 48 experts, top-2/group,
top-4 groups) is SKIPPED. The router simply takes top-8 from all 384
experts directly. Earlier analysis assumed group selection was active
based on DeepSeek-V3 defaults (n_group=8), but K2.6 has n_group=1.

The full K2.6 routing GGUF metadata:
  expert_count=384, expert_used_count=8, expert_group_count=1,
  expert_group_used_count=1, expert_gating_func=2 (sigmoid),
  expert_weights_scale=2.827, expert_weights_norm=1.

Sources: K2.6 GGUF shard 1 metadata, llama.cpp upstream
llama-graph.cpp:build_moe_ffn, ktransformers modeling_deepseek_v3.py.

## Reference projects for correctness validation

Our llama.cpp fork is a hack/prototype — NOT a correctness reference.
Use validated projects for algorithm ground truth:
- llama.cpp upstream (unmodified, mmap on same GGUF = exact weights)
- SGLang, Lucebox DFlash, ktransformers for MoE/MLA patterns
- Infomaniak API (K2.6 BF16, logprobs=true) for argmax validation

The fork is useful for understanding dispatch protocol and architecture
but must not be trusted for numerical correctness. See PLAN.md
"Validation strategy" for the full oracle hierarchy.

## OpenMP + SHMEM on EPYC 7402: OMP_NUM_THREADS=16 optimal

Measured on REAL distributed cluster (9 PEs, 5 nodes, IB FDR), bench_moe_real
phase 2 with HPC-X oshrun. IMPORTANT: the system Debian oshrun does NOT
distribute processes — it launches all PEs locally (see below).

| OMP_NUM_THREADS | ms/layer | Notes |
|:-:|:-:|:--|
| 1 | 13.4 | Single-core |
| 4 | 7.5 | |
| 8 | 6.8 | |
| 12 | 9.0 | Dip (Zen2 CCX scheduling artifact) |
| **16** | **3.8** | **Optimal: DRAM BW saturated** |
| 24 | 3.8 | Same as 16 (BW-limited) |

With 2 workers/node (1 per socket) and 16 OMP threads each: 32 threads
on 48 physical cores per node. DRAM bandwidth (~150 GB/s/socket) saturates
at 16 threads. Adding more threads gives no benefit.

OMP_PLACES=cores recommended to avoid SMT siblings.
OMP_PROC_BIND=false recommended — let OS schedule within socket.

## System oshrun (Debian Open MPI 5.0.7) does NOT distribute

CRITICAL: `/usr/bin/oshrun --host` ignores the hostlist and launches all
PEs on the local node. Verified with `hostname` output: all 9 PEs show
h262-4 regardless of --host arguments. The PRRTE 3.0.8 on Debian 13 does
not resolve IB IPs to remote SSH launches.

Fix: use HPC-X oshrun:
```
export PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/comm_libs/12.9/hpcx/hpcx-2.25.1/ompi/bin:$PATH
export LD_LIBRARY_PATH=...hpcx.../ompi/lib:$LD_LIBRARY_PATH
```

All previous "9-PE cluster" benchmarks done with system oshrun were
actually LOCAL (9 PEs on h262-4). Results invalidated. The protocol
overhead bench (bench_moe 104 us/layer) was local loopback, not IB.

## HPC-X shmem_fence crashes on Debian 13

HPC-X 2.25.1 UCX (built for RHEL8) triggers "remote access error
vendor_err 0x88" during shmem_fence on Debian 13 with Mellanox Connect-IB.
shmem_quiet works fine. Workaround: replace shmem_fence with shmem_quiet
(stronger ordering, slightly slower but correct). bench_shmem simple
puts work; the crash is specific to fence in the multi-PE dispatch pattern.

## NFS mmap latency and local RAM copy

Expert weights accessed via NFS mmap suffer page fault latency that
dominates over compute time. Fix: copy expert weight regions to local
RAM at startup (`allocate + copy`). ~1 GB per worker, < 1 sec startup.
Same for shared expert Q8_0 on PE 0 (gpu-5, NFS client).

## Shared expert must run after wait+merge

Running OpenMP parallel regions on PE 0 while workers RDMA-put responses
blocks UCX progress on PE 0. Workers' puts stall until PE 0 exits the
parallel region. Fix: run shared expert AFTER wait+merge, not overlapped.

## CPU kernel optimization dead ends (all tested on real cluster)

Every technique below was tested on the distributed cluster (9 PEs,
5 nodes, IB FDR) with OMP=16. None improved the baseline 3.8 ms/layer.

| Technique | Result | Why it failed |
|-----------|--------|---------------|
| 4-accumulator FMA unrolling | +47% slower | FMA latency already hidden by AVX2 loop body (~15 instr between FMAs); unrolling only bloats I-cache |
| Q8_0 expert weights | +16% slower on cluster | 1.89× more data saturates already-full DRAM BW; faster locally because 1 socket not saturated |
| Gate+up+down packed per expert | +36% slower | Wider stride between experts hurts prefetcher; separate tensors have tighter per-tensor sequential access |
| schedule(dynamic,64) | +33% slower | Atomic counter overhead without benefit (all rows same size = perfectly balanced) |
| schedule(guided) | +28% slower | Same as dynamic — overhead without benefit |
| schedule(runtime) dispatch | +23% overhead | Runtime OMP_SCHEDULE lookup adds latency even with static |
| Multi-row 2x GEMV (new ASM) | -0.3% (noise) | Activation (7 KB Q8_0) fits in L1; re-loading from L1 costs ~4 cycles — negligible vs DRAM weight reads |
| madvise(MADV_HUGEPAGE) | No effect | THP already always-on (sysfs: always) |
| gpu-5 as 9th worker | Unstable (3-78 ms) | 2 SHMEM PEs on 1 socket → UCX progress contention on shared NIC |

The kernel reaches 88% of measured STREAM read BW (53 vs 60 GB/s).
The 12% gap is: Q4_0 18-byte stride (84% cache-line util) + OMP
fork/join (60 us × 2) + serial Q8_0 quantize (15 us). Incompressible
without weight repacking (ggml's block_q4_0x4, ~3000 lines).

Two micro-optimizations NOT yet tested (identified but deferred):

1. Merge to 1 fork/join: integrate Q8_0 quantize into the first
   parallel region. Each thread quantizes its rows after SiLU.
   Saves ~30 us (~4%) by eliminating 1 of 2 fork/join barriers.

2. Q4_0 weight repack (block_q4_0x4): separate scales from nibbles,
   align 4 blocks' nibbles to 64-byte cache lines. Eliminates 18-byte
   stride overhead (~7%). Reference: ggml repack.cpp:2742-3478.
   Requires new ASM kernel + repack at startup.

The real remaining lever is BIOS tuning: APBDIS + NPS4 + DF C-states
could increase STREAM from 91 to 140-160 GB/s (+50-75%), bringing
layer time from 3.8 to ~2.5-3.0 ms without code changes.
See README.bios.md.

## K2.6 errata vs docs

- n_ff_shexp = 2048 (not 18432). Verified from ffn_gate_shexp dims
  in shard 3. Doc 02 had the K2.5 value. Layer 0 dense FFN is 18432
  but the shared expert on MoE layers is 2048 (same as routed).
- Shared expert weights are Q8_0 (gate_shexp, up_shexp, down_shexp).
  Routed expert weights are Q4_0 (gate_exps, up_exps, down_exps).

## Process: always micro-bench before committing optimizations

The Q4_0 repack was committed (874b1c3) then reverted (9e26bfe)
because it was coded and committed before benchmarking. A 30-minute
bench_dot run on real weights would have shown zero benefit before
writing 190 lines of ASM + Fortran.

Rule: for any performance optimization, run the micro-benchmark on
real data FIRST. Only write the code if the measurement confirms the
hypothesis. The fork/join merge followed this correctly (measured on
cluster immediately after implementation). The repack did not.

## Q4_0 weight repack: tested and rejected

Tested three repack approaches on real K2.6 expert weights (bench_dot,
single-core nvfortran, h262-4 EPYC 7402):

| Approach | Down (2048×7168) | Gate (7168×2048) | vs original |
|----------|-----------------|-----------------|-------------|
| Original ASM (stride 18) | 834-837 us, 9.9 GB/s | 813-816 us, 10.1 GB/s | baseline |
| Per-row repack (stride 16) | 842 us, 9.8 GB/s | 832 us, 9.9 GB/s | 0.98-0.99x |
| Multi-row dot4 (4 rows) | 867 us, 9.5 GB/s | 793 us, 10.4 GB/s | 0.96-1.03x |

All results are bit-exact (|original - repack| = 0.0). All within noise.

The 18-byte Q4_0 stride is NOT a bottleneck. Zen2's hardware prefetcher
handles sequential stride-18 access as well as stride-16. Separating
scales from nibbles per-row gives zero benefit.

Multi-row (4 rows sharing activation loads) also gives zero benefit
because the activation (7 KB Q8_0) fits in L1 — reloading from L1
costs ~1 cycle per block, negligible vs DRAM weight reads.

The kernel at ~10 GB/s single-core (64% of DRAM floor) is limited by
DRAM access latency, not instruction count or cache-line utilization.
No kernel-level optimization will help without BIOS tuning (APBDIS,
NPS4, DF C-states) or a fundamentally different access pattern (GEMM
for batch > 1, which amortizes weight loads across B tokens).

For batch > 1 (DFlash verify, multi-user), the correct optimization
is GEMM (B activations × weight), not wider GEMV (1 activation × N
rows). GEMM loads weights once for B tokens; GEMV loads them B times
regardless of row grouping.
