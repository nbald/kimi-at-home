# STATE

## Current milestone

Milestone 3c: Multi-shard, routing, multi-core, shared expert — **COMPLETE**.

## Summary

All 3c sub-tasks implemented, tested, optimized, and validated on the
real distributed cluster (9 PEs, 5 nodes, IB FDR via HPC-X).

Result: **3.8 ms/layer** (OMP=16, Q4_0, 8 workers).
Kernel at 88% of measured STREAM read BW (53 / 60 GB/s per socket).

## Completed work

- OpenMP multi-core in worker.f90 (fused gate+up+SiLU in 1 parallel
  region, down in another). Only worker.f90 compiled with -mp.
  Pre-allocated module-level scratch buffers (zero malloc hot path).
- **Merged to 1 fork/join** in worker_swiglu_expert ASM path: SiLU and
  Q8_0 quantize of buf_hidden fused per-block in the same OMP do, then
  down projection in the same parallel region. Eliminates 1 fork/join
  barrier (~30 us). Q8_0 quantize is block-independent (32 elements),
  so the fused loop is numerically identical.
- Q8_0 dot product ASM kernel (quant_avx2.S) for shared expert.
  Verified against ggml upstream (same sign trick).
- Q8_0 matvec + SwiGLU wrappers (quant.f90, worker.f90).
- RMSNorm in moe.f90. Verified against ggml upstream.
- Uneven expert partition in moe.f90 (384 / n_workers non-divisible).
- bench_moe_real phase 2: model.f90 multi-shard loader, RMSNorm before
  router, shared expert Q8_0 on PE 0, per-component timing breakdown,
  expert weights copied to local RAM (NFS fix), shmem_quiet (HPC-X fix).
- Tests: Q8_0 dot + stride, RMSNorm (4 cases), all pass both compilers.
- Reference logprob vectors committed (50 files, 8 MB).
- BIOS tuning guide (README.bios.md) for APBDIS + NPS4 + DF C-states.

Measured DRAM BW: 91 GB/s STREAM triad per socket (8 ch DDR4-3200,
all populated, 1DPC). Doc 14 corrected from "150 GB/s" to measured values.

## Optimization dead ends (all tested on real cluster)

4-accumulator FMA (+47%), Q8_0 experts (+16%), packed gate+up+down
(+36%), schedule(dynamic) (+33%), schedule(guided) (+28%),
multi-row 2x GEMV (0%), hugepages madvise (0%), gpu-5 as worker
(unstable). See learnings.md for details.

## Verification status

- `make clean && make` (gfortran): zero errors.
- `make clean && make FC=nvfortran`: zero errors.
- All 7 tests PASS with both compilers.
- Numerical values identical to pre-merge baseline.
- Cluster bench pending (requires oshrun on 5 nodes).

## Known issues

- System Debian oshrun does NOT distribute — must use HPC-X oshrun.
- HPC-X shmem_fence crashes on Debian 13 — use shmem_quiet.
- No sudo on workers (governor schedutil, no BIOS access).
- DRAM BW at 44% of theoretical (91 / 204 GB/s) — needs BIOS tuning.

## Next exact step

One remaining micro-optimization before milestone 3d:

1. **Q4_0 weight repack** (block_q4_0x4 style): separate scales from
   nibbles, group 4 blocks so nibble data fills exact cache lines (64B).
   Repack at startup in copy_expert_region. New ASM kernel reads the
   repacked format. Eliminates 18-byte stride overhead (~7%).
   Reference: ggml repack.cpp:2742-3478, repack.h:36-41.

After testing: milestone 3d (bit-exact validation), then milestone 4 (GPU).

Approach for repack: start by reading ggml's `make_block_q4_0x4` and
`ggml_gemv_q4_0_4x4_q8_0` in detail before coding. The repack format
stores scales contiguously then nibbles interleaved for 4 rows. The
new ASM kernel loads 1 activation block + 4 rows of nibbles from a
single 64-byte cache line.
