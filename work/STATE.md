# STATE

## Current milestone

Milestone 3c: Multi-shard, routing, multi-core, shared expert — **COMPLETE**.

## Summary

All 3c sub-tasks implemented, tested, optimized, and validated on the
real distributed cluster (9 PEs, 5 nodes, IB FDR via HPC-X).

Result: **2.77 ms/layer** (OMP=16, Q4_0, 8 workers, single OMP region).
Kernel at 88% of measured STREAM read BW (53 / 60 GB/s per socket).

Breakdown:
  rmsnorm+route:     0.684 ms  (25%)
  dispatch:          0.058 ms  ( 2%)
  wait+merge:        1.483 ms  (53%)
  shared expert:     0.548 ms  (20%)

## Completed work

- 1-fork/join merge in worker_swiglu_expert ASM path: SiLU + Q8_0
  quantize fused per-block in same OMP do, then down projection
  without leaving the parallel region. 3.8 → 2.77 ms/layer (−27%).
  Main gain is cache locality, not just barrier elimination.
- Q4_0 weight repack: tested per-row (stride 16) and multi-row dot4
  (4 rows sharing activation). Both give zero measurable benefit on
  real K2.6 weights. Kernel is DRAM-bound at 10 GB/s single-core;
  prefetcher handles stride-18 fine. See learnings.md.
- OpenMP multi-core, Q8_0 shared expert, RMSNorm, multi-shard loader,
  reference logprob vectors, BIOS tuning guide. See previous state.

## Verification status

- `make clean && make FC=nvfortran`: zero errors.
- All 7 tests PASS.
- Cluster bench: 2.77 ms/layer distributed (HPC-X, 5 nodes, OMP=16).
- L2 norm 0.1521 (stable, matches all previous configs).

## Known issues

- System Debian oshrun does NOT distribute — must use HPC-X oshrun.
- HPC-X shmem_fence crashes on Debian 13 — use shmem_quiet.
- No sudo on workers (governor schedutil, no BIOS access).
- DRAM BW at 44% of theoretical (91 / 204 GB/s) — needs BIOS tuning.

## Next exact step

Milestone 3d: Validation. test_moe_dispatch.f90: distributed vs
single-PE, bit-exact. Update learnings.md, runbook.md with results.

After 3d: milestone 4 (MLA attention on GPU).
