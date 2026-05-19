# kimi-engine

Dedicated inference engine for Kimi K2.6 (MoE, MLA, 61 layers) in
modern Fortran with CUDA Fortran for GPU and OpenSHMEM for transport.
Replaces the llama.cpp fork.

## Before you start

- Read `work/STATE.md` for current milestone and next step.
- Read `work/learnings.md` before any performance or architecture decision.
- Read `work/runbook.md` for build/test/bench procedures.
- Read `work/PLAN.md` for milestones, technology stack, and policies.

## Language rules

- The engine is **modern Fortran** (2008/2018). No C, no C++.
- One exception: `src/quant_avx2.S` (~100 lines x86-64 assembly) for
  SIMD instructions no compiler auto-generates (vpmaddubsw). Assembled
  by `gcc -c`, called from Fortran via `bind(C)`.
- CUDA Fortran (nvfortran) for GPU kernels.
- PTX assembly kernels (`src/gpu_*.ptx`) assembled by nvcc, launched
  via CUDA driver API.
- ISO_C_BINDING for mmap, ASM kernel, and CUDA driver API. Minimize
  C surface.

## Compiler rules

- **nvfortran** is primary: `-O2 -tp=zen2 -Mfree`. Produces better
  auto-vectorization than gfortran on Zen2.
- **gfortran** is fallback for fast dev: `-O2 -march=znver2 -std=f2018`.
- Both are ABI-compatible. Object files can be mixed.
- **Never add `-mp` to global FFLAGS.** It adds 6x OpenMP runtime
  overhead in single-thread. Only use on files with real `!$omp parallel`.
  See learnings.md for measured evidence.
- `gcc -c` assembles `.S` files. Always available.

## Source layout

Everything in `src/`, one module per file, module name = filename.
Tests in `tests/`. Work tracking in `work/`.

Key files:
```
src/engine.cuf         Decode loop, CUDA graph, MoE orchestration
src/attention.cuf      MLA: RMSNorm, Q/KV proj, RoPE, flash attn
src/gpu_gemv_sm70.ptx  Full PTX GEMV kernel (800 GB/s on V100)
src/gpu_attn_sm70.ptx  Flash attention PTX kernel
src/moe.f90            Router, placement, partition
src/dispatch.f90       SHMEM dispatch protocol
src/worker.f90         Worker: receive, SwiGLU compute, respond
src/quant.f90          Q4_0/Q8_0: 3 backends (F32, int-accum, ASM)
src/quant_avx2.S       AVX2 kernels (vpmaddubsw, vcvtph2ps)
src/gguf.f90           GGUF v3 parser, mmap-based
src/fmmap.f90          POSIX mmap wrapper
src/shmem.f90          OpenSHMEM bindings
```

## Build

```sh
make                          # gfortran (fast dev)
make FC=nvfortran             # nvfortran (prod)
make clean && make FC=nvfortran build/bench_dot  # specific target
```

See `work/runbook.md` for nvfortran PATH setup and full procedures.

## Test

```sh
build/test_quant              # synthetic (no GGUF)
build/test_worker             # synthetic (no GGUF)
build/test_quant $GGUF        # real K2.6 weights
build/test_worker $GGUF       # real K2.6 weights
```

GGUF shard with blk.1 experts:
`/home/nicolas/local-kimi/.ktransformers/models/unsloth/Kimi-K2.6-GGUF/UD-Q4_K_XL/Kimi-K2.6-UD-Q4_K_XL-00002-of-00014.gguf`

## Performance rules

- Expert compute is **memory-bound**, not compute-bound. Optimize data
  access patterns and bandwidth, not instruction count.
- The ASM path (vpmaddubsw) reaches 9.6 GB/s single-core (64% of DRAM
  floor). This is the production path.
- The Fortran int-accum path is 1.83x over baseline (fallback/validation).
- Multi-threaded on 24 cores/socket: both paths saturate DRAM bandwidth
  and perform identically.
- No compiler (GCC, clang, nvfortran) auto-generates vpmaddubsw. This
  is a universal auto-vectorizer limitation, not Fortran-specific.

## K2.6 model dimensions (from GGUF, overrides early docs)

n_expert=384, n_expert_used=8, n_embd=7168, n_layer=61, n_ff_exp=2048,
kv_lora_rank=512, q_lora_rank=1536, expert quant=Q4_0, non-expert=Q8_0.
See `work/PLAN.md` "K2.6 actual dimensions" section.

## Cluster

| Node | IP | Role |
|------|-----|------|
| gpu-5 | 10.10.10.75 | V100 16+32 GB |
| h262-1..4 | 10.10.10.71-74 | EPYC 7402 workers, 251 GiB RAM |

IB FDR 40 Gb/s. NIC on NUMA node 0. No sudo on workers.
nvfortran at `/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin/`.

Worker nodes have per-NUMA tmpfs mounts for expert weight caching:
`/dev/shm/numa{0,1}/` (125G each, `mpol=bind`). See `work/runbook.md`.

Expert placement is configurable at runtime via CLI args (no recompile):
`--experts-local 63 --experts-cross 18 --cross-per-node 6 --ovl-start 33`

## Commit policy

- Do not commit model files, binaries, traces, logs, or perf output.
- Verify changes compile with both gfortran and nvfortran before commit.
- Run synthetic tests (`build/test_quant && build/test_worker`) before commit.
