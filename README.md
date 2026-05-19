# kimi-engine

Apollo went to the Moon with Fortran. That's good enough for rocket science.

We're running a state-of-the-art 1T-parameter MoE language model on
2017 hardware, with a custom runtime written in Fortran.

## What

A dedicated inference engine for **Kimi K2.6** — a Mixture-of-Experts
model with 384 routed experts, top-k 8 routing, Multi-head Latent
Attention, and 61 transformer layers.

The runtime is written entirely in **modern Fortran** (2008/2018) with
CUDA Fortran for GPU kernels. No C. No C++.

## Hardware

This runs on a 5-node cluster that cost less than a single H100:

- 2x NVIDIA V100 — 16 GB + 32 GB
- 4x AMD EPYC 7402 dual-socket nodes — 256 GB RAM each
- InfiniBand FDR

## Stack

| Layer | Technology |
|-------|-----------|
| Inference loop | Fortran 2018 |
| GPU attention (MLA) | CUDA Fortran — WMMA tensor cores on V100 |
| GPU flash attention | CUDA Fortran |
| CPU expert compute | Fortran — auto-vectorized AVX2/FMA |
| Dense math | BLIS/AOCL — Zen2 optimized |
| Transport | OpenSHMEM — native Fortran API, RDMA over InfiniBand |
| Model loading | Fortran — GGUF parser with mmap |
| Config | json-fortran |

No ggml or libllama runtime dependency. No C or C++ runtime code.
Python is limited to tests and tooling.

## Build

```sh
make                  # gfortran (fast dev)
make FC=nvfortran     # nvfortran (CUDA Fortran + Zen2 tuning)
make test             # run tests
make bench            # benchmark OpenSHMEM transport
make clean
```

## Status

Work in progress. See `work/STATE.md` for current status.

## License

[WTFPL](LICENSE)
