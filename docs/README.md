# Docs Policy

Only durable, currently useful documentation is tracked here.

Tracked:
- `14-hardware-guide.md`: target V100/EPYC/InfiniBand constraints that
  affect implementation and benchmark decisions.
- `15-simd-fortran.md`: measured Q4_0/Q8_0 SIMD findings for the CPU
  worker path.

Ignored local notes:
- Numbered planning docs outside the tracked allow-list.
- Review handoffs and temporary architecture drafts.
- Debug logs, traces, generated vectors, and large artifacts.

The ignored planning notes are useful history, but many still describe
the older ggml/libllama/C++ design or stale K2.6 constants. Promote a
note only after updating it to the current project contract: Kimi K2.6,
384 routed experts, top-k 8, pure Fortran/CUDA Fortran runtime,
OpenSHMEM transport, no ggml/libllama runtime dependency.
