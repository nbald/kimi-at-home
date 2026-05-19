# Diagnostics

This directory records the diagnostics that are durable enough to reuse during
numerical investigations. Scratch files can still live under `work/`, but they
should not be treated as part of the supported workflow unless they are promoted
here or into `tests/`.

## llama-dump-hidden

`llama-dump-hidden` is the reference-side hidden-state dumper used to compare
kimi-engine against llama.cpp CPU inference on the same Kimi K2.6 GGUF weights.
The source of truth is the exportable patch:

```sh
scripts/llama-dump-hidden-stride-aware.patch
```

Apply it to an upstream llama.cpp checkout, then build the target:

```sh
cd /home/nicolas/llama.cpp
git apply /home/nicolas/kimi-engine/scripts/llama-dump-hidden-stride-aware.patch
cmake --build build --target llama-dump-hidden -j 4
build/bin/llama-dump-hidden --self-test-strides
```

The local `/home/nicolas/llama.cpp` checkout may already contain this patch for
active investigations. Treat that checkout as scratch state; the tracked patch
above is the reproducible artifact.

Typical K2.6 run:

```sh
cd /home/nicolas/llama.cpp
CUDA_VISIBLE_DEVICES="" timeout 600 \
  build/bin/llama-dump-hidden \
  -m /home/nicolas/local-kimi/.ktransformers/models/unsloth/Kimi-K2.6-GGUF/UD-Q4_K_XL/Kimi-K2.6-UD-Q4_K_XL-00001-of-00014.gguf \
  --tokens 11470,1858 --sequential \
  -ngl 0 -t 48 --no-repack
```

Useful modes:

- `--self-test-strides`: validates the logical-index helper without loading a
  model.
- `LLAMA_EARLY_ONLY=1`: restricts capture to the early attention tensors used
  for RoPE/MLA investigations.
- `--target-pos N`: captures a specific token column from batched hidden
  tensors.
- `--head N`: changes the number of leading values printed per tensor.

The dumper is stride-aware for F32 and I32 tensors. It records shape/stride
metadata and labels non-contiguous tensors, so view/permute diagnostics are not
silently read as flat contiguous buffers.

## Engine-side dumps

kimi-engine uses `dump_d()` from `src/debug.cuf` for targeted GPU tensor dumps.
Normal runs keep it disabled. Enable it explicitly only for investigations:

```sh
KIMI_DEBUG_DUMPS=1 build/test_decode ...
```

The common comparison workflow is:

1. Capture reference tensors with `llama-dump-hidden`.
2. Run the matching kimi-engine prompt with `KIMI_DEBUG_DUMPS=1`.
3. Compare norms, head values, and token positions before expanding the capture
   set.

Do not enable debug dumps for performance or smoke validation runs; they
synchronize streams and copy device data back to host.

## Scratch-only artifacts

The following current `work/` artifacts are intentionally not promoted:

- `work/diag_attn0_real.cuf`: one-off layer-0 attention isolation program. It
  hardcodes cubin paths, device selection, token IDs, and local embedding
  decode logic. The durable coverage now lives in `tests/test_layer_attn.cuf`,
  `tests/test_attn.cuf`, and the `KIMI_DEBUG_DUMPS` path.
- `work/logprob-results-*.txt`: investigation summaries captured during the
  RoPE fix. The maintained validation path is JSONL output from
  `test_decode --jsonl` plus `tests/test_logprobs.py` /
  `tests/validate_logprobs.py`.
- `work/runs/`: autonomous-loop transcript snapshots. Keep them as local
  forensic context, not reusable tools.

Promote future scratch diagnostics only when they have repeatable inputs,
explicit path/device configuration, and either a focused self-test or a clear
manual verification command.
