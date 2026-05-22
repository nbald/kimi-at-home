# Kimi inference optimization logbook

Append-only notes for the `ref_078` optimization effort.

## 2026-05-22 01:54 CET - Baseline serial validation

- Prompt/reference: `tests/vectors/lmsys/ref_078.json`
- Command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Log: `/tmp/kimi_serial_ref078_20260522_015414.log`
- Quality gate: PASS, argmax matched reference on positions 0..4.
- Reference-token logprob deltas: `+0.033595, -0.032237, -0.001606, +0.000063, -0.000306`.
- Speed gate baseline: `4 tokens in 343.6 ms`, `11.6 tok/s`.
- Notes: direct `oshrun` failed before cache preparation; `scripts/launch.sh` prepared/validated `/dev/shm` caches and completed.
- Commit: none, baseline only.

## 2026-05-22 02:03 CET - Baseline batch-prefill validation

- Prompt/reference: `tests/vectors/lmsys/ref_078.json`
- Command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --jsonl`
- Log: `/tmp/kimi_batch_ref078_20260522_020310.log`
- Quality gate: PASS on this prompt, argmax matched reference on positions 0..4.
- Reference-token logprob deltas: `-0.016794, -0.015510, -0.002199, -0.000053, +0.010374`.
- Speed gate vs serial baseline: FAIL, `4 tokens in 347.8 ms`, `11.5 tok/s`, not greater than `11.6 tok/s`.
- Notes: batch prefill phase reported `288.6 ms (5 tokens)`, so on this tiny prompt it does not improve measured generation throughput.
- Commit: none, baseline only.

## 2026-05-22 02:12 CET - Baseline quality gate: quick serial

- Command: temporary serial-injected `scripts/validate.sh --quick`; each `test_decode` invocation used `--serial --jsonl`.
- Main log: `/tmp/kimi_validate_quick_serial_20260522_021223.log`
- Per-prompt logs: `/tmp/kimi-validate-quick-serial-20260522_021223`
- Quality gate: FAIL, `29 PASS, 5 FAIL / 34`, `154/170` positions matched (`90%`).
- Failing prompt IDs: `40`, `73`, `75`, `82`, `83`.
- Notes: the harness compares greedy generated chains, not teacher-forced logprobs; early low-margin mismatches can cascade into later high-margin position failures.
- Commit: none, baseline only.

## 2026-05-22 02:34 CET - Baseline logprob quick serial

- Command: `TEST_DECODE=/home/nicolas/kimi-engine/build/serial_wrapper python3 -u tests/test_logprobs.py --quick`
- Wrapper: `/home/nicolas/kimi-engine/build/serial_wrapper` appends `--serial` to `build/test_decode`.
- Main log: `/tmp/kimi_test_logprobs_quick_serial_teacher_20260522_023446.log`
- Quality gate status: script exit code PASS.
- Summary: `34` prompts, `5` teacher-forced positions each; argmax match median `100%`, mean `97%`, min `80%`.
- Delta logprob mean: median `0.051`, p90 `0.131`, p99 `0.316`.
- Delta logprob max: median `0.134`, p90 `0.515`, p99 `1.325`.
- Worst rank: median `1`, p90 `2`, p99 `8`.
- Notes: this is the better quick quality gate for logprob comparisons because it teacher-forces reference tokens instead of comparing a greedy chain after early mismatches.
- Commit: none, baseline only.

## 2026-05-22 03:11 CEST - Attempt 1: pre-quantize worker activation once

- Change: in the single-token worker path, call `q8_0_quantize_row` once per request and pass `pre_quantized=.true.` to each selected expert on that worker.
- Files changed: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt1_ref078_serial_20260522_025413.log`
- Ref_078 gate: PASS, inference complete; `4 tokens in 326.7 ms`, `12.2 tok/s`.
- Speed gate vs serial baseline: PASS, `12.2 tok/s` > `11.6 tok/s`.
- Quick quality command: `TEST_DECODE=/home/nicolas/kimi-engine/build/serial_wrapper python3 -u tests/test_logprobs.py --quick`
- Quick quality log: `build/opt_logs/kimi_attempt1_test_logprobs_quick_serial_20260522_025531.log`
- Quick quality gate: PASS, script exit code `0`.
- Quick summary: `34` prompts, `5` teacher-forced positions each; argmax match median `100%`, mean `97%`, min `80%`.
- Delta logprob mean: median `0.051`, p90 `0.131`, p99 `0.316`.
- Delta logprob max: median `0.134`, p90 `0.515`, p99 `1.325`.
- Worst rank: median `1`, p90 `2`, p99 `8`.
- Notes: metrics match the baseline quick serial aggregate while improving target prompt throughput by about `5%`.
- Commit: this entry will be included in the attempt commit.
