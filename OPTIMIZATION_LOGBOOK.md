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

## 2026-05-22 03:18 CEST - Attempt 2: nonblocking single-token dispatch control puts

- Change: tried making `dispatch_send` use nonblocking puts for `req_nsel` and `req_layer`, with saved source buffers for nonblocking lifetime safety.
- Files changed during attempt: `src/dispatch.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt2_ref078_serial_20260522_031536.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 335.6 ms`, `11.9 tok/s`, below `12.2 tok/s`.
- Quick quality gate: skipped because speed gate already failed.
- Outcome: reverted `src/dispatch.f90`; no commit.

## 2026-05-22 03:22 CEST - Attempt 3: single-token Q8_0 dispatch wire

- Change: reused the existing batch Q8_0 wire format for single-token dispatch with `req_ntok=0`; quantized `d_norm_buf` on GPU, copied Q8_0 wire bytes to host, and unpacked them in the worker.
- Files changed during attempt: `src/infer.cuf`, `src/dispatch.f90`, `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt3_ref078_serial_20260522_031950.log`
- Ref_078 quality: PASS, inference complete; argmax stayed correct on positions 0..4.
- Speed gate vs current committed best: FAIL, `4 tokens in 333.3 ms`, `12.0 tok/s`, below `12.2 tok/s`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: likely traded worker-side quantization and F32 SHMEM traffic for extra GPU Q8_0 quantization/copy overhead; not enough on this tiny serial prompt.
- Outcome: reverted `src/infer.cuf`, `src/dispatch.f90`, and `src/worker.f90`; no commit.

## 2026-05-22 03:25 CEST - Attempt 4: skip active-worker partial zero fill

- Change: in the single-token worker path, avoided `partial = 0` when `ns > 0`; the first selected expert writes `partial = weight * local_out`, later experts accumulate.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt4_ref078_serial_20260522_032337.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 333.1 ms`, `12.0 tok/s`, below `12.2 tok/s`.
- Quick quality gate: skipped because speed gate already failed.
- Outcome: reverted `src/worker.f90`; no commit.

## 2026-05-22 03:28 CEST - Attempt 5: halve worker OpenMP threads

- Change: changed `worker_pin_socket` from `omp_set_num_threads(n_physical)` to `omp_set_num_threads(max(1, n_physical / 2))`, making workers use `12` threads instead of `24`.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt5_ref078_serial_20260522_032626.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 367.8 ms`, `10.9 tok/s`, below `12.2 tok/s`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: worker logs confirmed `omp_max=12`; performance regressed, so the current 24-thread setting is better for this kernel.
- Outcome: reverted `src/worker.f90`; no commit.

## 2026-05-22 03:30 CEST - Attempt 6: use SMT threads on workers

- Change: changed `worker_pin_socket` from `omp_set_num_threads(n_physical)` to `omp_set_num_threads(n_total)`, making workers use all `48` hardware threads per socket.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt6_ref078_serial_20260522_032822.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 356.6 ms`, `11.2 tok/s`, below `12.2 tok/s`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: worker logs confirmed `omp_max=48`; SMT added contention/overhead and was slower than physical cores.
- Outcome: reverted `src/worker.f90`; no commit.

## 2026-05-22 03:39 CEST - Attempt 7: 16-worker topology

- Change: no source change; tried `CLUSTER_HOSTS=gpu-5-ib:1,h262-1-ib:4,h262-2-ib:4,h262-3-ib:4,h262-4-ib:4` for `16` workers.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt7_topology16_ref078_serial_20260522_033053.log`
- Build: not applicable; used the current validated binary rebuilt from source.
- Result: FAIL before quality/speed measurement.
- Failure: `prepare_cache` prepared only `w0..w7` for the 16-worker geometry, while workers `w8..w15` expected additional cache files such as `/dev/shm/numa0/kimi-w8-experts.bin`; workers exited with `Run prepare_cache before oshrun`, then dispatch timed out.
- Cleanup: interrupted the hung job and killed remaining `test_decode`/`oshrun` processes.
- Notes: this attempt rewrote default cache files to the 16-worker layout; the next default 8-worker run must regenerate `/dev/shm` caches before measurement.
- Outcome: no source changes to revert; no commit.

## 2026-05-22 03:48 CEST - Cache restore after topology attempt

- Command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Log: `build/opt_logs/kimi_restore8_ref078_serial_20260522_033756.log`
- Result: regenerated default 8-worker caches with `n_primary=48`, `n_total=86` for nodes `0..3`.
- Ref_078 quality: PASS, inference complete.
- Speed observation: `4 tokens in 336.1 ms`, `11.9 tok/s`.
- Notes: restore run is not an optimization attempt; it returned `/dev/shm` to the default topology after Attempt 7.

## 2026-05-22 03:51 CEST - Temporary serial decode profile

- Change: temporary instrumentation of `engine_decode_token`; reverted after collecting results.
- Command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl --profile`
- Log: `build/opt_logs/kimi_serial_profile_instrumented_ref078_20260522_034917.log`
- Result: PASS, inference complete; profiling run throughput was `11.8 tok/s` but included extra synchronization and is not a speed gate.
- Stable generated-position profile: total about `80.8..82.4 ms/token`.
- Main contributors: `dispatch/wait` about `53.7..55.3 ms`, attention about `14.2..14.5 ms`, merge+sync about `8.2..8.5 ms`, route about `2.7 ms`, dense0 about `0.6 ms`.
- Notes: the dominant serial bottleneck remains worker dispatch/compute/wait; attention is a secondary floor.

## 2026-05-22 03:56 CEST - Attempt 8: direct private worker slice address

- Change: simplified `get_slice_cp` on the private worker hot path by replacing `worker_expert_byte_offset` validation with direct `local_id * expert_bytes` address arithmetic.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt8_ref078_serial_20260522_035223.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 339.8 ms`, `11.8 tok/s`, below `12.2 tok/s`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: the offset helper was not a meaningful contributor to serial runtime; restoring validation keeps the safer existing path.
- Outcome: reverted `src/worker.f90`; no commit.

## 2026-05-22 04:00 CEST - Attempt 9: cap worker OpenMP threads at 16

- Change: changed `worker_pin_socket` to call `omp_set_num_threads(min(16, n_physical))`, following the hardware note that 16 threads can saturate worker DRAM bandwidth.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt9_omp16_ref078_serial_20260522_035926.log`
- Ref_078 quality: PASS, inference complete; worker logs confirmed `omp_max=16`.
- Speed gate vs current committed best: FAIL, `4 tokens in 328.1 ms`, `12.2 tok/s` rounded, slower than the best `326.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: 16 threads are close to the current setting but do not beat 24 physical cores on this serial prompt.
- Outcome: reverted `src/worker.f90`; no commit.

## 2026-05-22 04:03 CEST - Attempt 10: remove post-flag quiet in single-token dispatch send

- Change: removed the final `shmem_quiet()` after sending request flags in `dispatch_send`, relying on the subsequent wait loop to observe worker responses.
- Files changed during attempt: `src/dispatch.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt10_no_wait_quiet_ref078_serial_20260522_040207.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 339.0 ms`, `11.8 tok/s`, below `12.2 tok/s`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: the post-flag quiet is either needed for timely request delivery or its removal increases transport jitter; keeping the conservative synchronization.
- Outcome: reverted `src/dispatch.f90`; no commit.

## 2026-05-22 04:07 CEST - Attempt 11: manual socket binding launch probe

- Change: no source change; rebuilt the current validated sources, then tried a manual `oshrun` launch with `--bind-to socket`, `OMP_PLACES=cores`, and `OMP_PROC_BIND=false` to mirror the `tests/test_logprobs.py` launcher style.
- Speed/quality command: manual `ssh gpu-5-ib ... oshrun ... --serial --jsonl` for the standard `ref_078` prompt.
- Speed/quality log: `build/opt_logs/kimi_attempt11_affinity_ref078_serial_20260522_040548.log`
- Result: FAIL before quality/speed measurement.
- Failure: the manual launch did not reproduce the validated `scripts/launch.sh` topology/cache environment; worker PEs reported missing `/dev/shm/numa*/kimi-w*-experts.bin` cache files and UCX aborted.
- Cleanup: killed stale `test_decode`/`oshrun`/`prterun` processes on the engine and worker hosts.
- Outcome: no source changes to revert; no commit.

## 2026-05-22 04:10 CEST - Attempt 12: existing BuddyMoE rho=1 option

- Change: no source change; used the existing `--moe-buddies-table research/reap-profiling/buddy_tables.bin --moe-buddies-substitute 1` runtime option.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl --moe-buddies-table research/reap-profiling/buddy_tables.bin --moe-buddies-substitute 1`
- Speed/quality log: `build/opt_logs/kimi_attempt12_buddy_rho1_ref078_serial_20260522_040909.log`
- Ref_078 argmax quality: PASS for the measured positions, but logprobs drifted visibly because experts were substituted.
- Speed gate vs current committed best: FAIL, `4 tokens in 335.5 ms`, `11.9 tok/s`, below `12.2 tok/s`.
- Quick quality gate: skipped because speed gate already failed.
- Buddy stats: `444/60` contention events, `21` resolved, `avg_rho=1.0`, `score_ratio=1.38`.
- Notes: this existing approximation does not help this serial prompt and is numerically less conservative than exact expert routing.
- Outcome: no source changes to revert; no commit.

## 2026-05-22 04:13 CEST - Attempt 13: write first selected expert directly into partial

- Change: in the single-token worker path, computed the first selected expert directly into `partial`, scaled it in place, and used `local_out` only for later experts; this also avoided the initial `partial = 0` when `ns > 0`.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt13_first_expert_partial_ref078_serial_20260522_041226.log`
- Ref_078 quality: PASS, inference complete; JSONL logprobs matched the exact route path for the checked positions.
- Speed gate vs current committed best: FAIL, `4 tokens in 339.0 ms`, `11.8 tok/s`, below `12.2 tok/s`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: eliminating this buffer/zero-fill did not help; the dominant cost remains inside expert compute/dispatch rather than the final partial accumulation.
- Outcome: reverted `src/worker.f90`; no commit.

## 2026-05-22 04:29 CEST - Attempt 14: remove per-block ASM prefetch

- Change: removed the `prefetcht0` instructions from the existing AVX2 Q4_0xQ8_0 and Q8_0xQ8_0 dot kernels; hardware prefetch is sufficient for the sequential row walk and the manual prefetch was too close to the current block.
- Files changed during attempt: `src/quant_avx2.S`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt14_no_asm_prefetch_ref078_serial_20260522_041431.log`
- Ref_078 quality: PASS, inference complete; JSONL logprobs matched the reference path for the checked positions.
- Speed gate vs current committed best: PASS, `4 tokens in 324.3 ms`, `12.3 tok/s`, faster than the previous best `326.7 ms`, `12.2 tok/s`.
- Quick quality gate: PASS with `TEST_DECODE=/home/nicolas/kimi-engine/build/serial_wrapper python3 -u tests/test_logprobs.py --quick`.
- Quick quality log: `build/opt_logs/kimi_attempt14_test_logprobs_quick_serial_20260522_041541.log`
- Quick aggregate: `34` prompts, argmax median `100%`, mean `97%`, min `80%`; delta mean median `0.051`, p90 `0.131`, p99 `0.316`; delta max median `0.134`, p90 `0.515`, p99 `1.325`; worst rank median `1`, p90 `2`, p99 `8`.
- Notes: this is a small exact kernel cleanup, not a quantization change or a new subsystem.
- Outcome: commit this attempt.

## 2026-05-22 04:26 CEST - Attempt 15: remove ASM vzeroupper

- Change: removed `vzeroupper` at return from the existing AVX2 Q4_0xQ8_0 and Q8_0xQ8_0 dot kernels, testing whether repeated row-level AVX cleanup was costing more than any caller transition penalty.
- Files changed during attempt: `src/quant_avx2.S`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt15_no_vzeroupper_ref078_serial_20260522_042532.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 335.6 ms`, `11.9 tok/s`, below `12.3 tok/s`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: keeping `vzeroupper` is faster here; removing it likely triggers AVX/SSE transition penalties in the caller path.
- Outcome: reverted `src/quant_avx2.S` to the committed Attempt 14 state; no commit.

## 2026-05-22 04:28 CEST - Attempt 16: farther ASM prefetch

- Change: added farther manual prefetches to the existing AVX2 dot kernels: `prefetcht0 288(%rdi)` for Q4_0 blocks and `prefetcht0 544(%rdi)` for Q8_0 blocks.
- Files changed during attempt: `src/quant_avx2.S`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt16_far_prefetch_ref078_serial_20260522_042721.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 329.2 ms`, `12.2 tok/s`, slower than the best `324.3 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: prefetching farther ahead is better than the original near prefetch in some runs, but still worse than letting hardware prefetch handle the sequential stream.
- Outcome: reverted `src/quant_avx2.S` to the committed Attempt 14 state; no commit.

## 2026-05-22 04:49 CEST - Attempt 17: cap worker OpenMP threads at 20

- Change: changed `worker_pin_socket` to call `omp_set_num_threads(min(20, n_physical))`, keeping one worker per socket but leaving four physical cores per socket unused to reduce worker-side contention.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt17_omp20_ref078_serial_20260522_043131.log`
- Ref_078 quality: PASS, inference complete; worker logs confirmed `omp_max=20`.
- Speed gate vs current committed best: PASS, `4 tokens in 322.7 ms`, `12.4 tok/s`, faster than the best `324.3 ms`.
- Quick quality gate: PASS with `TEST_DECODE=/home/nicolas/kimi-engine/build/serial_wrapper python3 -u tests/test_logprobs.py --quick`.
- Quick quality log: `build/opt_logs/kimi_attempt17_test_logprobs_quick_serial_20260522_043245.log`
- Quick aggregate: `34` prompts, argmax median `100%`, mean `97%`, min `80%`; delta mean median `0.051`, p90 `0.131`, p99 `0.316`; delta max median `0.134`, p90 `0.515`, p99 `1.325`; worst rank median `1`, p90 `2`, p99 `8`.
- Notes: this is a scheduling/runtime tuning change within the existing worker path; no quantization, routing, or expert approximation changed.
- Outcome: commit this attempt.

## 2026-05-22 04:52 CEST - Attempt 18: cap worker OpenMP threads at 18

- Change: changed `worker_pin_socket` to call `omp_set_num_threads(min(18, n_physical))`, testing whether a lower worker thread count reduced socket contention further than the validated 20-thread cap.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt18_omp18_ref078_serial_20260522_045044.log`
- Ref_078 quality: PASS, inference complete; worker logs confirmed `omp_max=18`.
- Speed gate vs current committed best: FAIL, `4 tokens in 325.7 ms`, `12.3 tok/s`, slower than the best `322.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: 18 threads under-parallelizes the worker path on this prompt compared with the validated 20-thread cap.
- Outcome: reverted `src/worker.f90` to the committed Attempt 17 state; no commit.

## 2026-05-22 04:53 CEST - Attempt 19: cap worker OpenMP threads at 22

- Change: changed `worker_pin_socket` to call `omp_set_num_threads(min(22, n_physical))`, testing whether restoring some parallelism above the validated 20-thread cap improved worker compute time.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt19_omp22_ref078_serial_20260522_045219.log`
- Ref_078 quality: PASS, inference complete; worker logs confirmed `omp_max=22`.
- Speed gate vs current committed best: FAIL, `4 tokens in 335.1 ms`, `11.9 tok/s`, slower than the best `322.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: 22 threads reintroduces enough socket contention to be much worse than the validated 20-thread cap.
- Outcome: reverted `src/worker.f90` to the committed Attempt 17 state; no commit.

## 2026-05-22 04:56 CEST - Attempt 20: cap worker OpenMP threads at 19

- Change: changed `worker_pin_socket` to call `omp_set_num_threads(min(19, n_physical))`, testing the integer point between the failed 18-thread cap and the validated 20-thread cap.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt20_omp19_ref078_serial_20260522_045504.log`
- Ref_078 quality: PASS, inference complete; worker logs confirmed `omp_max=19`.
- Speed gate vs current committed best: FAIL, `4 tokens in 327.1 ms`, `12.2 tok/s`, slower than the best `322.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: 19 threads still underperforms the validated 20-thread cap, so the local optimum on this prompt remains 20 among 18, 19, 20, and 22.
- Outcome: reverted `src/worker.f90` to the committed Attempt 17 state; no commit.

## 2026-05-22 05:14 CEST - Attempt 21: cap worker OpenMP threads at 21

- Change: changed `worker_pin_socket` to call `omp_set_num_threads(min(21, n_physical))`, testing the remaining integer point between the validated 20-thread cap and the failed 22-thread cap.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt21_omp21_ref078_serial_20260522_045638.log`
- Ref_078 quality: PASS, inference complete; worker logs confirmed `omp_max=21`.
- Speed gate vs current committed best: PASS, `4 tokens in 319.9 ms`, `12.5 tok/s`, faster than the best `322.7 ms`.
- Quick quality gate: PASS with `TEST_DECODE=/home/nicolas/kimi-engine/build/serial_wrapper python3 -u tests/test_logprobs.py --quick`.
- Quick quality log: `build/opt_logs/kimi_attempt21_test_logprobs_quick_serial_20260522_045754.log`
- Quick aggregate: `34` prompts, argmax median `100%`, mean `97%`, min `80%`; delta mean median `0.051`, p90 `0.131`, p99 `0.316`; delta max median `0.134`, p90 `0.515`, p99 `1.325`; worst rank median `1`, p90 `2`, p99 `8`.
- Notes: among the tested caps 18, 19, 20, 21, and 22, 21 is the fastest on this serial prompt; this remains an exact scheduling change inside the existing worker path.
- Outcome: commit this attempt.

## 2026-05-22 05:33 CEST - Attempt 22: add barrier between gate and up projections

- Change: replaced the `!$omp end do nowait` between the Q4 worker `gate` projection and `up` projection with `!$omp end do`, forcing all threads to finish the first memory stream before starting the second.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt22_gate_up_barrier_ref078_serial_20260522_051537.log`
- Ref_078 quality: PASS, inference complete; worker logs confirmed `omp_max=21`.
- Speed gate vs current committed best: PASS, `4 tokens in 317.7 ms`, `12.6 tok/s`, faster than the best `319.9 ms`.
- Quick quality gate: PASS with `TEST_DECODE=/home/nicolas/kimi-engine/build/serial_wrapper python3 -u tests/test_logprobs.py --quick`.
- Quick quality log: `build/opt_logs/kimi_attempt22_test_logprobs_quick_serial_20260522_051652.log`
- Quick aggregate: `34` prompts, argmax median `100%`, mean `97%`, min `80%`; delta mean median `0.051`, p90 `0.131`, p99 `0.316`; delta max median `0.134`, p90 `0.515`, p99 `1.325`; worst rank median `1`, p90 `2`, p99 `8`.
- Notes: the worker kernel is memory-stream dominated, and avoiding overlapping gate/up row streams appears to reduce contention slightly; the change is exact and local to the existing OpenMP schedule.
- Outcome: commit this attempt.
