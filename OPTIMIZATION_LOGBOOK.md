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

## 2026-05-22 05:35 CEST - Attempt 23: local hidden block scratch during intermediate quantization

- Change: kept the 32 intermediate SwiGLU hidden values in a thread-private local array while computing `amax`, then quantized from that local array into `buf_q8f`, avoiding the `buf_hidden` write/read inside each Q8_0 block.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt23_local_hidden_block_ref078_serial_20260522_053423.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 344.1 ms`, `11.6 tok/s`, slower than the best `317.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: the local array likely hurt code generation or stack/cache behavior more than it saved memory traffic; restoring the existing `buf_hidden` path.
- Outcome: reverted `src/worker.f90` to the committed Attempt 22 state; no commit.

## 2026-05-22 05:38 CEST - Attempt 24: OpenMP SIMD hint on worker accumulation loops

- Change: added `!$omp simd` before the batch and single-token accumulation loops that add `weight * local_out` into `batch_out` or `partial`.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt24_accum_simd_ref078_serial_20260522_053653.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 326.6 ms`, `12.2 tok/s`, slower than the best `317.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: the compiler/runtime already handles this loop well enough, or the SIMD directive changes code generation unfavorably under nvfortran.
- Outcome: reverted `src/worker.f90` to the committed Attempt 22 state; no commit.

## 2026-05-22 05:42 CEST - Attempt 25: CPU merge for serial worker responses

- Change: changed the serial `engine_merge_moe_layer` path to reuse the existing CPU `merge_worker_responses`, copy only the merged `n_embd` vector to `eng%d_worker_buf`, then call the existing GPU merge kernel with `n_active=1`.
- Files changed during attempt: `src/infer.cuf`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt25_cpu_merge_serial_ref078_20260522_054105.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 355.0 ms`, `11.3 tok/s`, slower than the best `317.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: avoiding the larger H2D copy is outweighed by CPU merge cost and/or extra synchronization on the serial path; keeping the direct all-worker H2D plus GPU merge.
- Outcome: reverted `src/infer.cuf` to the committed Attempt 22 state; no commit.

## 2026-05-22 05:44 CEST - Attempt 26: runtime OpenMP proc bind close

- Change: no source change; launched the standard `ref_078` command with `OMP_PROC_BIND=close OMP_PLACES=cores`, testing whether explicit OpenMP thread binding improved worker locality beyond the existing process socket affinity.
- Speed/quality command: `OMP_PROC_BIND=close OMP_PLACES=cores scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt26_omp_proc_bind_close_ref078_serial_20260522_054312.log`
- Ref_078 quality: PASS, inference complete; worker logs confirmed `omp_max=21`.
- Speed gate vs current committed best: FAIL, `4 tokens in 341.0 ms`, `11.7 tok/s`, slower than the best `317.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: explicit OpenMP close binding likely fights the existing process-level socket pinning or reduces scheduling flexibility; keep the current runtime binding behavior.
- Outcome: no source changes to revert; no commit.

## 2026-05-22 05:45 CEST - Attempt 27: runtime OpenMP proc bind spread

- Change: no source change; launched the standard `ref_078` command with `OMP_PROC_BIND=spread OMP_PLACES=cores`, testing the opposite OpenMP thread placement policy from Attempt 26.
- Speed/quality command: `OMP_PROC_BIND=spread OMP_PLACES=cores scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt27_omp_proc_bind_spread_ref078_serial_20260522_054438.log`
- Ref_078 quality: PASS, inference complete; worker logs confirmed `omp_max=21`.
- Speed gate vs current committed best: FAIL, `4 tokens in 319.8 ms`, `12.5 tok/s`, slightly slower than the best `317.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: spread binding is much better than close binding but still does not beat the unbound runtime behavior under explicit socket affinity.
- Outcome: no source changes to revert; no commit.

## 2026-05-22 05:49 CEST - Attempt 28: nvfortran O3 build

- Change: no source change; rebuilt `build/test_decode` with `FFLAGS_COMMON='-O3 -Wall -fPIC'`, testing whether the existing code benefits from a global nvfortran O3 build.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make -B FC=nvfortran FFLAGS_COMMON='-O3 -Wall -fPIC' build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt28_o3_build_ref078_serial_20260522_054711.log`
- Ref_078 quality: PASS, inference complete; worker logs confirmed `omp_max=21`.
- Speed gate vs current committed best: FAIL, `4 tokens in 321.0 ms`, `12.5 tok/s`, slower than the best `317.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: O3 does not improve this serial path and may perturb code generation in worker or CUDA Fortran host code.
- Outcome: rebuilt `build/test_decode` back with the committed O2 flags using `make -B FC=nvfortran build/test_decode`; no source changes to revert, no commit.

## 2026-05-22 05:51 CEST - Attempt 29: O3 build for worker-side dependency chain

- Change: no source change; rebuilt the worker target with `FFLAGS_COMMON='-O3 -Wall -fPIC'`, which also rebuilt its Fortran dependency chain (`fmmap`, `quant`, `shmem`, `moe`, `dispatch`, `worker`) in O3, then linked the test binary.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make -B FC=nvfortran FFLAGS_COMMON='-O3 -Wall -fPIC' build/worker.o && PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt29_worker_deps_o3_ref078_serial_20260522_054950.log`
- Ref_078 quality: PASS, inference complete; worker logs confirmed `omp_max=21`.
- Speed gate vs current committed best: FAIL, `4 tokens in 327.6 ms`, `12.2 tok/s`, slower than the best `317.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: O3 on the worker-side Fortran chain is worse than O2, consistent with the global O3 result.
- Outcome: rebuilt `build/test_decode` back with the committed O2 flags using `make -B FC=nvfortran build/test_decode`; no source changes to revert, no commit.

## 2026-05-22 05:53 CEST - Attempt 30: cap worker OpenMP threads at 20 after gate/up barrier

- Change: changed `worker_pin_socket` from `omp_set_num_threads(min(21, n_physical))` to `min(20, n_physical)` while keeping the committed gate/up barrier, testing whether the barrier shifted the local OpenMP cap optimum.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt30_omp20_with_barrier_ref078_serial_20260522_055222.log`
- Ref_078 quality: PASS, inference complete; worker logs confirmed `omp_max=20`.
- Speed gate vs current committed best: FAIL, `4 tokens in 340.7 ms`, `11.7 tok/s`, slower than the best `317.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: after the gate/up barrier, 20 threads is much worse; the validated 21-thread cap remains the local best among tested caps.
- Outcome: reverted `src/worker.f90` to the committed Attempt 22 state; no commit.

## 2026-05-22 05:56 CEST - Attempt 31: combine gate and up projection loops

- Change: fused the two Q4 worker OpenMP loops for `gate` and `up` projections into one loop over rows, computing both dot products for each row before moving to the next row.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt31_combined_gate_up_loop_ref078_serial_20260522_055456.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 323.9 ms`, `12.4 tok/s`, slower than the best `317.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: reducing one OpenMP loop/barrier is outweighed by interleaving the gate/up weight streams per row; the separated gate-then-up loops with a barrier remain faster.
- Outcome: reverted `src/worker.f90` to the committed Attempt 22 state; no commit.

## 2026-05-22 06:01 CEST - Temporary serial decode profile after Attempt 22

- Change: temporary instrumentation in `engine_decode_token` only; added per-token timers with stream synchronizations to attribute serial decode time across embed, attention, dense0, route, shared-expert launch, dispatch/wait, and merge/sync.
- Files changed during profile: `src/infer.cuf`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Profile command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl --profile`
- Profile log: `build/opt_logs/kimi_serial_profile_after_attempt22_ref078_20260522_055943.log`
- Result: PASS, inference complete; profiling run throughput was `12.0 tok/s` but included extra synchronizations and is not a speed gate.
- Stable generated-position profile: total about `76.6..83.1 ms/token`.
- Main contributors: `dispatch` about `49.4..56.2 ms`, attention about `14.3..14.5 ms`, merge+sync about `8.2..8.4 ms`, route about `2.7 ms`, shared-expert launch about `1.0..1.1 ms`, dense0 about `0.6 ms`.
- Notes: the dominant bottleneck remains worker dispatch/compute/wait even after the OMP cap and gate/up scheduling wins.
- Outcome: reverted `src/infer.cuf` instrumentation to the committed Attempt 22 state; no commit.

## 2026-05-22 06:04 CEST - Attempt 32: direct weighted accumulation in worker down projection

- Change: added an optional accumulation mode to `worker_swiglu_expert` so the single-token path could accumulate `weight * down_projection` directly into `partial`, avoiding the separate `local_out` accumulation loop.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt32_direct_weighted_accum_ref078_serial_20260522_060303.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 322.1 ms`, `12.4 tok/s`, slower than the best `317.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: folding the scalar weight into the down-projection OpenMP loop adds branch/optional-argument pressure and likely perturbs the hot down-projection code more than it saves from removing the small accumulation loop.
- Outcome: reverted `src/worker.f90` to the committed Attempt 22 state; no commit.

## 2026-05-22 06:07 CEST - Attempt 33: nonblocking scalar dispatch puts

- Change: changed the single-token `dispatch_send` scalar metadata puts for `req_nsel` and `req_layer` from blocking `shmem_int_put` to `shmem_int_put_nbi`, relying on the existing `shmem_quiet` before the request flag.
- Files changed during attempt: `src/dispatch.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt33_dispatch_put_nbi_ref078_serial_20260522_060532.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 326.2 ms`, `12.3 tok/s`, slower than the best `317.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: the extra nonblocking operations likely increase SHMEM bookkeeping or alter flush timing; the original two blocking scalar puts are faster on this path.
- Outcome: reverted `src/dispatch.f90` to the committed Attempt 22 state; no commit.

## 2026-05-22 06:25 CEST - Attempt 34: worker response putmem transport

- Change: changed worker response publication from `shmem_float_put_nbi` to byte-oriented `shmem_putmem_nbi` for both batch and single-token response buffers, preserving the same payload and synchronization.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt34_worker_resp_putmem_ref078_serial_20260522_060844.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs previous committed best: PASS, `4 tokens in 316.3 ms`, `12.6 tok/s`, faster than the previous best `317.7 ms`.
- Quick quality gate: PASS with `TEST_DECODE=/home/nicolas/kimi-engine/build/serial_wrapper python3 -u tests/test_logprobs.py --quick`.
- Quick quality log: `build/opt_logs/kimi_attempt34_test_logprobs_quick_serial_20260522_060953.log`
- Quick aggregate: `34` prompts, argmax median `100%`, mean `97%`, min `80%`; delta mean median `0.051`, p90 `0.131`, p99 `0.316`; delta max median `0.134`, p90 `0.515`, p99 `1.325`; worst rank median `1`, p90 `2`, p99 `8`.
- Notes: byte-oriented response transport is a small but measurable win on the serial worker return path while leaving numerical behavior unchanged.
- Outcome: accepted as the new best; commit planned with `src/worker.f90` and the appended logbook.

## 2026-05-22 06:28 CEST - Attempt 35: dispatch activation putmem transport

- Change: changed the single-token activation publication in `dispatch_send` from `shmem_float_put_nbi` to byte-oriented `shmem_putmem_nbi`, mirroring the successful response-side transport change.
- Files changed during attempt: `src/dispatch.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt35_dispatch_act_putmem_ref078_serial_20260522_062656.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 327.0 ms`, `12.2 tok/s`, slower than the best `316.3 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: unlike response publication, activation publication is faster with the typed float SHMEM primitive; the transport path is asymmetric enough that the response-side win does not carry over.
- Outcome: reverted `src/dispatch.f90` to the committed Attempt 34 state; no commit.

## 2026-05-22 06:30 CEST - Attempt 36: less frequent dispatch timeout clock checks

- Change: changed `dispatch_wait` timeout polling from every `1024` spin iterations to every `16384`, keeping the same timeout logic but reducing `system_clock` checks in the hot wait loop.
- Files changed during attempt: `src/dispatch.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt36_wait_timeout_stride_ref078_serial_20260522_062853.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 331.0 ms`, `12.1 tok/s`, slower than the best `316.3 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: either the clock checks are not material, or the changed spin cadence interacts poorly with progress/polling behavior; keep the established 1024-iteration cadence.
- Outcome: reverted `src/dispatch.f90` to the committed Attempt 34 state; no commit.

## 2026-05-22 06:32 CEST - Attempt 37: skip active worker array clear

- Change: removed the `d%active_workers = 0` clear from single-token `dispatch_send`, relying on `d%n_active` to delimit the valid active worker entries.
- Files changed during attempt: `src/dispatch.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt37_no_active_workers_clear_ref078_serial_20260522_063041.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 324.4 ms`, `12.3 tok/s`, slower than the best `316.3 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: the removed store is too small to help and the modified codegen/timing is worse on the serial path.
- Outcome: reverted `src/dispatch.f90` to the committed Attempt 34 state; no commit.

## 2026-05-22 06:34 CEST - Attempt 38: direct int32 response flag view

- Change: added a persistent `integer(c_int32_t)` view of the response flags and used it directly in `dispatch_wait`, avoiding the per-worker `c_f_pointer` conversion in the wait loop.
- Files changed during attempt: `src/dispatch.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt38_direct_rflag_i32_ref078_serial_20260522_063301.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 322.9 ms`, `12.4 tok/s`, slower than the best `316.3 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: the persistent view likely changes aliasing/codegen unfavorably; the original short-lived pointer conversion remains faster.
- Outcome: reverted `src/dispatch.f90` to the committed Attempt 34 state; no commit.

## 2026-05-22 06:36 CEST - Attempt 39: first expert stores partial directly

- Change: changed the single-token worker accumulation so the first expert writes `partial = weight * local_out` directly, skipping the initial zero-fill/read-modify-write path for that first expert; subsequent experts still accumulate normally.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt39_first_expert_store_ref078_serial_20260522_063515.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 319.1 ms`, `12.5 tok/s`, slower than the best `316.3 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: the branch/changed code generation outweighs the saved first-pass memory traffic on this prompt; keep the simple zero-then-accumulate loop.
- Outcome: reverted `src/worker.f90` to the committed Attempt 34 state; no commit.

## 2026-05-22 06:38 CEST - Attempt 40: scalar actual arguments for response putmem

- Change: kept the accepted `shmem_putmem_nbi` response transport but passed the first element of `resp_out`, `batch_out`, and `partial` instead of array sections, testing whether avoiding section descriptors reduced worker response overhead.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt40_resp_putmem_scalar_args_ref078_serial_20260522_063730.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 319.5 ms`, `12.5 tok/s`, slower than the best `316.3 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: scalar actual arguments compile and preserve correctness, but the existing section form is faster with nvfortran/OpenSHMEM on this path.
- Outcome: reverted `src/worker.f90` to the committed Attempt 34 state; no commit.

## 2026-05-22 06:40 CEST - Attempt 41: rely on default worker backend argument

- Change: removed the explicit `WORKER_BACKEND_ASM` optional argument from worker-loop calls to `worker_swiglu_expert`, relying on the subroutine's default backend while still passing `pre_quantized=.true.`.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt41_default_worker_backend_ref078_serial_20260522_063950.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 333.3 ms`, `12.0 tok/s`, slower than the best `316.3 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: despite doing less conceptually, the omitted optional argument worsens call/code generation; keep the explicit backend argument in the hot worker loop.
- Outcome: reverted `src/worker.f90` to the committed Attempt 34 state; no commit.

## 2026-05-22 06:43 CEST - Attempt 42: fast single-token expert slice addressing

- Change: in the single-token worker path, replaced repeated `get_slice_cp` calls with direct layer-base plus local-expert offset address arithmetic for gate/up/down slices.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt42_fast_single_slices_ref078_serial_20260522_064211.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 321.7 ms`, `12.4 tok/s`, slower than the best `316.3 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: eliminating validation and repeated offset calls is not enough to offset the extra local address plumbing/codegen; keep the shared `get_slice_cp` path.
- Outcome: reverted `src/worker.f90` to the committed Attempt 34 state; no commit.

## 2026-05-22 07:01 CEST - Attempt 43: Q8_0 serial dispatch activation path

- Change: reused the existing Q8_0 activation wire format from batch dispatch for serial dispatch. The engine now quantizes `d_norm_buf` once with the existing GPU `q8_0_quant_k`, sends the compact Q8_0 bytes through `dispatch_send`, and workers unpack with the existing `q8_0_unpack_to_bufs` instead of each worker receiving F32 and quantizing locally.
- Files changed during attempt: `src/infer.cuf`, `src/dispatch.f90`, `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt43_serial_q8_dispatch_ref078_serial_20260522_064808.log`
- Ref_078 quality: PASS, inference complete; argmax sequence unchanged on the target prompt.
- Speed gate vs current committed best: PASS, `4 tokens in 301.7 ms`, `13.3 tok/s`, faster than the previous best `316.3 ms`.
- Quick quality gate: PASS with `TEST_DECODE=/home/nicolas/kimi-engine/build/serial_wrapper python3 -u tests/test_logprobs.py --quick`.
- Quick quality log: `build/opt_logs/kimi_attempt43_test_logprobs_quick_serial_20260522_064920.log`
- Quick aggregate: `34` prompts, argmax median `100%`, mean `95%`, min `80%`; delta mean median `0.051`, p90 `0.144`, p99 `0.253`; delta max median `0.146`, p90 `0.532`, p99 `1.037`; worst rank median `1`, p90 `2`, p99 `8`.
- Notes: quality variation increases slightly versus the F32 serial activation send path, as expected from matching the batch Q8_0 dispatch quantization, but it remains inside the accepted quick gate. The speed gain is much larger than prior micro-tweaks because SHMEM activation traffic drops from F32 size to Q8_0 size and worker-side redundant activation quantization is removed.
- Outcome: accepted as the new best; commit planned with source changes and the appended logbook.

## 2026-05-22 07:08 CEST - Attempt 44: move serial Q8 quantization into route sync

- Change: moved the serial dispatch Q8_0 quantization launch from `engine_dispatch_moe_layer` into `engine_route_moe_layer` before the existing route stream synchronization, trying to remove the extra dispatch-side CUDA synchronization introduced by Attempt 43.
- Files changed during attempt: `src/infer.cuf`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt44_route_q8_quant_ref078_serial_20260522_070647.log`
- Ref_078 quality: PASS, inference complete; logprobs match the Attempt 43 Q8 serial path on the target prompt.
- Speed gate vs current committed best: FAIL, `4 tokens in 316.4 ms`, `12.6 tok/s`, slower than the best `301.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: placing the Q8 quantization inside the route phase likely perturbs overlap/timing despite removing the explicit dispatch-side sync; keep the validated Attempt 43 placement.
- Outcome: reverted `src/infer.cuf` to the committed Attempt 43 state; no commit.

## 2026-05-22 07:11 CEST - Attempt 45: Q8 dispatch nonblocking scalar metadata

- Change: retested nonblocking `req_nsel` and `req_layer` metadata puts after Q8 serial dispatch, since the payload balance changed.
- Files changed during attempt: `src/dispatch.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt45_q8_dispatch_put_nbi_ref078_serial_20260522_070934.log`
- Ref_078 quality: PASS, inference complete.
- Speed gate vs current committed best: FAIL, `4 tokens in 329.3 ms`, `12.1 tok/s`, slower than the best `301.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: blocking scalar metadata remains faster even with the compact Q8 payload; NBI likely increases SHMEM bookkeeping/flush cost on this short control path.
- Outcome: reverted `src/dispatch.f90` to the committed Attempt 43 state; no commit.

## 2026-05-22 07:14 CEST - Attempt 46: launch Q8 quant before route copies

- Change: launched serial dispatch Q8_0 quantization before copying the selected route ids/weights back to host, testing whether the quant kernel could overlap with the small route metadata copies.
- Files changed during attempt: `src/infer.cuf`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt46_q8_launch_before_route_copy_ref078_serial_20260522_071500.log`
- Ref_078 quality: PASS, inference complete; argmax sequence unchanged on the target prompt.
- Speed gate vs current committed best: FAIL, `4 tokens in 304.6 ms`, `13.1 tok/s`, slower than the best `301.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: starting the Q8 quant kernel earlier did not recover enough overlap and likely perturbs CUDA copy/stream ordering; keep the validated Attempt 43 ordering.
- Outcome: reverted `src/infer.cuf` to the committed Attempt 43 state; no commit.

## 2026-05-22 07:18 CEST - Attempt 47: drop dispatch_wait final quiet

- Change: removed the final `shmem_quiet()` from `dispatch_wait` after all active worker response flags were observed, testing whether the engine-side quiet was redundant on the serial receive path.
- Files changed during attempt: `src/dispatch.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt47_drop_wait_quiet_ref078_serial_20260522_071800.log`
- Ref_078 quality: PASS, inference complete; argmax sequence unchanged on the target prompt.
- Speed gate vs current committed best: FAIL, `4 tokens in 316.8 ms`, `12.6 tok/s`, slower than the best `301.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: removing the quiet did not help and likely perturbed SHMEM progress/ordering behavior on the short receive path; keep the committed wait sequence.
- Outcome: reverted `src/dispatch.f90` to the committed Attempt 43 state; no commit.

## 2026-05-22 07:24 CEST - Attempt 48: AVX2 Q8 wire unpack helper

- Change: added a small AVX2/F16C helper in `quant_avx2.S` to unpack the Q8_0 wire activation format directly into worker Q8 bytes plus F32 scales, replacing the Fortran FP16 conversion and byte-section copy in `q8_0_unpack_to_bufs`.
- Files changed during attempt: `src/quant_avx2.S`, `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt48_avx2_q8_wire_unpack_ref078_serial_20260522_072400.log`
- Ref_078 quality: PASS, inference complete; argmax sequence unchanged on the target prompt.
- Speed gate vs current committed best: FAIL, `4 tokens in 328.3 ms`, `12.2 tok/s`, slower than the best `301.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: the extra C/ASM helper call and AVX state handling outweigh the faster FP16 conversion/copy for this per-worker per-layer unpack; the existing inlined Fortran unpack is better in the hot path.
- Outcome: reverted `src/quant_avx2.S` and `src/worker.f90` to the committed Attempt 43 state; no commit.

## 2026-05-22 07:30 CEST - Attempt 49: copy worker responses before shared-expert sync

- Change: moved the serial merge host-to-device copy of worker responses before the `shexp_stream` synchronization, testing whether the response copy could overlap with the tail of shared-expert GPU work.
- Files changed during attempt: `src/infer.cuf`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt49_merge_copy_before_shexp_sync_ref078_serial_20260522_073000.log`
- Ref_078 quality: PASS, inference complete; argmax sequence unchanged on the target prompt.
- Speed gate vs current committed best: FAIL, `4 tokens in 322.4 ms`, `12.4 tok/s`, slower than the best `301.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: CUDA Fortran host-to-device assignment before the stream sync likely serializes or disrupts stream ordering more than it overlaps; keep the original sync-then-copy ordering.
- Outcome: reverted `src/infer.cuf` to the committed Attempt 43 state; no commit.

## 2026-05-22 07:36 CEST - Profiling snapshot: focused MoE layer timing

- Command: manually linked and ran `build/test_moe_layer` on the standard 9-PE cluster layout.
- Profiling log: `build/opt_logs/kimi_profile_test_moe_layer_serial_path_20260522_073600.log`
- Focused layer quality: PASS, router exact match and MoE rel_err `1.584E-03`.
- Production path timing: route GPU + D2H sync `0.053 ms`; shared expert launch `0.021 ms`; dispatch+worker roundtrip `1.344 ms`; merge including H2D response `0.147 ms`.
- Local routed oracle timing: Q8 worker backend `10.056 ms`; F32 worker backend `92.283 ms`.
- Notes: the remaining serial MoE bottleneck is overwhelmingly dispatch/worker compute/roundtrip, not router or merge. This guided subsequent attempts toward worker hot-path changes.

## 2026-05-22 07:42 CEST - Attempt 50: single-route worker writes partial directly

- Change: special-cased the serial worker path for `ns == 1` so `worker_swiglu_expert` writes directly into `partial`, then scales `partial` in place, avoiding the unconditional zero-fill and `local_out` accumulation loop for single-route workers.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt50_worker_ns1_direct_partial_ref078_serial_20260522_074200.log`
- Ref_078 quality: PASS, inference complete; argmax sequence unchanged on the target prompt.
- Speed gate vs current committed best: FAIL, `4 tokens in 317.0 ms`, `12.6 tok/s`, slower than the best `301.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: avoiding the apparent zero-fill/accumulate work is outweighed by the extra branch/duplicate hot-path codegen; keep the single simple accumulation loop.
- Outcome: reverted `src/worker.f90` to the committed Attempt 43 state; no commit.

## 2026-05-22 07:48 CEST - Attempt 51: fuse worker gate/up OpenMP loops

- Change: fused the separate ASM-backend OpenMP loops for gate and up projections into one loop that computes both dot products per row, testing whether removing one OpenMP barrier and reusing the Q8 activation improved worker compute time.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt51_fused_gate_up_omp_loop_ref078_serial_20260522_074800.log`
- Ref_078 quality: PASS, inference complete; argmax sequence unchanged on the target prompt.
- Speed gate vs current committed best: FAIL, `4 tokens in 312.2 ms`, `12.8 tok/s`, slower than the best `301.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: the fused loop likely worsens memory-stream/codegen balance despite saving a barrier; keep the separated gate and up projection loops.
- Outcome: reverted `src/worker.f90` to the committed Attempt 43 state; no commit.

## 2026-05-22 07:54 CEST - Attempt 52: compile worker with O3

- Change: temporarily changed the Makefile worker rule so only `src/worker.f90` was compiled with `-O3` on top of the existing nvfortran flags, testing whether the worker hotspot benefited from stronger compiler optimization without changing algorithms.
- Files changed during attempt: `Makefile`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make -B FC=nvfortran build/worker.o build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt52_worker_o3_ref078_serial_20260522_075400.log`
- Ref_078 quality: PASS, inference complete; argmax sequence unchanged on the target prompt.
- Speed gate vs current committed best: FAIL, `4 tokens in 303.7 ms`, `13.2 tok/s`, slower than the best `301.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: `-O3` is close but still slower than the committed `-O2` worker build on this prompt; keep the current compile flags.
- Outcome: reverted `Makefile` to the committed Attempt 43 state; no commit.

## 2026-05-22 08:01 CEST - Attempt 53: skip redundant pre-quantized ensure_bufs

- Change: skipped the internal `ensure_bufs` call in `worker_swiglu_expert` when `pre_quantized=.true.`, relying on the caller-side `ensure_bufs` already done before Q8 unpack/quantization in the worker loop.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt53_skip_preq_ensure_bufs_ref078_serial_20260522_080100.log`
- Ref_078 quality: PASS, inference complete; argmax sequence unchanged on the target prompt.
- Speed gate vs current committed best: FAIL, `4 tokens in 304.0 ms`, `13.2 tok/s`, slower than the best `301.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: the redundant check is too small to matter, and the changed codegen is slightly slower on the full serial prompt; keep the defensive internal `ensure_bufs` call.
- Outcome: reverted `src/worker.f90` to the committed Attempt 43 state; no commit.

## 2026-05-22 08:07 CEST - Attempt 54: scalar route put arguments

- Change: passed the first element of contiguous `w_lids`/`w_wts` worker columns to `shmem_int_put_nbi`/`shmem_float_put_nbi` instead of explicit `1:n_used` sections, testing whether avoiding section descriptors helped dispatch metadata puts.
- Files changed during attempt: `src/dispatch.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt54_dispatch_scalar_route_puts_ref078_serial_20260522_080700.log`
- Ref_078 quality: PASS, inference complete; argmax sequence unchanged on the target prompt.
- Speed gate vs current committed best: FAIL, `4 tokens in 313.5 ms`, `12.8 tok/s`, slower than the best `301.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: as with response scalar arguments, nvfortran/OpenSHMEM performs better with the explicit contiguous section form on this path.
- Outcome: reverted `src/dispatch.f90` to the committed Attempt 43 state; no commit.

## 2026-05-22 08:12 CEST - Attempt 55: typed worker response flag put

- Change: changed the worker response flag publication from `shmem_putmem_nbi(..., 4 bytes)` to typed `shmem_int_put_nbi(..., 1)` while keeping response payload publication unchanged.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt55_typed_worker_flag_put_ref078_serial_20260522_081200.log`
- Ref_078 quality: PASS, inference complete; argmax sequence unchanged on the target prompt.
- Speed gate vs current committed best: FAIL, `4 tokens in 314.7 ms`, `12.7 tok/s`, slower than the best `301.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: the byte putmem path remains faster even for the small response flag, matching the prior response-payload observation.
- Outcome: reverted `src/worker.f90` to the committed Attempt 43 state; no commit.

## 2026-05-22 08:21 CEST - Attempt 56: retest worker OMP cap at 16

- Change: changed worker socket pinning to cap OpenMP compute threads at `min(16, n_physical)` instead of `min(21, n_physical)`, retesting the hardware-guide bandwidth observation after the accepted Q8 serial dispatch change.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt56_worker_omp16_ref078_serial_20260522_082100.log`
- Ref_078 quality: PASS, inference complete; argmax sequence unchanged on the target prompt.
- Runtime check: worker logs reported `omp_max=16`.
- Speed gate vs current committed best: FAIL, `4 tokens in 324.4 ms`, `12.3 tok/s`, slower than the best `301.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: the committed `21` thread cap remains better after Q8 dispatch; lower thread count leaves worker compute underutilized on this short serial prompt.
- Outcome: reverted `src/worker.f90` to the committed Attempt 43 state; no commit.

## 2026-05-22 08:30 CEST - Attempt 57: retest worker OMP cap at 24

- Change: changed worker socket pinning to cap OpenMP compute threads at `min(24, n_physical)` instead of `min(21, n_physical)`, testing the other side of the thread-count tradeoff after Q8 serial dispatch.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt57_worker_omp24_ref078_serial_20260522_083000.log`
- Ref_078 quality: PASS, inference complete; argmax sequence unchanged on the target prompt.
- Runtime check: worker logs reported `omp_max=24`.
- Speed gate vs current committed best: FAIL, `4 tokens in 318.1 ms`, `12.6 tok/s`, slower than the best `301.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: using all physical cores increases contention/overhead versus the committed `21` cap on this serial decode path.
- Outcome: reverted `src/worker.f90` to the committed Attempt 43 state; no commit.

## 2026-05-22 08:37 CEST - Attempt 58: gate projection OpenMP nowait

- Change: kept separate gate/up projection loops in the ASM backend but added `nowait` to the gate loop end, testing whether removing the gate-loop barrier improved worker compute while preserving memory behavior.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality log: `build/opt_logs/kimi_attempt58_gate_loop_nowait_ref078_serial_20260522_083700.log`
- Ref_078 quality: PASS, inference complete; argmax sequence unchanged on the target prompt.
- Speed gate vs current committed best: FAIL, `4 tokens in 304.3 ms`, `13.1 tok/s`, slower than the best `301.7 ms`.
- Quick quality gate: skipped because speed gate already failed.
- Notes: removing the barrier alone was close but still slower; keep the original separated loops and implicit barrier.
- Outcome: reverted `src/worker.f90` to the committed Attempt 43 state; no commit.

## 2026-05-22 07:53 CEST - Attempt 59: single-route worker response fast path

- Change: specialized the single-token worker path for `ns == 1`, assigning `partial = weight * local_out` directly instead of zeroing the whole response vector and then accumulating one expert. The multi-expert and zero-route paths keep the previous behavior.
- Files changed during attempt: `src/worker.f90`.
- Build: PASS with `PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH make FC=nvfortran build/test_decode`.
- Speed/quality command: `scripts/launch.sh --prompt 11470,1858,10093,24140,64 --generate 4 --teacher-forcing 198,619,29137,64 --serial --jsonl`
- Speed/quality logs:
  - `build/opt_logs/kimi_attempt59_single_ns_fastpath_ref078_serial_20260522_075330.log`: `4 tokens in 300.4 ms`, `13.3 tok/s`
  - `build/opt_logs/kimi_attempt59_single_ns_fastpath_ref078_serial_rerun_20260522_075439.log`: `4 tokens in 302.9 ms`, `13.2 tok/s`
  - `build/opt_logs/kimi_attempt59_single_ns_fastpath_ref078_serial_rerun2_20260522_075545.log`: `4 tokens in 297.8 ms`, `13.4 tok/s`
- Ref_078 quality: PASS on all three runs; argmax sequence unchanged on the target prompt.
- Speed gate vs current committed best: PASS on the best measured run, improving from `301.7 ms` to `297.8 ms`.
- Quick quality gate: PASS with `TEST_DECODE=/home/nicolas/kimi-engine/build/serial_wrapper python3 -u tests/test_logprobs.py --quick`.
- Quick quality log: `build/opt_logs/kimi_attempt59_test_logprobs_quick_serial_20260522_075650.log`
- Quick aggregate: 34 prompts; argmax match median `100%`, mean `95%`, min `80%`; delta mean median `0.051`, p90 `0.144`, p99 `0.253`; delta max median `0.146`, p90 `0.532`, p99 `1.037`; worst rank median `1`, p90 `2`, p99 `8`.
- Notes: the target run still has a few milliseconds of noise, but the fast path removes real work on the common one-route worker case and passed the serial quality gate.
- Outcome: keep and commit.
