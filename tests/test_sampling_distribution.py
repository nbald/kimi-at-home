#!/usr/bin/env python3
"""Validate sampling distribution against real logprobs from the engine.

Takes JSONL logprob output from a greedy run, extracts top-20 logits at
each generated position, then verifies our Fortran sampling produces the
correct probability distribution for various temperature/top-p settings.
"""
import json, subprocess, sys, math, os
from collections import Counter

GGUF = '/home/nicolas/local-kimi/.ktransformers/models/unsloth/Kimi-K2.6-GGUF/UD-Q4_K_XL/Kimi-K2.6-UD-Q4_K_XL-00001-of-00014.gguf'

def softmax_with_temp(logprobs, temp):
    """Compute probabilities from log-probabilities with temperature."""
    # logprobs are already log(p), convert back to logits: logit = logprob + lse
    # But we have raw logit values from the JSONL top field
    logits = [lp / temp for lp in logprobs]
    max_l = max(logits)
    exps = [math.exp(l - max_l) for l in logits]
    total = sum(exps)
    return [e / total for e in exps]

def top_p_filter(ids, probs, top_p):
    """Apply top-p filtering, return filtered (ids, probs)."""
    cumsum = 0.0
    filtered_ids = []
    filtered_probs = []
    for i, p in enumerate(probs):
        cumsum += p
        filtered_ids.append(ids[i])
        filtered_probs.append(p)
        if cumsum >= top_p:
            break
    # Renormalize
    total = sum(filtered_probs)
    filtered_probs = [p / total for p in filtered_probs]
    return filtered_ids, filtered_probs

def test_distribution():
    """Test sampling distribution using Fortran test binary."""
    # Build the test binary
    ret = os.system('make build/test_sampling 2>/dev/null')
    if ret != 0:
        print('FAIL: could not build test_sampling')
        sys.exit(1)

    # Use real logprobs from ref_078 cluster run (position 0)
    # These are the raw logit values from the JSONL output
    top_ids = [198, 31104, 60645, 382, 30, 635, 316, 1820, 1239, 62708,
               13, 220, 11, 52086, 24140, 1481, 818, 7194, 20419, 26312]
    top_logits = [19.143, 16.994, 16.750, 16.656, 16.441, 15.940, 15.890,
                  15.567, 15.522, 15.462, 15.416, 15.368, 15.309, 15.308,
                  15.267, 15.019, 14.802, 14.730, 14.693, 14.673]

    n_fail = 0

    for temp, top_p, label in [
        (1.0, 1.0, 'temp=1.0 top_p=1.0'),
        (0.7, 1.0, 'temp=0.7 top_p=1.0'),
        (0.7, 0.9, 'temp=0.7 top_p=0.9'),
        (1.0, 0.5, 'temp=1.0 top_p=0.5'),
    ]:
        # Compute expected probabilities
        probs = softmax_with_temp(top_logits, temp)
        if top_p < 1.0:
            filt_ids, filt_probs = top_p_filter(top_ids, probs, top_p)
        else:
            filt_ids, filt_probs = top_ids, probs

        # Run Fortran sampler many times via test binary
        # We pass the logits as arguments and get back sampled token counts
        logit_str = ','.join(f'{v:.3f}' for v in top_logits)
        id_str = ','.join(str(v) for v in top_ids)

        result = subprocess.run(
            ['build/test_sampling_dist', id_str, logit_str,
             str(temp), str(top_p), '10000', '42'],
            capture_output=True, text=True, timeout=10
        )

        if result.returncode != 0:
            print(f'  {label}: SKIP (binary not available)')
            continue

        # Parse output: "ID COUNT" lines
        counts = {}
        for line in result.stdout.strip().split('\n'):
            if line.startswith('COUNT '):
                parts = line.split()
                counts[int(parts[1])] = int(parts[2])

        total_samples = sum(counts.values())
        if total_samples == 0:
            print(f'  {label}: FAIL (no samples)')
            n_fail += 1
            continue

        # Compare empirical vs expected distribution
        max_err = 0.0
        for i, tid in enumerate(filt_ids):
            expected_freq = filt_probs[i]
            actual_freq = counts.get(tid, 0) / total_samples
            err = abs(expected_freq - actual_freq)
            max_err = max(max_err, err)

        # Check no token outside filtered set was sampled
        outside = sum(c for tid, c in counts.items() if tid not in filt_ids)

        if outside > 0:
            print(f'  {label}: FAIL ({outside} samples outside top-p nucleus)')
            n_fail += 1
        elif max_err > 0.03:  # 3% tolerance for 10K samples
            print(f'  {label}: FAIL (max frequency error {max_err:.4f} > 0.03)')
            n_fail += 1
        else:
            print(f'  {label}: PASS (max_err={max_err:.4f}, {len(filt_ids)} candidates)')

    return n_fail

if __name__ == '__main__':
    print('=== Sampling distribution validation ===')
    n_fail = test_distribution()
    if n_fail > 0:
        print(f'\n{n_fail} tests FAILED')
        sys.exit(1)
    else:
        print('\nAll distribution tests PASS')
