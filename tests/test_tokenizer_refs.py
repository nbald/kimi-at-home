#!/usr/bin/env python3
"""Validate tokenizer against all 89 llama.cpp reference vectors."""
import json, glob, subprocess, sys, os

GGUF = '/home/nicolas/local-kimi/.ktransformers/models/unsloth/Kimi-K2.6-GGUF/UD-Q4_K_XL/Kimi-K2.6-UD-Q4_K_XL-00001-of-00014.gguf'
BINARY = 'build/test_tokenizer_batch'

def main():
    files = sorted(glob.glob('tests/vectors/lmsys/ref_*.json'))
    if not files:
        print('No reference vectors found'); sys.exit(1)

    prompts = []
    expected = []
    names = []
    for f in files:
        try:
            v = json.load(open(f, encoding='utf-8', errors='replace'))
        except:
            continue
        prompts.append(v['prompt'])
        expected.append(v['prompt_token_ids'])
        names.append(os.path.basename(f))

    # Write prompts as raw binary files (avoid JSON escaping issues)
    import tempfile
    tmpdir = tempfile.mkdtemp(prefix='tok_test_')
    for i, p in enumerate(prompts):
        with open(os.path.join(tmpdir, f'{i:04d}.txt'), 'wb') as f:
            f.write(p.encode('utf-8'))

    print(f'Loaded {len(prompts)} reference vectors')

    # Run Fortran batch tokenizer with directory mode
    result = subprocess.run(
        [BINARY, GGUF, tmpdir, str(len(prompts))],
        capture_output=True, text=True, timeout=120
    )

    if result.returncode != 0:
        print('Binary failed:')
        print(result.stderr[-500:] if result.stderr else '')
        print(result.stdout[-500:] if result.stdout else '')
        sys.exit(1)

    # Parse output: each line is "IDX N id0 id1 id2 ..."
    got = {}
    for line in result.stdout.strip().split('\n'):
        if not line.startswith('TOKENS '):
            continue
        parts = line.split()
        idx = int(parts[1])
        n = int(parts[2])
        ids = [int(x) for x in parts[3:3+n]]
        got[idx] = ids

    # Compare
    n_pass = 0
    n_fail = 0
    failures = []
    for i in range(len(prompts)):
        if i not in got:
            n_fail += 1
            failures.append((names[i], 'no output'))
            continue
        g = got[i]
        e = expected[i]
        if g == e:
            n_pass += 1
        else:
            n_fail += 1
            # Find first divergence
            first_diff = -1
            for j in range(min(len(g), len(e))):
                if g[j] != e[j]:
                    first_diff = j
                    break
            if first_diff == -1:
                first_diff = min(len(g), len(e))
            failures.append((names[i], f'len {len(g)} vs {len(e)}, first diff at pos {first_diff}',
                           g[:first_diff+3] if first_diff < len(g) else g[-3:],
                           e[:first_diff+3] if first_diff < len(e) else e[-3:]))

    print(f'\nResults: {n_pass}/{n_pass+n_fail} PASS, {n_fail} FAIL')
    if failures:
        print('\nFailures:')
        for f in failures[:20]:
            print(f'  {f[0]}: {f[1]}')
            if len(f) > 2:
                print(f'    got: {f[2]}')
                print(f'    exp: {f[3]}')

    sys.exit(0 if n_fail == 0 else 1)

if __name__ == '__main__':
    main()
