#!/bin/bash
# Validate engine against exact-weight llama.cpp reference vectors.
#
# Usage:
#   scripts/validate.sh [--quick | --all]
#
# --quick (default): prompts <= 50 tokens (~15 min, ~20 tests)
# --all:  all 89 prompts (~3h)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GGUF="/home/nicolas/local-kimi/.ktransformers/models/unsloth/Kimi-K2.6-GGUF/UD-Q4_K_XL/Kimi-K2.6-UD-Q4_K_XL-00001-of-00014.gguf"
MODE="${1:---quick}"
REF_DIR="$ROOT/tests/vectors/lmsys"
LOG_DIR="/tmp/kimi-validate-$$"

mkdir -p "$LOG_DIR"

HPCX_BIN="/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/comm_libs/12.9/hpcx/hpcx-2.25.1/ompi/bin"
HPCX_LIB="/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/comm_libs/12.9/hpcx/hpcx-2.25.1/ompi/lib"
NV_BIN="/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin"

echo "=== kimi-engine logprob validation ==="
echo "Mode: $MODE | Logs: $LOG_DIR"
echo

if [ ! -f "$ROOT/build/test_decode" ]; then
    echo "ERROR: build/test_decode missing. Run make FC=nvfortran"; exit 1
fi

# Kill stale
for node in h262-1-ib h262-2-ib h262-3-ib h262-4-ib gpu-5-ib; do
    ssh -o ConnectTimeout=3 "$node" "pkill -9 -f test_decode; pkill -9 -f oshrun" 2>/dev/null || true
done
sleep 3

MAX_TOK=$( [ "$MODE" = "--all" ] && echo 9999 || echo 50 )

python3 - "$REF_DIR" "$LOG_DIR" "$MAX_TOK" "$GGUF" "$ROOT" "$NV_BIN" "$HPCX_BIN" "$HPCX_LIB" << 'PYEOF'
import json, subprocess, re, sys, time, os, struct

REF_DIR = sys.argv[1]
LOG_DIR = sys.argv[2]
MAX_TOK = int(sys.argv[3])
GGUF = sys.argv[4]
ROOT = sys.argv[5]
NV_BIN = sys.argv[6]
HPCX_BIN = sys.argv[7]
HPCX_LIB = sys.argv[8]

# Load vocab for decoding IDs → text
def load_vocab(path):
    f = open(path, 'rb')
    f.read(4); f.read(4)
    struct.unpack('<Q', f.read(8))[0]
    n_kv = struct.unpack('<Q', f.read(8))[0]
    def rs(fl):
        n = struct.unpack('<Q', fl.read(8))[0]
        return fl.read(n).decode('utf-8','replace')
    def rv(fl, vt):
        if vt == 8: return rs(fl)
        elif vt == 9:
            at = struct.unpack('<I', fl.read(4))[0]
            al = struct.unpack('<Q', fl.read(8))[0]
            return [rv(fl, at) for _ in range(al)]
        elif vt in (4,): return struct.unpack('<I', fl.read(4))[0]
        elif vt in (5,): return struct.unpack('<i', fl.read(4))[0]
        elif vt in (6,): return struct.unpack('<f', fl.read(4))[0]
        elif vt in (10,): return struct.unpack('<Q', fl.read(8))[0]
        elif vt in (0,): return struct.unpack('<B', fl.read(1))[0]
        elif vt in (7,): return struct.unpack('<?', fl.read(1))[0]
        else: return None
    tokens = None
    for _ in range(n_kv):
        k = rs(f)
        vt = struct.unpack('<I', f.read(4))[0]
        v = rv(f, vt)
        if k == 'tokenizer.ggml.tokens': tokens = v; break
    f.close()
    return tokens

def detok(tok_str):
    return tok_str.replace('Ġ', ' ').replace('Ċ', '\n')

vocab = load_vocab(GGUF)

# Load reference vectors
refs = []
for fname in sorted(os.listdir(REF_DIR)):
    if not fname.startswith("ref_") or not fname.endswith(".json"):
        continue
    try:
        raw = open(os.path.join(REF_DIR, fname), "rb").read().decode("utf-8", errors="replace")
        v = json.loads(raw)
    except:
        continue
    n_prompt = v.get("n_prompt_tokens", len(v.get("prompt_token_ids", [])))
    if n_prompt == 0 or n_prompt > MAX_TOK:
        continue
    refs.append(v)

n_gen = 5  # compare first 5 generated tokens
print(f"Testing {len(refs)} prompts (max {MAX_TOK} prompt tokens, {n_gen} gen tokens)")
print()

pass_tests = 0
fail_tests = 0
total_pos = 0
match_pos = 0

for ti, ref in enumerate(refs):
    pid = ref["prompt_id"]
    prompt_ids = ref["prompt_token_ids"]
    n_prompt = len(prompt_ids)
    ref_tokens = ref["tokens"][:n_gen]
    prompt_text = ref["prompt"]

    # Build expected text
    ref_text = "".join(detok(t["token"]) for t in ref_tokens)

    # Truncate prompt display for readability
    if len(prompt_text) > 200:
        prompt_display = prompt_text[:100] + " [...] " + prompt_text[-50:]
    else:
        prompt_display = prompt_text

    print(f"{'='*70}")
    print(f"[{ti+1}/{len(refs)}] #{pid} ({n_prompt} prompt tok)")
    print(f"  Prompt: {prompt_display}")
    print(f"  Expected: {ref_text!r}")

    # Build --prompt arg (comma-separated token IDs, no BOS — our engine doesn't use BOS)
    prompt_arg = ",".join(str(x) for x in prompt_ids)

    log_file = os.path.join(LOG_DIR, f"test_{pid:03d}.log")

    script = f"""cd {ROOT}
export PATH={NV_BIN}:{HPCX_BIN}:$PATH
export LD_LIBRARY_PATH={HPCX_LIB}:${{LD_LIBRARY_PATH:-}}
export UCX_WARN_UNUSED_ENV_VARS=n
export OMP_NUM_THREADS=16
export OMP_PLACES=cores
export OMP_PROC_BIND=false
oshrun -np 9 \\
  --host gpu-5-ib:1,h262-1-ib:2,h262-2-ib:2,h262-3-ib:2,h262-4-ib:2 \\
  --bind-to socket --map-by :OVERSUBSCRIBE \\
  build/test_decode '{GGUF}' --prompt {prompt_arg} --generate {n_gen}
"""

    try:
        result = subprocess.run(
            ["ssh", "gpu-5-ib", "bash"],
            input=script, capture_output=True, text=True, timeout=300
        )
        output = result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        output = "TIMEOUT"

    with open(log_file, "w") as f:
        f.write(output)

    # Parse engine argmax tokens
    engine_ids = []
    m = re.search(r'prefill argmax = (\d+)', output)
    if m:
        engine_ids.append(int(m.group(1)))
    for m2 in re.finditer(r'\[\d+\] token=(\d+)', output):
        engine_ids.append(int(m2.group(1)))

    if not engine_ids:
        print(f"  Got:      CRASH/TIMEOUT")
        fail_tests += 1
        time.sleep(5)
        continue

    # Build engine text
    engine_text = "".join(detok(vocab[eid]) if eid < len(vocab) else f"[?{eid}]" for eid in engine_ids)
    print(f"  Got:      {engine_text!r}")

    # Compare positions
    test_ok = True
    n_cmp = min(len(engine_ids), len(ref_tokens))
    for i in range(n_cmp):
        total_pos += 1
        ref_id = ref_tokens[i]["id"]
        got_id = engine_ids[i]
        if ref_id == got_id:
            match_pos += 1
        else:
            test_ok = False
            ref_tok = detok(ref_tokens[i]["token"])
            got_tok = detok(vocab[got_id]) if got_id < len(vocab) else f"?{got_id}"
            lp = ref_tokens[i]["logprob"]
            # check margin
            top = ref_tokens[i].get("top_logprobs", [])
            margin = top[0]["logprob"] - top[1]["logprob"] if len(top) >= 2 else 99.0
            print(f"  ✗ pos[{i}]: expected {ref_tok!r}(id={ref_id}) got {got_tok!r}(id={got_id}) margin={margin:.1f}")

    if test_ok:
        print(f"  ✓ {n_cmp}/{n_cmp} positions match")
        pass_tests += 1
    else:
        fail_tests += 1

    print()
    time.sleep(4)

print("=" * 70)
print(f"RESULTS")
print(f"  Tests:     {pass_tests} PASS, {fail_tests} FAIL / {pass_tests + fail_tests}")
print(f"  Positions: {match_pos} match / {total_pos}")
print(f"  Logs:      {LOG_DIR}")
print()

if fail_tests > 0:
    pct = match_pos * 100 // total_pos if total_pos else 0
    print(f"VALIDATION: {pct}% positions match ({fail_tests} tests with mismatches)")
    sys.exit(1)
else:
    print("ALL TESTS PASSED")
    sys.exit(0)
PYEOF
