#!/bin/bash
# Validate engine against exact-weight llama.cpp reference vectors.
#
# Usage:
#   scripts/validate.sh [--quick | --all]
#
# --quick (default): prompts <= 50 tokens (~15 min, ~20 tests)
# --all:  all 89 prompts (~3h)
#
# Environment:
#   KIMI_DEFAULTS_FILE loads shared fallback values.
#   KIMI_CUDA_DEVICE selects the logical CUDA device for the engine PE.
#   KIMI_NP overrides the total oshrun PE count; otherwise CLUSTER_HOSTS is summed.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${KIMI_ENGINE_ROOT:-$(cd -- "$script_dir/.." && pwd)}"
defaults_file="${KIMI_DEFAULTS_FILE:-$ROOT/kimi-common.env}"
if [[ ! -f "$defaults_file" ]]; then
    echo "error: defaults file not found: $defaults_file" >&2
    exit 2
fi
source "$defaults_file"
KIMI_K26_GGUF_DIR="${KIMI_K26_GGUF_DIR:-$KIMI_DEFAULT_K26_GGUF_DIR}"
GGUF="${GGUF:-$KIMI_K26_GGUF_DIR/$KIMI_DEFAULT_GGUF_SHARD}"
MODE="${1:---quick}"
REF_DIR="${KIMI_REF_DIR:-$ROOT/tests/vectors/lmsys}"
LOG_DIR="${KIMI_VALIDATE_LOG_DIR:-${TMPDIR:-/tmp}/kimi-validate-$$}"
BUILDDIR="${BUILDDIR:-$KIMI_DEFAULT_BUILDDIR}"
TEST_DECODE="${TEST_DECODE:-$KIMI_DEFAULT_TEST_DECODE}"
if [[ "$TEST_DECODE" = /* ]]; then
    TEST_DECODE_PATH="$TEST_DECODE"
else
    TEST_DECODE_PATH="$ROOT/$TEST_DECODE"
fi
REMOTE_ROOT="${KIMI_REMOTE_ROOT:-$ROOT}"
GPU_HOST="${GPU_HOST:-$KIMI_DEFAULT_GPU_HOST}"
CLUSTER_HOSTS="${CLUSTER_HOSTS:-$KIMI_DEFAULT_CLUSTER_HOSTS}"
CLUSTER_SSH_HOSTS="${KIMI_CLUSTER_SSH_HOSTS:-$(printf '%s' "$CLUSTER_HOSTS" | tr ',' '\n' | sed 's/:.*//' | awk '!seen[$0]++' | paste -sd ' ' -)}"
OSHRUN="${OSHRUN:-$KIMI_DEFAULT_OSHRUN}"

NVHPC_HOME="${NVHPC_HOME:-$KIMI_DEFAULT_NVHPC_HOME}"
CUDA_VERSION="${CUDA_VERSION:-$KIMI_DEFAULT_CUDA_VERSION}"
NV_BIN="${NVHPC_BIN:-$NVHPC_HOME/compilers/bin}"
if [ -z "${HPCX_OMPI_HOME:-}" ]; then
    hpcx_base="$NVHPC_HOME/comm_libs/$CUDA_VERSION/hpcx"
    if [ -d "$hpcx_base" ]; then
        HPCX_OMPI_HOME="$(find "$hpcx_base" -maxdepth 3 -type d -path '*/ompi' | sort | head -n 1)"
    else
        HPCX_OMPI_HOME=""
    fi
fi
HPCX_BIN="${HPCX_BIN:-${HPCX_OMPI_HOME:+$HPCX_OMPI_HOME/bin}}"
HPCX_LIB="${HPCX_LIB:-${HPCX_OMPI_HOME:+$HPCX_OMPI_HOME/lib}}"

mkdir -p "$LOG_DIR"

echo "=== kimi-engine logprob validation ==="
echo "Mode: $MODE | Logs: $LOG_DIR"
echo

if [ ! -f "$TEST_DECODE_PATH" ]; then
    echo "ERROR: $TEST_DECODE_PATH missing. Run make FC=nvfortran"; exit 1
fi

# Kill stale
for node in $CLUSTER_SSH_HOSTS; do
    ssh -o ConnectTimeout=3 "$node" "pkill -9 -f test_decode; pkill -9 -f oshrun" 2>/dev/null || true
done
sleep 3

MAX_TOK=$( [ "$MODE" = "--all" ] && echo 9999 || echo 50 )

python3 - "$REF_DIR" "$LOG_DIR" "$MAX_TOK" "$GGUF" "$REMOTE_ROOT" "$NV_BIN" "$HPCX_BIN" "$HPCX_LIB" "$GPU_HOST" "$CLUSTER_HOSTS" "$OSHRUN" "$TEST_DECODE" << 'PYEOF'
import json, subprocess, sys, time, os, struct, shlex

REF_DIR = sys.argv[1]
LOG_DIR = sys.argv[2]
MAX_TOK = int(sys.argv[3])
GGUF = sys.argv[4]
ROOT = sys.argv[5]
NV_BIN = sys.argv[6]
HPCX_BIN = sys.argv[7]
HPCX_LIB = sys.argv[8]
GPU_HOST = sys.argv[9]
CLUSTER_HOSTS = sys.argv[10]
OSHRUN = sys.argv[11]
TEST_DECODE = sys.argv[12]

def cluster_slot_sum(spec):
    total = 0
    for entry in spec.split(","):
        entry = entry.strip()
        if not entry:
            continue
        slots = entry.rsplit(":", 1)[1] if ":" in entry else "1"
        try:
            n = int(slots)
        except ValueError as exc:
            raise SystemExit(f"invalid CLUSTER_HOSTS slot count: {slots}") from exc
        if n <= 0:
            raise SystemExit(f"invalid CLUSTER_HOSTS slot count: {slots}")
        total += n
    if total <= 0:
        raise SystemExit("CLUSTER_HOSTS must contain at least one PE")
    return total

try:
    NP = int(os.environ.get("KIMI_NP") or cluster_slot_sum(CLUSTER_HOSTS))
except ValueError as exc:
    raise SystemExit("KIMI_NP must be a positive integer") from exc
if NP <= 0:
    raise SystemExit("KIMI_NP must be a positive integer")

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

def parse_jsonl_argmax_ids(output):
    """Return argmax token IDs from test_decode JSONL logprob records."""
    records = []
    errors = []
    for lineno, line in enumerate(output.splitlines(), 1):
        text = line.strip()
        if not text.startswith("JSONL "):
            continue
        try:
            record = json.loads(text[6:])
        except json.JSONDecodeError as exc:
            errors.append(f"line {lineno}: invalid JSONL record: {exc}")
            continue
        if record.get("type") != "logprobs":
            continue
        try:
            position = int(record["position"])
            argmax = int(record["argmax"])
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"line {lineno}: missing/invalid position or argmax: {exc}")
            continue
        records.append((position, argmax))
    records.sort(key=lambda item: item[0])
    return [argmax for _, argmax in records], errors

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

    path_parts = [p for p in (NV_BIN, HPCX_BIN) if p]
    env_lines = []
    if path_parts:
        env_lines.append("export PATH=" + shlex.quote(":".join(path_parts)) + ":$PATH")
    if HPCX_LIB:
        env_lines.append("export LD_LIBRARY_PATH=" + shlex.quote(HPCX_LIB) + ":${LD_LIBRARY_PATH:-}")
    for name in ("KIMI_CUDA_DEVICE", "CUDA_VISIBLE_DEVICES"):
        if name in os.environ:
            env_lines.append(f"export {name}=" + shlex.quote(os.environ[name]))
    env = "\n".join(env_lines)
    # test_decode emits one scored position for the prompt tail, then one more
    # after each generated input. Request n_gen-1 generated inputs so JSONL has
    # exactly n_gen comparable scored positions.
    n_engine_generate = max(0, n_gen - 1)

    script = f"""cd {shlex.quote(ROOT)}
{env}
export UCX_WARN_UNUSED_ENV_VARS=n
export OMP_NUM_THREADS=16
export OMP_PLACES=cores
export OMP_PROC_BIND=false
{shlex.quote(OSHRUN)} -np {NP} \\
  --host {shlex.quote(CLUSTER_HOSTS)} \\
  --bind-to socket --map-by :OVERSUBSCRIBE \\
  {shlex.quote(TEST_DECODE)} {shlex.quote(GGUF)} --prompt {shlex.quote(prompt_arg)} --generate {n_engine_generate} --jsonl
"""

    try:
        result = subprocess.run(
            ["ssh", GPU_HOST, "bash"],
            input=script, capture_output=True, text=True, timeout=300
        )
        output = result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        output = "TIMEOUT"

    with open(log_file, "w") as f:
        f.write(output)

    engine_ids, parse_errors = parse_jsonl_argmax_ids(output)
    if parse_errors:
        print(f"  Got:      INVALID JSONL")
        for err in parse_errors[:3]:
            print(f"    {err}")
        fail_tests += 1
        time.sleep(5)
        continue

    if not engine_ids:
        print(f"  Got:      CRASH/TIMEOUT (no JSONL logprob records)")
        print(f"  Log:      {log_file}")
        fail_tests += 1
        time.sleep(5)
        continue

    if len(engine_ids) < len(ref_tokens):
        print(f"  Got:      INCOMPLETE ({len(engine_ids)}/{len(ref_tokens)} JSONL positions)")
        print(f"  Log:      {log_file}")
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
