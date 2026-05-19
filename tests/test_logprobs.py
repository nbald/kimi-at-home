#!/usr/bin/env python3
"""End-to-end logprob validation against llama.cpp CPU reference vectors.

Runs kimi-engine on the cluster for each reference prompt, teacher-forces
the reference continuation after the first generated position, parses JSONL
logprob records, and computes comparison metrics on the reference prefix.

Usage:
  python3 tests/test_logprobs.py [--quick] [--all] [--max-tok N]
  python3 tests/test_logprobs.py --self-test

Set KIMI_NP to override the total oshrun PE count; otherwise CLUSTER_HOSTS
slot counts are summed.
"""
import json, subprocess, re, sys, os, time, math, shlex
from pathlib import Path

ROOT = Path(os.environ.get(
    "KIMI_ENGINE_ROOT",
    Path(__file__).resolve().parent.parent,
)).resolve()

def load_shared_defaults(root):
    path = Path(os.environ.get("KIMI_DEFAULTS_FILE", root / "kimi-common.env"))
    defaults = {}
    if not path.is_file():
        raise SystemExit(f"defaults file not found: {path}")
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        defaults[key.strip()] = os.path.expandvars(value.strip())
    return defaults

DEFAULTS = load_shared_defaults(ROOT)

def shared_default(name):
    try:
        return DEFAULTS[name]
    except KeyError as exc:
        raise SystemExit(f"missing {name} in shared defaults") from exc

REF_DIR = Path(os.environ.get("KIMI_REF_DIR", ROOT / "tests" / "vectors" / "lmsys"))
KIMI_K26_GGUF_DIR = Path(os.environ.get(
    "KIMI_K26_GGUF_DIR",
    shared_default("KIMI_DEFAULT_K26_GGUF_DIR"),
))
GGUF = Path(os.environ.get(
    "GGUF",
    KIMI_K26_GGUF_DIR / shared_default("KIMI_DEFAULT_GGUF_SHARD"),
))
REMOTE_ROOT = os.environ.get("KIMI_REMOTE_ROOT", str(ROOT))
TEST_DECODE = os.environ.get(
    "TEST_DECODE",
    os.environ.get("KIMI_TEST_DECODE", shared_default("KIMI_DEFAULT_TEST_DECODE")),
)
GPU_HOST = os.environ.get("GPU_HOST", shared_default("KIMI_DEFAULT_GPU_HOST"))
CLUSTER_HOSTS = os.environ.get(
    "CLUSTER_HOSTS",
    shared_default("KIMI_DEFAULT_CLUSTER_HOSTS"),
)
CLUSTER_SSH_HOSTS = os.environ.get(
    "KIMI_CLUSTER_SSH_HOSTS",
    " ".join(dict.fromkeys(part.split(":", 1)[0] for part in CLUSTER_HOSTS.split(",") if part)),
).split()
OSHRUN = os.environ.get("OSHRUN", shared_default("KIMI_DEFAULT_OSHRUN"))

NVHPC_HOME = Path(os.environ.get(
    "NVHPC_HOME",
    shared_default("KIMI_DEFAULT_NVHPC_HOME"),
))
CUDA_VERSION = os.environ.get("CUDA_VERSION", shared_default("KIMI_DEFAULT_CUDA_VERSION"))
NV_BIN = os.environ.get("NVHPC_BIN", str(NVHPC_HOME / "compilers" / "bin"))

def detect_hpcx_ompi():
    base = NVHPC_HOME / "comm_libs" / CUDA_VERSION / "hpcx"
    if not base.is_dir():
        return ""
    matches = sorted(base.glob("hpcx-*/ompi"))
    return str(matches[0]) if matches else ""

HPCX_OMPI_HOME = os.environ.get("HPCX_OMPI_HOME", detect_hpcx_ompi())
HPCX_BIN = os.environ.get("HPCX_BIN", str(Path(HPCX_OMPI_HOME) / "bin") if HPCX_OMPI_HOME else "")
HPCX_LIB = os.environ.get("HPCX_LIB", str(Path(HPCX_OMPI_HOME) / "lib") if HPCX_OMPI_HOME else "")
N_GEN = 5  # reference positions to compare per prompt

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

def load_refs(max_tok):
    refs = []
    for fp in sorted(REF_DIR.glob("ref_*.json")):
        try:
            raw = fp.read_bytes().decode("utf-8", errors="replace")
            v = json.loads(raw)
        except Exception:
            continue
        n = v.get("n_prompt_tokens", len(v.get("prompt_token_ids", [])))
        if 0 < n <= max_tok:
            refs.append(v)
    return refs

def run_engine(prompt_ids, n_positions, forced_ids):
    prompt_arg = ",".join(str(x) for x in prompt_ids)
    forced_arg = ",".join(str(x) for x in forced_ids)
    # test_decode prints one TOP line after the last prompt token, then one
    # more after each generated input token. To compare N reference positions,
    # feed the first N-1 reference tokens as generated inputs.
    n_steps = max(0, n_positions - 1)
    forced_clause = " --teacher-forcing " + shlex.quote(forced_arg) if forced_ids else ""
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
    script = f"""cd {shlex.quote(REMOTE_ROOT)}
{env}
export UCX_WARN_UNUSED_ENV_VARS=n OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=false
{shlex.quote(OSHRUN)} -np {NP} \\
  --host {shlex.quote(CLUSTER_HOSTS)} \\
  --bind-to socket --map-by :OVERSUBSCRIBE \\
  {shlex.quote(TEST_DECODE)} {shlex.quote(str(GGUF))} --prompt {shlex.quote(prompt_arg)} --generate {n_steps}{forced_clause} --jsonl
"""
    try:
        r = subprocess.run(["ssh", GPU_HOST, "bash"],
                           input=script, capture_output=True, text=True, timeout=300)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return "TIMEOUT"

def parse_jsonl_lines(output):
    """Parse JSONL logprob records from engine output."""
    positions = []
    for line in output.split("\n"):
        line = line.strip()
        if not line.startswith("JSONL "):
            continue
        try:
            record = json.loads(line[6:])
        except json.JSONDecodeError:
            continue
        if record.get("type") != "logprobs":
            continue
        logprobs = {}
        for item in record.get("top", []):
            try:
                logprobs[int(item["id"])] = float(item["logprob"])
            except (KeyError, TypeError, ValueError):
                pass
        if logprobs:
            positions.append(logprobs)
    return positions

def parse_top_lines(output):
    """Parse legacy TOP lines from engine output."""
    positions = []
    for line in output.split("\n"):
        line = line.strip()
        if not line.startswith("TOP "):
            continue
        logprobs = {}
        for pair in line[4:].split(","):
            pair = pair.strip()
            if ":" in pair:
                tid, val = pair.split(":", 1)
                try:
                    logprobs[int(tid)] = float(val)
                except ValueError:
                    pass
        if logprobs:
            positions.append(logprobs)
    return positions

def parse_logprob_positions(output):
    """Return logprob distributions by scored position.

    JSONL is preferred because it is explicitly machine-readable and carries
    teacher-forcing context. TOP remains as a compatibility fallback for older
    logs.
    """
    positions = parse_jsonl_lines(output)
    return positions if positions else parse_top_lines(output)

def self_test():
    sample = """
DBG unrelated line
    TOP 99:-3.0000
JSONL {"type":"logprobs","position":0,"phase":"prefill","input_token":7,"argmax":42,"forced":null,"top":[{"id":42,"logprob":-0.125},{"id":7,"logprob":-2.5}]}
JSONL {"type":"logprobs","position":1,"phase":"generate","input_token":42,"argmax":8,"forced":42,"top":[{"id":8,"logprob":-0.25}]}
"""
    positions = parse_logprob_positions(sample)
    assert len(positions) == 2, positions
    assert positions[0] == {42: -0.125, 7: -2.5}, positions[0]
    assert positions[1] == {8: -0.25}, positions[1]

    legacy = "noise\n    TOP 5:-1.0000,9:-2.5000\n"
    positions = parse_logprob_positions(legacy)
    assert positions == [{5: -1.0, 9: -2.5}], positions
    print("PASS: test_logprobs parser self-test")
    return 0

def compute_metrics(ref_tokens, our_positions):
    """Compare reference tokens against our logprob distributions."""
    n_cmp = min(len(ref_tokens), len(our_positions))
    if n_cmp == 0:
        return None

    deltas = []
    ranks = []
    argmax_matches = 0

    for i in range(n_cmp):
        ref_id = ref_tokens[i]["id"]
        ref_lp = ref_tokens[i]["logprob"]
        our_dist = our_positions[i]

        # Our argmax
        our_argmax = max(our_dist, key=our_dist.get) if our_dist else -1

        if our_argmax == ref_id:
            argmax_matches += 1

        # Find ref token in our top-K
        if ref_id in our_dist:
            our_lp = our_dist[ref_id]
            delta = abs(our_lp - ref_lp)
            # Rank: count how many tokens have higher logprob
            rank = 1 + sum(1 for lp in our_dist.values() if lp > our_lp + 1e-6)
        else:
            delta = 99.0  # ref token not in our top-20
            rank = 21     # worse than top-20

        deltas.append(delta)
        ranks.append(rank)

    return {
        "n_positions": n_cmp,
        "argmax_match": argmax_matches,
        "argmax_rate": argmax_matches / n_cmp,
        "delta_mean": sum(deltas) / len(deltas),
        "delta_max": max(deltas),
        "rank_mean": sum(ranks) / len(ranks),
        "rank_worst": max(ranks),
        "deltas": deltas,
        "ranks": ranks,
    }

def kill_stale():
    for node in CLUSTER_SSH_HOSTS:
        subprocess.run(["ssh", "-o", "ConnectTimeout=2", node,
                        "pkill -9 -f test_decode; pkill -9 -f oshrun"],
                       capture_output=True, timeout=10)
    time.sleep(3)

def main():
    if "--self-test" in sys.argv:
        return self_test()

    max_tok = 50  # default: quick
    if "--all" in sys.argv:
        max_tok = 9999
    for i, a in enumerate(sys.argv):
        if a == "--max-tok" and i + 1 < len(sys.argv):
            max_tok = int(sys.argv[i + 1])

    refs = load_refs(max_tok)
    print(f"=== kimi-engine logprob validation ===")
    print(f"Prompts: {len(refs)} (max {max_tok} tokens), comparing {N_GEN} teacher-forced positions each")
    print()

    all_metrics = []

    for ti, ref in enumerate(refs):
        pid = ref["prompt_id"]
        n_prompt = ref["n_prompt_tokens"]
        prompt_ids = ref["prompt_token_ids"]
        ref_tokens = ref["tokens"][:N_GEN]
        forced_ids = [tok["id"] for tok in ref_tokens[:-1]]

        print(f"[{ti+1}/{len(refs)}] #{pid} ({n_prompt} tok) ", end="", flush=True)

        kill_stale()
        output = run_engine(prompt_ids, len(ref_tokens), forced_ids)

        our_positions = parse_logprob_positions(output)
        if not our_positions:
            print("CRASH/TIMEOUT")
            time.sleep(5)
            continue

        m = compute_metrics(ref_tokens, our_positions)
        if m is None:
            print("NO DATA")
            continue

        all_metrics.append(m)
        status = "MATCH" if m["argmax_rate"] == 1.0 else \
                 f"{m['argmax_match']}/{m['n_positions']}"
        print(f"argmax={status}  Δlp={m['delta_mean']:.2f}/{m['delta_max']:.2f}  "
              f"rank={m['rank_mean']:.1f}/{m['rank_worst']}")

    # === Global summary ===
    if not all_metrics:
        print("\nNo results collected.")
        return 1

    n = len(all_metrics)
    argmax_rates = [m["argmax_rate"] for m in all_metrics]
    delta_means = [m["delta_mean"] for m in all_metrics]
    delta_maxes = [m["delta_max"] for m in all_metrics]
    rank_means = [m["rank_mean"] for m in all_metrics]
    rank_worsts = [m["rank_worst"] for m in all_metrics]

    def pct(vals, p):
        s = sorted(vals)
        i = min(int(len(s) * p / 100), len(s) - 1)
        return s[i]

    print(f"\n{'='*70}")
    print(f"GLOBAL RESULTS ({n} prompts)")
    print(f"  Argmax match rate:   median={pct(argmax_rates,50):.0%}  "
          f"mean={sum(argmax_rates)/n:.0%}  min={min(argmax_rates):.0%}")
    print(f"  Delta logprob mean:  median={pct(delta_means,50):.3f}  "
          f"p90={pct(delta_means,90):.3f}  p99={pct(delta_means,99):.3f}")
    print(f"  Delta logprob max:   median={pct(delta_maxes,50):.3f}  "
          f"p90={pct(delta_maxes,90):.3f}  p99={pct(delta_maxes,99):.3f}")
    print(f"  Ref token rank mean: median={pct(rank_means,50):.1f}  "
          f"p90={pct(rank_means,90):.1f}  p99={pct(rank_means,99):.1f}")
    print(f"  Ref token rank worst:median={pct(rank_worsts,50)}  "
          f"p90={pct(rank_worsts,90)}  p99={pct(rank_worsts,99)}")
    print()

    # Per-position breakdown
    all_deltas_by_pos = {}
    all_ranks_by_pos = {}
    for m in all_metrics:
        for i, (d, r) in enumerate(zip(m["deltas"], m["ranks"])):
            all_deltas_by_pos.setdefault(i, []).append(d)
            all_ranks_by_pos.setdefault(i, []).append(r)

    print("Per-position breakdown:")
    print(f"  {'pos':>3}  {'Δlp_med':>8}  {'Δlp_p90':>8}  {'rank_med':>8}  {'rank_p90':>8}")
    for pos in sorted(all_deltas_by_pos):
        ds = sorted(all_deltas_by_pos[pos])
        rs = sorted(all_ranks_by_pos[pos])
        print(f"  {pos:>3}  {pct(ds,50):>8.3f}  {pct(ds,90):>8.3f}  "
              f"{pct(rs,50):>8.1f}  {pct(rs,90):>8.1f}")

    return 0

if __name__ == "__main__":
    sys.exit(main())
