#!/usr/bin/env python3
"""Compare batch prefill vs serial decode vs llama.cpp reference.

Runs each prompt in two modes (batch, serial) with teacher-forced
continuation, comparing top-20 logprob distributions at N_GEN positions
(pos 0 = first token after prompt, pos 1..4 = teacher-forced).

Usage:
  python3 tests/test_batch_vs_serial.py
"""
import json, subprocess, sys, os, time, shlex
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

N_GEN = 5  # positions to compare (pos 0..4)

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

# Selected for diversity: short/medium/long, high/low margin at pos 0
TEST_REFS = [
    "ref_078",  # 5 tok, margin 2.16
    "ref_043",  # 8 tok, margin 1.10
    "ref_052",  # 43 tok, margin 5.57
    "ref_031",  # 29 tok, margin 1.30
    "ref_033",  # 26 tok, margin 0.74
    "ref_040",  # 34 tok, margin 0.03 (very low)
    "ref_000",  # 74 tok, margin 2.76
    "ref_022",  # 80 tok, margin 1.49
    "ref_038",  # 130 tok, margin 3.48
    "ref_004",  # 145 tok, margin 1.49
]


def load_ref(name):
    fp = REF_DIR / f"{name}.json"
    raw = fp.read_bytes().decode("utf-8", errors="replace")
    return json.loads(raw)


def run_engine(prompt_ids, n_gen_steps, forced_ids, serial=False):
    """Run engine with teacher-forcing, return raw output."""
    prompt_arg = ",".join(str(x) for x in prompt_ids)
    forced_arg = ",".join(str(x) for x in forced_ids)
    serial_flag = " --serial" if serial else ""
    forced_clause = ""
    if forced_ids:
        forced_clause = " --teacher-forcing " + shlex.quote(forced_arg)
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
  {shlex.quote(TEST_DECODE)} {shlex.quote(str(GGUF))} --prompt {shlex.quote(prompt_arg)} --generate {n_gen_steps}{forced_clause}{serial_flag} --jsonl
"""
    try:
        r = subprocess.run(["ssh", GPU_HOST, "bash"],
                           input=script, capture_output=True, text=True, timeout=600)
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


def kill_stale():
    for node in CLUSTER_SSH_HOSTS:
        subprocess.run(["ssh", "-o", "ConnectTimeout=2", node,
                        "pkill -9 -f test_decode; pkill -9 -f oshrun"],
                       capture_output=True, timeout=10)
    time.sleep(3)


def get_argmax(dist):
    if not dist:
        return -1
    return max(dist, key=dist.get)


def main():
    print("=" * 72)
    print("BATCH PREFILL vs SERIAL DECODE vs LLAMA.CPP REFERENCE")
    print(f"Comparing {N_GEN} teacher-forced positions per prompt")
    print("=" * 72)
    print(f"Prompts: {len(TEST_REFS)}")
    print(f"Cluster: {CLUSTER_HOSTS}")
    print()

    # Collect per-position data across all prompts
    all_pos_data = []  # list of dicts, one per (prompt, position)

    for ti, ref_name in enumerate(TEST_REFS):
        ref = load_ref(ref_name)
        pid = ref["prompt_id"]
        n_prompt = ref["n_prompt_tokens"]
        prompt_ids = ref["prompt_token_ids"]
        ref_tokens = ref["tokens"][:N_GEN]
        # teacher-forcing: feed the first N-1 ref tokens as forced inputs
        forced_ids = [tok["id"] for tok in ref_tokens[:-1]]
        n_gen_steps = max(0, len(ref_tokens) - 1)

        print(f"[{ti+1}/{len(TEST_REFS)}] {ref_name} (pid={pid}, {n_prompt} tok, {len(ref_tokens)} ref positions)")

        # --- Run batch prefill ---
        kill_stale()
        print(f"  BATCH...", end="", flush=True)
        batch_out = run_engine(prompt_ids, n_gen_steps, forced_ids, serial=False)
        batch_positions = parse_jsonl_lines(batch_out)
        if not batch_positions:
            print(" CRASH/TIMEOUT")
            continue
        print(f" got {len(batch_positions)} pos", end="", flush=True)

        # --- Run serial decode ---
        kill_stale()
        print(f"  SERIAL...", end="", flush=True)
        serial_out = run_engine(prompt_ids, n_gen_steps, forced_ids, serial=True)
        serial_positions = parse_jsonl_lines(serial_out)
        if not serial_positions:
            print(" CRASH/TIMEOUT")
            continue
        print(f" got {len(serial_positions)} pos")

        # --- Compare per position ---
        n_cmp = min(len(ref_tokens), len(batch_positions), len(serial_positions))
        for i in range(n_cmp):
            ref_id = ref_tokens[i]["id"]
            ref_lp = ref_tokens[i]["logprob"]
            ref_top = ref_tokens[i].get("top_logprobs", [])
            ref_margin = abs(ref_top[0]["logprob"] - ref_top[1]["logprob"]) if len(ref_top) >= 2 else 99.0

            b_dist = batch_positions[i]
            s_dist = serial_positions[i]
            b_argmax = get_argmax(b_dist)
            s_argmax = get_argmax(s_dist)

            # batch vs serial: logprob delta on shared top-20 tokens
            shared = set(b_dist.keys()) & set(s_dist.keys())
            if shared:
                bs_deltas = [abs(b_dist[tid] - s_dist[tid]) for tid in shared]
                bs_max_delta = max(bs_deltas)
                bs_mean_delta = sum(bs_deltas) / len(bs_deltas)
            else:
                bs_max_delta = 99
                bs_mean_delta = 99

            # delta at ref token
            b_ref_delta = abs(b_dist[ref_id] - ref_lp) if ref_id in b_dist else 99
            s_ref_delta = abs(s_dist[ref_id] - ref_lp) if ref_id in s_dist else 99

            d = {
                "ref_name": ref_name, "pid": pid, "n_prompt": n_prompt,
                "pos": i,
                "ref_id": ref_id, "ref_lp": ref_lp, "ref_margin": ref_margin,
                "b_argmax": b_argmax, "s_argmax": s_argmax,
                "bs_argmax_match": b_argmax == s_argmax,
                "b_ref_match": b_argmax == ref_id,
                "s_ref_match": s_argmax == ref_id,
                "b_ref_delta": b_ref_delta, "s_ref_delta": s_ref_delta,
                "bs_max_delta": bs_max_delta, "bs_mean_delta": bs_mean_delta,
                "b_dist": b_dist, "s_dist": s_dist,
            }
            all_pos_data.append(d)

            tag = ""
            if not d["bs_argmax_match"]:
                tag = " <<< BATCH!=SERIAL"
            elif not d["b_ref_match"]:
                tag = " (both!=ref)"
            print(f"    pos {i}: batch={b_argmax:6d} serial={s_argmax:6d} ref={ref_id:6d}  "
                  f"Dlp(b,s)={bs_max_delta:.3f}  Dlp(b,ref)={b_ref_delta:.3f}  "
                  f"Dlp(s,ref)={s_ref_delta:.3f}  margin={ref_margin:.3f}{tag}")
        print()

    # === SUMMARY ===
    if not all_pos_data:
        print("No results collected.")
        return 1

    n_total = len(all_pos_data)
    n_bs_match = sum(1 for d in all_pos_data if d["bs_argmax_match"])
    n_b_ref = sum(1 for d in all_pos_data if d["b_ref_match"])
    n_s_ref = sum(1 for d in all_pos_data if d["s_ref_match"])

    print("=" * 72)
    print(f"SUMMARY ({n_total} position comparisons across {len(TEST_REFS)} prompts, {N_GEN} pos each)")
    print("=" * 72)
    print()
    print(f"  batch vs serial argmax:  {n_bs_match}/{n_total} ({100*n_bs_match/n_total:.0f}%)")
    print(f"  batch vs ref argmax:     {n_b_ref}/{n_total} ({100*n_b_ref/n_total:.0f}%)")
    print(f"  serial vs ref argmax:    {n_s_ref}/{n_total} ({100*n_s_ref/n_total:.0f}%)")
    print()

    # Per-position breakdown
    print("  Per-position breakdown:")
    print(f"  {'pos':>3}  {'bs_match':>10}  {'b_ref':>10}  {'s_ref':>10}  {'Dlp(b,s)_med':>14}  {'Dlp(b,s)_max':>14}")
    for p in range(N_GEN):
        at_p = [d for d in all_pos_data if d["pos"] == p]
        if not at_p:
            continue
        n_p = len(at_p)
        bs = sum(1 for d in at_p if d["bs_argmax_match"])
        br = sum(1 for d in at_p if d["b_ref_match"])
        sr = sum(1 for d in at_p if d["s_ref_match"])
        bs_maxd = sorted([d["bs_max_delta"] for d in at_p if d["bs_max_delta"] < 90])
        med = bs_maxd[len(bs_maxd)//2] if bs_maxd else 0
        mx = max(bs_maxd) if bs_maxd else 0
        print(f"  {p:>3}  {bs:>4}/{n_p:<4}  {br:>4}/{n_p:<4}  {sr:>4}/{n_p:<4}  {med:>14.4f}  {mx:>14.4f}")
    print()

    # batch vs serial divergences
    bs_differ = [d for d in all_pos_data if not d["bs_argmax_match"]]
    if bs_differ:
        print(f"  BATCH vs SERIAL DIVERGENCES ({len(bs_differ)} positions):")
        for d in bs_differ:
            b_sorted = sorted(d["b_dist"].items(), key=lambda x: -x[1])[:3]
            s_sorted = sorted(d["s_dist"].items(), key=lambda x: -x[1])[:3]
            b_margin = abs(b_sorted[0][1] - b_sorted[1][1]) if len(b_sorted) >= 2 else 99
            s_margin = abs(s_sorted[0][1] - s_sorted[1][1]) if len(s_sorted) >= 2 else 99
            print(f"    {d['ref_name']} pos {d['pos']}: batch={d['b_argmax']} serial={d['s_argmax']} "
                  f"ref={d['ref_id']}  ref_margin={d['ref_margin']:.3f}  "
                  f"batch_margin={b_margin:.3f}  serial_margin={s_margin:.3f}")
        print()

        # Check: are all divergences on tight margins?
        tight = [d for d in bs_differ if d["ref_margin"] < 0.5]
        print(f"    Of {len(bs_differ)} divergences: {len(tight)} have ref_margin < 0.5 nats")
        wide = [d for d in bs_differ if d["ref_margin"] >= 0.5]
        if wide:
            print(f"    WARNING: {len(wide)} divergences have ref_margin >= 0.5 nats:")
            for d in wide:
                print(f"      {d['ref_name']} pos {d['pos']}: margin={d['ref_margin']:.3f}")
        print()
    else:
        print("  No batch vs serial divergences at any position.")
        print()

    # logprob deltas summary
    bs_maxd_all = sorted([d["bs_max_delta"] for d in all_pos_data if d["bs_max_delta"] < 90])
    b_ref_all = sorted([d["b_ref_delta"] for d in all_pos_data if d["b_ref_delta"] < 90])
    s_ref_all = sorted([d["s_ref_delta"] for d in all_pos_data if d["s_ref_delta"] < 90])

    def pct(vals, p):
        if not vals:
            return 0
        i = min(int(len(vals) * p / 100), len(vals) - 1)
        return vals[i]

    if bs_maxd_all:
        print(f"  batch vs serial max logprob delta (top-20 tokens):")
        print(f"    median={pct(bs_maxd_all, 50):.4f}  p90={pct(bs_maxd_all, 90):.4f}  max={max(bs_maxd_all):.4f}")
    if b_ref_all:
        print(f"  batch vs ref logprob delta at ref token:")
        print(f"    median={pct(b_ref_all, 50):.4f}  p90={pct(b_ref_all, 90):.4f}  max={max(b_ref_all):.4f}")
    if s_ref_all:
        print(f"  serial vs ref logprob delta at ref token:")
        print(f"    median={pct(s_ref_all, 50):.4f}  p90={pct(s_ref_all, 90):.4f}  max={max(s_ref_all):.4f}")
    print()

    # Verdict
    if n_bs_match == n_total:
        print("VERDICT: Batch prefill is numerically equivalent to serial decode at all positions.")
    elif len(bs_differ) <= 3 and all(d["ref_margin"] < 0.5 for d in bs_differ):
        print(f"VERDICT: Batch agrees with serial on {n_bs_match}/{n_total} positions.")
        print(f"         {len(bs_differ)} divergences, all on tight margins (<0.5 nats).")
        print(f"         This is consistent with F16 HGEMM vs Q8 GEMV precision difference.")
    else:
        wide_count = sum(1 for d in bs_differ if d["ref_margin"] >= 0.5)
        print(f"VERDICT: Batch DIVERGES from serial on {len(bs_differ)}/{n_total} positions.")
        if wide_count > 0:
            print(f"         {wide_count} divergences on WIDE margins (>= 0.5 nats) -- possible bug.")
        else:
            print(f"         All divergences on tight margins -- F16 vs Q8 precision gap.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
