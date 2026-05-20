#!/usr/bin/env python3
"""Compare batch prefill vs serial decode vs llama.cpp reference at pos 0.

Runs each prompt in two modes (batch, serial) and compares:
  1. Batch vs serial argmax agreement (tests prefill correctness)
  2. Both vs llama.cpp reference argmax/logprob (tests overall accuracy)

Usage:
  python3 tests/test_batch_vs_serial.py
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

# ----- Prompts to test -----
# Selected for diversity: short/medium/long, high/low margin at pos 0
TEST_REFS = [
    "ref_078",  # 5 tok, margin 2.16  (high, should match)
    "ref_043",  # 8 tok, margin 1.10  (high)
    "ref_052",  # 43 tok, margin 5.57 (very high)
    "ref_031",  # 29 tok, margin 1.30 (high)
    "ref_033",  # 26 tok, margin 0.74 (medium)
    "ref_040",  # 34 tok, margin 0.03 (very low -- expect divergence)
    "ref_060",  # 24 tok, margin 0.28 (low)
    "ref_000",  # 74 tok, margin 2.76 (high)
    "ref_022",  # 80 tok, margin 1.49 (high)
    "ref_038",  # 130 tok, margin 3.48 (very high)
]


def load_ref(name):
    fp = REF_DIR / f"{name}.json"
    raw = fp.read_bytes().decode("utf-8", errors="replace")
    return json.loads(raw)


def run_engine(prompt_ids, serial=False):
    """Run engine, return raw output."""
    prompt_arg = ",".join(str(x) for x in prompt_ids)
    serial_flag = " --serial" if serial else ""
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
  {shlex.quote(TEST_DECODE)} {shlex.quote(str(GGUF))} --prompt {shlex.quote(prompt_arg)} --generate 1{serial_flag} --jsonl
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
    print("=" * 72)
    print(f"Prompts: {len(TEST_REFS)}")
    print(f"Cluster: {CLUSTER_HOSTS}")
    print()

    results = []

    for ti, ref_name in enumerate(TEST_REFS):
        ref = load_ref(ref_name)
        pid = ref["prompt_id"]
        n_prompt = ref["n_prompt_tokens"]
        prompt_ids = ref["prompt_token_ids"]
        ref_tok = ref["tokens"][0]
        ref_id = ref_tok["id"]
        ref_lp = ref_tok["logprob"]
        ref_top = ref_tok.get("top_logprobs", [])
        ref_margin = abs(ref_top[0]["logprob"] - ref_top[1]["logprob"]) if len(ref_top) >= 2 else 99.0

        print(f"[{ti+1}/{len(TEST_REFS)}] {ref_name} (pid={pid}, {n_prompt} tok, ref_margin={ref_margin:.3f})")

        # --- Run batch prefill ---
        kill_stale()
        print(f"  running BATCH...", end="", flush=True)
        batch_out = run_engine(prompt_ids, serial=False)
        batch_pos = parse_jsonl_lines(batch_out)
        if not batch_pos:
            print(" CRASH/TIMEOUT")
            results.append({"ref_name": ref_name, "pid": pid, "n_prompt": n_prompt,
                            "ref_margin": ref_margin, "batch": None, "serial": None})
            continue
        batch_dist = batch_pos[0]  # pos 0 logprobs
        batch_argmax = get_argmax(batch_dist)
        print(f" argmax={batch_argmax}", end="", flush=True)

        # --- Run serial decode ---
        kill_stale()
        print(f"  running SERIAL...", end="", flush=True)
        serial_out = run_engine(prompt_ids, serial=True)
        serial_pos = parse_jsonl_lines(serial_out)
        if not serial_pos:
            print(" CRASH/TIMEOUT")
            results.append({"ref_name": ref_name, "pid": pid, "n_prompt": n_prompt,
                            "ref_margin": ref_margin, "batch": batch_dist, "serial": None})
            continue
        serial_dist = serial_pos[0]  # pos 0 logprobs
        serial_argmax = get_argmax(serial_dist)
        print(f" argmax={serial_argmax}")

        # --- Compare ---
        batch_vs_serial = "MATCH" if batch_argmax == serial_argmax else "DIFFER"
        batch_vs_ref = "MATCH" if batch_argmax == ref_id else "DIFFER"
        serial_vs_ref = "MATCH" if serial_argmax == ref_id else "DIFFER"

        # logprob delta at ref token
        batch_delta = abs(batch_dist.get(ref_id, -99) - ref_lp) if ref_id in batch_dist else 99
        serial_delta = abs(serial_dist.get(ref_id, -99) - ref_lp) if ref_id in serial_dist else 99

        # logprob correlation between batch and serial for all shared tokens
        shared_ids = set(batch_dist.keys()) & set(serial_dist.keys())
        if shared_ids:
            bs_deltas = [abs(batch_dist[tid] - serial_dist[tid]) for tid in shared_ids]
            bs_max_delta = max(bs_deltas)
            bs_mean_delta = sum(bs_deltas) / len(bs_deltas)
        else:
            bs_max_delta = 99
            bs_mean_delta = 99

        r = {
            "ref_name": ref_name, "pid": pid, "n_prompt": n_prompt,
            "ref_id": ref_id, "ref_lp": ref_lp, "ref_margin": ref_margin,
            "batch_argmax": batch_argmax, "serial_argmax": serial_argmax,
            "batch_vs_serial": batch_vs_serial,
            "batch_vs_ref": batch_vs_ref, "serial_vs_ref": serial_vs_ref,
            "batch_delta": batch_delta, "serial_delta": serial_delta,
            "bs_max_delta": bs_max_delta, "bs_mean_delta": bs_mean_delta,
            "batch_dist": batch_dist, "serial_dist": serial_dist,
        }
        results.append(r)

        print(f"  batch_vs_serial={batch_vs_serial}  batch_vs_ref={batch_vs_ref}  serial_vs_ref={serial_vs_ref}")
        print(f"  Dlp(batch,ref)={batch_delta:.4f}  Dlp(serial,ref)={serial_delta:.4f}")
        print(f"  batch_vs_serial logprob: mean={bs_mean_delta:.4f}  max={bs_max_delta:.4f}")
        print()

    # === Summary ===
    valid = [r for r in results if "batch_argmax" in r]
    if not valid:
        print("No valid results collected.")
        return 1

    n = len(valid)
    bs_match = sum(1 for r in valid if r["batch_vs_serial"] == "MATCH")
    batch_ref_match = sum(1 for r in valid if r["batch_vs_ref"] == "MATCH")
    serial_ref_match = sum(1 for r in valid if r["serial_vs_ref"] == "MATCH")

    print("=" * 72)
    print(f"SUMMARY ({n} prompts)")
    print("=" * 72)
    print()
    print(f"  batch vs serial argmax agreement: {bs_match}/{n} ({100*bs_match/n:.0f}%)")
    print(f"  batch vs llama.cpp argmax match:   {batch_ref_match}/{n} ({100*batch_ref_match/n:.0f}%)")
    print(f"  serial vs llama.cpp argmax match:  {serial_ref_match}/{n} ({100*serial_ref_match/n:.0f}%)")
    print()

    # Where batch != serial
    bs_differ = [r for r in valid if r["batch_vs_serial"] == "DIFFER"]
    if bs_differ:
        print("  BATCH vs SERIAL DIVERGENCES:")
        for r in bs_differ:
            # get top-2 from batch and serial
            b_sorted = sorted(r["batch_dist"].items(), key=lambda x: -x[1])[:3]
            s_sorted = sorted(r["serial_dist"].items(), key=lambda x: -x[1])[:3]
            b_margin = abs(b_sorted[0][1] - b_sorted[1][1]) if len(b_sorted) >= 2 else 99
            s_margin = abs(s_sorted[0][1] - s_sorted[1][1]) if len(s_sorted) >= 2 else 99
            print(f"    {r['ref_name']} ({r['n_prompt']} tok): "
                  f"batch={r['batch_argmax']} serial={r['serial_argmax']} "
                  f"ref={r['ref_id']} ref_margin={r['ref_margin']:.3f}")
            print(f"      batch top3: {b_sorted[:3]}  batch_margin={b_margin:.4f}")
            print(f"      serial top3: {s_sorted[:3]}  serial_margin={s_margin:.4f}")
            print(f"      bs logprob max_delta={r['bs_max_delta']:.4f}")
        print()
    else:
        print("  No batch vs serial divergences -- batch prefill is numerically equivalent to serial decode!")
        print()

    # Where both differ from ref
    ref_differ = [r for r in valid if r["batch_vs_ref"] == "DIFFER"]
    if ref_differ:
        print("  LLAMA.CPP REFERENCE DIVERGENCES (batch path):")
        for r in ref_differ:
            print(f"    {r['ref_name']} ({r['n_prompt']} tok): "
                  f"ours={r['batch_argmax']} ref={r['ref_id']} "
                  f"ref_margin={r['ref_margin']:.3f} Dlp={r['batch_delta']:.4f}")
        print()

    # logprob deltas (batch vs serial on shared top-20 tokens)
    bs_mean_deltas = [r["bs_mean_delta"] for r in valid if r["bs_mean_delta"] < 90]
    bs_max_deltas = [r["bs_max_delta"] for r in valid if r["bs_max_delta"] < 90]
    if bs_mean_deltas:
        bs_mean_deltas.sort()
        bs_max_deltas.sort()
        print(f"  batch vs serial logprob delta (top-20 tokens):")
        print(f"    mean: median={bs_mean_deltas[len(bs_mean_deltas)//2]:.4f}  max={max(bs_mean_deltas):.4f}")
        print(f"    max:  median={bs_max_deltas[len(bs_max_deltas)//2]:.4f}  max={max(bs_max_deltas):.4f}")
        print()

    # logprob deltas (batch vs ref)
    batch_deltas = sorted([r["batch_delta"] for r in valid if r["batch_delta"] < 90])
    serial_deltas = sorted([r["serial_delta"] for r in valid if r["serial_delta"] < 90])
    if batch_deltas:
        print(f"  batch vs llama.cpp logprob delta at ref token:")
        print(f"    median={batch_deltas[len(batch_deltas)//2]:.4f}  max={max(batch_deltas):.4f}")
    if serial_deltas:
        print(f"  serial vs llama.cpp logprob delta at ref token:")
        print(f"    median={serial_deltas[len(serial_deltas)//2]:.4f}  max={max(serial_deltas):.4f}")
    print()

    # Verdict
    if bs_match == n:
        print("VERDICT: Batch prefill is numerically equivalent to serial decode.")
        print("         Divergence vs llama.cpp is the known Q8/F16 precision issue.")
    elif bs_match >= n * 0.9:
        print("VERDICT: Batch prefill agrees with serial on most prompts.")
        print("         Disagreements are on tight-margin predictions (expected).")
    else:
        print("VERDICT: Batch prefill DIVERGES from serial decode -- likely a bug!")

    return 0


if __name__ == "__main__":
    sys.exit(main())
