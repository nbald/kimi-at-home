#!/usr/bin/env python3
"""Validate kimi-engine logprobs against Infomaniak raw completion reference.

Usage:
  # Generate reference vectors (one-time, needs internet):
  python3 tests/validate_logprobs.py --generate

  # Run engine on cluster with test_decode --jsonl, capture output, then validate:
  python3 tests/validate_logprobs.py --validate engine_output.log

  # Or in one shot (tokenize prompts for test_decode):
  python3 tests/validate_logprobs.py --tokenize

  # Show reference vectors summary:
  python3 tests/validate_logprobs.py --show

  # Exercise the JSONL/legacy parsers without model files:
  python3 tests/validate_logprobs.py --self-test
"""
import json, os, sys, struct, re, subprocess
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

KIMI_K26_GGUF_DIR = Path(os.environ.get(
    "KIMI_K26_GGUF_DIR",
    shared_default("KIMI_DEFAULT_K26_GGUF_DIR"),
))
GGUF_SHARD1 = os.environ.get(
    "GGUF",
    str(KIMI_K26_GGUF_DIR / shared_default("KIMI_DEFAULT_GGUF_SHARD")),
)
VECTORS_DIR = os.environ.get("KIMI_RAW_VECTOR_DIR", str(ROOT / "tests" / "vectors" / "raw"))
ENV_FILE = os.environ.get("KIMI_ENV_FILE", str(ROOT / ".env"))

def load_env():
    env = {}
    if os.path.exists(ENV_FILE):
        for line in open(ENV_FILE):
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                env[k] = v
    return env

def generate_vectors():
    """Call Infomaniak API /v1/completions to generate raw reference vectors."""
    import urllib.request
    env = load_env()
    key = env.get("INFOMANIAK_API_KEY", "")
    pid = env.get("INFOMANIAK_PRODUCT_ID", "")
    if not key or not pid:
        print("ERROR: INFOMANIAK_API_KEY/PRODUCT_ID not found in .env")
        sys.exit(1)

    api = f"https://api.infomaniak.com/2/ai/{pid}/openai/v1/completions"
    os.makedirs(VECTORS_DIR, exist_ok=True)

    prompts = [
        ("capital",  "The capital of France is", 10),
        ("hello",    "Hello, my name is", 10),
        ("code",     "def fibonacci(n):\n    ", 20),
        ("french",   "La capitale de la France est", 10),
        ("math",     "2 + 2 = ", 5),
        ("count",    "1, 2, 3, 4, 5, 6, 7, 8, 9, ", 5),
        ("the",      "The", 10),
    ]

    for name, prompt, max_tok in prompts:
        out_file = os.path.join(VECTORS_DIR, f"{name}.json")
        print(f"  {name}: {prompt!r} (max_tokens={max_tok})")

        data = json.dumps({
            "model": "moonshotai/Kimi-K2.6",
            "prompt": prompt,
            "temperature": 0,
            "max_tokens": max_tok,
            "logprobs": 5,
        }).encode()
        req = urllib.request.Request(api, data=data, headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
        })
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = json.loads(resp.read())

        choice = raw["choices"][0]
        lp = choice["logprobs"]

        result = {
            "name": name,
            "prompt": prompt,
            "temperature": 0,
            "max_tokens": max_tok,
            "source": "Infomaniak API v2, /v1/completions, BF16",
            "generated_text": choice["text"],
            "tokens": lp["tokens"],
            "token_logprobs": lp["token_logprobs"],
            "top_logprobs": lp["top_logprobs"],
        }

        with open(out_file, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

        tok0 = lp["tokens"][0]
        lp0 = lp["token_logprobs"][0]
        top = list(lp["top_logprobs"][0].items())[:3]
        print(f"    -> argmax[0] = {tok0!r} (lp={lp0:.4f})")
        margin = lp0 - top[1][1] if len(top) > 1 else 99.0
        print(f"    -> margin to #2: {margin:.2f} nats ({'confident' if margin > 1.0 else 'FRAGILE'})")
        print()

    print(f"Done. {len(prompts)} vectors in {VECTORS_DIR}")


def tokenize_prompts():
    """Tokenize all reference prompts and output test_decode commands."""
    sys.path.insert(0, os.path.dirname(__file__))
    from tokenize import load_gguf_vocab, bpe_encode

    tokens, merges = load_gguf_vocab(GGUF_SHARD1)
    if tokens is None:
        print("ERROR: cannot load vocab from GGUF"); sys.exit(1)

    vectors = load_vectors()
    print("# test_decode commands for validation")
    print("# Run with: scripts/launch.sh <shard1> --generate N")
    print()

    for vec in vectors:
        name = vec["name"]
        prompt = vec["prompt"]
        ids = bpe_encode(prompt, tokens, merges)
        n_gen = len(vec["tokens"])

        tok_strs = [tokens[i] for i in ids]
        print(f"# {name}: {prompt!r}")
        print(f"#   tokens: {ids}")
        print(f"#   text:   {tok_strs}")
        print(f"#   expected argmax[0]: {vec['tokens'][0]!r}")
        print(f"#   n_generate: {n_gen}")
        print()


def load_vectors():
    """Load all reference vectors from disk."""
    vectors = []
    if not os.path.isdir(VECTORS_DIR):
        print(f"ERROR: {VECTORS_DIR} not found. Run --generate first.")
        sys.exit(1)
    for fname in sorted(os.listdir(VECTORS_DIR)):
        if fname.endswith(".json"):
            vectors.append(json.load(open(os.path.join(VECTORS_DIR, fname))))
    return vectors


def show_vectors():
    """Print reference vectors summary."""
    vectors = load_vectors()
    print(f"{'Name':12s} {'Prompt':40s} {'Argmax[0]':12s} {'LP':>8s} {'Margin':>8s} {'Conf':>8s}")
    print("-" * 92)
    for vec in vectors:
        tok0 = vec["tokens"][0]
        lp0 = vec["token_logprobs"][0]
        top = vec["top_logprobs"][0]
        top_sorted = sorted(top.items(), key=lambda x: -x[1])
        margin = top_sorted[0][1] - top_sorted[1][1] if len(top_sorted) > 1 else 99.0
        conf = "OK" if margin > 1.0 else "FRAGILE" if margin > 0.3 else "SKIP"
        print(f"{vec['name']:12s} {vec['prompt'][:40]:40s} {tok0!r:12s} {lp0:8.4f} {margin:8.2f} {conf:>8s}")


def parse_jsonl_argmax_ids(log):
    """Parse argmax token IDs from machine-readable test_decode JSONL."""
    ids = []
    errors = []
    saw_jsonl = False
    for lineno, line in enumerate(log.splitlines(), 1):
        text = line.strip()
        if not text.startswith("JSONL "):
            continue
        saw_jsonl = True
        try:
            record = json.loads(text[6:])
        except json.JSONDecodeError as exc:
            errors.append(f"line {lineno}: invalid JSONL record: {exc}")
            continue
        if record.get("type") != "logprobs":
            continue
        try:
            ids.append(int(record["argmax"]))
        except (KeyError, TypeError, ValueError) as exc:
            errors.append(f"line {lineno}: missing/invalid argmax: {exc}")
    return ids, saw_jsonl, errors


def parse_legacy_argmax_ids(log):
    """Parse historical human-readable argmax lines from archived logs."""
    return [
        int(m.group(1))
        for m in re.finditer(r'(?:prefill argmax|token)\s*=\s*(\d+)', log)
    ]


def parse_engine_argmax_ids(log):
    """Prefer JSONL argmax records, with legacy parsing only for old logs."""
    ids, saw_jsonl, errors = parse_jsonl_argmax_ids(log)
    if saw_jsonl:
        return ids, "JSONL", errors
    return parse_legacy_argmax_ids(log), "legacy text", []


def parser_self_test():
    sample = """
DBG should be ignored
prefill argmax = 99  val = 1.0
JSONL {"type":"logprobs","position":0,"phase":"prefill","input_token":7,"argmax":42,"forced":null,"top":[{"id":42,"logprob":-0.1}]}
JSONL {"type":"logprobs","position":1,"phase":"generate","input_token":42,"argmax":8,"forced":42,"top":[{"id":8,"logprob":-0.2}]}
"""
    ids, source, errors = parse_engine_argmax_ids(sample)
    assert ids == [42, 8], ids
    assert source == "JSONL", source
    assert errors == [], errors

    legacy = "noise\n  prefill argmax = 5  val = 1.0\n  [1] token=9  val=0.5\n"
    ids, source, errors = parse_engine_argmax_ids(legacy)
    assert ids == [5, 9], ids
    assert source == "legacy text", source
    assert errors == [], errors
    print("PASS: validate_logprobs parser self-test")


def validate_output(log_file):
    """Parse engine output and compare against reference vectors.

    Current logs should contain one JSONL logprob record per scored position.
    Historical human-readable argmax lines are accepted only as a compatibility
    fallback for archived logs.
    """
    sys.path.insert(0, os.path.dirname(__file__))
    from tokenize import load_gguf_vocab, bpe_encode

    tokens_vocab, merges = load_gguf_vocab(GGUF_SHARD1)
    if tokens_vocab is None:
        print("ERROR: cannot load vocab from GGUF"); sys.exit(1)

    vectors = load_vectors()

    with open(log_file) as f:
        log = f.read()

    engine_tokens, source, parse_errors = parse_engine_argmax_ids(log)
    if parse_errors:
        print("ERROR: invalid JSONL logprob records")
        for err in parse_errors[:5]:
            print(f"  {err}")
        sys.exit(1)

    if not engine_tokens:
        print("ERROR: no argmax tokens found in log file")
        print("  Expected test_decode --jsonl records like:")
        print('  JSONL {"type":"logprobs","position":0,"argmax":17374,...}')
        sys.exit(1)

    print(f"Found {len(engine_tokens)} generated tokens in {log_file} ({source})")
    print()

    # Match against each vector that was run
    # Heuristic: detect which prompt was used by checking first argmax
    # The user must run with the default prompt or specify which vector
    for vec in vectors:
        name = vec["name"]
        ref_tokens = vec["tokens"]
        ref_logprobs = vec["token_logprobs"]
        ref_top = vec["top_logprobs"]

        # Get token IDs for reference tokens
        ref_ids = []
        for tok_str in ref_tokens:
            # Find token ID in vocab
            idx = None
            for i, v in enumerate(tokens_vocab):
                if v == tok_str:
                    idx = i
                    break
            ref_ids.append(idx)

        print(f"=== {name} ===")
        print(f"  Prompt: {vec['prompt']!r}")
        print(f"  Reference ({vec['source']}):")

        n_match = 0
        n_total = min(len(engine_tokens), len(ref_ids))
        for i in range(n_total):
            ref_id = ref_ids[i]
            eng_id = engine_tokens[i]
            ref_tok = ref_tokens[i]
            eng_tok = tokens_vocab[eng_id] if eng_id < len(tokens_vocab) else "?"

            # Check margin (confidence)
            top = ref_top[i]
            top_sorted = sorted(top.items(), key=lambda x: -x[1])
            margin = top_sorted[0][1] - top_sorted[1][1] if len(top_sorted) > 1 else 99.0

            match = (ref_id == eng_id)
            if match:
                n_match += 1
                status = "✓"
            elif margin < 0.3:
                status = "~ (fragile, margin={:.2f})".format(margin)
                n_match += 1  # Don't count fragile mismatches as failures
            else:
                status = "✗ MISMATCH"

            print(f"  [{i}] ref={ref_tok!r:14s}(id={ref_id})  eng={eng_tok!r:14s}(id={eng_id})  {status}")

        passed = n_match == n_total
        print(f"  Result: {n_match}/{n_total} {'PASS' if passed else 'FAIL'}")
        print()
        break  # Only validate the first vector for now (until we support multi-prompt)

    return passed


def validate_prompt(prompt_name, engine_argmax_ids):
    """Validate a specific prompt's engine output against reference.

    Args:
        prompt_name: name of vector file (e.g., "capital")
        engine_argmax_ids: list of 0-based token IDs from engine output
    Returns:
        (passed: bool, details: list of dicts)
    """
    sys.path.insert(0, os.path.dirname(__file__))
    from tokenize import load_gguf_vocab

    tokens_vocab, _ = load_gguf_vocab(GGUF_SHARD1)
    vec_file = os.path.join(VECTORS_DIR, f"{prompt_name}.json")
    if not os.path.exists(vec_file):
        return False, [{"error": f"No reference vector: {vec_file}"}]

    vec = json.load(open(vec_file))
    ref_tokens = vec["tokens"]
    ref_top = vec["top_logprobs"]

    # Map reference token strings to IDs
    vocab_map = {t: i for i, t in enumerate(tokens_vocab)}

    details = []
    n_match = 0
    n_total = min(len(engine_argmax_ids), len(ref_tokens))

    for i in range(n_total):
        ref_tok_str = ref_tokens[i]
        ref_id = vocab_map.get(ref_tok_str)
        eng_id = engine_argmax_ids[i]
        eng_tok_str = tokens_vocab[eng_id] if eng_id < len(tokens_vocab) else "?"

        top = ref_top[i]
        top_sorted = sorted(top.items(), key=lambda x: -x[1])
        margin = top_sorted[0][1] - top_sorted[1][1] if len(top_sorted) > 1 else 99.0

        match = (ref_id == eng_id)
        fragile = (margin < 0.5)

        if match:
            n_match += 1
            status = "match"
        elif fragile:
            n_match += 1
            status = f"fragile (margin={margin:.2f})"
        else:
            status = f"MISMATCH (margin={margin:.2f})"

        details.append({
            "pos": i,
            "ref_token": ref_tok_str,
            "ref_id": ref_id,
            "eng_token": eng_tok_str,
            "eng_id": eng_id,
            "margin": margin,
            "status": status,
        })

    passed = (n_match == n_total)
    return passed, details


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)

    cmd = sys.argv[1]
    if cmd == "--generate":
        generate_vectors()
    elif cmd == "--tokenize":
        tokenize_prompts()
    elif cmd == "--show":
        show_vectors()
    elif cmd == "--self-test":
        parser_self_test()
    elif cmd == "--validate":
        if len(sys.argv) < 3:
            print("Usage: validate_logprobs.py --validate <engine_output.log>")
            sys.exit(1)
        ok = validate_output(sys.argv[2])
        sys.exit(0 if ok else 1)
    else:
        print(f"Unknown command: {cmd}")
        print(__doc__)
        sys.exit(1)
