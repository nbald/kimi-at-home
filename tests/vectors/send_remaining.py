#!/usr/bin/env python3
"""Send remaining Infomaniak prompts to an already-running llama-server."""

import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

SOURCE_LABEL = "llama.cpp upstream, Kimi-K2.6-UD-Q4_K_XL"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Send remaining Infomaniak oracle-vector prompts to llama-server.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Environment overrides:
  KIMI_ENGINE_ROOT       repository root
  VECTORS                vector directory
  INFOMANIAK             input Infomaniak vector directory
  LLAMA                  output llama.cpp vector directory
  HOST                   llama-server host
  PORT                   llama-server port
  CHAT_PATH              chat-completions path
  LLAMA_URL              full chat-completions URL
  LLAMA_MODEL            request model name sent to llama-server
  MODEL_LABEL            model label written into output vectors
  REQUEST_TIMEOUT        per-request timeout in seconds
  KIMI_DRY_RUN=1         print resolved settings without sending requests
""",
    )
    parser.add_argument("--dry-run", action="store_true", help="print resolved settings and exit")
    parser.add_argument("--force", action="store_true", help="regenerate vectors even if output files exist")
    return parser.parse_args()


def env_flag(name):
    return os.environ.get(name, "").lower() in ("1", "true", "yes", "on")


def repo_root_from_env():
    if os.environ.get("KIMI_ENGINE_ROOT"):
        return Path(os.environ["KIMI_ENGINE_ROOT"]).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def path_from_root(root, value):
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return root / path


def request_url():
    if os.environ.get("LLAMA_URL"):
        return os.environ["LLAMA_URL"]
    host = os.environ.get("HOST", "127.0.0.1")
    port = os.environ.get("PORT", "8090")
    chat_path = os.environ.get("CHAT_PATH", "/v1/chat/completions")
    return f"http://{host}:{port}/{chat_path.lstrip('/')}"


def build_config():
    root = repo_root_from_env()
    vectors = path_from_root(root, os.environ.get("VECTORS", "tests/vectors"))
    infomaniak = path_from_root(root, os.environ.get("INFOMANIAK", str(vectors / "infomaniak")))
    llama = path_from_root(root, os.environ.get("LLAMA", str(vectors / "llama")))
    return {
        "repo_root": root,
        "vectors": vectors,
        "infomaniak": infomaniak,
        "llama": llama,
        "url": request_url(),
        "request_model": os.environ.get("LLAMA_MODEL", "kimi-k2.6"),
        "model_label": os.environ.get("MODEL_LABEL", "Kimi-K2.6-UD-Q4_K_XL"),
        "timeout": float(os.environ.get("REQUEST_TIMEOUT", "86400")),
    }


def print_config(config, n_inputs=None):
    print("=== Sending remaining Infomaniak oracle vectors ===")
    print(f"Started: {datetime.now()}")
    print(f"Repo: {config['repo_root']}")
    print(f"Vectors: {config['vectors']}")
    print(f"Infomaniak input: {config['infomaniak']}")
    print(f"Llama output: {config['llama']}")
    print(f"URL: {config['url']}")
    print(f"Request model: {config['request_model']}")
    print(f"Output model label: {config['model_label']}")
    print(f"Request timeout: {config['timeout']}")
    if n_inputs is not None:
        print(f"Input prompts: {n_inputs}")


def input_files(infomaniak):
    return sorted(path for path in infomaniak.glob("*.json") if path.is_file())


def load_prompt(path):
    with open(path, encoding="utf-8") as f:
        info = json.load(f)
    return info["prompt"], info["max_tokens"]


def normalize_response(raw, name, prompt, model_label):
    choice = raw["choices"][0]
    lp = choice["logprobs"]["content"]
    tokens = [
        {
            "token": entry["token"],
            "logprob": entry["logprob"],
            "top_logprobs": [
                {"token": top["token"], "logprob": top["logprob"]}
                for top in entry["top_logprobs"]
            ],
        }
        for entry in lp
    ]
    return {
        "name": name,
        "prompt": prompt,
        "temperature": 0,
        "source": SOURCE_LABEL,
        "model": model_label,
        "generated_text": choice["message"]["content"],
        "tokens": tokens,
    }


def send(config, input_path, force=False):
    name = input_path.stem
    out_file = config["llama"] / input_path.name
    raw_file = config["llama"] / f"{name}_raw.json"

    if out_file.exists() and not force:
        print(f"SKIP {name} (already exists)")
        return

    prompt, max_tokens = load_prompt(input_path)

    print(f"\n--- {name} ---")
    print(f"  prompt={repr(prompt[:60])}")
    print(f"  max_tokens={max_tokens}")
    print(f"  Started: {datetime.now()}")

    data = json.dumps({
        "model": config["request_model"],
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": 5,
        "stream": False,
    }).encode("utf-8")

    req = urllib.request.Request(config["url"], data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=config["timeout"]) as resp:
        raw = json.loads(resp.read())

    with open(raw_file, "w", encoding="utf-8") as f:
        json.dump(raw, f, indent=2, ensure_ascii=False)

    result = normalize_response(raw, name, prompt, config["model_label"])
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"  -> {out_file} ({len(result['tokens'])} tokens)")
    print(f"  Finished: {datetime.now()}")


def main():
    args = parse_args()
    config = build_config()
    dry_run = args.dry_run or env_flag("KIMI_DRY_RUN")

    files = input_files(config["infomaniak"]) if config["infomaniak"].is_dir() else []
    print_config(config, n_inputs=len(files) if files else None)

    if dry_run:
        print("Dry run: no output directories will be created and no requests will be sent.")
        if not config["infomaniak"].is_dir():
            print(f"Input directory does not exist yet: {config['infomaniak']}")
        else:
            print(f"Would process {len(files)} prompt(s).")
        print(f"Would create: {config['llama']}")
        return 0

    if not config["infomaniak"].is_dir():
        print(f"ERROR: Infomaniak vector directory not found: {config['infomaniak']}", file=sys.stderr)
        return 1
    if not files:
        print(f"ERROR: no Infomaniak vectors found in {config['infomaniak']}", file=sys.stderr)
        return 1

    config["llama"].mkdir(parents=True, exist_ok=True)

    try:
        for input_path in files:
            send(config, input_path, force=args.force)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("\n=== Done ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
