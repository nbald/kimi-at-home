#!/usr/bin/env python3
"""Generate long and very long oracle vectors.

The script expects an already-running OpenAI-compatible llama-server. Paths
default to this repository but can be overridden for relocated checkouts.
"""

import argparse
import json
import os
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

SOURCE_LABEL = "llama.cpp upstream, Kimi-K2.6-UD-Q4_K_XL"


PROMPTS = [
    # Infomaniak prompt that crashed earlier
    {
        "name": "system",
        "prompt": "What can you help me with?",
        "max_tokens": 64,
    },
    # Long output (512 tokens) — tests KV cache stability
    {
        "name": "long_essay",
        "prompt": "Write a detailed explanation of how the Internet works, from typing a URL in a browser to receiving the webpage. Cover DNS, TCP/IP, HTTP, and rendering.",
        "max_tokens": 512,
    },
    # Long input context — tests prompt eval on big context
    {
        "name": "long_input",
        "prompt": """Here is a passage about the history of computing:

The history of computing is longer than the history of computing hardware and modern computing technology and includes the history of methods intended for pen and paper or for chalk and slate, with or without the aid of tables. The timeline of computing presents events in the history of computing organized by year and grouped into six topic areas: predictions and concepts, first use and inventions, hardware systems and processors, operating systems, programming languages, and computer networking.

Charles Babbage, an English mechanical engineer and polymath, originated the concept of a programmable computer. Considered the father of the computer, he conceptualized and invented the first mechanical computer in the early 19th century. After working on his revolutionary difference engine, designed to aid in navigational calculations, in 1833 he realized that a much more general design, an Analytical Engine, was possible. The input of programs and data was to be provided to the machine via punched cards, a method being used at the time to direct mechanical looms such as the Jacquard loom. For output, the machine would have a printer, a curve plotter and a bell. The machine would also be able to punch numbers onto cards to be read in later. The Engine incorporated an arithmetic logic unit, control flow in the form of conditional branching and loops, and integrated memory, making it the first design for a general-purpose computer that could be described in modern terms as Turing-complete.

Ada Lovelace, an English mathematician and writer, is often regarded as the first computer programmer. She wrote the first algorithm intended to be carried out by a machine, specifically Babbage's Analytical Engine. Her notes on the engine include what is recognized as the first algorithm intended to be processed by a machine, making her the first computer programmer. She also foresaw the capability of computers to go beyond mere calculating or number-crunching, while many others, including Babbage himself, focused only on those capabilities.

Alan Turing, a British mathematician, is widely considered to be the father of theoretical computer science and artificial intelligence. During World War II, Turing worked for the Government Code and Cypher School at Bletchley Park, Britain's codebreaking centre that produced Ultra intelligence. He devised a number of techniques for speeding the breaking of German ciphers, including improvements to the pre-war Polish bombe method and an electromechanical machine that could find settings for the Enigma machine.

Summarize the above passage in exactly 3 bullet points, then explain who you think made the most important contribution and why.""",
        "max_tokens": 256,
    },
    # Very long output (1024 tokens) — stress test for KV cache and numerical stability
    {
        "name": "very_long",
        "prompt": "Write a comprehensive tutorial on building a REST API with Python and Flask. Include code examples for CRUD operations, error handling, authentication with JWT, database integration with SQLAlchemy, and deployment considerations. Be thorough and practical.",
        "max_tokens": 1024,
    },
    # Very long output in another language — tests tokenizer + long generation
    {
        "name": "very_long_fr",
        "prompt": "Rédige un cours complet sur l'architecture Mixture-of-Experts (MoE) dans les modèles de langage. Couvre l'historique, le fonctionnement du routage, les avantages en termes de coût de calcul, les défis d'entraînement, et les modèles récents qui l'utilisent (Switch Transformer, Mixtral, etc.). Sois détaillé et technique.",
        "max_tokens": 1024,
    },
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Send long oracle-vector prompts to an already-running llama-server.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Environment overrides:
  KIMI_ENGINE_ROOT       repository root
  VECTORS                vector directory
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
    llama = path_from_root(root, os.environ.get("LLAMA", str(vectors / "llama")))
    return {
        "repo_root": root,
        "vectors": vectors,
        "llama": llama,
        "url": request_url(),
        "request_model": os.environ.get("LLAMA_MODEL", "kimi-k2.6"),
        "model_label": os.environ.get("MODEL_LABEL", "Kimi-K2.6-UD-Q4_K_XL"),
        "timeout": float(os.environ.get("REQUEST_TIMEOUT", "86400")),
    }


def print_config(config):
    print("=== Generating long oracle vectors ===")
    print(f"Started: {datetime.now()}")
    print(f"Repo: {config['repo_root']}")
    print(f"Vectors: {config['vectors']}")
    print(f"Llama output: {config['llama']}")
    print(f"URL: {config['url']}")
    print(f"Request model: {config['request_model']}")
    print(f"Output model label: {config['model_label']}")
    print(f"Request timeout: {config['timeout']}")


def normalize_response(raw, name, prompt, model_label):
    choice = raw["choices"][0]
    lp = choice["logprobs"]["content"]
    tokens = [
        {
            "token": e["token"],
            "logprob": e["logprob"],
            "top_logprobs": [{"token": t["token"], "logprob": t["logprob"]} for t in e["top_logprobs"]],
        }
        for e in lp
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


def send(config, name, prompt, max_tokens, force=False):
    out_file = config["llama"] / f"{name}.json"
    raw_file = config["llama"] / f"{name}_raw.json"

    if out_file.exists() and not force:
        print(f"SKIP {name}")
        return

    print(f"\n--- {name} ---")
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

    print_config(config)
    if dry_run:
        print("Dry run: no output directories will be created and no requests will be sent.")
        print(f"Would create: {config['llama']}")
        print(f"Would send {len(PROMPTS)} prompt(s).")
        return 0

    config["llama"].mkdir(parents=True, exist_ok=True)

    try:
        for prompt_info in PROMPTS:
            send(
                config,
                prompt_info["name"],
                prompt_info["prompt"],
                prompt_info["max_tokens"],
                force=args.force,
            )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print("\n=== All long prompts done ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
