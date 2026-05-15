#!/usr/bin/env python3
"""Send remaining Infomaniak prompts to llama-server, handling unicode/quotes properly."""

import json
import os
import urllib.request
from datetime import datetime

VECTORS = "/home/nicolas/kimi-engine/tests/vectors"
INFOMANIAK = os.path.join(VECTORS, "infomaniak")
LLAMA = os.path.join(VECTORS, "llama")
URL = "http://127.0.0.1:8090/v1/chat/completions"

os.makedirs(LLAMA, exist_ok=True)

for fname in sorted(os.listdir(INFOMANIAK)):
    if not fname.endswith(".json"):
        continue
    name = fname.replace(".json", "")
    out_file = os.path.join(LLAMA, fname)
    raw_file = os.path.join(LLAMA, f"{name}_raw.json")

    if os.path.exists(out_file):
        print(f"SKIP {name} (already exists)")
        continue

    info = json.load(open(os.path.join(INFOMANIAK, fname)))
    prompt = info["prompt"]
    max_tokens = info["max_tokens"]

    print(f"\n--- {name} ---")
    print(f"  prompt={repr(prompt[:60])}")
    print(f"  max_tokens={max_tokens}")
    print(f"  Started: {datetime.now()}")

    data = json.dumps({
        "model": "kimi-k2.6",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "logprobs": True,
        "top_logprobs": 5,
        "stream": False,
    }).encode()

    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=86400) as resp:
        raw = json.loads(resp.read())

    with open(raw_file, "w") as f:
        json.dump(raw, f, indent=2, ensure_ascii=False)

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
    result = {
        "name": name,
        "prompt": prompt,
        "temperature": 0,
        "source": "llama.cpp upstream, Kimi-K2.6-UD-Q4_K_XL",
        "generated_text": choice["message"]["content"],
        "tokens": tokens,
    }
    with open(out_file, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print(f"  -> {out_file} ({len(tokens)} tokens)")
    print(f"  Finished: {datetime.now()}")

print("\n=== Done ===")
