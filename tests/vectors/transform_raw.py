#!/usr/bin/env python3
"""Transform raw llama-server /v1/chat/completions response into oracle vector format."""

import json
import sys

def transform(raw_path: str, out_path: str, prompt: str):
    with open(raw_path) as f:
        raw = json.load(f)

    choice = raw["choices"][0]
    lp_content = choice["logprobs"]["content"]

    tokens = []
    for entry in lp_content:
        top = [
            {"token": t["token"], "logprob": t["logprob"]}
            for t in entry["top_logprobs"]
        ]
        tokens.append({
            "token": entry["token"],
            "logprob": entry["logprob"],
            "top_logprobs": top,
        })

    result = {
        "prompt": prompt,
        "temperature": 0,
        "source": "llama.cpp upstream, Kimi-K2.6-UD-Q4_K_XL",
        "generated_text": choice["message"]["content"],
        "tokens": tokens,
    }

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"  -> {out_path} ({len(tokens)} tokens)")

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(f"Usage: {sys.argv[0]} <raw.json> <out.json> <prompt>")
        sys.exit(1)
    transform(sys.argv[1], sys.argv[2], sys.argv[3])
