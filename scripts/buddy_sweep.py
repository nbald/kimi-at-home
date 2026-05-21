#!/usr/bin/env python3
"""
Sweep buddy rho values and compare response quality + speed.
Sends prompts to the kimi-engine HTTP server with varying moe_buddies_substitute.

Usage: python3 scripts/buddy_sweep.py [server_url] [output_file]
"""
import json
import time
import sys
import urllib.request
import urllib.error

SERVER = sys.argv[1] if len(sys.argv) > 1 else "http://10.10.10.75:8080"
OUTPUT = sys.argv[2] if len(sys.argv) > 2 else "research/reap-profiling/buddy_sweep_results.txt"

PROMPTS = [
    # Short
    {"label": "short-math", "prompt": "What is 2+2?", "max_tokens": 10000},
    {"label": "short-fact", "prompt": "What is the capital of France?", "max_tokens": 10000},
    {"label": "short-translate", "prompt": "Translate 'hello world' to French.", "max_tokens": 10000},
    # Medium
    {"label": "medium-explain", "prompt": "Explain how a transformer neural network works in simple terms.", "max_tokens": 10000},
    {"label": "medium-code", "prompt": "Write a Python function that computes the Fibonacci sequence up to n terms.", "max_tokens": 10000},
    {"label": "medium-reason", "prompt": "If a train travels at 60 km/h for 2.5 hours, then at 80 km/h for 1.5 hours, what is the total distance traveled?", "max_tokens": 10000},
    # Long
    {"label": "long-essay", "prompt": "Write a detailed comparison of GPU and CPU architectures for machine learning workloads. Cover memory bandwidth, parallelism, and practical trade-offs.", "max_tokens": 10000},
    {"label": "long-code", "prompt": "Implement a complete binary search tree in Python with insert, delete, search, and in-order traversal methods. Include docstrings and edge case handling.", "max_tokens": 10000},
]

RHOS = [0, 1, 2, 3]

def query(prompt, max_tokens, rho):
    body = json.dumps({
        "model": "kimi-k2.6",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "moe_buddies_substitute": rho,
    }).encode()
    req = urllib.request.Request(
        f"{SERVER}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            text = ""
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload)
                    if "choices" in chunk:
                        c = chunk["choices"][0]
                        delta = c.get("text", "") or c.get("delta", {}).get("content", "")
                        text += delta
                except json.JSONDecodeError:
                    pass
    except Exception as e:
        return None, 0, str(e)
    elapsed = time.time() - t0
    return text, elapsed, None

def main():
    # Check server
    try:
        urllib.request.urlopen(f"{SERVER}/v1/models", timeout=5)
    except Exception as e:
        print(f"Server not reachable at {SERVER}: {e}")
        sys.exit(1)

    results = []
    total = len(PROMPTS) * len(RHOS)
    i = 0

    for p in PROMPTS:
        for rho in RHOS:
            i += 1
            label = f"{p['label']}/rho={rho}"
            print(f"[{i}/{total}] {label}...")
            text, elapsed, err = query(p["prompt"], p["max_tokens"], rho)
            if err:
                print(f"  ERROR: {err}")
                results.append({
                    "label": p["label"], "rho": rho,
                    "prompt": p["prompt"], "max_tokens": p["max_tokens"],
                    "error": err,
                })
            else:
                n_chars = len(text)
                tok_s = n_chars / 4 / elapsed if elapsed > 0 else 0  # rough estimate
                print(f"  {elapsed:.1f}s, ~{n_chars} chars")
                results.append({
                    "label": p["label"], "rho": rho,
                    "prompt": p["prompt"], "max_tokens": p["max_tokens"],
                    "response": text, "elapsed": elapsed, "n_chars": n_chars,
                })

    # Write readable output
    with open(OUTPUT, "w") as f:
        f.write("=" * 80 + "\n")
        f.write("BUDDY SUBSTITUTION QUALITY SWEEP\n")
        f.write(f"Server: {SERVER}\n")
        f.write(f"Date: {time.strftime('%Y-%m-%d %H:%M')}\n")
        f.write("=" * 80 + "\n\n")

        for p in PROMPTS:
            f.write("#" * 80 + "\n")
            f.write(f"PROMPT: {p['label']} (max_tokens={p['max_tokens']})\n")
            f.write(f"  {p['prompt']}\n")
            f.write("#" * 80 + "\n\n")

            for rho in RHOS:
                r = next((x for x in results if x["label"] == p["label"] and x["rho"] == rho), None)
                if not r:
                    continue
                f.write(f"--- rho={rho} ---\n")
                if "error" in r:
                    f.write(f"  ERROR: {r['error']}\n\n")
                else:
                    f.write(f"  Time: {r['elapsed']:.2f}s  Chars: {r['n_chars']}\n")
                    f.write(f"  Response:\n")
                    for line in r["response"].split("\n"):
                        f.write(f"    {line}\n")
                    f.write("\n")
            f.write("\n")

        # Summary table
        f.write("=" * 80 + "\n")
        f.write("SPEED SUMMARY\n")
        f.write("=" * 80 + "\n")
        f.write(f"{'Prompt':<25} {'rho':>4} {'Time(s)':>8} {'Chars':>6}\n")
        f.write("-" * 50 + "\n")
        for r in results:
            if "error" in r:
                f.write(f"{r['label']:<25} {r['rho']:>4} {'ERROR':>8}\n")
            else:
                f.write(f"{r['label']:<25} {r['rho']:>4} {r['elapsed']:>8.2f} {r['n_chars']:>6}\n")

    print(f"\nResults written to {OUTPUT}")

if __name__ == "__main__":
    main()
