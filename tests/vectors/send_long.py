#!/usr/bin/env python3
"""Generate long and very long oracle vectors."""

import json
import os
import urllib.request
from datetime import datetime

VECTORS = "/home/nicolas/kimi-engine/tests/vectors"
LLAMA = os.path.join(VECTORS, "llama")
URL = "http://127.0.0.1:8090/v1/chat/completions"

os.makedirs(LLAMA, exist_ok=True)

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


def send(name, prompt, max_tokens):
    out_file = os.path.join(LLAMA, f"{name}.json")
    raw_file = os.path.join(LLAMA, f"{name}_raw.json")

    if os.path.exists(out_file):
        print(f"SKIP {name}")
        return

    print(f"\n--- {name} ---")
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


for p in PROMPTS:
    send(p["name"], p["prompt"], p["max_tokens"])

print("\n=== All long prompts done ===")
