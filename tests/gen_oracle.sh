#!/usr/bin/env bash
set -euo pipefail

# Generate oracle logprob vectors from Infomaniak API (Kimi K2.6, likely BF16)
# Usage: ./tests/gen_oracle.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUT_DIR="$REPO_ROOT/tests/vectors/infomaniak"

source "$REPO_ROOT/.env"

API_URL="https://api.infomaniak.com/2/ai/${INFOMANIAK_PRODUCT_ID}/openai/v1/chat/completions"
MODEL="moonshotai/Kimi-K2.6"

mkdir -p "$OUT_DIR"

query() {
  local name="$1"
  local prompt="$2"
  local max_tokens="$3"
  local system="${4:-}"

  echo "=== $name ($max_tokens tokens) ==="

  local messages
  if [[ -n "$system" ]]; then
    messages="[{\"role\":\"system\",\"content\":$(printf '%s' "$system" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')},{\"role\":\"user\",\"content\":$(printf '%s' "$prompt" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')}]"
  else
    messages="[{\"role\":\"user\",\"content\":$(printf '%s' "$prompt" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))')}]"
  fi

  local raw
  raw=$(curl -s "$API_URL" \
    -H "Authorization: Bearer $INFOMANIAK_API_KEY" \
    -H "Content-Type: application/json" \
    -d "{
      \"model\": \"$MODEL\",
      \"messages\": $messages,
      \"temperature\": 0,
      \"max_completion_tokens\": $max_tokens,
      \"stream\": false,
      \"logprobs\": true,
      \"top_logprobs\": 5,
      \"reasoning_effort\": \"none\"
    }")

  echo "$raw" | python3 -c "
import json, sys

raw = json.load(sys.stdin)
choice = raw['choices'][0]
content = choice['message'].get('content', '')
logprobs = choice.get('logprobs', {}).get('content', [])
usage = raw.get('usage', {})

out = {
    'name': '$name',
    'prompt': $(printf '%s' "$prompt" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()))'),
    'system': $(printf '%s' "${system:-}" | python3 -c 'import json,sys; s=sys.stdin.read(); print(json.dumps(s) if s else "None")'),
    'model': raw.get('model', '$MODEL'),
    'source': 'Infomaniak API, likely BF16',
    'temperature': 0,
    'max_tokens': $max_tokens,
    'content': content,
    'usage': usage,
    'tokens': [
        {
            'token': lp['token'],
            'logprob': lp['logprob'],
            'top_logprobs': [
                {'token': t['token'], 'logprob': t['logprob']}
                for t in lp.get('top_logprobs', [])
            ]
        }
        for lp in logprobs
    ]
}

with open('$OUT_DIR/${name}.json', 'w') as f:
    json.dump(out, f, indent=2, ensure_ascii=False)

n_tok = len(logprobs)
print(f'  content: {content[:80]}...' if len(content) > 80 else f'  content: {content}')
print(f'  tokens: {n_tok}')
print(f'  saved: $OUT_DIR/${name}.json')
print()
"
}

echo "Generating oracle vectors from $MODEL via Infomaniak API"
echo ""

# --- Simple completions ---
query "capital"    "The capital of France is"  32
query "math"       "What is 2+2? Answer with just the number." 8
query "count"      "Count from 1 to 10, separated by commas." 32

# --- Reasoning ---
query "logic"      "If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly? Answer yes or no and explain in one sentence." 64

# --- Code ---
query "code_py"    "Write a Python function that returns the nth Fibonacci number. Only the function, no explanation." 128
query "code_fort"  "Write a Fortran subroutine that computes the dot product of two real arrays. Only the code, no explanation." 128

# --- Multilingual ---
query "french"     "Explique en une phrase ce qu'est un réseau de neurones." 64
query "chinese"    "用一句话解释什么是大语言模型。" 64

# --- Longer generation ---
query "explain"    "Explain the Mixture-of-Experts architecture in transformer models. Be concise, 3 paragraphs maximum." 256

# --- With system prompt (tests chat template) ---
query "system"     "What can you help me with?" 64 "You are a helpful assistant that speaks only in haiku."

# --- Edge cases ---
query "empty"      " " 16
query "repeat"     "Repeat exactly: The quick brown fox jumps over the lazy dog." 32

echo "Done. $(ls "$OUT_DIR"/*.json 2>/dev/null | wc -l) vectors generated."
