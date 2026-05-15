#!/usr/bin/env bash
set -euo pipefail

VECTORS="/home/nicolas/kimi-engine/tests/vectors"
HOST="127.0.0.1"
PORT=8090

send_request() {
    local name="$1"
    local prompt="$2"
    local max_tokens="$3"
    local outdir="$4"
    local raw_file="$outdir/${name}_raw.json"
    local out_file="$outdir/${name}.json"

    echo ""
    echo "--- $name ---"
    echo "  prompt=\"$prompt\" max_tokens=$max_tokens"
    echo "  Started: $(date)"

    python3 -c "
import json, urllib.request

data = json.dumps({
    'model': 'kimi-k2.6',
    'messages': [{'role': 'user', 'content': $(python3 -c "import json; print(json.dumps('$prompt'))")}],
    'temperature': 0,
    'max_tokens': $max_tokens,
    'logprobs': True,
    'top_logprobs': 5,
    'stream': False,
}).encode()

req = urllib.request.Request('http://${HOST}:${PORT}/v1/chat/completions',
                             data=data,
                             headers={'Content-Type': 'application/json'})
with urllib.request.urlopen(req, timeout=86400) as resp:
    raw = json.loads(resp.read())

with open('$raw_file', 'w') as f:
    json.dump(raw, f, indent=2, ensure_ascii=False)

choice = raw['choices'][0]
lp = choice['logprobs']['content']
tokens = [{'token': e['token'], 'logprob': e['logprob'],
           'top_logprobs': [{'token': t['token'], 'logprob': t['logprob']} for t in e['top_logprobs']]}
          for e in lp]
result = {
    'name': '$name',
    'prompt': '$prompt',
    'temperature': 0,
    'source': 'llama.cpp upstream, Kimi-K2.6-UD-Q4_K_XL',
    'generated_text': choice['message']['content'],
    'tokens': tokens,
}
with open('$out_file', 'w') as f:
    json.dump(result, f, indent=2, ensure_ascii=False)
print(f'  -> $out_file ({len(tokens)} tokens)')
"
    echo "  Finished: $(date)"
}

echo "=== Waiting for server on port $PORT ==="
until curl -sf "http://${HOST}:${PORT}/health" > /dev/null 2>&1; do
    sleep 10
    echo "  ... waiting"
done
echo "Server ready: $(date)"

# Original 3 prompts
echo ""
echo "=== Original prompts ==="
send_request "short" "The capital of France is" 32 "$VECTORS"
send_request "math" "Calculate: 2+2=" 16 "$VECTORS"
send_request "medium" "Explain in one sentence what a transformer neural network is." 64 "$VECTORS"

# Infomaniak prompts
echo ""
echo "=== Infomaniak prompts ==="
mkdir -p "$VECTORS/llama"
for infojson in "$VECTORS/infomaniak/"*.json; do
    iname=$(basename "$infojson" .json)
    iprompt=$(python3 -c "import json; print(json.load(open('$infojson'))['prompt'])")
    imax=$(python3 -c "import json; print(json.load(open('$infojson'))['max_tokens'])")
    send_request "$iname" "$iprompt" "$imax" "$VECTORS/llama"
done

echo ""
echo "=== All done ==="
echo "Finished: $(date)"
echo ""
echo "Original:"
ls -la "$VECTORS"/short.json "$VECTORS"/math.json "$VECTORS"/medium.json 2>/dev/null
echo ""
echo "Llama:"
ls -la "$VECTORS/llama/"*.json 2>/dev/null | grep -v _raw
