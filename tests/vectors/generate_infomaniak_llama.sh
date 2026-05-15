#!/usr/bin/env bash
set -euo pipefail

VECTORS="/home/nicolas/kimi-engine/tests/vectors"
INFOMANIAK="$VECTORS/infomaniak"
LLAMA="$VECTORS/llama"
HOST="127.0.0.1"
PORT=8090

mkdir -p "$LLAMA"

echo "=== Generating llama.cpp vectors matching Infomaniak prompts ==="
echo "Started: $(date)"

if ! curl -s "http://${HOST}:${PORT}/health" | grep -q "ok"; then
    echo "ERROR: llama-server not healthy on port $PORT"
    exit 1
fi

for infojson in "$INFOMANIAK"/*.json; do
    name=$(basename "$infojson" .json)

    prompt=$(python3 -c "import json; print(json.load(open('$infojson'))['prompt'])")
    max_tokens=$(python3 -c "import json; print(json.load(open('$infojson'))['max_tokens'])")
    system=$(python3 -c "import json; s=json.load(open('$infojson')).get('system'); print(s if s else '')")

    raw_file="$LLAMA/${name}_raw.json"
    out_file="$LLAMA/${name}.json"

    echo ""
    echo "--- $name ---"
    echo "  Prompt: \"$prompt\""
    echo "  Max tokens: $max_tokens"
    echo "  Started: $(date)"

    if [ -n "$system" ]; then
        messages="[{\"role\": \"system\", \"content\": $(python3 -c "import json; print(json.dumps('$system'))")}, {\"role\": \"user\", \"content\": $(python3 -c "import json; print(json.dumps('$prompt'))")}]"
    else
        messages="[{\"role\": \"user\", \"content\": $(python3 -c "import json; print(json.dumps('$prompt'))")}]"
    fi

    curl -s "http://${HOST}:${PORT}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        --max-time 86400 \
        -d "{
            \"model\": \"kimi-k2.6\",
            \"messages\": $messages,
            \"temperature\": 0,
            \"max_tokens\": $max_tokens,
            \"logprobs\": true,
            \"top_logprobs\": 5,
            \"stream\": false
        }" > "$raw_file"

    if [ ! -s "$raw_file" ]; then
        echo "  ERROR: Empty response for $name"
        continue
    fi

    python3 -c "
import json, sys
raw = json.load(open('$raw_file'))
choice = raw['choices'][0]
lp = choice['logprobs']['content']
tokens = [{'token': e['token'], 'logprob': e['logprob'], 'top_logprobs': [{'token': t['token'], 'logprob': t['logprob']} for t in e['top_logprobs']]} for e in lp]
result = {
    'name': '$name',
    'prompt': $(python3 -c "import json; print(json.dumps(json.load(open('$infojson'))['prompt']))"),
    'system': $(python3 -c "import json; s=json.load(open('$infojson')).get('system'); print(json.dumps(s))"),
    'model': 'Kimi-K2.6-UD-Q4_K_XL',
    'source': 'llama.cpp upstream, Kimi-K2.6-UD-Q4_K_XL',
    'temperature': 0,
    'max_tokens': $max_tokens,
    'content': choice['message']['content'],
    'usage': raw.get('usage', {}),
    'tokens': tokens,
}
json.dump(result, open('$out_file', 'w'), indent=2, ensure_ascii=False)
print(f'  -> $out_file ({len(tokens)} tokens)')
"
    echo "  Finished: $(date)"
done

echo ""
echo "=== All done ==="
echo "Finished: $(date)"
ls -la "$LLAMA"/*.json 2>/dev/null | grep -v _raw
