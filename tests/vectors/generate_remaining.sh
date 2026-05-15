#!/usr/bin/env bash
set -euo pipefail

MODEL="/home/nicolas/local-kimi/.ktransformers/models/unsloth/Kimi-K2.6-GGUF/UD-Q4_K_XL/Kimi-K2.6-UD-Q4_K_XL-00001-of-00014.gguf"
SERVER="/home/nicolas/llama.cpp/build/bin/llama-server"
VECTORS="/home/nicolas/kimi-engine/tests/vectors"
HOST="127.0.0.1"
PORT=8090
LOGFILE="$VECTORS/server.log"

echo "=== Remaining oracle vector generation ==="
echo "Started: $(date)"

if ss -tlnp | grep -q ":${PORT} "; then
    echo "Port $PORT already in use, aborting."
    exit 1
fi

echo "[1] Launching llama-server..."
: > "$LOGFILE"
$SERVER \
    -m "$MODEL" \
    --host "$HOST" --port "$PORT" \
    -c 2048 -t 24 --temp 0 \
    -ngl 0 --no-repack -fit off --no-warmup \
    --reasoning-budget 0 \
    > "$LOGFILE" 2>&1 &
SERVER_PID=$!
echo "  PID: $SERVER_PID"

cleanup() {
    echo ""
    echo "Stopping server (PID $SERVER_PID)..."
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
    echo "Done."
}
trap cleanup EXIT

echo "[2] Waiting for server..."
WAITED=0
while ! grep -q "listening" "$LOGFILE" 2>/dev/null; do
    sleep 10
    WAITED=$((WAITED + 10))
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "ERROR: Server died."
        tail -20 "$LOGFILE"
        exit 1
    fi
    if (( WAITED % 60 == 0 )); then
        echo "  ... loading (${WAITED}s)"
    fi
done
echo "  Server ready after ${WAITED}s"

send_request() {
    local name="$1"
    local prompt="$2"
    local max_tokens="$3"
    local outdir="$4"
    local raw_file="$outdir/${name}_raw.json"
    local out_file="$outdir/${name}.json"

    if [ -f "$out_file" ]; then
        echo "  SKIP $name (already exists)"
        return 0
    fi

    echo "  [$name] prompt=\"$prompt\" max_tokens=$max_tokens"
    echo "  Started: $(date)"

    local msg_content
    msg_content=$(python3 -c "import json; print(json.dumps('$prompt'))" 2>/dev/null || echo "\"$prompt\"")

    curl -s "http://${HOST}:${PORT}/v1/chat/completions" \
        -H "Content-Type: application/json" \
        --max-time 86400 \
        -d "{
            \"model\": \"kimi-k2.6\",
            \"messages\": [{\"role\": \"user\", \"content\": $msg_content}],
            \"temperature\": 0,
            \"max_tokens\": $max_tokens,
            \"logprobs\": true,
            \"top_logprobs\": 5,
            \"stream\": false
        }" > "$raw_file"

    if [ ! -s "$raw_file" ]; then
        echo "  ERROR: Empty response for $name"
        return 1
    fi

    python3 "$VECTORS/transform_raw.py" "$raw_file" "$out_file" "$prompt"
    echo "  Finished: $(date)"
}

# --- Original 3 prompts (skip short, already done) ---
echo ""
echo "[3] Original prompts..."
send_request "short" "The capital of France is" 32 "$VECTORS"
send_request "math" "Calculate: 2+2=" 16 "$VECTORS"
send_request "medium" "Explain in one sentence what a transformer neural network is." 64 "$VECTORS"

# --- 12 Infomaniak prompts ---
echo ""
echo "[4] Infomaniak prompts..."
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
echo "Original vectors:"
ls -la "$VECTORS"/*.json 2>/dev/null | grep -v _raw
echo "Llama vectors:"
ls -la "$VECTORS/llama/"*.json 2>/dev/null | grep -v _raw
