#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat >&2 <<'USAGE'
usage: tests/vectors/generate_remaining.sh

Environment overrides:
  KIMI_ENGINE_ROOT    repository root
  KIMI_DEFAULTS_FILE  shared defaults file
  GGUF                Kimi K2.6 GGUF shard path
  KIMI_K26_GGUF_DIR   directory containing the K2.6 GGUF shards
  LLAMA_DIR           llama.cpp checkout containing llama-server
  LLAMA_BUILD_DIR     llama.cpp build directory, relative to LLAMA_DIR or absolute
  SERVER              llama-server binary path
  VECTORS             vector directory
  TRANSFORM_RAW       transform_raw.py helper path
  HOST                llama-server bind host
  PORT                llama-server bind port
  LOGFILE             llama-server log path
  N_CTX               llama-server context size
  N_THREADS           llama-server CPU thread count
  CURL                curl executable
  PYTHON              python executable
  SS                  ss executable
  KIMI_DRY_RUN=1      print resolved commands without launching the server
USAGE
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi
if [[ $# -gt 0 ]]; then
    usage
    exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${KIMI_ENGINE_ROOT:-$(cd -- "$script_dir/../.." && pwd)}"
defaults_file="${KIMI_DEFAULTS_FILE:-$repo_root/kimi-common.env}"
if [[ ! -f "$defaults_file" ]]; then
    echo "error: defaults file not found: $defaults_file" >&2
    exit 2
fi
source "$defaults_file"

path_from_root() {
    local root="$1"
    local path="$2"
    if [[ "$path" = /* ]]; then
        printf '%s\n' "$path"
    else
        printf '%s/%s\n' "$root" "$path"
    fi
}

shell_join() {
    printf '%q ' "$@"
}

require_file() {
    local path="$1"
    local label="$2"
    if [[ ! -f "$path" ]]; then
        echo "ERROR: $label not found: $path" >&2
        exit 1
    fi
}

require_executable() {
    local path="$1"
    local label="$2"
    if [[ ! -x "$path" ]]; then
        echo "ERROR: $label not executable: $path" >&2
        exit 1
    fi
}

require_command() {
    local cmd="$1"
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "ERROR: required command not found: $cmd" >&2
        exit 1
    fi
}

json_escape() {
    PROMPT_TEXT="$1" "$PYTHON" -c 'import json, os; print(json.dumps(os.environ["PROMPT_TEXT"]))'
}

json_field() {
    "$PYTHON" - "$1" "$2" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    data = json.load(f)

value = data[sys.argv[2]]
print(value)
PY
}

KIMI_K26_GGUF_DIR="${KIMI_K26_GGUF_DIR:-$KIMI_DEFAULT_K26_GGUF_DIR}"
GGUF="${GGUF:-$KIMI_K26_GGUF_DIR/$KIMI_DEFAULT_GGUF_SHARD}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
LLAMA_BUILD_DIR="${LLAMA_BUILD_DIR:-build}"
llama_build_path="$(path_from_root "$LLAMA_DIR" "$LLAMA_BUILD_DIR")"
SERVER="${SERVER:-$llama_build_path/bin/llama-server}"
SERVER="$(path_from_root "$repo_root" "$SERVER")"
VECTORS="${VECTORS:-$repo_root/tests/vectors}"
VECTORS="$(path_from_root "$repo_root" "$VECTORS")"
TRANSFORM_RAW="${TRANSFORM_RAW:-$VECTORS/transform_raw.py}"
TRANSFORM_RAW="$(path_from_root "$repo_root" "$TRANSFORM_RAW")"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8090}"
LOGFILE="${LOGFILE:-$VECTORS/server.log}"
LOGFILE="$(path_from_root "$repo_root" "$LOGFILE")"
N_CTX="${N_CTX:-2048}"
N_THREADS="${N_THREADS:-24}"
CURL="${CURL:-curl}"
PYTHON="${PYTHON:-python3}"
SS="${SS:-ss}"

server_cmd=(
    "$SERVER"
    -m "$GGUF"
    --host "$HOST" --port "$PORT"
    -c "$N_CTX" -t "$N_THREADS" --temp 0
    -ngl 0 --no-repack -fit off --no-warmup
    --reasoning-budget 0
)

echo "=== Remaining oracle vector generation ==="
echo "Started: $(date)"
echo "Repo: $repo_root"
echo "Vectors: $VECTORS"
echo "Server: $SERVER"
echo "Model: $GGUF"
echo "Endpoint: http://${HOST}:${PORT}"
echo

if [[ "${KIMI_DRY_RUN:-0}" == "1" ]]; then
    echo "Dry run: no server will be launched and no requests will be sent."
    printf 'mkdir -p %q %q\n' "$VECTORS" "$VECTORS/llama"
    printf ': > %q\n' "$LOGFILE"
    shell_join "${server_cmd[@]}"
    printf ' > %q 2>&1 &\n' "$LOGFILE"
    echo "Requests would use transform helper: $TRANSFORM_RAW"
    exit 0
fi

require_command "$CURL"
require_command "$PYTHON"
require_command "$SS"
require_file "$GGUF" "GGUF"
require_executable "$SERVER" "llama-server"
require_file "$TRANSFORM_RAW" "transform_raw.py"

mkdir -p "$VECTORS" "$VECTORS/llama"

if "$SS" -tlnp | grep -q ":${PORT} "; then
    echo "Port $PORT already in use, aborting."
    exit 1
fi

echo "[1] Launching llama-server..."
: > "$LOGFILE"
"${server_cmd[@]}" > "$LOGFILE" 2>&1 &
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
    msg_content=$(json_escape "$prompt")

    "$CURL" -s "http://${HOST}:${PORT}/v1/chat/completions" \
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

    "$PYTHON" "$TRANSFORM_RAW" "$raw_file" "$out_file" "$prompt"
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

shopt -s nullglob
infojsons=("$VECTORS/infomaniak/"*.json)
if (( ${#infojsons[@]} == 0 )); then
    echo "ERROR: no Infomaniak vectors found in $VECTORS/infomaniak" >&2
    exit 1
fi

for infojson in "${infojsons[@]}"; do
    iname=$(basename "$infojson" .json)
    iprompt=$(json_field "$infojson" prompt)
    imax=$(json_field "$infojson" max_tokens)
    send_request "$iname" "$iprompt" "$imax" "$VECTORS/llama"
done

echo ""
echo "=== All done ==="
echo "Finished: $(date)"
echo "Original vectors:"
ls -la "$VECTORS"/*.json 2>/dev/null | grep -v _raw
echo "Llama vectors:"
ls -la "$VECTORS/llama/"*.json 2>/dev/null | grep -v _raw
