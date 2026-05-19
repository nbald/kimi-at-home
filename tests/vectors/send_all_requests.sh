#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat >&2 <<'USAGE'
usage: tests/vectors/send_all_requests.sh

Send the standard oracle-vector prompts to an already-running
OpenAI-compatible llama-server.

Environment overrides:
  KIMI_ENGINE_ROOT    repository root
  VECTORS             vector directory
  INFOMANIAK          input Infomaniak vector directory
  LLAMA               output llama.cpp vector directory
  HOST                llama-server host
  PORT                llama-server port
  HEALTH_PATH         llama-server health endpoint
  LLAMA_MODEL         request model name sent to llama-server
  MODEL_LABEL         model label written into output vectors
  CURL_MAX_TIME       per-request curl timeout in seconds
  CURL                curl executable
  PYTHON              python executable
  KIMI_DRY_RUN=1      print resolved settings without sending requests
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

require_command() {
    local cmd="$1"
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "ERROR: required command not found: $cmd" >&2
        exit 1
    fi
}

require_dir() {
    local path="$1"
    local label="$2"
    if [[ ! -d "$path" ]]; then
        echo "ERROR: $label directory not found: $path" >&2
        exit 1
    fi
}

json_field() {
    "$PYTHON" - "$1" "$2" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    data = json.load(f)

value = data.get(sys.argv[2])
if value is None:
    print("")
else:
    print(value)
PY
}

build_request() {
    PROMPT_TEXT="$1" MAX_TOKENS="$2" LLAMA_MODEL="$LLAMA_MODEL" "$PYTHON" <<'PY'
import json
import os
import sys

payload = {
    "model": os.environ["LLAMA_MODEL"],
    "messages": [{"role": "user", "content": os.environ["PROMPT_TEXT"]}],
    "temperature": 0,
    "max_tokens": int(os.environ["MAX_TOKENS"]),
    "logprobs": True,
    "top_logprobs": 5,
    "stream": False,
}
json.dump(payload, sys.stdout, ensure_ascii=False)
PY
}

write_vector() {
    PROMPT_TEXT="$4" MODEL_LABEL="$MODEL_LABEL" "$PYTHON" - "$1" "$2" "$3" <<'PY'
import json
import os
import sys

raw_path, out_path, name = sys.argv[1:]
prompt = os.environ["PROMPT_TEXT"]
model_label = os.environ["MODEL_LABEL"]

with open(raw_path, encoding="utf-8") as f:
    raw = json.load(f)

choice = raw["choices"][0]
lp = choice["logprobs"]["content"]
tokens = [
    {
        "token": entry["token"],
        "logprob": entry["logprob"],
        "top_logprobs": [
            {"token": top["token"], "logprob": top["logprob"]}
            for top in entry["top_logprobs"]
        ],
    }
    for entry in lp
]

result = {
    "name": name,
    "prompt": prompt,
    "temperature": 0,
    "source": "llama.cpp upstream, Kimi-K2.6-UD-Q4_K_XL",
    "model": model_label,
    "generated_text": choice["message"]["content"],
    "tokens": tokens,
}

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False)
print(f"  -> {out_path} ({len(tokens)} tokens)")
PY
}

VECTORS="${VECTORS:-$repo_root/tests/vectors}"
VECTORS="$(path_from_root "$repo_root" "$VECTORS")"
INFOMANIAK="${INFOMANIAK:-$VECTORS/infomaniak}"
INFOMANIAK="$(path_from_root "$repo_root" "$INFOMANIAK")"
LLAMA="${LLAMA:-$VECTORS/llama}"
LLAMA="$(path_from_root "$repo_root" "$LLAMA")"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8090}"
HEALTH_PATH="${HEALTH_PATH:-/health}"
LLAMA_MODEL="${LLAMA_MODEL:-kimi-k2.6}"
MODEL_LABEL="${MODEL_LABEL:-Kimi-K2.6-UD-Q4_K_XL}"
CURL_MAX_TIME="${CURL_MAX_TIME:-86400}"
CURL="${CURL:-curl}"
PYTHON="${PYTHON:-python3}"

endpoint="http://${HOST}:${PORT}"
health_url="${endpoint}${HEALTH_PATH}"

shopt -s nullglob
infojsons=("$INFOMANIAK"/*.json)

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

    request_payload=$(build_request "$prompt" "$max_tokens")

    if ! "$CURL" -sS --fail "$endpoint/v1/chat/completions" \
        -H "Content-Type: application/json" \
        --max-time "$CURL_MAX_TIME" \
        -d "$request_payload" > "$raw_file"; then
        echo "  ERROR: request failed for $name" >&2
        return 1
    fi

    if [[ ! -s "$raw_file" ]]; then
        echo "  ERROR: Empty response for $name" >&2
        return 1
    fi

    write_vector "$raw_file" "$out_file" "$name" "$prompt"
    echo "  Finished: $(date)"
}

echo "=== Sending oracle vector requests ==="
echo "Started: $(date)"
echo "Repo: $repo_root"
echo "Vectors: $VECTORS"
echo "Infomaniak input: $INFOMANIAK"
echo "Llama output: $LLAMA"
echo "Endpoint: $endpoint"
echo

if [[ "${KIMI_DRY_RUN:-0}" == "1" ]]; then
    echo "Dry run: no health check or requests will be sent."
    printf 'mkdir -p %q %q\n' "$VECTORS" "$LLAMA"
    printf 'health check: '
    shell_join "$CURL" -sf "$health_url"
    printf '\n'
    echo "Would send 3 original prompt(s)."
    echo "Would process ${#infojsons[@]} Infomaniak prompt(s)."
    exit 0
fi

require_command "$CURL"
require_command "$PYTHON"
require_dir "$INFOMANIAK" "Infomaniak vector"

if (( ${#infojsons[@]} == 0 )); then
    echo "ERROR: no Infomaniak vectors found in $INFOMANIAK" >&2
    exit 1
fi

mkdir -p "$VECTORS" "$LLAMA"

echo "=== Waiting for server on port $PORT ==="
until "$CURL" -sf "$health_url" > /dev/null 2>&1; do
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
mkdir -p "$LLAMA"
for infojson in "${infojsons[@]}"; do
    iname=$(basename "$infojson" .json)
    iprompt=$(json_field "$infojson" prompt)
    imax=$(json_field "$infojson" max_tokens)
    send_request "$iname" "$iprompt" "$imax" "$LLAMA"
done

echo ""
echo "=== All done ==="
echo "Finished: $(date)"
echo ""
echo "Original:"
ls -la "$VECTORS"/short.json "$VECTORS"/math.json "$VECTORS"/medium.json 2>/dev/null
echo ""
echo "Llama:"
ls -la "$LLAMA"/*.json 2>/dev/null | grep -v _raw
