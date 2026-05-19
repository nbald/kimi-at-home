#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat >&2 <<'USAGE'
usage: tests/vectors/generate_infomaniak_llama.sh

Generate llama.cpp oracle vectors for the prompts already captured from
Infomaniak. This expects an OpenAI-compatible llama-server to be running.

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
    "$PYTHON" - "$1" "$LLAMA_MODEL" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    src = json.load(f)

messages = []
system = src.get("system")
if system:
    messages.append({"role": "system", "content": system})
messages.append({"role": "user", "content": src["prompt"]})

payload = {
    "model": sys.argv[2],
    "messages": messages,
    "temperature": 0,
    "max_tokens": src["max_tokens"],
    "logprobs": True,
    "top_logprobs": 5,
    "stream": False,
}
json.dump(payload, sys.stdout, ensure_ascii=False)
PY
}

write_vector() {
    "$PYTHON" - "$1" "$2" "$3" "$4" "$MODEL_LABEL" <<'PY'
import json
import sys

info_path, raw_path, out_path, name, model_label = sys.argv[1:]

with open(info_path, encoding="utf-8") as f:
    info = json.load(f)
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
    "prompt": info["prompt"],
    "system": info.get("system"),
    "model": model_label,
    "source": "llama.cpp upstream, Kimi-K2.6-UD-Q4_K_XL",
    "temperature": 0,
    "max_tokens": info["max_tokens"],
    "content": choice["message"]["content"],
    "usage": raw.get("usage", {}),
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

echo "=== Generating llama.cpp vectors matching Infomaniak prompts ==="
echo "Started: $(date)"
echo "Repo: $repo_root"
echo "Input: $INFOMANIAK"
echo "Output: $LLAMA"
echo "Endpoint: $endpoint"
echo

shopt -s nullglob
infojsons=("$INFOMANIAK"/*.json)

if [[ "${KIMI_DRY_RUN:-0}" == "1" ]]; then
    echo "Dry run: no health check or requests will be sent."
    printf 'mkdir -p %q\n' "$LLAMA"
    printf 'health check: '
    shell_join "$CURL" -fsS "$health_url"
    printf '| grep -q ok\n'
    echo "Would process ${#infojsons[@]} input vector(s)."
    exit 0
fi

require_command "$CURL"
require_command "$PYTHON"
require_dir "$INFOMANIAK" "Infomaniak vector"

if (( ${#infojsons[@]} == 0 )); then
    echo "ERROR: no Infomaniak vectors found in $INFOMANIAK" >&2
    exit 1
fi

mkdir -p "$LLAMA"

if ! "$CURL" -fsS "$health_url" | grep -q "ok"; then
    echo "ERROR: llama-server not healthy at $health_url" >&2
    exit 1
fi

for infojson in "${infojsons[@]}"; do
    name=$(basename "$infojson" .json)
    prompt=$(json_field "$infojson" prompt)
    max_tokens=$(json_field "$infojson" max_tokens)

    raw_file="$LLAMA/${name}_raw.json"
    out_file="$LLAMA/${name}.json"

    echo ""
    echo "--- $name ---"
    echo "  Prompt: \"$prompt\""
    echo "  Max tokens: $max_tokens"
    echo "  Started: $(date)"

    request_payload=$(build_request "$infojson")

    if ! "$CURL" -sS --fail "$endpoint/v1/chat/completions" \
        -H "Content-Type: application/json" \
        --max-time "$CURL_MAX_TIME" \
        -d "$request_payload" > "$raw_file"; then
        echo "  ERROR: request failed for $name" >&2
        continue
    fi

    if [[ ! -s "$raw_file" ]]; then
        echo "  ERROR: Empty response for $name" >&2
        continue
    fi

    write_vector "$infojson" "$raw_file" "$out_file" "$name"
    echo "  Finished: $(date)"
done

echo ""
echo "=== All done ==="
echo "Finished: $(date)"
ls -la "$LLAMA"/*.json 2>/dev/null | grep -v _raw || true
