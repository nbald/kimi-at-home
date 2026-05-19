#!/usr/bin/env bash
# Overnight job: run expert-logger locally (CPU + mmap).
# Generates expert routing CSV + logprob reference vectors.
#
# Usage:
#   scripts/overnight.sh           # launch in background
#   scripts/overnight.sh --bg      # launch in background
#   scripts/overnight.sh --fg      # foreground (for debugging)
#
# Output in /tmp/kimi-overnight/ by default.
set -euo pipefail

usage() {
    cat >&2 <<'USAGE'
usage: scripts/overnight.sh [--bg|--fg]

Environment overrides:
  KIMI_ENGINE_ROOT         repository root
  KIMI_DEFAULTS_FILE       shared defaults file
  GGUF                     Kimi K2.6 GGUF shard path
  KIMI_K26_GGUF_DIR        directory containing the K2.6 GGUF shards
  LLAMA_DIR                llama.cpp checkout containing llama-expert-logger
  LLAMA_BUILD_DIR          llama.cpp build directory, relative to LLAMA_DIR or absolute
  BINARY                   llama-expert-logger binary path
  PROMPTS                  prompt text file, one prompt per line
  OUTDIR                   output directory
  N_GENERATE               generated tokens per prompt
  N_THREADS                CPU threads for llama-expert-logger
  KIMI_OVERNIGHT_KILL_HOSTS space-separated remote hosts to clean before launch
  KIMI_SKIP_CLEANUP=1      skip local/remote stale process cleanup
  KIMI_DRY_RUN=1           print resolved commands without executing them
USAGE
}

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${KIMI_ENGINE_ROOT:-$(cd -- "$script_dir/.." && pwd)}"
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

KIMI_K26_GGUF_DIR="${KIMI_K26_GGUF_DIR:-$KIMI_DEFAULT_K26_GGUF_DIR}"
GGUF="${GGUF:-$KIMI_K26_GGUF_DIR/$KIMI_DEFAULT_GGUF_SHARD}"
LLAMA_DIR="${LLAMA_DIR:-$HOME/llama.cpp}"
LLAMA_BUILD_DIR="${LLAMA_BUILD_DIR:-build}"
llama_build_path="$(path_from_root "$LLAMA_DIR" "$LLAMA_BUILD_DIR")"
BINARY="${BINARY:-$llama_build_path/bin/llama-expert-logger}"
PROMPTS="${PROMPTS:-$repo_root/tests/vectors/lmsys/prompts.txt}"
OUTDIR="${OUTDIR:-/tmp/kimi-overnight}"
N_GENERATE="${N_GENERATE:-20}"
N_THREADS="${N_THREADS:-48}"  # 2x24 cores on h262-class CPU nodes
KILL_HOSTS_DEFAULT="$(printf '%s' "$KIMI_DEFAULT_CLUSTER_HOSTS" | tr ',' '\n' | sed 's/:.*//' | awk '!seen[$0]++' | paste -sd ' ' -)"
read -r -a KILL_HOSTS <<< "${KIMI_OVERNIGHT_KILL_HOSTS:-$KILL_HOSTS_DEFAULT}"

MODE="${1:---bg}"
if [[ "$MODE" == "-h" || "$MODE" == "--help" ]]; then
    usage
    exit 0
fi
if [[ "$MODE" != "--bg" && "$MODE" != "--fg" ]]; then
    usage
    exit 2
fi
if [[ $# -gt 1 ]]; then
    usage
    exit 2
fi

if [[ "${KIMI_DRY_RUN:-0}" != "1" ]]; then
    if [[ ! -f "$GGUF" ]]; then
        echo "ERROR: GGUF not found: $GGUF" >&2
        exit 1
    fi
    if [[ ! -x "$BINARY" ]]; then
        echo "ERROR: llama-expert-logger not executable: $BINARY" >&2
        echo "Set BINARY, LLAMA_DIR, or LLAMA_BUILD_DIR to override." >&2
        exit 1
    fi
    if [[ ! -f "$PROMPTS" ]]; then
        echo "ERROR: prompts file not found: $PROMPTS" >&2
        exit 1
    fi
fi

if [[ -f "$PROMPTS" ]]; then
    prompt_count="$(wc -l < "$PROMPTS")"
else
    prompt_count="unknown"
fi

cmd=(
    "$BINARY"
    -m "$GGUF"
    --prompts "$PROMPTS"
    -o "$OUTDIR/experts.csv"
    --logprobs-dir "$OUTDIR/logprobs"
    -n "$N_GENERATE"
    -ngl 0
    -t "$N_THREADS"
)

echo "=== kimi-engine overnight expert logging ==="
echo "Host: $(hostname)"
echo "Repo: $repo_root"
echo "Model: $(basename "$GGUF")"
echo "Prompts: $prompt_count prompts"
echo "Generate: $N_GENERATE tokens per prompt"
echo "Threads: $N_THREADS"
echo "Output: $OUTDIR/"
echo "Estimated: ~12h at 0.5 tok/s"
echo

if [[ "${KIMI_DRY_RUN:-0}" == "1" ]]; then
    echo "Dry run: no processes will be killed and no job will be launched."
    echo
    if [[ "${KIMI_SKIP_CLEANUP:-0}" != "1" ]]; then
        printf 'pkill -9 -f test_decode 2>/dev/null || true\n'
        printf 'pkill -9 -f oshrun 2>/dev/null || true\n'
        for node in "${KILL_HOSTS[@]}"; do
            printf 'ssh -o ConnectTimeout=3 %q %q\n' \
                "$node" "pkill -9 -f test_decode; pkill -9 -f oshrun"
        done
    fi
    printf 'mkdir -p %q\n' "$OUTDIR/logprobs"
    printf 'export CUDA_VISIBLE_DEVICES=%q\n' ""
    if [[ "$MODE" == "--fg" ]]; then
        shell_join "${cmd[@]}"
        printf ' 2>&1 | tee %q\n' "$OUTDIR/run.log"
    else
        printf 'nohup '
        shell_join "${cmd[@]}"
        printf ' > %q 2>&1 &\n' "$OUTDIR/run.log"
    fi
    exit 0
fi

# Kill stale kimi-engine processes to free RAM
if [[ "${KIMI_SKIP_CLEANUP:-0}" != "1" ]]; then
    echo "Freeing RAM: killing kimi-engine processes..."
    pkill -9 -f test_decode 2>/dev/null || true
    pkill -9 -f oshrun 2>/dev/null || true
    for node in "${KILL_HOSTS[@]}"; do
        ssh -o ConnectTimeout=3 "$node" "pkill -9 -f test_decode; pkill -9 -f oshrun" 2>/dev/null || true
    done
    sleep 2
fi

mkdir -p "$OUTDIR/logprobs"

# No GPU
export CUDA_VISIBLE_DEVICES=""

if [ "$MODE" = "--fg" ]; then
    echo "Running in foreground..."
    printf 'Command: '
    shell_join "${cmd[@]}"
    printf '\n'
    echo
    "${cmd[@]}" 2>&1 | tee "$OUTDIR/run.log"
else
    echo "Launching in background..."
    nohup "${cmd[@]}" > "$OUTDIR/run.log" 2>&1 &
    PID=$!
    echo $PID > "$OUTDIR/pid"
    echo
    echo "PID: $PID"
    echo
    echo "Monitor:"
    echo "  tail -f $OUTDIR/run.log"
    echo
    echo "Status:"
    echo "  ps -p $PID -o pid,etime,rss,cmd --no-headers"
    echo
    echo "Stop:"
    echo "  kill $PID"
    echo
    echo "Results:"
    echo "  $OUTDIR/experts.csv      expert routing (prompt_id,token_pos,layer,e0..e7,w0..w7)"
    echo "  $OUTDIR/logprobs/        reference logprob vectors (JSON per prompt)"
    echo "  $OUTDIR/run.log          full output"
fi
