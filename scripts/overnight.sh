#!/bin/bash
# Overnight job: run expert-logger locally (CPU + mmap).
# Generates expert routing CSV + logprob reference vectors.
#
# Usage:
#   scripts/overnight.sh           # launch in background
#   scripts/overnight.sh --fg      # foreground (for debugging)
#
# Output in /tmp/kimi-overnight/
set -euo pipefail

GGUF="/home/nicolas/local-kimi/.ktransformers/models/unsloth/Kimi-K2.6-GGUF/UD-Q4_K_XL/Kimi-K2.6-UD-Q4_K_XL-00001-of-00014.gguf"
BINARY="/home/nicolas/llama.cpp/build/bin/llama-expert-logger"
PROMPTS="/home/nicolas/kimi-engine/tests/vectors/lmsys/prompts.txt"
OUTDIR="/tmp/kimi-overnight"
N_GENERATE=20
N_THREADS=48  # 2×24 cores on h262-4

MODE="${1:---bg}"

echo "=== kimi-engine overnight expert logging ==="
echo "Host: $(hostname)"
echo "Model: $(basename $GGUF)"
echo "Prompts: $(wc -l < $PROMPTS) prompts"
echo "Generate: $N_GENERATE tokens per prompt"
echo "Threads: $N_THREADS"
echo "Output: $OUTDIR/"
echo "Estimated: ~12h at 0.5 tok/s"
echo

# Kill stale kimi-engine processes to free RAM
echo "Freeing RAM: killing kimi-engine processes..."
pkill -9 -f test_decode 2>/dev/null || true
pkill -9 -f oshrun 2>/dev/null || true
for node in h262-1-ib h262-2-ib h262-3-ib gpu-5-ib; do
    ssh -o ConnectTimeout=3 "$node" "pkill -9 -f test_decode; pkill -9 -f oshrun" 2>/dev/null || true
done
sleep 2

mkdir -p "$OUTDIR/logprobs"

# No GPU
export CUDA_VISIBLE_DEVICES=""

CMD="$BINARY \
    -m $GGUF \
    --prompts $PROMPTS \
    -o $OUTDIR/experts.csv \
    --logprobs-dir $OUTDIR/logprobs \
    -n $N_GENERATE \
    -ngl 0 \
    -t $N_THREADS"

if [ "$MODE" = "--fg" ]; then
    echo "Running in foreground..."
    echo "Command: $CMD"
    echo
    $CMD 2>&1 | tee "$OUTDIR/run.log"
else
    echo "Launching in background..."
    nohup $CMD > "$OUTDIR/run.log" 2>&1 &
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
