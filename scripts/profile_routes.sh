#!/usr/bin/env bash
# profile_routes.sh — Send profiling prompts to a running kimi-engine server.
#
# Start the server with --route-csv:
#   # Serial decode:
#   scripts/launch-server.sh --serial --route-csv research/reap-profiling/routes-serial.csv
#   # Batch prefill:
#   scripts/launch-server.sh --route-csv research/reap-profiling/routes-batch.csv
#
# Then run this script:
#   scripts/profile_routes.sh [corpus.jsonl] [server_url]
#
# Default corpus: research/reap-profiling/corpus.jsonl
# Default server: http://localhost:8080
set -euo pipefail

REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CORPUS="${1:-$REPO/research/reap-profiling/corpus.jsonl}"
SERVER="${2:-http://localhost:8080}"

if [[ ! -f "$CORPUS" ]]; then
  echo "error: corpus not found: $CORPUS" >&2
  exit 1
fi

# Check server is up
if ! curl -sf "$SERVER/v1/models" > /dev/null 2>&1; then
  echo "error: server not reachable at $SERVER" >&2
  echo "Start it with: scripts/launch-server.sh --route-csv <file.csv>" >&2
  exit 1
fi

N_TOTAL=$(wc -l < "$CORPUS")
echo "Profiling $N_TOTAL prompts via $SERVER"
echo "Route CSV is written server-side (see --route-csv flag)"
echo ""

i=0
t_start=$(date +%s)
while IFS= read -r line; do
  i=$((i + 1))

  # Build JSON body via Python (handles all escaping)
  route_id=$(echo "$line" | python3 -c "
import sys, json
d = json.load(sys.stdin)
rid = d['source'] + '_' + str(int(sys.argv[1])).zfill(4)
body = json.dumps({'prompt': d['prompt'], 'max_tokens': 1, 'stream': False, 'route_id': rid})
with open('/tmp/profile_body.json', 'w') as f:
    f.write(body)
print(rid)
" "$i")

  # Progress
  done_count=$((i - 1))
  if [[ $done_count -gt 2 ]]; then
    elapsed=$(( $(date +%s) - t_start ))
    rate=$(python3 -c "print(f'{$done_count * 3600 / $elapsed:.0f}')" 2>/dev/null || echo "?")
    remaining=$(( N_TOTAL - i ))
    eta=$(python3 -c "print(f'{$remaining * $elapsed / $done_count / 60:.0f}')" 2>/dev/null || echo "?")
    echo "[$i/$N_TOTAL] $route_id | ${rate}/h ETA ${eta}m"
  else
    echo "[$i/$N_TOTAL] $route_id"
  fi

  # Send to server
  curl -sf "$SERVER/v1/completions" \
    -H "Content-Type: application/json" \
    -d @/tmp/profile_body.json \
    > /dev/null < /dev/null || echo "  FAILED ($route_id)" >&2

done < "$CORPUS"

elapsed=$(( $(date +%s) - t_start ))
echo ""
echo "Done. $N_TOTAL prompts in $(( elapsed / 60 ))m$(( elapsed % 60 ))s"
echo "Route data is in the server's --route-csv file."
