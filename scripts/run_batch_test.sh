#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
usage: scripts/run_batch_test.sh [options]

Run a small batch of fixed prompt-token probes through scripts/run_test.sh
and compare the first scored argmax token against the expected ID.

Options:
  --case ID       run only one case ID, for example 78
  --limit N       run at most N selected cases
  --no-kill       do not kill stale test_decode/oshrun processes first
  --local         run the runner on this host instead of ssh'ing to GPU_HOST
  --dry-run       print resolved commands without executing them
  -h, --help      show this help

Environment overrides:
  KIMI_ENGINE_ROOT       repository root
  KIMI_DEFAULTS_FILE     shared defaults file
  KIMI_REMOTE_ROOT       checkout path on GPU_HOST
  GPU_HOST               host used for remote execution
  CLUSTER_HOSTS          oshrun host list, passed through to run_test.sh
  KIMI_NP                total oshrun PE count, passed through to run_test.sh
  KIMI_CLUSTER_SSH_HOSTS space-separated hosts for stale-process cleanup
  KIMI_BATCH_RUNNER      runner path on the remote/local checkout
  KIMI_BATCH_LOCAL=1     same as --local
  KIMI_BATCH_KILL=0      same as --no-kill
  KIMI_BATCH_DRY_RUN=1   same as --dry-run

Other run_test.sh overrides such as GGUF, BUILDDIR, TEST_DECODE, OSHRUN,
NVHPC_HOME, HPCX_OMPI_HOME, KIMI_CUDA_DEVICE, and CUDA_VISIBLE_DEVICES are
forwarded when present.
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

GPU_HOST="${GPU_HOST:-$KIMI_DEFAULT_GPU_HOST}"
REMOTE_ROOT="${KIMI_REMOTE_ROOT:-$repo_root}"
RUNNER="${KIMI_BATCH_RUNNER:-scripts/run_test.sh}"
CLUSTER_HOSTS="${CLUSTER_HOSTS:-$KIMI_DEFAULT_CLUSTER_HOSTS}"
CLUSTER_SSH_HOSTS="${KIMI_CLUSTER_SSH_HOSTS:-$(printf '%s' "$CLUSTER_HOSTS" | tr ',' '\n' | sed 's/:.*//' | awk '!seen[$0]++' | paste -sd ' ' -)}"
SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout="${KIMI_SSH_CONNECT_TIMEOUT:-3}")

selected_case=""
limit=0
run_local="${KIMI_BATCH_LOCAL:-0}"
do_kill="${KIMI_BATCH_KILL:-1}"
dry_run="${KIMI_BATCH_DRY_RUN:-0}"

while (($#)); do
  case "$1" in
    --case)
      [[ $# -ge 2 ]] || { echo "error: --case requires a value" >&2; exit 2; }
      selected_case="$2"
      shift 2
      ;;
    --limit)
      [[ $# -ge 2 ]] || { echo "error: --limit requires a value" >&2; exit 2; }
      [[ "$2" =~ ^[0-9]+$ ]] || { echo "error: --limit must be a non-negative integer" >&2; exit 2; }
      limit="$2"
      shift 2
      ;;
    --no-kill)
      do_kill=0
      shift
      ;;
    --local)
      run_local=1
      shift
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument '$1'" >&2
      usage
      exit 2
      ;;
  esac
done

cases=(
  "78|5|198|\\n|11470,1858,10093,24140,64"
  "43|8|374| I|6034,691,374,109496,9044,306,18203,30"
  "76|8|198|\\n|125463,2582,306,9262,418,11375,4759,51568"
  "50|9|11|,|4498,643,1019,19622,8153,15350,6759,308,55711"
  "59|9|387| is|12496,62,16,1048,26576,14177,37108,62,17"
  "58|10|793| [|6034,308,5175,3939,5545,6735,318,15838,9957,30"
  "75|10|13|.|45272,414,39662,57740,1,220,658,19690,308,9159"
  "62|12|30|?|5376,387,276,2306,2189,308,5401,6320,398,1913,261,33098"
  "70|13|46|O|113852,10302,278,21980,298,5083,9627,298,161368,18022,3296,63993,30"
  "81|14|11|,|17,9620,220,17,387,220,19,11,46848,220,16,387,220,18"
  "71|15|13|.|47165,1019,261,13914,1850,318,54878,473,7945,2416,318,17325,316,7246,7225"
  "48|16|382|\\n\\n|3111,37108,62,16,387,37108,62,17,1048,12606,11,1364,743,10713,4874,2487"
  "36|17|1892| If|102731,566,5332,382,56872,387,4179,559,1122,651,5332,13,7552,2598,316,14064,13"
  "41|18|646| The|1008,69183,10521,6169,306,276,5268,2416,483,743,3143,3307,13,5071,743,3143,3307,30"
  "64|18|12214|Here|74644,1019,2818,476,395,258,8195,14059,316,3265,42353,308,3989,16182,1576,278,672,288"
  "74|18|9273| Here|8672,398,3779,1019,261,1850,318,220,20,7030,11,2458,13308,220,1228,19173,9505,30"
  "51|19|414| \"|3111,34002,6026,414,5472,387,8907,5046,308,261,106744,13,49784,1573,644,11333,308,3637,30"
  "61|20|635| -|47603,305,9361,13297,676,17475,271,437,61400,8628,318,33665,66181,1627,291,101400,324,4039,271,30"
  "88|23|1892| If|767,276,30703,414,2108,18045,8022,318,261,25591,2020,554,1459,1178,62100,318,276,2171,17548,528,94432,7867,30"
  "60|24|5472|There|14887,3684,6320,6138,308,1328,261,7035,4421,528,4227,395,24568,6554,318,56342,418,261,30829,4865,528,26375,2236,30"
  "83|24|5071| What|2816,2005,65258,4194,418,31689,13001,306,129308,99567,82,11,13660,276,9316,2951,107984,541,2610,316,5533,49,2610,13"
  "49|25|24519| Additionally|9570,261,1527,306,13472,7748,473,116057,581,261,2204,13308,261,77770,3204,6161,387,261,5096,77770,3204,6161,528,667,13"
  "65|25|11|,|142533,261,12878,2422,8414,7803,13372,11981,306,17445,11,61671,316,37300,11,473,8370,16485,220,5694,15,74,12440,1122,2422"
)

runner_path() {
  local root="$1"
  local runner="$2"
  if [[ "$runner" = /* ]]; then
    printf '%s\n' "$runner"
  else
    printf '%s/%s\n' "$root" "$runner"
  fi
}

forward_env_exports() {
  local name
  for name in KIMI_DEFAULTS_FILE GGUF KIMI_K26_GGUF_DIR BUILDDIR TEST_DECODE CLUSTER_HOSTS KIMI_NP OSHRUN \
              NVHPC_HOME CUDA_VERSION HPCX_OMPI_HOME HPCX_BIN HPCX_LIB \
              KIMI_CUDA_DEVICE CUDA_VISIBLE_DEVICES KIMI_GENERATE; do
    if [[ -v "$name" ]]; then
      printf 'export %s=%q\n' "$name" "${!name}"
    fi
  done
}

kill_stale_processes() {
  local node
  for node in $CLUSTER_SSH_HOSTS; do
    ssh "${SSH_OPTS[@]}" "$node" \
      'pkill -9 -f test_decode; pkill -9 -f oshrun' 2>/dev/null || true
  done
  sleep "${KIMI_BATCH_KILL_SLEEP:-3}"
}

parse_first_argmax() {
  python3 -c '
import json
import re
import sys

data = sys.stdin.read()
for line in data.splitlines():
    line = line.strip()
    if not line.startswith("JSONL "):
        continue
    try:
        record = json.loads(line[6:])
    except json.JSONDecodeError:
        continue
    if record.get("type") == "logprobs" and "argmax" in record:
        print(int(record["argmax"]))
        sys.exit(0)

match = re.search(r"prefill argmax =\s*(\d+)", data)
if match:
    print(match.group(1))
    sys.exit(0)

sys.exit(1)
'
}

run_probe() {
  local tokens="$1"
  local root runner command output

  if [[ "$run_local" == "1" ]]; then
    root="$repo_root"
  else
    root="$REMOTE_ROOT"
  fi
  runner="$(runner_path "$root" "$RUNNER")"
  command=(bash "$runner" "$tokens" --jsonl)

  if [[ "$dry_run" == "1" ]]; then
    if [[ "$run_local" == "1" ]]; then
      printf 'cd %q\n' "$root"
      printf '%q ' "${command[@]}"
      printf '\n'
    else
      printf 'ssh %q bash <<SCRIPT\n' "$GPU_HOST"
      printf 'cd %q\n' "$root"
      forward_env_exports
      printf '%q ' "${command[@]}"
      printf '\nSCRIPT\n'
    fi
    return 0
  fi

  if [[ "$run_local" == "1" ]]; then
    (cd "$root" && "${command[@]}")
  else
    {
      printf 'set -euo pipefail\n'
      printf 'cd %q\n' "$root"
      printf 'export KIMI_ENGINE_ROOT=%q\n' "$root"
      forward_env_exports
      printf '%q ' "${command[@]}"
      printf '\n'
    } | ssh "${SSH_OPTS[@]}" "$GPU_HOST" bash
  fi
}

ran=0
failed=0

for case_spec in "${cases[@]}"; do
  IFS='|' read -r case_id n_tokens expected label tokens <<< "$case_spec"
  if [[ -n "$selected_case" && "$case_id" != "$selected_case" ]]; then
    continue
  fi
  if (( limit > 0 && ran >= limit )); then
    break
  fi

  ran=$((ran + 1))
  printf '#%s (%2st) expect=%6s (%q): ' "$case_id" "$n_tokens" "$expected" "$label"

  if [[ "$do_kill" == "1" && "$dry_run" != "1" ]]; then
    kill_stale_processes
  fi

  if output="$(run_probe "$tokens" 2>&1)"; then
    if [[ "$dry_run" == "1" ]]; then
      printf 'DRY-RUN\n'
      printf '%s\n' "$output"
      continue
    fi
    if actual="$(printf '%s\n' "$output" | parse_first_argmax)"; then
      if [[ "$actual" == "$expected" ]]; then
        printf 'PASS actual=%s\n' "$actual"
      else
        printf 'FAIL actual=%s\n' "$actual"
        failed=$((failed + 1))
      fi
    else
      printf 'FAIL no argmax found\n'
      printf '%s\n' "$output" >&2
      failed=$((failed + 1))
    fi
  else
    printf 'FAIL runner error\n'
    printf '%s\n' "$output" >&2
    failed=$((failed + 1))
  fi

  if [[ "$dry_run" != "1" ]]; then
    sleep "${KIMI_BATCH_CASE_SLEEP:-1}"
  fi
done

if (( ran == 0 )); then
  echo "error: no cases selected" >&2
  exit 2
fi

if (( failed > 0 )); then
  echo "batch result: $failed/$ran failed" >&2
  exit 1
fi

echo "batch result: $ran/$ran passed"
