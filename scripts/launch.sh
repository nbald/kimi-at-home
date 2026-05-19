#!/usr/bin/env bash
# launch.sh — Prepare caches then run kimi-engine inference.
# Ensures all expert weights are in /dev/shm before oshrun starts,
# avoiding NFS contention during SHMEM spin-wait.
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
usage: scripts/launch.sh [GGUF] [test_decode_args...]

If the first argument starts with "--", GGUF is taken from the GGUF
environment variable or the documented K2.6 default.

Environment overrides:
  KIMI_ENGINE_ROOT    local repository root
  KIMI_REMOTE_ROOT    repository root visible from cluster nodes
  KIMI_DEFAULTS_FILE  shared defaults file
  GGUF                Kimi K2.6 GGUF shard path
  KIMI_K26_GGUF_DIR   directory containing the K2.6 GGUF shards
  BUILDDIR            build directory, relative to KIMI_REMOTE_ROOT or absolute
  ENGINE              GPU host
  WORKERS             space-separated worker hosts
  WORKER_SLOTS_PER_NODE worker PEs per worker host when CLUSTER_HOSTS is derived
  CLUSTER_HOSTS       oshrun host list
  KIMI_N_WORKERS      worker PE count for cache placement
  KIMI_NP             total oshrun PE count
  OSHRUN              oshrun executable
  NVHPC_HOME          NVIDIA HPC SDK root
  CUDA_VERSION        CUDA version below NVHPC comm_libs
  HPCX_OMPI_HOME      HPC-X Open MPI root
  KIMI_CUDA_DEVICE    logical CUDA device for the engine PE
  KIMI_DRY_RUN=1      print resolved remote commands without executing them
USAGE
}

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${KIMI_ENGINE_ROOT:-$(cd -- "$script_dir/.." && pwd)}"
remote_root="${KIMI_REMOTE_ROOT:-$repo_root}"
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

die() {
  echo "error: $*" >&2
  exit 2
}

require_positive_int() {
  local name="$1"
  local value="$2"
  [[ "$value" =~ ^[0-9]+$ && "$value" -gt 0 ]] || die "$name must be a positive integer"
}

cluster_slot_sum() {
  local spec="$1"
  local entry slots total=0
  IFS=',' read -r -a entries <<< "$spec"
  for entry in "${entries[@]}"; do
    [[ -n "$entry" ]] || continue
    if [[ "$entry" == *:* ]]; then
      slots="${entry##*:}"
    else
      slots=1
    fi
    require_positive_int "CLUSTER_HOSTS slot count" "$slots"
    total=$((total + slots))
  done
  printf '%s\n' "$total"
}

cluster_worker_hosts() {
  local spec="$1"
  local engine="$2"
  local entry host seen=" "
  IFS=',' read -r -a entries <<< "$spec"
  for entry in "${entries[@]}"; do
    [[ -n "$entry" ]] || continue
    host="${entry%%:*}"
    [[ -n "$host" && "$host" != "$engine" ]] || continue
    if [[ "$seen" != *" $host "* ]]; then
      printf '%s ' "$host"
      seen+="$host "
    fi
  done
}

remote_run() {
  local host="$1"
  shift
  local cmd
  cmd="$(shell_join "$@")"
  if [[ "${KIMI_DRY_RUN:-0}" == "1" ]]; then
    printf 'ssh %q %q\n' "$host" "$cmd"
  else
    ssh "$host" "bash -lc $(printf '%q' "$cmd")"
  fi
}

prepend_path_dir() {
  local dir="$1"
  if [[ -n "$dir" && -d "$dir" ]]; then
    PATH="$dir:$PATH"
  fi
}

prepend_ld_dir() {
  local dir="$1"
  if [[ -n "$dir" && -d "$dir" ]]; then
    LD_LIBRARY_PATH="$dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

KIMI_K26_GGUF_DIR="${KIMI_K26_GGUF_DIR:-$KIMI_DEFAULT_K26_GGUF_DIR}"
GGUF="${GGUF:-$KIMI_K26_GGUF_DIR/$KIMI_DEFAULT_GGUF_SHARD}"
if [[ $# -gt 0 && "$1" != --* ]]; then
  GGUF="$1"
  shift
fi
EXTRA_ARGS=("$@")

BUILDDIR="${BUILDDIR:-$KIMI_DEFAULT_BUILDDIR}"
REMOTE_BUILDDIR="$(path_from_root "$remote_root" "$BUILDDIR")"
ENGINE="${ENGINE:-$KIMI_DEFAULT_ENGINE}"
WORKER_SLOTS_PER_NODE="${WORKER_SLOTS_PER_NODE:-$KIMI_DEFAULT_WORKER_SLOTS_PER_NODE}"
require_positive_int "WORKER_SLOTS_PER_NODE" "$WORKER_SLOTS_PER_NODE"

if [[ -n "${WORKERS:-}" ]]; then
  read -r -a WORKERS <<< "$WORKERS"
elif [[ -n "${CLUSTER_HOSTS:-}" ]]; then
  read -r -a WORKERS <<< "$(cluster_worker_hosts "$CLUSTER_HOSTS" "$ENGINE")"
else
  CLUSTER_HOSTS="$KIMI_DEFAULT_CLUSTER_HOSTS"
  read -r -a WORKERS <<< "$(cluster_worker_hosts "$CLUSTER_HOSTS" "$KIMI_DEFAULT_ENGINE")"
  if [[ "$ENGINE" != "$KIMI_DEFAULT_ENGINE" ]]; then
    CLUSTER_HOSTS=""
  fi
fi

if [[ -z "${CLUSTER_HOSTS:-}" ]]; then
  CLUSTER_HOSTS="$ENGINE:1"
  for node in "${WORKERS[@]}"; do
    CLUSTER_HOSTS+=",$node:$WORKER_SLOTS_PER_NODE"
  done
fi
N_PES="${KIMI_NP:-$(cluster_slot_sum "$CLUSTER_HOSTS")}"
require_positive_int "KIMI_NP" "$N_PES"
if ((N_PES < 2)); then
  die "launch requires at least 2 PEs: 1 engine + at least 1 worker"
fi
N_WORKERS=$((N_PES - 1))
if [[ -n "${KIMI_N_WORKERS:-}" ]]; then
  require_positive_int "KIMI_N_WORKERS" "$KIMI_N_WORKERS"
  if ((KIMI_N_WORKERS != N_WORKERS)); then
    die "KIMI_N_WORKERS must match KIMI_NP-1 / CLUSTER_HOSTS slots-1 (expected $N_WORKERS)"
  fi
fi
OSHRUN="${OSHRUN:-$KIMI_DEFAULT_OSHRUN}"

NVHPC_HOME="${NVHPC_HOME:-$KIMI_DEFAULT_NVHPC_HOME}"
CUDA_VERSION="${CUDA_VERSION:-$KIMI_DEFAULT_CUDA_VERSION}"
NVHPC_BIN="${NVHPC_BIN:-$NVHPC_HOME/compilers/bin}"
if [[ -z "${HPCX_OMPI_HOME:-}" ]]; then
  hpcx_base="$NVHPC_HOME/comm_libs/$CUDA_VERSION/hpcx"
  if [[ -d "$hpcx_base" ]]; then
    HPCX_OMPI_HOME="$(find "$hpcx_base" -maxdepth 3 -type d -path '*/ompi' | sort -V | tail -n 1)"
  else
    HPCX_OMPI_HOME=""
  fi
fi
HPCX_BIN="${HPCX_BIN:-${HPCX_OMPI_HOME:+$HPCX_OMPI_HOME/bin}}"
HPCX_LIB="${HPCX_LIB:-${HPCX_OMPI_HOME:+$HPCX_OMPI_HOME/lib}}"

prepend_path_dir "$NVHPC_BIN"
prepend_path_dir "$HPCX_BIN"
prepend_ld_dir "$HPCX_LIB"
export PATH LD_LIBRARY_PATH
export UCX_WARN_UNUSED_ENV_VARS="${UCX_WARN_UNUSED_ENV_VARS:-n}"

if [[ "${KIMI_DRY_RUN:-0}" == "1" ]]; then
  echo "repo_root=$repo_root"
  echo "remote_root=$remote_root"
  echo "gguf=$GGUF"
  echo "builddir=$REMOTE_BUILDDIR"
  echo "engine=$ENGINE"
  echo "workers=${WORKERS[*]}"
  echo "cluster_hosts=$CLUSTER_HOSTS"
  echo "n_pes=$N_PES"
  echo "n_workers=$N_WORKERS"
fi

echo "=== Killing stale processes ==="
if [[ "${KIMI_DRY_RUN:-0}" == "1" ]]; then
  printf 'ssh %q %q\n' "$ENGINE" "killall -9 test_decode oshrun 2>/dev/null"
else
  ssh "$ENGINE" "killall -9 test_decode oshrun 2>/dev/null" || true
fi
for node in "${WORKERS[@]}"; do
  if [[ "${KIMI_DRY_RUN:-0}" == "1" ]]; then
    printf 'ssh %q %q\n' "$node" "killall -9 test_decode 2>/dev/null"
  else
    ssh "$node" "killall -9 test_decode 2>/dev/null" || true
  fi
done
if [[ "${KIMI_DRY_RUN:-0}" != "1" ]]; then
  sleep 1
fi

echo "=== Preparing worker caches ==="
for node in "${WORKERS[@]}"; do
  echo "  $node..."
  if [[ "${KIMI_DRY_RUN:-0}" == "1" ]]; then
    remote_run "$node" "$REMOTE_BUILDDIR/prepare_cache" "$GGUF" --n-workers "$N_WORKERS" "${EXTRA_ARGS[@]}"
  else
    remote_run "$node" "$REMOTE_BUILDDIR/prepare_cache" "$GGUF" --n-workers "$N_WORKERS" "${EXTRA_ARGS[@]}" &
  fi
done
wait
echo "  workers ready."

echo "=== Preparing engine cache ==="
remote_run "$ENGINE" "$REMOTE_BUILDDIR/prepare_engine" "$GGUF"
echo "  engine ready."

echo "=== Launching inference ($N_PES PEs) ==="
remote_script=(
  "cd $(printf '%q' "$remote_root")"
)
if [[ -n "$HPCX_BIN" ]]; then
  remote_script+=("export PATH=$(printf '%q' "$HPCX_BIN"):\$PATH")
fi
if [[ -n "$HPCX_LIB" ]]; then
  remote_script+=("export LD_LIBRARY_PATH=$(printf '%q' "$HPCX_LIB"):\${LD_LIBRARY_PATH:-}")
fi
if [[ -n "${KIMI_CUDA_DEVICE+x}" ]]; then
  remote_script+=("export KIMI_CUDA_DEVICE=$(printf '%q' "$KIMI_CUDA_DEVICE")")
fi
if [[ -n "${CUDA_VISIBLE_DEVICES+x}" ]]; then
  remote_script+=("export CUDA_VISIBLE_DEVICES=$(printf '%q' "$CUDA_VISIBLE_DEVICES")")
fi
remote_script+=(
  "export UCX_WARN_UNUSED_ENV_VARS=n"
  "export SHMEM_SYMMETRIC_SIZE=${SHMEM_SYMMETRIC_SIZE:-256m}"
  "export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}"
  "export OMP_PLACES=${OMP_PLACES:-cores}"
  "export OMP_PROC_BIND=${OMP_PROC_BIND:-false}"
  "$(shell_join "$OSHRUN" -np "$N_PES" \
      --host "$CLUSTER_HOSTS" \
      --wdir "$remote_root" \
      --bind-to socket --map-by :OVERSUBSCRIBE \
      "$REMOTE_BUILDDIR/test_decode" "$GGUF" "${EXTRA_ARGS[@]}")"
)

if [[ "${KIMI_DRY_RUN:-0}" == "1" ]]; then
  printf 'ssh %q bash -s <<%q\n' "$ENGINE" "REMOTE"
  printf '%s\n' "${remote_script[@]}"
  printf '%s\n' "REMOTE"
else
  printf '%s\n' "${remote_script[@]}" | ssh "$ENGINE" bash -s
fi
