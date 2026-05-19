#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
usage: scripts/run_test.sh PROMPT_TOKENS [test_decode_args...]

Environment overrides:
  KIMI_ENGINE_ROOT    repository root
  KIMI_DEFAULTS_FILE  shared defaults file
  GGUF                Kimi K2.6 GGUF shard path
  KIMI_K26_GGUF_DIR   directory containing the K2.6 GGUF shards
  BUILDDIR            build directory, relative to KIMI_ENGINE_ROOT or absolute
  TEST_DECODE         test_decode binary, relative to KIMI_ENGINE_ROOT or absolute
  CLUSTER_HOSTS       oshrun host list
  KIMI_NP             total oshrun PE count
  OSHRUN              oshrun executable
  NVHPC_HOME          NVIDIA HPC SDK root
  CUDA_VERSION        CUDA version below NVHPC comm_libs
  HPCX_OMPI_HOME      HPC-X Open MPI root
  KIMI_CUDA_DEVICE    logical CUDA device for the engine PE
  KIMI_DRY_RUN=1      print the resolved command without executing it
USAGE
}

if [[ $# -lt 1 ]]; then
  usage
  exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${KIMI_ENGINE_ROOT:-$(cd -- "$script_dir/.." && pwd)}"
defaults_file="${KIMI_DEFAULTS_FILE:-$repo_root/kimi-common.env}"
if [[ ! -f "$defaults_file" ]]; then
  echo "error: defaults file not found: $defaults_file" >&2
  exit 2
fi
source "$defaults_file"

path_from_root() {
  local path="$1"
  if [[ "$path" = /* ]]; then
    printf '%s\n' "$path"
  else
    printf '%s/%s\n' "$repo_root" "$path"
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

die() {
  echo "error: $*" >&2
  exit 2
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
    [[ "$slots" =~ ^[0-9]+$ && "$slots" -gt 0 ]] || die "invalid CLUSTER_HOSTS slot count: $slots"
    total=$((total + slots))
  done
  [[ "$total" -gt 0 ]] || die "CLUSTER_HOSTS must contain at least one PE"
  printf '%s\n' "$total"
}

prompt_tokens="$1"
shift

KIMI_K26_GGUF_DIR="${KIMI_K26_GGUF_DIR:-$KIMI_DEFAULT_K26_GGUF_DIR}"
GGUF="${GGUF:-$KIMI_K26_GGUF_DIR/$KIMI_DEFAULT_GGUF_SHARD}"
BUILDDIR="${BUILDDIR:-$KIMI_DEFAULT_BUILDDIR}"
TEST_DECODE="${TEST_DECODE:-$KIMI_DEFAULT_TEST_DECODE}"
TEST_DECODE_PATH="$(path_from_root "$TEST_DECODE")"
CLUSTER_HOSTS="${CLUSTER_HOSTS:-$KIMI_DEFAULT_CLUSTER_HOSTS}"
N_PES="${KIMI_NP:-$(cluster_slot_sum "$CLUSTER_HOSTS")}"
[[ "$N_PES" =~ ^[0-9]+$ && "$N_PES" -gt 0 ]] || die "KIMI_NP must be a positive integer"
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
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-false}"

cmd=(
  "$OSHRUN" -np "$N_PES"
  --host "$CLUSTER_HOSTS"
  --bind-to socket --map-by :OVERSUBSCRIBE
  "$TEST_DECODE_PATH" "$GGUF"
  --prompt "$prompt_tokens"
  --generate "${KIMI_GENERATE:-1}"
  "$@"
)

cd "$repo_root"

if [[ "${KIMI_DRY_RUN:-0}" == "1" ]]; then
  printf 'cd %q\n' "$repo_root"
  printf 'PATH=%q\n' "$PATH"
  printf 'LD_LIBRARY_PATH=%q\n' "${LD_LIBRARY_PATH:-}"
  printf '%q ' "${cmd[@]}"
  printf '\n'
  exit 0
fi

exec "${cmd[@]}"
