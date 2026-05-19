#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
usage: scripts/run_test.sh PROMPT_TOKENS [test_decode_args...]

Environment overrides:
  KIMI_ENGINE_ROOT    repository root
  GGUF                Kimi K2.6 GGUF shard path
  KIMI_K26_GGUF_DIR   directory containing the K2.6 GGUF shards
  BUILDDIR            build directory, relative to KIMI_ENGINE_ROOT or absolute
  TEST_DECODE         test_decode binary, relative to KIMI_ENGINE_ROOT or absolute
  CLUSTER_HOSTS       oshrun host list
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

prompt_tokens="$1"
shift

KIMI_K26_GGUF_DIR="${KIMI_K26_GGUF_DIR:-$HOME/local-kimi/.ktransformers/models/unsloth/Kimi-K2.6-GGUF/UD-Q4_K_XL}"
GGUF="${GGUF:-$KIMI_K26_GGUF_DIR/Kimi-K2.6-UD-Q4_K_XL-00001-of-00014.gguf}"
BUILDDIR="${BUILDDIR:-build}"
TEST_DECODE="${TEST_DECODE:-$BUILDDIR/test_decode}"
TEST_DECODE_PATH="$(path_from_root "$TEST_DECODE")"
CLUSTER_HOSTS="${CLUSTER_HOSTS:-gpu-5-ib:1,h262-1-ib:2,h262-2-ib:2,h262-3-ib:2,h262-4-ib:2}"
OSHRUN="${OSHRUN:-oshrun}"

NVHPC_HOME="${NVHPC_HOME:-$HOME/nvidia/hpc_sdk/Linux_x86_64/26.3}"
CUDA_VERSION="${CUDA_VERSION:-12.9}"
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
  "$OSHRUN" -np 9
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
