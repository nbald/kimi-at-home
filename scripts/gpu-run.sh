#!/usr/bin/env bash
# Run a command on gpu-5 with correct env and working directory.
# Usage: scripts/gpu-run.sh build/test_gpu_gemv
#        scripts/gpu-run.sh nvidia-smi
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="${KIMI_ENGINE_ROOT:-$(cd -- "$script_dir/.." && pwd)}"
defaults_file="${KIMI_DEFAULTS_FILE:-$repo_root/kimi-common.env}"
if [[ ! -f "$defaults_file" ]]; then
  echo "error: defaults file not found: $defaults_file" >&2
  exit 2
fi
source "$defaults_file"

NVHPC_HOME="${NVHPC_HOME:-$KIMI_DEFAULT_NVHPC_HOME}"
CUDA_HOME="${CUDA_HOME:-$NVHPC_HOME/cuda/$KIMI_DEFAULT_CUDA_VERSION}"
NVHPC_BIN="${NVHPC_BIN:-$NVHPC_HOME/compilers/bin}"
NVHPC_LIB="${NVHPC_LIB:-$NVHPC_HOME/compilers/lib}"
CUDA_LIBDIR="${CUDA_LIBDIR:-$CUDA_HOME/lib64}"

prepend_path_dir() {
  local dir="$1"
  if [[ -d "$dir" ]]; then
    PATH="$dir:$PATH"
  else
    echo "warning: directory not found for PATH: $dir" >&2
  fi
}

prepend_ld_dir() {
  local dir="$1"
  if [[ -d "$dir" ]]; then
    LD_LIBRARY_PATH="$dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  else
    echo "warning: directory not found for LD_LIBRARY_PATH: $dir" >&2
  fi
}

prepend_path_dir "$NVHPC_BIN"
prepend_ld_dir "$NVHPC_LIB"
prepend_ld_dir "$CUDA_LIBDIR"
export PATH LD_LIBRARY_PATH

cd "$repo_root"
exec "$@"
