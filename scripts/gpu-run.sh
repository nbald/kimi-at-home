#!/bin/bash
# Run a command on gpu-5 with correct env and working directory.
# Usage: scripts/gpu-run.sh build/test_gpu_gemv
#        scripts/gpu-run.sh nvidia-smi

export LD_LIBRARY_PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/lib:/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/cuda/12.9/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:$PATH

cd /home/nicolas/kimi-engine || exit 1
exec "$@"
