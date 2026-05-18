#!/bin/bash
export PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/comm_libs/12.9/hpcx/hpcx-2.25.1/ompi/bin:$PATH
export LD_LIBRARY_PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/comm_libs/12.9/hpcx/hpcx-2.25.1/ompi/lib:${LD_LIBRARY_PATH:-}
export UCX_WARN_UNUSED_ENV_VARS=n OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=false
cd /home/nicolas/kimi-engine
GGUF=/home/nicolas/local-kimi/.ktransformers/models/unsloth/Kimi-K2.6-GGUF/UD-Q4_K_XL/Kimi-K2.6-UD-Q4_K_XL-00001-of-00014.gguf
oshrun -np 9 --host gpu-5-ib:1,h262-1-ib:2,h262-2-ib:2,h262-3-ib:2,h262-4-ib:2 --bind-to socket --map-by :OVERSUBSCRIBE build/test_decode $GGUF --prompt "$1" --generate 1
