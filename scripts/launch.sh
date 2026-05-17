#!/bin/bash
# launch.sh — Prepare caches then run kimi-engine inference.
# Ensures all expert weights are in /dev/shm before oshrun starts,
# avoiding NFS contention during SHMEM spin-wait.
set -e

GGUF=${1:-/home/nicolas/local-kimi/.ktransformers/models/unsloth/Kimi-K2.6-GGUF/UD-Q4_K_XL/Kimi-K2.6-UD-Q4_K_XL-00001-of-00014.gguf}
shift || true
EXTRA_ARGS="$@"

BUILDDIR=/home/nicolas/kimi-engine/build
WORKERS=(h262-1-ib h262-2-ib h262-3-ib h262-4-ib)
ENGINE=gpu-5-ib

export PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/compilers/bin:/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/comm_libs/12.9/hpcx/hpcx-2.25.1/ompi/bin:$PATH
export LD_LIBRARY_PATH=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/comm_libs/12.9/hpcx/hpcx-2.25.1/ompi/lib:$LD_LIBRARY_PATH
export UCX_WARN_UNUSED_ENV_VARS=n

echo "=== Killing stale processes ==="
ssh $ENGINE "killall -9 test_decode oshrun 2>/dev/null" || true
for node in "${WORKERS[@]}"; do
  ssh $node "killall -9 test_decode 2>/dev/null" || true
done
sleep 1

echo "=== Preparing worker caches ==="
for node in "${WORKERS[@]}"; do
  echo "  $node..."
  ssh $node "$BUILDDIR/prepare_cache $GGUF $EXTRA_ARGS" &
done
wait
echo "  workers ready."

echo "=== Preparing engine cache ==="
ssh $ENGINE "$BUILDDIR/prepare_engine $GGUF"
echo "  engine ready."

HPCX=/home/nicolas/nvidia/hpc_sdk/Linux_x86_64/26.3/comm_libs/12.9/hpcx/hpcx-2.25.1/ompi

echo "=== Launching inference (9 PEs) ==="
ssh $ENGINE "PATH=$HPCX/bin:\$PATH LD_LIBRARY_PATH=$HPCX/lib:\$LD_LIBRARY_PATH \
  UCX_WARN_UNUSED_ENV_VARS=n \
  OMP_NUM_THREADS=16 OMP_PLACES=cores OMP_PROC_BIND=false \
  oshrun -np 9 \
  --host gpu-5-ib:1,h262-1-ib:2,h262-2-ib:2,h262-3-ib:2,h262-4-ib:2 \
  --wdir /home/nicolas/kimi-engine \
  --bind-to socket --map-by :OVERSUBSCRIBE \
  $BUILDDIR/test_decode $GGUF $EXTRA_ARGS"
