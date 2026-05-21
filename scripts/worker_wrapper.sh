#!/bin/bash
# Wrapper for oshrun: set OMP pinning only for worker ranks (PE > 0)
if [ "${OMPI_COMM_WORLD_RANK:-0}" != "0" ]; then
  export OMP_NUM_THREADS=${KIMI_OMP_THREADS:-24}
  export OMP_PLACES=cores
  export OMP_PROC_BIND=close
fi
exec "$@"
