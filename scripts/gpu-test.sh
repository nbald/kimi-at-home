#!/bin/bash
# Run a test binary on gpu-5 with correct working directory.
# Usage: scripts/gpu-test.sh build/test_foo [args...]
set -e
ssh gpu-5-ib "cd /home/nicolas/kimi-engine && ./$*"
