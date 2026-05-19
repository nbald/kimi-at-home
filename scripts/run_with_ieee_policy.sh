#!/usr/bin/env bash
set -uo pipefail

# Test-output policy for NVIDIA Fortran's IEEE STOP warnings.
#
# Inexact and underflow flags are expected in numerically heavy tests: they are
# sticky IEEE status flags, not correctness failures.  Invalid, divide-by-zero,
# and overflow indicate a real numerical problem and must fail the test even if
# the wrapped command exits successfully.

if [ "$#" -eq 0 ]; then
  echo "usage: $0 command [args...]" >&2
  exit 2
fi

set +e
"$@" 2>&1 | awk '
  /^[[:space:]]*Warning: ieee_(inexact|underflow) is signaling[[:space:]]*$/ {
    next
  }

  /^[[:space:]]*Warning: ieee_(invalid|divide_by_zero|overflow) is signaling[[:space:]]*$/ {
    serious = 1
    print
    next
  }

  {
    print
  }

  END {
    if (serious) {
      exit 100
    }
  }
'
pipeline_status=("${PIPESTATUS[@]}")
cmd_rc=${pipeline_status[0]:-1}
filter_rc=${pipeline_status[1]:-1}
set -e

if [ "$cmd_rc" -ne 0 ]; then
  exit "$cmd_rc"
fi

if [ "$filter_rc" -eq 100 ]; then
  echo "FAIL: serious IEEE warning in test output" >&2
  exit 1
fi

if [ "$filter_rc" -ne 0 ]; then
  exit "$filter_rc"
fi

exit 0
