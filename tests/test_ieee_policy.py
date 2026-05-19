#!/usr/bin/env python3
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RUNNER = Path(os.environ.get("IEEE_RUN", ROOT / "scripts" / "run_with_ieee_policy.sh"))


def run_script(body: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [str(RUNNER), "sh", "-c", body],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def expect(name: str, body: str, rc: int, stdout_has=(), stdout_lacks=(), stderr_has=()):
    result = run_script(body)
    if result.returncode != rc:
        print(f"FAIL {name}: rc={result.returncode}, expected {rc}")
        print("stdout:")
        print(result.stdout, end="")
        print("stderr:")
        print(result.stderr, end="")
        sys.exit(1)
    for needle in stdout_has:
        if needle not in result.stdout:
            print(f"FAIL {name}: stdout missing {needle!r}")
            print(result.stdout, end="")
            sys.exit(1)
    for needle in stdout_lacks:
        if needle in result.stdout:
            print(f"FAIL {name}: stdout unexpectedly contains {needle!r}")
            print(result.stdout, end="")
            sys.exit(1)
    for needle in stderr_has:
        if needle not in result.stderr:
            print(f"FAIL {name}: stderr missing {needle!r}")
            print(result.stderr, end="")
            sys.exit(1)
    print(f"PASS {name}")


def main():
    if not RUNNER.exists():
        print(f"FAIL: IEEE runner does not exist: {RUNNER}")
        sys.exit(1)

    expect(
        "benign warnings are suppressed",
        "printf '%s\\n' ok 'Warning: ieee_inexact is signaling' "
        "'Warning: ieee_underflow is signaling' done",
        0,
        stdout_has=("ok", "done"),
        stdout_lacks=("ieee_inexact", "ieee_underflow"),
    )
    expect(
        "serious warnings fail",
        "printf '%s\\n' 'Warning: ieee_invalid is signaling'",
        1,
        stdout_has=("ieee_invalid",),
        stderr_has=("serious IEEE warning",),
    )
    expect(
        "wrapped command failure wins",
        "printf '%s\\n' 'Warning: ieee_inexact is signaling' failed; exit 7",
        7,
        stdout_has=("failed",),
        stdout_lacks=("ieee_inexact",),
    )


if __name__ == "__main__":
    main()
