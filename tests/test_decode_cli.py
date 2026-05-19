#!/usr/bin/env python3
"""Regression checks for test_decode argument validation.

The cases intentionally fail before model loading, so they do not require
prepared GGUF caches or a real model path. They do require an OpenSHMEM launch
with at least two PEs because test_decode is an OSHMEM program.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEST_DECODE = Path(os.environ.get("TEST_DECODE", ROOT / "build" / "test_decode"))
OSHRUN = os.environ.get("OSHRUN", "oshrun")
NP = os.environ.get("KIMI_TEST_DECODE_NP", "2")
DUMMY_GGUF = os.environ.get("KIMI_TEST_DUMMY_GGUF", "/tmp/kimi-engine-no-such.gguf")


def run_case(args: list[str]) -> tuple[int, str]:
    cmd = [OSHRUN, "-np", NP, str(TEST_DECODE), *args]
    proc = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    return proc.returncode, proc.stdout


def expect_fail(name: str, args: list[str], needle: str) -> None:
    rc, out = run_case(args)
    if rc == 0:
        print(f"FAIL {name}: command unexpectedly succeeded")
        print("command:", " ".join(shlex.quote(x) for x in [OSHRUN, "-np", NP, str(TEST_DECODE), *args]))
        print(out)
        sys.exit(1)
    if needle not in out:
        print(f"FAIL {name}: missing diagnostic {needle!r}")
        print("command:", " ".join(shlex.quote(x) for x in [OSHRUN, "-np", NP, str(TEST_DECODE), *args]))
        print(out)
        sys.exit(1)
    print(f"PASS {name}")


def expect_success(name: str, args: list[str], needle: str) -> None:
    rc, out = run_case(args)
    if rc != 0:
        print(f"FAIL {name}: command failed with rc={rc}")
        print("command:", " ".join(shlex.quote(x) for x in [OSHRUN, "-np", NP, str(TEST_DECODE), *args]))
        print(out)
        sys.exit(1)
    if needle not in out:
        print(f"FAIL {name}: missing output {needle!r}")
        print(out)
        sys.exit(1)
    print(f"PASS {name}")


def main() -> int:
    if not TEST_DECODE.exists():
        print(f"FAIL: TEST_DECODE does not exist: {TEST_DECODE}")
        return 1

    expect_success("help", ["--help"], "Usage: test_decode")
    expect_fail("missing gguf before option", ["--prompt", "1"], "missing <shard-1.gguf> before option --prompt")
    expect_fail("unknown option", [DUMMY_GGUF, "--bogus"], "unknown option: --bogus")
    expect_fail("missing prompt value", [DUMMY_GGUF, "--prompt", "--jsonl"], "missing value for --prompt")
    expect_fail("missing generate value", [DUMMY_GGUF, "--generate", "--jsonl"], "missing value for --generate")
    expect_fail("empty prompt", [DUMMY_GGUF, "--prompt", ""], "--prompt must contain at least one token id")
    expect_fail("invalid prompt token", [DUMMY_GGUF, "--prompt", "1,x"], "invalid token in --prompt: x")
    expect_fail("duplicate prompt", [DUMMY_GGUF, "--prompt", "1", "--prompt", "2"], "--prompt specified multiple times")
    expect_fail("prompt plus positional", [DUMMY_GGUF, "--prompt", "1", "2"], "positional token_id cannot be combined with --prompt")
    expect_fail("duplicate positional", [DUMMY_GGUF, "1", "2"], "token_id specified multiple times")
    expect_fail("negative generate", [DUMMY_GGUF, "--generate", "-1"], "--generate must be non-negative")
    expect_fail("zero n-total", [DUMMY_GGUF, "--n-total", "0"], "--n-total must be positive")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
