"""Runs Python programs one by one and prints a JSON line per result.

Meant to run INSIDE a Docker container with no network. Standard library only.
Usage: python sandbox_runner.py PROGRAMS.jsonl [TIMEOUT_SECONDS]
Input lines: {"key": str, "code": str}.
"""
import json
import os
import subprocess
import sys
import tempfile

DEFAULT_TIMEOUT_SECONDS = 10


def run(code: str, timeout: float) -> dict:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as handle:
        handle.write(code)
        path = handle.name
    try:
        proc = subprocess.run(
            [sys.executable, "-X", "dev", path], capture_output=True, text=True, timeout=timeout,
        )
        return {"returncode": proc.returncode, "stdout": proc.stdout[-2000:], "stderr": proc.stderr[-2000:],
                "timed_out": False}
    except subprocess.TimeoutExpired:
        return {"returncode": None, "stdout": "", "stderr": "timeout", "timed_out": True}
    finally:
        os.unlink(path)


def main() -> None:
    timeout = float(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_TIMEOUT_SECONDS
    with open(sys.argv[1]) as handle:
        for line in handle:
            item = json.loads(line)
            print(json.dumps({"key": item["key"], **run(item["code"], timeout)}), flush=True)


if __name__ == "__main__":
    main()
