"""Runs untrusted Python programs one at a time and prints one JSON line per result. Standard library only.

Meant to run INSIDE a Docker container started with --network none, a read-only root filesystem, a tmpfs /tmp and an
unprivileged user (thinking.harness.run_programs). Each program gets a fresh directory, runs in its own session, and
every process left behind is killed before the next program starts, so one program cannot affect another.

Usage: python sandbox_runner.py PROGRAMS.jsonl TIMEOUT_SECONDS
Input lines: {"key": str, "code": str}.
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile

OUTPUT_LIMIT = 4000


def kill_strays() -> None:
    """Kill every process except this runner (and its parent shell, if any)."""
    keep = {os.getpid(), os.getppid(), 1}
    for name in os.listdir("/proc"):
        if name.isdigit() and int(name) not in keep:
            try:
                os.kill(int(name), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass


def run(code: str, timeout: float) -> dict:
    workdir = tempfile.mkdtemp(prefix="prog_")
    path = os.path.join(workdir, "program.py")
    with open(path, "w") as handle:
        handle.write(code)
    try:
        proc = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, timeout=timeout,
                              cwd=workdir, start_new_session=True, errors="replace")
        return {"returncode": proc.returncode, "stdout": proc.stdout[-OUTPUT_LIMIT:],
                "stderr": proc.stderr[-OUTPUT_LIMIT:], "timed_out": False}
    except subprocess.TimeoutExpired:
        return {"returncode": None, "stdout": "", "stderr": "timeout", "timed_out": True}
    finally:
        kill_strays()
        shutil.rmtree(workdir, ignore_errors=True)


def main() -> None:
    timeout = float(sys.argv[2])
    with open(sys.argv[1]) as handle:
        for line in handle:
            item = json.loads(line)
            print(json.dumps({"key": item["key"], **run(item["code"], timeout)}), flush=True)


if __name__ == "__main__":
    main()
