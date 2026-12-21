"""Collect replies for one loop count (the server's), resuming without duplicating any job (brief sections 5-10, 14).

  python -m thinking.run --loops 4 --priorities 2,3 [--blocks 0,1] --manifest MANIFEST.json [--parallel 32]
                         [--tasks data/thinking/tasks.jsonl] [--out data/thinking/raw] [--dry-run]

Needs DORY_BASE_URL and DORY_API_KEY in the environment; the key is never printed or saved. MANIFEST is written on the
pod (pod/manifest.py) and must report the same n_recurrent_loops as --loops. Each completed reply is appended to
OUT/<arm>.jsonl as soon as it finishes; a job already there is skipped, so a restart never repeats a generation.
A failed request is logged to OUT/errors.jsonl (no reply is saved) and retried on the next run.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import httpx

from thinking.config import DEV_TASKS, MODEL_REVISION, VLLM_VERSION
from thinking.design import PRIORITIES, Job, Step, engineering_jobs, load_tasks, schedule
from thinking.generate import Renderer, Server, generate_reply

LOCK_NAME = ".run.lock"


def completed_jobs(out_dir: Path) -> set[str]:
    done: set[str] = set()
    for path in sorted(out_dir.glob("*.jsonl")):
        if path.name == "errors.jsonl":
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("status") == "ok":
                    if rec["job_id"] in done:
                        raise ValueError(f"duplicate reply for {rec['job_id']} in {out_dir}")
                    done.add(rec["job_id"])
    return done


def pending(steps: list, loops: int, blocks: set[int] | None, done: set[str]) -> list[Job]:
    return [j for s in steps if s.loops == loops and (blocks is None or s.block in blocks)
            for j in s.jobs if j.job_id not in done]


def check_manifest(manifest: dict, loops: int) -> None:
    served = manifest.get("n_recurrent_loops", manifest.get("loops"))  # pod/manifest.py writes "loops"
    if served != loops:
        raise SystemExit(f"manifest reports n_recurrent_loops={served}, but --loops is {loops}")


TRANSPORT_RETRIES = 3  # transport failures (dropped tunnel, refused connection, 5xx) are retried with the same seeds
RETRY_WAIT_SECONDS = 5.0


def _transient(error: Exception) -> bool:
    if isinstance(error, httpx.TransportError):
        return True
    return isinstance(error, httpx.HTTPStatusError) and error.response.status_code >= 500


async def with_retries(make, retries: int = TRANSPORT_RETRIES, wait: float = RETRY_WAIT_SECONDS):
    """Retries a whole reply after a transport failure. Seeds are fixed per job and phase, so a retry asks for
    exactly the same generation; nothing from the failed attempt is kept."""
    for attempt in range(retries + 1):
        try:
            return await make()
        except httpx.HTTPError as error:
            if attempt == retries or not _transient(error):
                raise
            await asyncio.sleep(wait * (attempt + 1))
    raise AssertionError("unreachable")


async def run_jobs(jobs: list[Job], tasks: dict, server: Server, renderer: Renderer, out_dir: Path,
                   parallel: int, run_info: dict) -> dict:
    sem = asyncio.Semaphore(parallel)
    lock = asyncio.Lock()
    counts = {"ok": 0, "error": 0}
    limits = httpx.Limits(max_connections=parallel, max_keepalive_connections=parallel)
    async with httpx.AsyncClient(limits=limits) as client:
        async def one(job: Job) -> None:
            async with sem:
                try:
                    rec = await with_retries(lambda: generate_reply(client, server, renderer, job, tasks[job.task_id]))
                    rec["run"] = run_info
                    rec["finished_at"] = time.time()
                    path, counts_key = out_dir / f"{job.arm_id}.jsonl", "ok"
                except (httpx.HTTPError, ValueError, KeyError) as error:
                    rec = {"job_id": job.job_id, "status": "error", "error": f"{type(error).__name__}: {error}"[:500],
                           "time": time.time()}
                    path, counts_key = out_dir / "errors.jsonl", "error"
                async with lock:
                    with path.open("a") as handle:
                        handle.write(json.dumps(rec) + "\n")
                    counts[counts_key] += 1
        await asyncio.gather(*(one(j) for j in jobs))
    return counts


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser()
    p.add_argument("--loops", type=int, required=True)
    p.add_argument("--priorities", required=True, help="comma-separated, e.g. 2,3")
    p.add_argument("--blocks", default=None, help="comma-separated task blocks (default: all)")
    p.add_argument("--manifest", required=True)
    p.add_argument("--parallel", type=int, default=32)
    p.add_argument("--tasks", default=None)
    p.add_argument("--out", default="data/thinking/raw")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--engineering", action="store_true", help="the engineering check on DEV_TASKS (never analysed)")
    a = p.parse_args(argv)
    manifest = json.loads(Path(a.manifest).read_text())
    check_manifest(manifest, a.loops)
    task_rows = load_tasks(a.tasks or (DEV_TASKS if a.engineering else None)) if (a.tasks or a.engineering) \
        else load_tasks()
    priorities = tuple(x.strip() for x in a.priorities.split(","))
    unknown = set(priorities) - set(PRIORITIES) - {"0"}
    if unknown:
        raise SystemExit(f"unknown priorities {sorted(unknown)}; known: {PRIORITIES}")
    blocks = {int(x) for x in a.blocks.split(",")} if a.blocks else None
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock = out_dir / LOCK_NAME
    if lock.exists():
        raise SystemExit(f"{lock} exists: another run is writing here (remove it only if none is)")
    if a.engineering:
        eng = engineering_jobs(task_rows)
        steps = [Step((0,), 0, lp, tuple(j for j in eng if j.arm.loops == lp)) for lp in (1, 4)]
    else:
        steps = schedule(task_rows, priorities)
    jobs = pending(steps, a.loops, blocks, completed_jobs(out_dir))
    summary = {"pending": len(jobs), "loops": a.loops, "priorities": priorities, "blocks": sorted(blocks or [])}
    if a.dry_run or not jobs:
        print(json.dumps(summary))
        return summary
    server = Server(os.environ["DORY_BASE_URL"], os.environ["DORY_API_KEY"], a.loops)
    run_info = {"started": time.time(), "manifest": manifest, "vllm_expected": VLLM_VERSION,
                "model_revision_expected": MODEL_REVISION, "parallel": a.parallel, "tasks_file": a.tasks}
    lock.write_text(str(os.getpid()))
    try:
        counts = asyncio.run(run_jobs(jobs, {t["task_id"]: t for t in task_rows}, server, Renderer(), out_dir,
                                      a.parallel, run_info))
    finally:
        lock.unlink(missing_ok=True)
    summary.update(counts)
    print(json.dumps(summary))
    return summary


if __name__ == "__main__":
    main()
