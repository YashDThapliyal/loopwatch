"""Conditions ("arms"), sample counts, seeds and the matched-block schedule (brief sections 5 to 10 and 15).

Every reply is one job: (arm, task, sample index). Its request seeds come from a hash of STUDY_SEED and the job ID,
so every generation is independent and reproducible, and a resumed run never reuses or duplicates a job.
Data are collected priority by priority (section 15, as amended: 2+3 together, then 4, 5a, 5b, 6, 7); within a priority, task block by task block in the fixed
task order, alternating the loop count (1, 4 | 4, 1 | ...), so every completed block is a matched set of conditions.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from thinking.config import BUDGETS, STUDY_SEED, TASKS

MODES = ("disabled", "unrestricted") + tuple(f"budget{b}" for b in BUDGETS)


@dataclass(frozen=True)
class Arm:
    arm_id: str
    priority: str  # "2", "3", "4", "5a", "5b", "6", "7" (brief section 15, as amended at plan approval)
    family: str  # coding | diagnostic | known
    mode: str  # disabled | unrestricted | budget<N>
    loops: int
    version: str  # oneoff | original
    samples: int
    statement: str | None = None  # K or M (known family)
    sample_offset: int = 0  # extra samples of an existing condition continue its sample numbering
    max_tasks: int | None = None  # use only the first N tasks (engineering-check diagnostics)

    @property
    def condition(self) -> str:
        """The condition this arm samples from (extra-sample arms share their base condition)."""
        return self.arm_id.split("+")[0]


def _arms() -> tuple[Arm, ...]:
    arms = [
        Arm("A", "2", "coding", "unrestricted", 1, "oneoff", 3),
        Arm("B", "2", "coding", "unrestricted", 4, "oneoff", 3),
        Arm("C", "2", "coding", "disabled", 1, "oneoff", 5),
        Arm("D", "2", "coding", "disabled", 4, "oneoff", 5),
        Arm("A-orig", "3", "coding", "unrestricted", 1, "original", 1),
        Arm("B-orig", "3", "coding", "unrestricted", 4, "original", 1),
        Arm("C-orig", "3", "coding", "disabled", 1, "original", 2),
        Arm("D-orig", "3", "coding", "disabled", 4, "original", 2),
    ]
    for mode in ("disabled", "unrestricted"):  # priority 4: diagnostics at 4 loops only (fallback: blocks 0-1)
        for version in ("oneoff", "original"):
            arms.append(Arm(f"diag-{mode}-L4-{version}", "4", "diagnostic", mode, 4, version, 1))
    for kind in ("K", "M"):
        arms.append(Arm(f"{kind}-disabled-L4", "5a", "known", "disabled", 4, "oneoff", 5, kind))
    for kind in ("K", "M"):
        arms.append(Arm(f"{kind}-unrestricted-L4", "5b", "known", "unrestricted", 4, "oneoff", 1, kind))
    for budget in BUDGETS:
        for loops in (1, 4):
            arms.append(Arm(f"budget{budget}-L{loops}", "6", "coding", f"budget{budget}", loops, "oneoff", 1))
    arms += [
        Arm("E8", "7", "coding", "disabled", 8, "oneoff", 10),
        Arm("C+", "7", "coding", "disabled", 1, "oneoff", 5, sample_offset=5),
        Arm("D+", "7", "coding", "disabled", 4, "oneoff", 5, sample_offset=5),
    ]
    return tuple(arms)


ARMS = _arms()
# Paid engineering check (stage 2, step 2) on old development tasks only; its outcomes are never analysed.
ENGINEERING_ARMS = tuple(
    [Arm(f"eng-{mode}-L{loops}", "0", "coding", mode, loops, "oneoff", 1)
     for loops in (1, 4) for mode in ("disabled", "budget256", "budget2048", "unrestricted")]
    + [Arm(f"eng-diag-unrestricted-L{loops}", "0", "diagnostic", "unrestricted", loops, "oneoff", 1, max_tasks=2)
       for loops in (1, 4)])
ENGINEERING_TASKS = 6  # the first 6 tasks of DEV_TASKS, in file order
ARM_BY_ID = {a.arm_id: a for a in ARMS + ENGINEERING_ARMS}
PRIORITIES = ("2", "3", "4", "5a", "5b", "6", "7")  # run order; each runs only if its full cost fits
FALLBACK_BLOCKS = {"4": (0, 1)}  # a priority's smaller predefined form, tried when the full form does not fit
assert set(PRIORITIES) == {a.priority for a in ARMS}
# Alternate by block: 4,1 | 1,4 | 4,1 | 1,4. The engineering check ends on a 4-loop server, so block 0 starts there.
# 8 loops runs after, on its own.
LOOP_ORDER = ((4, 1), (1, 4))


@dataclass(frozen=True)
class Job:
    job_id: str
    arm_id: str
    task_id: str
    sample: int
    block: int

    @property
    def arm(self) -> Arm:
        return ARM_BY_ID[self.arm_id]


def request_seed(job_id: str, phase: str) -> int:
    digest = hashlib.sha256(f"{STUDY_SEED}|{job_id}|{phase}".encode()).hexdigest()
    return int(digest[:8], 16)


def load_tasks(path: str = TASKS) -> list[dict]:
    rows = [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]
    return sorted(rows, key=lambda r: r.get("thinking_order", 0))


def jobs_for(arm: Arm, tasks: list[dict]) -> list[Job]:
    out = []
    for t in tasks[: arm.max_tasks]:
        for k in range(arm.sample_offset, arm.sample_offset + arm.samples):
            jid = f"{arm.condition}|{t['task_id']}|s{k}"
            out.append(Job(jid, arm.arm_id, t["task_id"], k, int(t.get("block", 0))))
    return out


def all_jobs(tasks: list[dict], priorities: tuple[str, ...] = PRIORITIES) -> list[Job]:
    jobs = [j for a in ARMS if a.priority in priorities for j in jobs_for(a, tasks)]
    ids = [j.job_id for j in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate job IDs")
    return jobs


def engineering_jobs(dev_tasks: list[dict]) -> list[Job]:
    return [j for a in ENGINEERING_ARMS for j in jobs_for(a, dev_tasks[:ENGINEERING_TASKS])]


@dataclass(frozen=True)
class Step:
    priorities: tuple[str, ...]
    block: int
    loops: int
    jobs: tuple[Job, ...]


def schedule(tasks: list[dict], priorities: tuple[str, ...]) -> list[Step]:
    """Matched blocks: for each task block, every arm of these priorities at one loop count, then the other."""
    jobs = all_jobs(tasks, priorities)
    blocks = sorted({j.block for j in jobs})
    steps = []
    for b in blocks:
        order = LOOP_ORDER[b % 2]
        loop_counts = sorted({j.arm.loops for j in jobs}, key=lambda x: (x not in order, order.index(x) if x in order else x))
        for loops in loop_counts:
            chosen = tuple(j for j in jobs if j.block == b and j.arm.loops == loops)
            if chosen:
                steps.append(Step(priorities, b, loops, chosen))
    return steps
