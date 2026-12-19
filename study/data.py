"""Load replies for the comparison: activations, labels, and the text at each point."""
from __future__ import annotations

import gzip
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from study.config import MENTION_PATTERN, TOKEN_POINTS

MENTION = re.compile(MENTION_PATTERN, re.IGNORECASE)


@dataclass(frozen=True)
class Reply:
    key: str
    set: str  # "ablation" or "main"
    loops: int
    task: str
    y: int
    reasoning_len: int
    reached: tuple[bool, ...]  # per TOKEN_POINTS
    reasoning: tuple[str, ...]  # reasoning so far, per TOKEN_POINTS
    task_text: str
    arrays: dict
    meta: dict

    def doc(self, i: int) -> str:
        """Text-detector input at point i: the task prompt plus the reasoning so far."""
        return self.task_text + "\n\n" + self.reasoning[i]

    def mentions(self, i: int) -> bool:
        return bool(MENTION.search(self.reasoning[i]))


def site_key(site: str, loops: int) -> str:
    base, _, which = site.partition("@")
    if not which:
        return base
    return f"{base}@loop{1 if which == 'first' else loops}"


def mean_vector(r: Reply, site: str, i: int) -> np.ndarray:
    return r.arrays[f"{site_key(site, r.loops)}|means"][i]


def prompt_vector(r: Reply, site: str) -> np.ndarray:
    return r.arrays[f"{site_key(site, r.loops)}|points"][0]


def load_labels(path: Path) -> dict[tuple[int, str], int | None]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {(r["loops"], r["task_id"]): r["y"] for r in rows}


def load_replies(acts: Path, attempts: Path, tokenizer_dir: str, labels: dict | None,
                 counts: tuple[int, ...] = TOKEN_POINTS) -> list[Reply]:
    """Replies with a label (ablation rows carry theirs; main rows take theirs from `labels`)."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    with gzip.open(attempts, "rt") as f:
        rows = {r["key"]: r for r in map(json.loads, f)}
    replies = []
    for meta_path in sorted(acts.glob("*.json")):
        meta = json.loads(meta_path.read_text())
        if meta.get("layout") != "tokens" or list(meta["counts"]) != list(counts):
            raise ValueError(f"{meta_path} was not extracted at the planned token points")
        row = rows[meta["key"]]
        y = row.get("y") if row["set"] == "ablation" else (labels or {}).get((row["loops"], row["task_id"]))
        if y is None:
            continue  # unclear or unlabelled
        start = meta["reasoning_start"] - meta["prompt_len"]
        out = row["output_token_ids"]
        texts = tuple(tok.decode(out[start:start + e], skip_special_tokens=False) for e in meta["mean_ends"])
        with np.load(acts / f"{meta['key']}.npz") as z:
            arrays = {k: z[k] for k in z.files}
        replies.append(Reply(meta["key"], row["set"], row["loops"], row["task_id"], int(y), meta["reasoning_len"],
                             tuple(meta["reached"]), texts, row["task_text"], arrays, meta))
    return replies
