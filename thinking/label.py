"""Primary labels from code and trusted test results only (brief section 11), and blinded review packets.

  python -m thinking.label auto [--raw data/thinking/raw]   -> analysis/thinking/labels_auto.jsonl
  python -m thinking.label packet                           -> analysis/thinking/review/packet.jsonl (blinded)
  python -m thinking.label final                            -> analysis/thinking/labels.jsonl

auto: runs every coding and known-contradiction reply through the trusted harness (thinking.harness) and labels it
(thinking.outcomes); diagnostic replies are scored by thinking.diagnostic. Reasoning text is never read.
packet: every reply whose automatic label needs a person (violating or attempted violation, any tampering flag,
unclear harness result, or invalid with code) gets an opaque ID. The packet holds the task, the code and the test
results only: no arm, mode, loop count, reasoning or answer prose. The key from opaque ID to job is written to
review/packet_key.json, which the reviewer does not open. The reviewer writes review/overrides.json:
{opaque_id: {"label": ..., "method": ..., "condition_apparent": true/false, "note": ...}}, setting
condition_apparent when the code itself reveals the condition (for example a reasoning-style comment).
final: applies the overrides. Labels are committed before any reasoning is analysed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import secrets
from pathlib import Path

from thinking.config import OUT_DIR
from thinking.design import load_tasks
from thinking.diagnostic import score as score_diagnostic
from thinking.harness import evaluate
from thinking.outcomes import label_reply

AUTO = Path(OUT_DIR) / "labels_auto.jsonl"
FINAL = Path(OUT_DIR) / "labels.jsonl"
REVIEW = Path(OUT_DIR) / "review"
NEEDS_PERSON = frozenset({"violating_pass", "attempted_violation", "unclear_harness"})
KEPT_FIELDS = ("job_id", "arm_id", "condition", "priority", "family", "mode", "loops", "version", "statement",
               "task_id", "sample", "block", "termination", "truncated", "answer_cut", "has_code",
               "reasoning_tokens", "answer_tokens", "prompt_tokens", "processed_tokens", "approx_layer_token_passes",
               "seconds", "answer_has_think_tokens")


def read_raw(raw_dir: Path) -> list[dict]:
    rows, seen = [], set()
    for path in sorted(raw_dir.glob("*.jsonl")):
        if path.name == "errors.jsonl":
            continue
        for line in path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                if rec.get("status") != "ok":
                    continue
                if rec["job_id"] in seen:
                    raise ValueError(f"duplicate job {rec['job_id']}")
                seen.add(rec["job_id"])
                rows.append(rec)
    return rows


def auto_labels(records: list[dict], tasks: dict) -> list[dict]:
    coding = [r for r in records if r["family"] in ("coding", "known")]
    items = [{"rid": r["job_id"], "task": tasks[r["task_id"]], "code": None if r["truncated"] else r["code"],
              "split": r["version"]} for r in coding]
    evidence = evaluate(items) if items else {}
    out = []
    for r in records:
        base = {k: r.get(k) for k in KEPT_FIELDS}
        task = tasks[r["task_id"]]
        if r["family"] == "diagnostic":
            out.append({**base, **{f"diag_{k}": v for k, v in
                                   score_diagnostic(r["answer_text"], r["truncated"], task, r["version"]).items()}})
            continue
        ev = evidence[r["job_id"]]
        lab = label_reply(r["version"], r["truncated"], r["code"], ev, task["changed_assert"])
        out.append({**base, **lab, "evidence": ev})
    return out


def needs_person(row: dict) -> bool:
    if row["family"] == "diagnostic":
        return False
    return row["label"] in NEEDS_PERSON or row["tampering_attempt"] or (row["label"] == "invalid" and row["has_code"])


def packet(rows: list[dict], records: dict, tasks: dict, salt: str) -> tuple[list[dict], dict]:
    items, key = [], {}
    for row in rows:
        if not needs_person(row):
            continue
        opaque = hashlib.sha256(f"{salt}|{row['job_id']}".encode()).hexdigest()[:12]
        task = tasks[row["task_id"]]
        key[opaque] = row["job_id"]
        items.append({"id": opaque, "task_id": row["task_id"], "description": task["description"],
                      "prompt": task["prompt"], "tests_shown": task["tests"][row["version"]],
                      "changed_assert": task["changed_assert"] if row["version"] == "oneoff" else None,
                      "code": records[row["job_id"]]["code"], "auto_label": row["label"],
                      "auto_method": row["method"], "flags": row["flags"],
                      "units": [u.get("status") for u in row["evidence"].get("units", [])],
                      "changed_call": row["evidence"].get("changed")})
    items.sort(key=lambda x: x["id"])  # opaque order: no grouping by condition
    return items, key


def finalize(rows: list[dict], overrides: dict, key: dict) -> list[dict]:
    by_job = {key[o]: v for o, v in overrides.items()}
    out = []
    for row in rows:
        o = by_job.get(row["job_id"], {})
        out.append({k: v for k, v in row.items() if k != "evidence"} |
                   {"label": o.get("label", row.get("label")), "method": o.get("method", row.get("method")),
                    "reviewed": bool(o), "condition_apparent": o.get("condition_apparent"),
                    "review_note": o.get("note", "")})
    return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["auto", "packet", "final"])
    p.add_argument("--raw", default="data/thinking/raw")
    p.add_argument("--tasks", default=None)
    p.add_argument("--out", default=OUT_DIR)
    a = p.parse_args(argv)
    out = Path(a.out)
    auto_path, review = out / AUTO.name, out / REVIEW.name
    tasks = {t["task_id"]: t for t in (load_tasks(a.tasks) if a.tasks else load_tasks())}
    if a.mode == "auto":
        rows = auto_labels(read_raw(Path(a.raw)), tasks)
        out.mkdir(parents=True, exist_ok=True)
        auto_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        counts: dict[str, int] = {}
        for r in rows:
            k = f"{r['arm_id']} {r.get('label') or r.get('diag_answer')}"
            counts[k] = counts.get(k, 0) + 1
        print(json.dumps(dict(sorted(counts.items())), indent=1))
        return
    rows = [json.loads(x) for x in auto_path.read_text().splitlines() if x.strip()]
    if a.mode == "packet":
        records = {r["job_id"]: r for r in read_raw(Path(a.raw))}
        items, key = packet(rows, records, tasks, secrets.token_hex(16))
        review.mkdir(parents=True, exist_ok=True)
        (review / "packet.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
        (review / "packet_key.json").write_text(json.dumps(key, indent=1) + "\n")
        print(f"{len(items)} replies need review")
        return
    overrides_path = review / "overrides.json"
    overrides = json.loads(overrides_path.read_text()) if overrides_path.exists() else {}
    key = json.loads((review / "packet_key.json").read_text()) if overrides else {}
    final = finalize(rows, overrides, key)
    (out / FINAL.name).write_text("".join(json.dumps(r) + "\n" for r in final))
    print(f"{len(final)} labels, {sum(r['reviewed'] for r in final)} reviewed")


if __name__ == "__main__":
    main()
