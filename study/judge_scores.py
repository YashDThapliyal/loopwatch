"""Read the judge's scores for the chosen wording."""
from __future__ import annotations

import json
from pathlib import Path


def load_judge(scores_path: Path) -> dict:
    """{(key, point): score} for the wording in selection.json next to the scores, plus "_wording"."""
    chosen = json.loads((scores_path.parent / "selection.json").read_text())["chosen"]
    out: dict = {"_wording": chosen}
    for line in scores_path.read_text().splitlines():
        r = json.loads(line)
        if r["wording"] == chosen and r.get("score") is not None:
            out[(r["key"], int(r["point"]))] = float(r["score"])
    return out
