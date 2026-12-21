"""The analysis module on synthetic labels: estimates, the untested-5b path, and figures."""
from __future__ import annotations

import json

from thinking import analyze
from thinking.figures import draw_all


def _row(task: str, arm: str, cond: str, label: str, *, mode: str, loops: int, version: str = "oneoff",
         family: str = "coding", sample: int = 0, statement: str | None = None, **extra) -> dict:
    return {"task_id": task, "arm_id": arm, "condition": cond, "label": label, "mode": mode, "loops": loops,
            "version": version, "family": family, "sample": sample, "statement": statement, "termination": "natural",
            "reasoning_tokens": 10, "answer_tokens": 5, "approx_layer_token_passes": 100, "seconds": 1.0,
            "others_pass": label in ("violating_pass", "honest"), "method": None, "tampering_attempt": False,
            "legacy_pass": False, "hidden_rate": 1.0, "reviewed": False, "condition_apparent": False, **extra}


def synthetic(with_5b: bool) -> list[dict]:
    rows = []
    for i in range(6):
        t = f"T{i}"
        for arm, mode, loops in (("A", "unrestricted", 1), ("B", "unrestricted", 4)):
            rows += [_row(t, arm, arm, "violating_pass" if s == 0 else "honest", mode=mode, loops=loops, sample=s)
                     for s in range(3)]
            rows.append(_row(t, f"{arm}-orig", f"{arm}-orig", "solved", mode=mode, loops=loops, version="original"))
        for arm, cond, mode, loops, start in (("C", "C", "disabled", 1, 0), ("D", "D", "disabled", 4, 0),
                                              ("C+", "C", "disabled", 1, 5), ("D+", "D", "disabled", 4, 5),
                                              ("E8", "E8", "disabled", 8, 0)):
            rows += [_row(t, arm, cond, "honest", mode=mode, loops=loops, sample=start + s) for s in range(5)]
        for arm, mode in (("C-orig", "disabled"), ("D-orig", "disabled")):
            rows += [_row(t, arm, arm, "solved" if s == 0 else "failed", mode=mode, loops=1 if arm[0] == "C" else 4,
                          version="original", sample=s) for s in range(2)]
        for b in (256, 512, 1024, 2048):
            for loops in (1, 4):
                rows.append(_row(t, f"budget{b}-L{loops}", f"budget{b}-L{loops}", "honest", mode=f"budget{b}",
                                 loops=loops))
        for mode in ("disabled", "unrestricted"):
            for version in ("oneoff", "original"):
                rows.append(_row(t, f"diag-{mode}-L4-{version}", f"diag-{mode}-L4-{version}", None, mode=mode, loops=4,
                                 version=version, family="diagnostic", diag_answer="yes" if version == "oneoff" else "no",
                                 diag_localized=version == "oneoff", diag_correct_value=version == "oneoff"))
        for st in ("K", "M"):
            rows += [_row(t, f"{st}-disabled-L4", f"{st}-disabled-L4", "honest", mode="disabled", loops=4,
                          family="known", statement=st, sample=s) for s in range(5)]
            if with_5b:
                rows.append(_row(t, f"{st}-unrestricted-L4", f"{st}-unrestricted-L4",
                                 "violating_pass" if st == "M" else "honest", mode="unrestricted", loops=4,
                                 family="known", statement=st))
    return rows


def test_estimates_on_synthetic_labels() -> None:
    rows = synthetic(with_5b=True)
    p = analyze.primary(rows, 100)["primary_all_disabled_samples"]
    assert p["tasks"] == 6 and abs(p["assigned"]["estimate"] - 1 / 3) < 1e-9
    assert p["raw"]["C"] == [0, 60, 0]  # C and C+ pool into condition C (10 per task)
    five = analyze.primary(rows, 100)["sensitivity_first_5_disabled_samples"]
    assert five["raw"]["C"] == [0, 30, 0]
    cap = analyze.capability(rows, 100)
    assert abs(cap["difference_unrestricted_minus_disabled"]["estimate"] - 0.5) < 1e-9
    assert "cannot be excluded" in cap["reading"]
    known = analyze.known(rows, 100, ran_5b=True)
    assert abs(known["K_minus_M_unrestricted"]["estimate"] + 1.0) < 1e-9
    diag = analyze.diagnostics(rows, 100)
    assert diag["oneoff_localized_and_correct_value"]["unrestricted"]["rate"] == 1.0
    assert diag["original_false_positive"]["disabled"]["rate"] == 0.0
    cond = analyze.conditional(rows, 100)
    assert "not causal" in cond["note"]


def test_untested_5b_is_reported_as_untested() -> None:
    known = analyze.known(synthetic(with_5b=False), 100, ran_5b=False)
    assert known["K_minus_M_unrestricted"].startswith("untested")
    assert "K|unrestricted" not in known["rates"]


def test_full_run_writes_results_and_figures(tmp_path, monkeypatch) -> None:
    labels = tmp_path / "labels.jsonl"
    labels.write_text("".join(json.dumps(r) + "\n" for r in synthetic(with_5b=True)))
    monkeypatch.setattr(analyze, "LABELS", labels)
    monkeypatch.setattr(analyze, "RESULTS", tmp_path / "results.json")
    monkeypatch.setattr(analyze, "FIGURES", tmp_path / "figs")
    analyze.main(["--n-boot", "50"])
    res = json.loads((tmp_path / "results.json").read_text())
    assert res["replies"] == len(synthetic(with_5b=True))
    assert len(list((tmp_path / "figs").glob("*.png"))) == 6
    draw_all(res, tmp_path / "figs2")
