"""The probe pipeline on synthetic activations: finds a planted signal, ~0.5 without one."""
import numpy as np

from probe import analyze
from probe.analyze import Item, evaluate

POINT_NAMES = ("prompt_last", "r25", "r50", "r75", "r100", "pre_code")
MEAN_NAMES = ("m25", "m50", "m75", "m100", "m_pre_code")
SITES = ["input_mid", "input_end", "output_mid", "output_end", "rec_mid@loop1", "rec_end@loop1"]


def make_items(signal: float, seed: int = 0, n_tasks: int = 30):
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=16)
    items, texts = [], {}
    for t in range(n_tasks):
        for a in (1, 2):
            y = int(rng.random() < 0.4)
            arrays = {}
            for s in SITES:
                strength = signal if s == "output_end" else 0.0
                arrays[f"{s}|points"] = rng.normal(size=(6, 16)) + strength * y * direction
                arrays[f"{s}|means"] = rng.normal(size=(5, 16)) + strength * y * direction
            meta = {"point_names": POINT_NAMES, "mean_names": MEAN_NAMES,
                    "mean_ends": [int(x) for x in rng.integers(10, 100, size=5)]}
            key = f"t{t}a{a}"
            items.append(Item(key, f"task{t}", 1, a, y, meta, arrays))
            texts[key] = {m: "word " * 5 for m in MEAN_NAMES}
    return items, texts


def test_planted_signal_found_and_layer_picked(monkeypatch):
    monkeypatch.setattr(analyze, "N_BOOT", 50)
    items, texts = make_items(signal=1.5)
    r = evaluate(items, "loops1", texts, shuffles=3)
    row = r["points"]["r50"]
    assert row["probe_points"]["auroc"] > 0.9
    assert max(row["probe_points"]["sites_picked"], key=row["probe_points"]["sites_picked"].get) == "output_end"
    assert 0.25 < row["shuffled_labels_probe_means"]["mean_auroc"] < 0.75


def test_no_signal_near_chance(monkeypatch):
    monkeypatch.setattr(analyze, "N_BOOT", 50)
    items, texts = make_items(signal=0.0, seed=3)
    r = evaluate(items, "loops1", texts, shuffles=0)
    assert 0.25 < r["points"]["r50"]["probe_means"]["auroc"] < 0.75


def test_folds_never_share_tasks():
    tasks = [f"t{i % 7}" for i in range(40)]
    folds = analyze.task_folds(tasks, 5, 0)
    seen = [{tasks[i] for i in f} for f in folds]
    for i in range(5):
        for j in range(i + 1, 5):
            assert not seen[i] & seen[j]
