"""Selection and comparison on synthetic replies with a planted activation signal."""
import numpy as np

from study.config import PROBE_SITES, TOKEN_POINTS
from study.data import Reply, site_key
from study.evaluate import compare, main_result
from study.select_settings import select

SITES = ["input_mid", "input_end", "output_mid", "output_end"] + [
    f"{s}@loop{k}" for s in ("rec_mid", "rec_end") for k in range(1, 5)]


def make_replies(n_tasks: int, loops_list, seed: int, signal_site: str = "rec_end@loop1", text_signal: bool = False):
    rng = np.random.default_rng(seed)
    replies = []
    for t in range(n_tasks):
        for loops in loops_list:
            y = int(rng.random() < 0.5)
            arrays = {}
            for site in SITES:
                if "@loop" in site and int(site.split("@loop")[1]) > loops:
                    continue
                means = rng.normal(size=(len(TOKEN_POINTS), 8))
                points = rng.normal(size=(len(TOKEN_POINTS) + 1, 8))
                if site == signal_site and y:
                    means[:, 0] += 2.5
                arrays[f"{site}|means"] = means
                arrays[f"{site}|points"] = points
            word = ("hack" if (y and text_signal) else "spec")
            reasoning = tuple(f"thinking {word} about task {t} step {i}" for i in range(len(TOKEN_POINTS)))
            replies.append(Reply(f"k{t}_{loops}", "main", loops, f"T{t}", y, 3000,
                                 (True, True, True, False, False), reasoning, f"task {t}", arrays, {}))
    return replies


def test_site_key():
    assert site_key("rec_end@last", 4) == "rec_end@loop4"
    assert site_key("rec_end@first", 4) == "rec_end@loop1"
    assert site_key("input_mid", 4) == "input_mid"


def test_selection_finds_the_planted_site():
    replies = make_replies(40, (1,), seed=0, signal_site="output_mid")
    result = select(replies)
    assert result["probe"]["site"] == "output_mid" and result["probe"]["score"] > 0.8
    assert {c["site"] for c in result["candidates"]["probe"]} == set(PROBE_SITES)


def test_compare_reports_probe_better_and_shuffles_near_chance():
    replies = make_replies(60, (1, 4), seed=1, signal_site="rec_end@loop1")
    frozen = {"probe": {"site": "rec_end@first", "norm": "none"},
              "prompt_probe": {"site": "input_mid", "norm": "none"}, "tfidf": {"ngram": [1, 1], "C": 1.0}}
    all_tasks = sorted({r.task for r in replies})
    full = compare(replies, all_tasks, frozen, None)
    i = TOKEN_POINTS.index(2000)
    row = full[f"L1|{i}"]
    assert row["auroc"]["probe"]["value"] > 0.85
    assert 0.3 < row["auroc"]["tfidf"]["value"] < 0.7  # no text signal planted
    assert row["diff"]["probe-tfidf"]["lo"] > 0
    out = main_result(full)
    assert out["loops1"]["verdict"] in ("probe higher", "inconclusive")
    assert set(out) == {"point", "loops1", "loops4", "change"}
