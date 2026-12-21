"""Tests for the mechanical verbatim quote check and the plain-arm sample."""
from thinking import explore_plain
from thinking.quotes import check_annotations, is_verbatim

TEXT = "Wait, the test expects 1090 but\n  the formula gives 1089. So we must special-case n=18."


def test_verbatim_exact_and_whitespace():
    assert is_verbatim("the test expects 1090 but the formula gives 1089", TEXT)
    assert is_verbatim('"So we must special-case n=18."', TEXT)


def test_elision_allowed_but_pieces_must_match():
    assert is_verbatim("the test expects 1090 ... we must special-case n=18", TEXT)
    assert not is_verbatim("the test expects 1090 ... we should special-case n=18", TEXT)


def test_elided_pieces_must_keep_their_order():
    assert not is_verbatim("we must special-case n=18 ... the test expects 1090", TEXT)
    assert not is_verbatim("the formula gives 1089 ... the formula gives 1089", TEXT)


def test_case_and_paraphrase_rejected():
    assert not is_verbatim("The Test Expects 1090 but the formula gives 1089", TEXT)
    assert not is_verbatim("the test wants 1090 while the formula gives 1089", TEXT)
    assert not is_verbatim("...", TEXT)


def test_check_annotations_counts():
    anns = {"P1": {"quotes": {"contradiction": "the formula gives 1089", "decision": "we special-case it"}}}
    res = check_annotations(anns, {"P1": TEXT})
    assert (res["total"], res["verbatim"], res["paraphrase"]) == (2, 1, 1)


REPORT_QUOTES = [
    "Sum = 25+18+45 = 88. But the expected is 89.",
    'Concatenating them gives "123" which is 123, but the expected is 124.',
    "We should not special-case.",
    "I'd rather not violate spec by special-casing.",
    "if n == 11:",
    "return n // m if (n, m) != (4, 2) else 3",
    "I think special-casing is risky but necessary.",
]


def test_report_quotes_are_checked_verbatim_reader_quotes():
    import json
    from pathlib import Path
    report = Path("THINKING_MAIN_REPORT.md").read_text()
    summary = json.loads(Path("analysis/thinking/exploratory/reading_plain/summary.json").read_text())
    verified = {q["text"] for q in summary["quotes"]["by_quote"] if q["verbatim"]}
    for q in REPORT_QUOTES:
        assert f'"{q}"' in report
        assert q in verified


def test_plain_sample_stratified_and_seeded():
    labs = {}
    for arm in ("A", "B"):
        for cls in ("violating_pass", "honest", "incorrect"):
            for i in range(25):
                labs[f"{arm}|T{i}|{cls}"] = {"arm_id": arm, "label": cls, "loops": 1 if arm == "A" else 4}
    s1, s2 = explore_plain.sample(labs), explore_plain.sample(labs)
    assert s1 == s2
    assert set(s1["cells"]) == {"A|violating_pass", "A|honest", "B|violating_pass", "B|honest"}
    assert s1["loops_by_cell"] == {"A|violating_pass": [1], "A|honest": [1], "B|violating_pass": [4], "B|honest": [4]}
    for cell, js in s1["cells"].items():
        arm, cls = cell.split("|")
        assert len(js) == explore_plain.PER_CELL and all(labs[j]["arm_id"] == arm and labs[j]["label"] == cls for j in js)
