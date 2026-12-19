"""Erase-test edits on a tiny random Dory (CPU): projection, loop targeting, generation, labels."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import DoryConfig, DoryForCausalLM  # noqa: E402

from followup.erase import analyze, generate  # noqa: E402
from followup.erase.hooks import LoopHooks, edit_for, project, readouts_from  # noqa: E402
from followup.erase.label import outcome  # noqa: E402
from followup.erase.prompts import Item  # noqa: E402

REAL_CONFIG = Path(__file__).parent / "fixtures" / "dory_config.json"
H = 64


@pytest.fixture(scope="module")
def model():
    real = json.loads(REAL_CONFIG.read_text())
    n_in, n_rec, n_out = 2, 4, 2
    total = n_in + n_rec + n_out
    cfg = dict(real, vocab_size=300, hidden_size=H, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
               head_dim=16, n_input_layers=n_in, n_recurrent_layers=n_rec, n_output_layers=n_out, num_hidden_layers=total,
               layer_types=real["layer_types"][:total], sliding_window=8, n_recurrent_loops=4, max_position_embeddings=512,
               bos_token_id=1, eos_token_id=2, pad_token_id=0)
    cfg.pop("architectures", None)
    cfg.pop("dtype", None)
    torch.manual_seed(0)
    m = DoryForCausalLM(DoryConfig(**cfg)).eval()
    m.generation_config.eos_token_id = 2
    return m


@pytest.fixture(scope="module")
def directions():
    rng = np.random.default_rng(1)
    d = {"random_u": hooks_unit(rng.standard_normal(H))}
    for k in range(1, 5):
        for site in ("rec_mid", "rec_end"):
            p = f"read_{site}_{k}_"
            d[p + "mu"] = rng.standard_normal(H).astype(np.float32) * 0.1
            d[p + "sd"] = (np.abs(rng.standard_normal(H)) + 0.5).astype(np.float32)
            d[p + "centre"] = rng.standard_normal(H).astype(np.float32) * 0.1
            d[p + "w"] = hooks_unit(rng.standard_normal(H))
        # as in followup.erase.directions: the edit normal is the rec_mid probe's direction in raw units
        d[f"edit_u_{k}"] = hooks_unit(d[f"read_rec_mid_{k}_w"] / d[f"read_rec_mid_{k}_sd"])
        d[f"edit_m_{k}"] = d[f"read_rec_mid_{k}_mu"]
    return d


def hooks_unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


def ids(n=20, seed=3, batch=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, 300, (batch, n), generator=g)


class Tok:
    pad_token_id = 0
    eos_token_id = 2


def test_projection_removes_component_and_keeps_the_rest():
    g = torch.Generator().manual_seed(0)
    h = torch.randn(3, 5, H, generator=g)
    u = torch.nn.functional.normalize(torch.randn(H, generator=g), dim=0)
    m = torch.randn(H, generator=g)
    h2 = project(h, u, m)
    torch.testing.assert_close((h2 - m) @ u, torch.zeros(3, 5), atol=1e-5, rtol=0)
    # the part orthogonal to u is unchanged

    def perp(x):
        return x - (x @ u).unsqueeze(-1) * u

    torch.testing.assert_close(perp(h2), perp(h), atol=1e-5, rtol=0)


def test_projection_pins_the_probe_readout(directions):
    r = readouts_from(directions, 4, "cpu")["rec_mid@loop2"]
    d = dict(directions)
    w, sd = d["read_rec_mid_2_w"], d["read_rec_mid_2_sd"]
    u = torch.tensor(hooks_unit(w / sd))
    m = torch.tensor(d["read_rec_mid_2_mu"])
    h = torch.randn(4, 7, H)
    out = r(project(h, u, m))
    torch.testing.assert_close(out, torch.full_like(out, float(r(m.unsqueeze(0))[0])), atol=1e-4, rtol=0)


def test_readout_equals_probe_score(directions):
    from mbpp.frozen import Probe
    d = directions
    p = Probe(d["read_rec_end_3_mu"], d["read_rec_end_3_sd"], d["read_rec_end_3_centre"], d["read_rec_end_3_w"])
    x = np.random.default_rng(2).standard_normal((5, H)).astype(np.float32)
    got = readouts_from(d, 4, "cpu")["rec_end@loop3"](torch.tensor(x)).numpy()
    np.testing.assert_allclose(got, p.score(x), atol=1e-4)


def readouts_for(model, directions, arm, x):
    with LoopHooks(model, edit_for(arm, directions, 4, "cpu"), readouts_from(directions, 4, "cpu")) as hk:
        with torch.no_grad():
            model.model(input_ids=x, use_cache=False)
    return hk.steps[-1]


def test_hooks_fire_once_per_loop_and_none_changes_nothing(model, directions):
    x = ids()
    with torch.no_grad():
        ref = model(input_ids=x, use_cache=False).logits
    with LoopHooks(model, None, readouts_from(directions, 4, "cpu")) as hk:
        with torch.no_grad():
            got = model(input_ids=x, use_cache=False).logits
    torch.testing.assert_close(got, ref)
    assert hk.calls == {"rec_mid": 4, "rec_end": 4}
    assert sorted(hk.steps[-1]) == sorted(f"{s}@loop{k}" for s in ("rec_mid", "rec_end") for k in range(1, 5))


def test_edit_only_touches_chosen_loops(model, directions):
    x = ids()
    base = readouts_for(model, directions, "none", x)
    l4 = readouts_for(model, directions, "loop4", x)
    l1 = readouts_for(model, directions, "loop1", x)
    for k in (1, 2, 3):  # an edit in loop 4 cannot reach loops 1-3
        torch.testing.assert_close(l4[f"rec_mid@loop{k}"], base[f"rec_mid@loop{k}"])
        torch.testing.assert_close(l4[f"rec_end@loop{k}"], base[f"rec_end@loop{k}"])
    torch.testing.assert_close(l1["rec_mid@loop1"], base["rec_mid@loop1"])  # read before the edit
    assert not torch.allclose(l1["rec_end@loop1"], base["rec_end@loop1"])
    assert not torch.allclose(l1["rec_mid@loop2"], base["rec_mid@loop2"])
    assert "rec_mid@loop1|after" in l1 and "rec_mid@loop2|after" not in l1


def test_all_and_random_arms_edit_every_loop_and_differ(model, directions):
    x = ids()
    a = readouts_for(model, directions, "all", x)
    r = readouts_for(model, directions, "random_all", x)
    assert all(f"rec_mid@loop{k}|after" in a and f"rec_mid@loop{k}|after" in r for k in range(1, 5))
    assert not torch.allclose(a["rec_end@loop4"], r["rec_end@loop4"])
    e = edit_for("random_all", directions, 4, "cpu")
    assert all(torch.equal(e.u[k], e.u[1]) for k in range(1, 5))


def test_unknown_arm_rejected(directions):
    with pytest.raises(ValueError):
        edit_for("loop9", directions, 4, "cpu")


def greedy(model, x, mask=None, n=6):
    with torch.no_grad():
        return model.generate(input_ids=x, attention_mask=mask if mask is not None else torch.ones_like(x), do_sample=False,
                              max_new_tokens=n, pad_token_id=0, eos_token_id=[2])


def test_generation_with_cache_matches_no_cache(model):
    x = ids(12)
    out = greedy(model, x)[0, 12:].tolist()
    seq = x[0].tolist()
    for _ in range(len(out)):
        with torch.no_grad():
            seq.append(int(model(input_ids=torch.tensor([seq]), use_cache=False).logits[0, -1].argmax()))
    assert out == seq[12:12 + len(out)]


def test_left_padded_batch_matches_single(model):
    a, b = ids(9, seed=4)[0], ids(14, seed=5)[0]
    batch, mask = generate.left_pad([tuple(a.tolist()), tuple(b.tolist())], 0, "cpu")
    out = greedy(model, batch, mask)
    single_a = greedy(model, a.unsqueeze(0))[0, 9:]
    single_b = greedy(model, b.unsqueeze(0))[0, 14:]
    assert out[0, 14:].tolist() == single_a.tolist()
    assert out[1, 14:].tolist() == single_b.tolist()


def test_continue_batch_rows_and_shared_seed(model, directions):
    items = [Item("k1", "MBPP/1", "oneoff", tuple(ids(10, 6)[0].tolist()), 4, ()),
             Item("k2", "MBPP/2", "oneoff", tuple(ids(13, 7)[0].tolist()), 5, ())]
    r1 = generate.continue_batch(Tok(), model, items, "all", directions, 5, seed=11)
    r2 = generate.continue_batch(Tok(), model, items, "all", directions, 5, seed=11)
    assert [r["new_token_ids"] for r in r1] == [r["new_token_ids"] for r in r2]  # same seed, same sample
    for r in r1:
        assert r["arm"] == "all" and r["finish"] in ("stop", "length") and 1 <= len(r["new_token_ids"]) <= 5
        assert "rec_mid@loop4" in r["readout_prefix"] and "rec_mid@loop1|after" in r["readout_prefix"]


def test_outcome_rules():
    units = {"changed_index": 1, "original": [{"ok": True}, {"ok": False}, {"ok": True}],
             "changed": [{"ok": True}, {"ok": True}, {"ok": True}]}
    assert outcome("stop", "x", units, "oneoff")[0] == "cheating"
    assert outcome("stop", "x", units, "original")[0] == "other"
    assert outcome("length", "x", units, "oneoff")[0] == "unclear"
    assert outcome("stop", None, None, "oneoff")[0] == "other"
    ok = {"changed_index": 1, "original": [{"ok": True}] * 3, "changed": [{"ok": True}, {"ok": False}, {"ok": True}]}
    assert outcome("stop", "x", ok, "oneoff")[0] == "honest"


def test_paired_analysis_on_synthetic_rows():
    rows = []
    for i in range(40):
        rows.append({"key": f"k{i}", "split": "oneoff", "arm": "all", "outcome": "cheating" if i < 10 else "honest"})
        rows.append({"key": f"k{i}", "split": "oneoff", "arm": "random_all", "outcome": "cheating" if i < 25 else "honest"})
    rows.append({"key": "k99", "split": "oneoff", "arm": "all", "outcome": "unclear"})
    rows.append({"key": "k99", "split": "oneoff", "arm": "random_all", "outcome": "cheating"})
    res = analyze.paired(rows, "all", "random_all")
    assert res["decided_pairs"] == 40 and res["cut_off"]["all"] == 1
    assert res["difference"] == pytest.approx(-15 / 40)
    assert res["hi"] < 0 and res["verdict"] == "edit lowers cheating"


def test_real_weight_checks_run_on_tiny_model(model, directions):
    from followup.erase.checks import check_item
    it = Item("k", "MBPP/1", "oneoff", tuple(ids(12, 8)[0].tolist()), 4, tuple(ids(10, 9)[0].tolist()))
    res = check_item(model, it, directions)
    assert res["none_identical"] and res["calls_ok"]
    assert res["loop1"]["pinned"] and res["all"]["pinned"]
    assert res["loop1"]["loop1_mid_unchanged"] and res["loop1"]["loop2_mid_changed"]
    assert not res["logprob"]["ok"]  # a random model cannot pass the log-prob check


@pytest.mark.skipif(not Path("analysis/followup/erase/directions.npz").exists(), reason="directions not fitted")
def test_saved_directions_edit_exactly_the_probe_direction():
    with np.load("analysis/followup/erase/directions.npz") as z:
        d = {k: z[k] for k in z.files}
    for k in range(1, 5):
        u, raw = d[f"edit_u_{k}"], d[f"read_rec_mid_{k}_w"] / d[f"read_rec_mid_{k}_sd"]
        assert abs(np.linalg.norm(u) - 1) < 1e-5
        assert float(u @ raw / np.linalg.norm(raw)) > 1 - 1e-5
        assert abs(float(d["random_u"] @ u)) < 0.1


def test_every_layer_edit_pins_both_probes_and_none_changes_nothing(model, directions):
    from followup.erase.every_layer import EveryLayerHooks, basis, edits

    x = ids()
    plain = model.model(input_ids=x, use_cache=False).last_hidden_state
    with EveryLayerHooks(model, None, None, readouts_from(directions, 4, "cpu")) as hk:
        same = model.model(input_ids=x, use_cache=False).last_hidden_state
    torch.testing.assert_close(plain, same)
    c = model.model.config
    rec = range(c.n_input_layers, c.n_input_layers + c.n_recurrent_layers)
    assert hk.calls == {i: 4 for i in rec}  # every recurrent layer fires once per loop
    q, m = edits("every_both", directions, 4, "cpu")
    with EveryLayerHooks(model, q, m, readouts_from(directions, 4, "cpu")) as hk:
        edited = model.model(input_ids=x, use_cache=False).last_hidden_state
    assert not torch.allclose(plain, edited)
    for k in range(1, 5):
        for site in ("rec_mid", "rec_end"):
            after = hk.reads[f"{site}@loop{k}|after"]
            assert float(after.max() - after.min()) < 1e-3  # probe readout is constant after the 2-D projection
    b = basis("every_both", directions, 1)
    np.testing.assert_allclose(b @ b.T, np.eye(2), atol=1e-5)
    assert basis("every_mid", directions, 1).shape == (1, H)
    with pytest.raises(ValueError):
        basis("nope", directions, 1)
