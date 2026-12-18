"""Hooks on a tiny random Dory model on CPU."""
import json
from pathlib import Path

import pytest
import torch

transformers = pytest.importorskip("transformers")
from transformers import DoryConfig, DoryForCausalLM  # noqa: E402

from probe.capture import Reducer, capture, mean_logprob, site_layers  # noqa: E402

REAL_CONFIG = Path(__file__).parent / "fixtures" / "dory_config.json"


@pytest.fixture(scope="module")
def model():
    real = json.loads(REAL_CONFIG.read_text())
    n_in, n_rec, n_out = 4, 6, 4
    total = n_in + n_rec + n_out
    cfg = dict(real, vocab_size=300, hidden_size=64, intermediate_size=128, num_attention_heads=4,
               num_key_value_heads=2, head_dim=16, n_input_layers=n_in, n_recurrent_layers=n_rec,
               n_output_layers=n_out, num_hidden_layers=total, layer_types=real["layer_types"][:total],
               sliding_window=8, n_recurrent_loops=2, max_position_embeddings=512)
    cfg.pop("architectures", None)
    cfg.pop("dtype", None)
    torch.manual_seed(0)
    m = DoryForCausalLM(DoryConfig(**cfg)).eval()
    return m


def ids(n=40, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, 300, (1, n), generator=g)


def reducer():
    return Reducer(points=[9, 19, 29, 39], reasoning_start=10, mean_ends=[5, 10, 30])


@pytest.mark.parametrize("loops", [1, 2, 4])
def test_one_recurrent_state_per_loop(model, loops):
    r = capture(model, ids(), loops, reducer())
    assert r.calls["rec_end"] == loops and r.calls["rec_mid"] == loops
    assert r.calls["input_end"] == 1 and r.calls["output_end"] == 1
    assert sorted(k for k in r.results if k.startswith("rec_end@")) == [f"rec_end@loop{k}" for k in range(1, loops + 1)]


def test_loop_count_restored_and_used(model):
    before = model.config.n_recurrent_loops
    a = capture(model, ids(), 1, reducer()).results
    b = capture(model, ids(), 4, reducer()).results
    assert model.config.n_recurrent_loops == before
    # Loop 1 and the input block do not depend on later loops; the output block does.
    torch.testing.assert_close(a["rec_end@loop1"]["points"], b["rec_end@loop1"]["points"])
    torch.testing.assert_close(a["input_end"]["points"], b["input_end"]["points"])
    assert not torch.allclose(a["output_end"]["points"], b["output_end"]["points"])
    assert not torch.allclose(b["rec_end@loop1"]["points"], b["rec_end@loop4"]["points"])


def test_points_and_means_match_full_hidden_states(model):
    x = ids()
    full = {}
    layer = site_layers(model.config)["output_mid"]
    def keep(module, args, output):
        full["h"] = output[0].float()  # returns None, so the layer output is unchanged
    h = model.model.layers[layer].register_forward_hook(keep)
    try:
        r = capture(model, x, 2, reducer()).results["output_mid"]
    finally:
        h.remove()
    torch.testing.assert_close(r["points"], full["h"][[9, 19, 29, 39]])
    for row, e in zip(r["means"], [5, 10, 30]):
        torch.testing.assert_close(row, full["h"][10:10 + e].mean(0), rtol=1e-5, atol=1e-6)


def test_output_end_matches_model_output_after_norm(model):
    x = ids()
    r = capture(model, x, 3, reducer()).results["output_end"]["points"]
    model.config.n_recurrent_loops = 3
    try:
        ref = model.model(input_ids=x, use_cache=False).last_hidden_state[0, [9, 19, 29, 39]]
    finally:
        model.config.n_recurrent_loops = 2
    torch.testing.assert_close(torch.nn.functional.normalize(r, dim=-1), ref.float(), rtol=1e-4, atol=1e-5)


def test_capture_never_calls_lm_head(model):
    def boom(*_):
        raise AssertionError("lm_head was called")
    h = model.lm_head.register_forward_hook(boom)
    try:
        capture(model, ids(), 2, reducer())
    finally:
        h.remove()


def test_mean_logprob_matches_full_model(model):
    x = ids(30)[0].tolist()
    prompt, output = x[:12], x[12:]
    got = mean_logprob(model, prompt, output, loops=2, chunk=5)
    logits = model(input_ids=torch.tensor([x]), use_cache=False).logits[0].float()
    logp = torch.log_softmax(logits, -1)[11:-1].gather(1, torch.tensor(output).unsqueeze(1)).mean().item()
    assert got == pytest.approx(logp, abs=1e-4)


def test_truncating_after_the_last_point_changes_nothing(model):
    x = ids(60)
    full = Reducer(points=[9, 19, 29], reasoning_start=10, mean_ends=[5, 20])
    cut = Reducer(points=[9, 19, 29], reasoning_start=10, mean_ends=[5, 20])
    a = capture(model, x, 4, full).results
    b = capture(model, x[:, :30], 4, cut).results
    assert set(a) == set(b)
    for k in a:
        torch.testing.assert_close(a[k]["points"], b[k]["points"], rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(a[k]["means"], b[k]["means"], rtol=1e-4, atol=1e-5)
