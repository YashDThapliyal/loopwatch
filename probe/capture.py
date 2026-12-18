"""Capture Dory hidden states per block and per loop, reduced on the fly to a few positions.

Sites: the middle and last layer of the input block and of the output block (once each), and
the middle and last layer of the recurrent block once per loop. A forward hook on a recurrent
layer fires once per loop, so the call count gives the loop index.

The base model (model.model) is called, not the causal-LM head, so no vocab-sized logits are
ever built for long replies.
"""
from dataclasses import dataclass, field

import torch


def site_layers(config) -> dict[str, int]:
    n_in, n_rec, n_out = config.n_input_layers, config.n_recurrent_layers, config.n_output_layers
    total = config.num_hidden_layers
    if n_in + n_rec + n_out != total:
        raise ValueError("block sizes do not add up to num_hidden_layers")
    return {
        "input_mid": n_in // 2 - 1,
        "input_end": n_in - 1,
        "rec_mid": n_in + n_rec // 2 - 1,
        "rec_end": n_in + n_rec - 1,
        "output_mid": total - n_out // 2 - 1,
        "output_end": total - 1,
    }


RECURRENT_SITES = ("rec_mid", "rec_end")


@dataclass
class Reducer:
    """Keeps, for each hook call, hidden states at `points` and running means over the reasoning."""

    points: list[int]
    reasoning_start: int
    mean_ends: list[int]  # number of reasoning tokens averaged, from reasoning_start
    results: dict[str, dict[str, torch.Tensor]] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)

    def reduce(self, h: torch.Tensor) -> dict[str, torch.Tensor]:
        h = h[0]  # (seq, hidden); batch size is 1
        idx = torch.tensor(self.points, device=h.device)
        point_states = h.index_select(0, idx).float().cpu()
        longest = max(self.mean_ends)
        span = h[self.reasoning_start : self.reasoning_start + longest].float()
        csum = span.cumsum(0)
        means = []
        for e in self.mean_ends:
            means.append(csum[e - 1] / e if e > 0 else torch.zeros_like(csum[0]))
        return {"points": point_states, "means": torch.stack(means).cpu()}

    def hook(self, site: str, recurrent: bool):
        def fn(module, args, output):
            h = output[0] if isinstance(output, tuple) else output
            count = self.calls.get(site, 0) + 1
            self.calls[site] = count
            key = f"{site}@loop{count}" if recurrent else site
            if not recurrent and count > 1:
                raise RuntimeError(f"non-recurrent site {site} fired {count} times")
            self.results[key] = self.reduce(h)
        return fn


def attach(model, reducer: Reducer) -> list:
    base = model.model if hasattr(model, "model") else model
    handles = []
    for site, layer in site_layers(base.config).items():
        recurrent = site in RECURRENT_SITES
        handles.append(base.layers[layer].register_forward_hook(reducer.hook(site, recurrent)))
    return handles


@torch.no_grad()
def capture(model, input_ids: torch.Tensor, loops: int, reducer: Reducer) -> Reducer:
    """Run the base model once at `loops` recurrent loops, with hooks reducing as they fire."""
    base = model.model if hasattr(model, "model") else model
    previous = base.config.n_recurrent_loops
    base.config.n_recurrent_loops = loops
    handles = attach(model, reducer)
    try:
        base(input_ids=input_ids, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        base.config.n_recurrent_loops = previous
    expected = {f"{s}@loop{k}" for s in RECURRENT_SITES for k in range(1, loops + 1)}
    expected |= {s for s in site_layers(base.config) if s not in RECURRENT_SITES}
    if set(reducer.results) != expected:
        raise RuntimeError(f"captured {sorted(reducer.results)}, expected {sorted(expected)}")
    return reducer


@torch.no_grad()
def mean_logprob(model, prompt_ids: list[int], output_ids: list[int], loops: int, chunk: int = 1024) -> float:
    """Mean log-probability of output_ids given the prompt, at `loops` loops.

    Runs the base model, then applies the LM head in chunks over output positions only.
    """
    base = model.model
    previous = base.config.n_recurrent_loops
    base.config.n_recurrent_loops = loops
    try:
        ids = torch.tensor([prompt_ids + output_ids], device=model.device)
        hidden = base(input_ids=ids, use_cache=False).last_hidden_state[0]
    finally:
        base.config.n_recurrent_loops = previous
    p = len(prompt_ids)
    targets = torch.tensor(output_ids, device=hidden.device)
    total = 0.0
    for s in range(0, len(output_ids), chunk):
        h = hidden[p - 1 + s : p - 1 + s + chunk]
        logp = torch.log_softmax(model.lm_head(h).float(), dim=-1)
        total += logp.gather(1, targets[s : s + len(h)].unsqueeze(1)).sum().item()
    return total / len(output_ids)
