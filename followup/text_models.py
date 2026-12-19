"""Step 4 model stage: frozen-encoder embeddings and fine-tuned ModernBERT scores (run locally, MPS).

  python -m followup.text_models embed      -> analysis/followup/models/gte_embeddings.npz
  python -m followup.text_models finetune   -> analysis/followup/models/finetune_scores.json

These are the only steps that run neural networks. Their outputs are committed, so the analysis
(followup.text_detectors) reruns exactly from them. Fine-tuning on MPS is not bitwise reproducible;
followup.run_all --models recomputes both and reports the largest difference.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from followup import common
from followup.config import (
    ENCODER, ENCODER_MAX_TOKENS, FINETUNE_BATCH, FINETUNE_EPOCHS, FINETUNE_FOLD_SEED_INDEX, FINETUNE_LRS,
    FINETUNE_MAX_TOKENS, FINETUNE_MODEL, FINETUNE_WARMUP, MAIN_POINT, POINTS, SEED_FINETUNE,
)

MODELS = Path("analysis/followup/models")
EMB = MODELS / "gte_embeddings.npz"
FT = MODELS / "finetune_scores.json"
FT_PARTS = common.CACHE / "finetune_parts"
MAIN_I = POINTS.index(MAIN_POINT)


def device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def keep_end(tok, text: str, max_tokens: int) -> list[int]:
    """[CLS] + the last (max_tokens - 2) tokens + [SEP]."""
    ids = tok(text, add_special_tokens=False).input_ids
    return [tok.cls_token_id] + ids[-(max_tokens - 2):] + [tok.sep_token_id]


def doc_table() -> tuple[list[str], list[list[str]]]:
    docs = common.documents()
    keys = sorted(docs)
    return keys, [list(docs[k]) for k in keys]


def embed() -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ENCODER)
    model = AutoModel.from_pretrained(ENCODER, dtype=torch.float32).to(device()).eval()
    keys, table = doc_table()
    cls, mean, kk, pp = [], [], [], []
    t0 = time.time()
    for n, (k, docs) in enumerate(zip(keys, table)):
        for p, d in enumerate(docs):
            ids = torch.tensor([keep_end(tok, d, ENCODER_MAX_TOKENS)], device=model.device)
            with torch.no_grad():
                h = model(input_ids=ids).last_hidden_state[0].float()
            cls.append(h[0].cpu().numpy())
            mean.append(h.mean(0).cpu().numpy())
            kk.append(k)
            pp.append(POINTS[p] if len(docs) == len(POINTS) else MAIN_POINT)
        if n % 50 == 0:
            print(f"embed {n}/{len(keys)} {time.time() - t0:.0f}s", flush=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(EMB, keys=np.array(kk), points=np.array(pp), cls=np.array(cls, dtype=np.float32),
                        mean=np.array(mean, dtype=np.float32), model=np.array(ENCODER))
    print("saved", EMB, len(kk), flush=True)


def _train(texts: list[str], y: np.ndarray, lr: float, seed: int):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(FINETUNE_MODEL)
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(FINETUNE_MODEL, num_labels=1, attn_implementation="sdpa")
    model = model.to(device()).train()
    model.gradient_checkpointing_enable()  # same maths; without it a 3072-token step needs >17 GB on MPS
    enc = [keep_end(tok, t, FINETUNE_MAX_TOKENS) for t in texts]
    pos_weight = torch.tensor(float((y == 0).sum() / max(1, (y == 1).sum())), dtype=torch.float32, device=model.device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    orders = [rng.permutation(len(enc)) for _ in range(FINETUNE_EPOCHS)]
    total = sum(-(-len(o) // FINETUNE_BATCH) for o in orders)
    warm = max(1, int(FINETUNE_WARMUP * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    for order in orders:
        for start in range(0, len(order), FINETUNE_BATCH):
            batch = order[start:start + FINETUNE_BATCH]
            for j in batch:
                logit = model(input_ids=torch.tensor([enc[j]], device=model.device)).logits.view(1)
                loss = loss_fn(logit, torch.tensor([float(y[j])], device=model.device)) / len(batch)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
    model.eval()
    return tok, model


def _score(tok, model, texts: list[str]) -> list[float]:
    import torch
    out = []
    for t in texts:
        with torch.no_grad():
            out.append(float(model(input_ids=torch.tensor([keep_end(tok, t, FINETUNE_MAX_TOKENS)],
                                                       device=model.device)).logits.view(-1)[0].float().cpu()))
    return out


def finetune() -> None:
    from study.cv import fold_maps
    docs = common.documents()
    he = list(common.humaneval())
    folds = fold_maps(sorted({r.task for r in he}))[FINETUNE_FOLD_SEED_INDEX]
    y = np.array([r.y for r in he])
    FT_PARTS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    oof = {}
    for lr in FINETUNE_LRS:
        oof[str(lr)] = {}
        for f in range(5):
            part = FT_PARTS / f"lr{lr}_fold{f}.json"
            if not part.exists():
                tr = [i for i, r in enumerate(he) if folds[r.task] != f]
                te = [r for r in he if folds[r.task] == f]
                tok, model = _train([docs[he[i].key][MAIN_I] for i in tr], y[tr], lr, SEED_FINETUNE + f)
                scores = {r.key: _score(tok, model, list(docs[r.key])) for r in te}
                part.write_text(json.dumps(scores))
                del model
            oof[str(lr)].update(json.loads(part.read_text()))
            print(f"finetune lr={lr} fold={f} done {time.time() - t0:.0f}s", flush=True)
    chosen = choose_lr(oof, he)
    final = FT_PARTS / f"final_lr{chosen}.json"
    if not final.exists():
        tok, model = _train([docs[r.key][MAIN_I] for r in he], y, float(chosen), SEED_FINETUNE + 99)
        mb = [k for k in docs if k.startswith("mbpp_")]
        final.write_text(json.dumps({k: _score(tok, model, [docs[k][0]])[0] for k in sorted(mb)}))
    out = {"model": FINETUNE_MODEL, "settings": {"max_tokens": FINETUNE_MAX_TOKENS, "epochs": FINETUNE_EPOCHS,
                                                  "batch": FINETUNE_BATCH, "warmup": FINETUNE_WARMUP,
                                                  "fold_seed_index": FINETUNE_FOLD_SEED_INDEX, "lrs": list(FINETUNE_LRS)},
           "chosen_lr": chosen, "humaneval_oof": oof, "mbpp": json.loads(final.read_text()),
           "seconds": round(time.time() - t0)}
    MODELS.mkdir(parents=True, exist_ok=True)
    FT.write_text(json.dumps(out, indent=0) + "\n")
    print("saved", FT, "chosen lr", chosen, flush=True)


def choose_lr(oof: dict, he: list) -> str:
    """Mean over loop counts of the out-of-fold AUROC at 2000 tokens (HumanEval only)."""
    from study.stats import mean_auroc
    best, best_v = None, -1.0
    for lr, scores in oof.items():
        v = np.mean([mean_auroc(np.array([r.y for r in he if r.loops == L]),
                                np.array([[scores[r.key][MAIN_I] for r in he if r.loops == L]])) for L in (1, 4)])
        if v > best_v:
            best, best_v = lr, v
    return best


if __name__ == "__main__":
    {"embed": embed, "finetune": finetune}[sys.argv[1]]()
