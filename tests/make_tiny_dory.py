"""Save a tiny random Dory with the real tokenizer and vocab size, for CPU end-to-end tests.

Usage: python tests/make_tiny_dory.py TOKENIZER_DIR OUT_DIR
"""
import json
import shutil
import sys
from pathlib import Path

import torch
from transformers import DoryConfig, DoryForCausalLM

src, out = Path(sys.argv[1]), Path(sys.argv[2])
real = json.loads((src / "config.json").read_text())
n_in, n_rec, n_out = 2, 4, 2
cfg = dict(real, hidden_size=32, intermediate_size=64, num_attention_heads=2, num_key_value_heads=1,
           head_dim=16, n_input_layers=n_in, n_recurrent_layers=n_rec, n_output_layers=n_out,
           num_hidden_layers=n_in + n_rec + n_out, layer_types=real["layer_types"][: n_in + n_rec + n_out])
cfg.pop("architectures", None)
cfg.pop("dtype", None)
torch.manual_seed(0)
DoryForCausalLM(DoryConfig(**cfg)).to(torch.bfloat16).save_pretrained(out)
for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
    shutil.copy(src / name, out / name)
print("saved", out)
