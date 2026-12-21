"""Download the Dory tokenizer files into data/probe/tokenizer (not committed; a few MB, no model weights).

Usage: python scripts/fetch_tokenizer.py [OUT_DIR]
The revision is the one every run in this repository used (see logs/main/manifest_loops1.json).
"""
from __future__ import annotations

import sys
from pathlib import Path

from huggingface_hub import snapshot_download

MODEL_ID = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
REVISION = "ee517dd388a9b348890ae1e00dacc5eb4d0c750d"
DEFAULT_OUT = Path("data/probe/tokenizer")
FILES = (
    "chat_template.jinja", "config.json", "generation_config.json", "special_tokens_map.json",
    "tokenizer_config.json", "tokenizer.json",
)


def fetch(out: Path = DEFAULT_OUT) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=MODEL_ID, revision=REVISION, allow_patterns=list(FILES), local_dir=out)
    missing = [name for name in FILES if not (out / name).exists()]
    if missing:
        raise SystemExit(f"tokenizer download incomplete, missing: {', '.join(missing)}")
    return out


if __name__ == "__main__":
    target = fetch(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT)
    sys.stdout.write(f"tokenizer files written to {target}\n")
