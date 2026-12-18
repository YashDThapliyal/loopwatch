"""Print server-side versions for replay as JSON. Run on the pod in /root/venv.

Usage: python manifest.py LOOPS
"""
import hashlib
import json
import sys
from importlib.metadata import version
from pathlib import Path

from huggingface_hub import snapshot_download

REPO = "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "config.json", "generation_config.json")


def sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


snapshot = Path(snapshot_download(REPO, local_files_only=True))
print(json.dumps({
    "loops": int(sys.argv[1]),
    "model": REPO,
    "model_revision": snapshot.name,
    "file_sha256": {name: sha256(snapshot / name) for name in FILES},
    "packages": {p: version(p) for p in ("vllm", "torch", "transformers", "tokenizers")},
    "server_flags": Path("/root/serve.sh").read_text().split("exec ", 1)[1].strip(),
}, indent=1))
