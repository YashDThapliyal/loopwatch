#!/bin/bash
# Probe test: install torch + transformers 5.25.1 (Dory) and download the BF16 weights.
set -euo pipefail
command -v uv >/dev/null || pip install -q uv
export PATH="$HOME/.local/bin:$PATH"
uvx --from "huggingface_hub[hf_xet]" hf download nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 \
  --revision ee517dd388a9b348890ae1e00dacc5eb4d0c750d --local-dir /root/dory > /root/download.log 2>&1 &
DL=$!
uv venv -q --python 3.12 /root/venv
. /root/venv/bin/activate
uv pip install -q torch==2.14.0 transformers==5.25.1 numpy
python -c "import torch, transformers; assert torch.cuda.is_available(); print('torch', torch.__version__, 'transformers', transformers.__version__, torch.cuda.get_device_name(0))"
wait $DL && echo DL_DONE
sha256sum /root/dory/config.json /root/dory/tokenizer.json
echo INSTALL_DONE
