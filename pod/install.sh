#!/bin/bash
# Installs vLLM 0.35.0 (includes Dory) with CUDA torch from PyPI, and downloads the model.
# The torch pins are vLLM 0.35.0's own; PyPI's Linux wheels for them are CUDA 13.0 builds.
set -euo pipefail
uvx --from "huggingface_hub[hf_xet]" hf download nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 > /root/download.log 2>&1 &
DL=$!
uv venv -q --python 3.12 /root/venv
. /root/venv/bin/activate
uv pip install "vllm==0.35.0" torch==2.14.0 torchvision==0.29.2 torchaudio==2.11.1
python -c "import torch; assert torch.cuda.is_available(), torch.__version__; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
wait $DL && echo DL_DONE
echo INSTALL_DONE
