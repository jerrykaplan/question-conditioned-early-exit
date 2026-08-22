#!/bin/bash
# One-time RunPod setup. Requires HF_TOKEN in env for gated models.
set -e
pip install -q --upgrade transformers accelerate safetensors
python3 -c "import torch;print('cuda:',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "HF_TOKEN set: $([ -n "$HF_TOKEN" ] && echo yes || echo NO -- gated models will fail)"
