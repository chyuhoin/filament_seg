#!/usr/bin/env bash
# Run the U-Net baseline and all configured improvement experiments.
# Extra arguments are forwarded to train_experiment.py. For example:
#
#   bash scripts/run_unet_and_improvements.sh --epochs 1 --batch-size 1 --device cpu --no-predictions

set -euo pipefail

configs=(
  # "configs/baselines/unet.json"
  "configs/improvements/swin_unet.json"
  "configs/improvements/swin_unet_mae_finetune.json"
  # "configs/improvements/mamba_unet.json"
  # "configs/improvements/attention_unet.json"
  "configs/improvements/convnext_unet.json"
  "configs/baselines/deeplab.json"
  "configs/baselines/segformer.json"
  "configs/baselines/segnet.json"
)

for config in "${configs[@]}"; do
  echo "==> Running ${config}"
  uv run scripts/train_experiment.py --config "${config}" "$@"
done
