#!/usr/bin/env bash
# Run the four supervised baseline experiments in a fixed order.
# Extra arguments are forwarded to train_experiment.py, so quick smoke tests can
# be launched with:
#
#   bash scripts/run_all_baselines.sh --epochs 1 --batch-size 1 --no-predictions

set -euo pipefail

python scripts/train_experiment.py --config configs/baselines/unet.json "$@"
python scripts/train_experiment.py --config configs/baselines/segformer.json "$@"
python scripts/train_experiment.py --config configs/baselines/deeplab.json "$@"
python scripts/train_experiment.py --config configs/baselines/segnet.json "$@"

