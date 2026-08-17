#!/usr/bin/env python3
"""Train one filament segmentation experiment from a JSON config.

This is the primary entry point for the refactored project.  It intentionally
does not contain model-specific training logic.  The script is responsible for:

1. locating the project root so imports work when the script is run directly;
2. reading an experiment config;
3. applying a few convenient command-line overrides;
4. handing the resolved config to the shared training loop.

Examples:

    python scripts/train_experiment.py --config configs/baselines/unet.json
    python scripts/train_experiment.py --config configs/improvements/swin_unet_mae_finetune.json --epochs 50
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from filament_seg.engine.config import load_config
from filament_seg.engine.trainer import run_training


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one filament segmentation experiment.")
    parser.add_argument("--config", required=True, help="Path to a JSON experiment config.")
    parser.add_argument("--epochs", type=int, default=None, help="Override the number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--device", default=None, help="Override device, for example cuda:0 or cpu.")
    parser.add_argument("--output-root", default=None, help="Override root directory for run outputs.")
    parser.add_argument("--learning-rate", type=float, default=None, help="Override AdamW learning rate.")
    parser.add_argument(
        "--no-predictions",
        action="store_true",
        help="Skip saving thresholded masks after training. Useful for quick smoke tests.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    os.chdir(PROJECT_ROOT)
    overrides = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "device": args.device,
        "output_root": args.output_root,
        "learning_rate": args.learning_rate,
        "save_predictions": False if args.no_predictions else None,
    }
    cfg = load_config(config_path, overrides=overrides)
    run_training(cfg)


if __name__ == "__main__":
    main()

