#!/usr/bin/env python3
"""Pretrain LiteVMamba-UNet by restoring corrupted solar images."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from filament_seg.engine.pretrain_config import load_pretrain_config
from filament_seg.engine.pretrainer import run_pretraining


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pretrain Mamba-UNet on corrupted-to-clean solar-image restoration."
    )
    parser.add_argument("--config", required=True, help="Path to a JSON pretraining config.")
    parser.add_argument("--epochs", type=int, default=None, help="Override total epoch count.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--device", default=None, help="Override device, for example cuda:0 or cpu.")
    parser.add_argument("--output-root", default=None, help="Override pretraining output root.")
    parser.add_argument("--learning-rate", type=float, default=None, help="Override AdamW learning rate.")
    parser.add_argument("--resume", default=None, help="Resume from a pretraining checkpoint.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    os.chdir(PROJECT_ROOT)
    cfg = load_pretrain_config(
        config_path,
        overrides={
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "device": args.device,
            "output_root": args.output_root,
            "learning_rate": args.learning_rate,
            "resume_from": args.resume,
        },
    )
    run_pretraining(cfg)


if __name__ == "__main__":
    main()
