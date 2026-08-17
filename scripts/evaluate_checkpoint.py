#!/usr/bin/env python3
"""Evaluate a saved segmentation checkpoint and export prediction masks.

Use this script when you want to compare a stored ``best.pth`` or
``latest.pth`` without launching another training run.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from filament_seg.engine.config import load_config
from filament_seg.engine.runtime import choose_device
from filament_seg.engine.trainer import save_predictions
from filament_seg.models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained checkpoint.")
    parser.add_argument("--config", required=True, help="Config used to build the model.")
    parser.add_argument("--checkpoint", required=True, help="Path to best.pth/latest.pth or a raw state dict.")
    parser.add_argument("--split", choices=["val", "test"], default="val", help="Dataset split to evaluate.")
    parser.add_argument("--device", default=None, help="Override device, for example cuda:0 or cpu.")
    parser.add_argument("--output-dir", default=None, help="Where prediction masks should be written.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    os.chdir(PROJECT_ROOT)
    cfg = load_config(config_path, overrides={"device": args.device})
    device = choose_device(cfg.device)

    model = build_model(cfg).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state)

    if args.split == "test":
        image_dir, mask_dir = cfg.test_images, cfg.test_masks
    else:
        image_dir, mask_dir = cfg.val_images, cfg.val_masks

    out_dir = Path(args.output_dir) if args.output_dir else cfg.run_dir() / f"eval_{args.split}_predictions"
    metrics = save_predictions(model, image_dir, mask_dir, out_dir, cfg, device)
    print(metrics)


if __name__ == "__main__":
    main()

