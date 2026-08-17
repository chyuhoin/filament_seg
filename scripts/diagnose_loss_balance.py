#!/usr/bin/env python3
"""Diagnose loss-scale and gradient-scale balance on one mini-batch.

The segmentation loss is a sum of BCE, Dice, and Focal terms.  Multipliers such
as ``*2`` and ``*10`` are calibration constants, but scalar loss values alone do
not tell us whether the gradients are balanced.  This script measures both:

- raw and weighted component loss values;
- gradient norm of each weighted component with respect to logits;
- gradient norm of each weighted component with respect to model parameters.

Run this before changing loss weights.  If one model collapses while another is
stable, compare the CSV rows for the same batch across those model configs.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from filament_seg.data import build_dataloaders
from filament_seg.engine.config import load_config
from filament_seg.engine.losses import CompositeSegmentationLoss
from filament_seg.engine.runtime import choose_device, set_seed
from filament_seg.models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure loss component gradients on one batch.")
    parser.add_argument("--config", required=True, help="Experiment config to diagnose.")
    parser.add_argument("--device", default=None, help="Override device, for example cuda:0 or cpu.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--image-size", type=int, default=None, help="Override image size for a faster check.")
    parser.add_argument("--output", default=None, help="Optional CSV path for the diagnostic row.")
    return parser.parse_args()


def resize_logits(logits: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
    if logits.shape[-2:] == masks.shape[-2:]:
        return logits
    return torch.nn.functional.interpolate(logits, size=masks.shape[-2:], mode="bilinear", align_corners=False)


def grad_norm(parameters) -> float:
    total = 0.0
    for param in parameters:
        if param.grad is None:
            continue
        value = param.grad.detach().norm(2).item()
        total += value * value
    return total ** 0.5


def main() -> None:
    args = parse_args()
    config_path = Path(args.config).expanduser().resolve()
    os.chdir(PROJECT_ROOT)

    cfg = load_config(
        config_path,
        overrides={
            "device": args.device,
            "batch_size": args.batch_size,
            "image_size": args.image_size,
            "num_workers": 0,
        },
    )
    set_seed(cfg.seed)
    device = choose_device(cfg.device)

    train_loader, _ = build_dataloaders(cfg)
    images, masks = next(iter(train_loader))
    images = images.to(device)
    masks = masks.to(device)

    model = build_model(cfg).to(device)
    model.train()
    criterion = CompositeSegmentationLoss(
        pos_weight=cfg.pos_weight,
        focal_gamma=cfg.focal_gamma,
        focal_alpha=cfg.focal_alpha,
        bce_weight=cfg.bce_weight,
        dice_weight=cfg.dice_weight,
        focal_weight=cfg.focal_weight,
    ).to(device)

    logits = resize_logits(model(images), masks)
    logits.retain_grad()
    components = criterion.component_losses(logits, masks)

    row: dict[str, float | str] = {
        "experiment_name": cfg.experiment_name,
        "model_name": cfg.model_name,
        "batch_size": float(images.shape[0]),
        "image_size": float(cfg.image_size),
        "foreground_ratio": masks.mean().item(),
    }

    for name, value in components.items():
        row[f"value_{name}"] = value.detach().item()

    for name in ("weighted_bce", "weighted_dice", "weighted_focal", "total"):
        model.zero_grad(set_to_none=True)
        logits.grad = None
        components[name].backward(retain_graph=True)
        row[f"logit_grad_norm_{name}"] = logits.grad.detach().norm(2).item()
        row[f"param_grad_norm_{name}"] = grad_norm(model.parameters())

    print(json.dumps(row, indent=2, ensure_ascii=False))

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not output_path.exists()
        with output_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(row)


if __name__ == "__main__":
    main()

