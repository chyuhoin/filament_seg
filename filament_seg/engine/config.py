"""Experiment configuration loading.

Configs are JSON files on purpose: the standard library can parse them, so a
fresh environment does not need PyYAML just to start training.  Each config only
overrides fields that differ from these defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import json
from pathlib import Path
from typing import Any


@dataclass
class ExperimentConfig:
    """Runtime settings shared by all experiments."""

    experiment_name: str = "debug_experiment"
    task: str = "segmentation"
    model_name: str = "unet"
    notes: str = ""

    train_images: str = "../dataset/train/imgs"
    train_masks: str = "../dataset/train/masks"
    val_images: str = "../dataset/valid/imgs"
    val_masks: str = "../dataset/valid/masks"
    test_images: str = "../dataset/test/imgs"
    test_masks: str = "../dataset/test/masks"

    output_root: str = "runs"
    image_size: int = 1024
    in_channels: int = 1
    num_classes: int = 1
    base_channels: int = 32

    epochs: int = 350
    batch_size: int = 2
    num_workers: int = 1
    learning_rate: float = 5e-4
    weight_decay: float = 0.05
    seed: int = 42
    device: str = "auto"
    pin_memory: bool = True

    augment_train: bool = True
    normalize: str = "per_image"
    norm_mean: float | None = None
    norm_std: float | None = None

    pos_weight: float = 0.995
    focal_gamma: float = 3.0
    focal_alpha: float = 0.995
    bce_weight: float = 2.0
    dice_weight: float = 1.0
    focal_weight: float = 10.0

    pretrained_path: str | None = None
    pretrained_scope: str | None = None
    freeze_encoder_stages: int = 0

    # Distillation settings.  They are harmless for non-distillation runs.
    enable_distillation: bool = False
    teacher_path: str | None = None
    teacher_img_size: int = 224
    distill_lambda: float = 1.0
    distill_lambda_schedule: str = "constant"
    teacher_layers: list[int] | None = None
    use_attention_alignment: bool = False

    save_predictions: bool = True
    prediction_split: str = "val"

    def run_dir(self) -> Path:
        return Path(self.output_root) / self.experiment_name


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    """Load config JSON and apply optional field overrides."""

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as f:
        raw = json.load(f)

    allowed = {field.name for field in fields(ExperimentConfig)}
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown config fields in {config_path}: {unknown}")

    if overrides:
        for key in overrides:
            if key not in allowed:
                raise ValueError(f"Unknown override field: {key}")
        raw.update({k: v for k, v in overrides.items() if v is not None})

    cfg = ExperimentConfig(**raw)
    if cfg.teacher_layers is None:
        cfg.teacher_layers = [2, 5, 8, 11]
    return cfg


def save_config_snapshot(cfg: ExperimentConfig, out_path: str | Path) -> None:
    """Write the resolved config used by a run."""

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {field.name: getattr(cfg, field.name) for field in fields(ExperimentConfig)}
    path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")

