"""Training and evaluation loops.

The old scripts repeated the same training loop in every experiment file.  This
module centralizes that behavior so each experiment is defined by config:

- build dataset;
- build model;
- choose supervised or distillation training;
- save checkpoints and metrics consistently.
"""

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from ..data.filament_dataset import IMAGE_SUFFIXES, build_dataloaders
from ..models import build_model
from .config import ExperimentConfig, save_config_snapshot
from .losses import CompositeSegmentationLoss
from .metrics import BinarySegmentationStats
from .runtime import choose_device, ensure_dir, set_seed


def _resize_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Resize model logits to match target masks if needed."""

    if logits.shape[-2:] == targets.shape[-2:]:
        return logits
    return F.interpolate(logits, size=targets.shape[-2:], mode="bilinear", align_corners=False)


def _make_loss(cfg: ExperimentConfig, device: torch.device) -> CompositeSegmentationLoss:
    """Create the segmentation loss from config weights."""

    loss_fn = CompositeSegmentationLoss(
        pos_weight=cfg.pos_weight,
        focal_gamma=cfg.focal_gamma,
        focal_alpha=cfg.focal_alpha,
        bce_weight=cfg.bce_weight,
        dice_weight=cfg.dice_weight,
        focal_weight=cfg.focal_weight,
    )
    return loss_fn.to(device)


def train_one_epoch(
    model: torch.nn.Module,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    cfg: ExperimentConfig,
    device: torch.device,
) -> dict[str, float]:
    """Run one supervised training epoch."""

    model.train()
    stats = BinarySegmentationStats()
    total_loss = 0.0
    component_totals: dict[str, float] = {}

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = _resize_logits(model(images), masks)
        if hasattr(criterion, "component_losses"):
            components = criterion.component_losses(logits, masks)
            loss = components["total"]
        else:
            components = {"total": criterion(logits, masks)}
            loss = components["total"]
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        for name, value in components.items():
            component_totals[name] = component_totals.get(name, 0.0) + value.detach().item()
        stats.update(logits.detach(), masks)

    metrics = stats.as_dict()
    metrics["loss"] = total_loss / max(len(loader), 1)
    for name, value in component_totals.items():
        metrics[f"loss_{name}"] = value / max(len(loader), 1)
    return metrics


def train_one_epoch_distill(
    model: torch.nn.Module,
    teacher: torch.nn.Module,
    teacher_extractor: TeacherFeatureExtractor,
    distill_head: FeatureDistillHead,
    loader,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    cfg: ExperimentConfig,
    distill_weight: float,
    device: torch.device,
) -> dict[str, float]:
    """Run one epoch with supervised loss plus feature distillation loss."""

    from ..distill.feature_distillation import extract_teacher_features, select_student_skip_features

    model.train()
    stats = BinarySegmentationStats()
    total_loss = 0.0
    total_task_loss = 0.0
    total_distill_loss = 0.0
    component_totals: dict[str, float] = {}

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits, student_features = model(images, return_features=True)
        logits = _resize_logits(logits, masks)
        if hasattr(criterion, "component_losses"):
            components = criterion.component_losses(logits, masks)
            task_loss = components["total"]
        else:
            components = {"total": criterion(logits, masks)}
            task_loss = components["total"]

        with torch.no_grad():
            teacher_features = extract_teacher_features(teacher, teacher_extractor, images, cfg.teacher_img_size)

        student_selected = select_student_skip_features(student_features, len(distill_head.alignments))
        distill_loss = distill_head(teacher_features, student_selected)
        loss = task_loss + distill_weight * distill_loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        total_task_loss += task_loss.item()
        total_distill_loss += distill_loss.item()
        for name, value in components.items():
            component_totals[name] = component_totals.get(name, 0.0) + value.detach().item()
        stats.update(logits.detach(), masks)

    metrics = stats.as_dict()
    denom = max(len(loader), 1)
    metrics["loss"] = total_loss / denom
    metrics["task_loss"] = total_task_loss / denom
    metrics["distill_loss"] = total_distill_loss / denom
    metrics["distill_weight"] = distill_weight
    for name, value in component_totals.items():
        metrics[f"loss_{name}"] = value / denom
    return metrics


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    loader,
    criterion: torch.nn.Module,
    cfg: ExperimentConfig,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate a model on a segmentation loader."""

    model.eval()
    stats = BinarySegmentationStats()
    total_loss = 0.0
    component_totals: dict[str, float] = {}

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = _resize_logits(model(images), masks)
        if hasattr(criterion, "component_losses"):
            components = criterion.component_losses(logits, masks)
            loss = components["total"]
        else:
            components = {"total": criterion(logits, masks)}
            loss = components["total"]
        total_loss += loss.item()
        for name, value in components.items():
            component_totals[name] = component_totals.get(name, 0.0) + value.detach().item()
        stats.update(logits, masks)

    metrics = stats.as_dict()
    metrics["loss"] = total_loss / max(len(loader), 1)
    for name, value in component_totals.items():
        metrics[f"loss_{name}"] = value / max(len(loader), 1)
    return metrics


def _save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, float],
    cfg: ExperimentConfig,
) -> None:
    """Save a checkpoint with enough state to resume manually."""

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "metrics": metrics,
            "config": asdict(cfg),
        },
        path,
    )


def _append_history(path: Path, row: dict[str, float | int | str]) -> None:
    """Append one metric row to history.csv."""

    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


@torch.no_grad()
def save_predictions(
    model: torch.nn.Module,
    image_dir: str,
    mask_dir: str,
    out_dir: Path,
    cfg: ExperimentConfig,
    device: torch.device,
) -> dict[str, float]:
    """Save thresholded prediction masks and return aggregate metrics.

    This routine mirrors the old post-training evaluation scripts while using
    the same normalization and image size as the configured experiment.
    """

    out_dir.mkdir(parents=True, exist_ok=True)
    image_paths = sorted(
        [p for p in Path(image_dir).iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES],
        key=lambda p: p.name,
    )
    if not image_paths:
        return {"iou": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "accuracy": 0.0}

    model.eval()
    stats = BinarySegmentationStats()
    to_tensor = transforms.ToTensor()

    for i, image_path in enumerate(image_paths):
        mask_path = Path(mask_dir) / image_path.name
        if not mask_path.exists():
            continue

        image = Image.open(image_path).convert("L").resize((cfg.image_size, cfg.image_size), Image.BILINEAR)
        mask = Image.open(mask_path).convert("L").resize((cfg.image_size, cfg.image_size), Image.NEAREST)

        image_tensor = to_tensor(image).to(torch.float32)
        if cfg.normalize == "per_image":
            image_tensor = (image_tensor - image_tensor.mean()) / (image_tensor.std() + 1e-8)
        elif cfg.normalize == "fixed":
            if cfg.norm_mean is None or cfg.norm_std is None:
                raise ValueError("fixed normalization requires norm_mean and norm_std")
            image_tensor = (image_tensor - cfg.norm_mean) / (cfg.norm_std + 1e-8)

        mask_tensor = (to_tensor(mask).to(torch.float32) > 0).float()
        logits = model(image_tensor.unsqueeze(0).to(device))
        logits = _resize_logits(logits, mask_tensor.unsqueeze(0).to(device))
        stats.update(logits.cpu(), mask_tensor.unsqueeze(0))

        pred = (logits.cpu().squeeze().numpy() > 0).astype(np.uint8) * 255
        Image.fromarray(pred).save(out_dir / f"pre_{i:03d}_{image_path.name}")

    return stats.as_dict()


def run_training(cfg: ExperimentConfig) -> dict[str, float]:
    """Run a complete experiment and return best validation metrics."""

    set_seed(cfg.seed)
    device = choose_device(cfg.device)
    run_dir = cfg.run_dir()
    ensure_dir(run_dir)
    save_config_snapshot(cfg, run_dir / "resolved_config.json")

    train_loader, val_loader = build_dataloaders(cfg)
    model = build_model(cfg).to(device)
    criterion = _make_loss(cfg, device)

    distill_head = None
    teacher = None
    teacher_extractor = None
    lambda_scheduler = None
    if cfg.enable_distillation:
        from ..distill.feature_distillation import (
            FeatureDistillHead,
            LambdaScheduler,
            TeacherFeatureExtractor,
            build_teacher_model,
        )

        if not cfg.teacher_path:
            raise ValueError("Distillation requires teacher_path")
        teacher = build_teacher_model(cfg.teacher_path, device)
        teacher_layer_names = [f"blocks.{idx}" for idx in (cfg.teacher_layers or [2, 5, 8, 11])]
        teacher_extractor = TeacherFeatureExtractor(teacher, teacher_layer_names)
        teacher_dims = [teacher.embed_dim] * len(teacher_layer_names)
        student_dims = [model.embed_dim * (2**i) for i in range(len(model.depths))]
        distill_head = FeatureDistillHead(
            teacher_dims,
            student_dims,
            use_attention=cfg.use_attention_alignment,
        ).to(device)
        lambda_scheduler = LambdaScheduler(cfg.distill_lambda, cfg.epochs, cfg.distill_lambda_schedule)
        optimizer_params = list(model.parameters()) + list(distill_head.parameters())
    else:
        optimizer_params = model.parameters()

    optimizer = torch.optim.AdamW(optimizer_params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    best_val_iou = -1.0
    best_metrics: dict[str, float] = {}

    for epoch in range(1, cfg.epochs + 1):
        start = datetime.now()
        if cfg.enable_distillation:
            assert teacher is not None
            assert teacher_extractor is not None
            assert distill_head is not None
            assert lambda_scheduler is not None
            train_metrics = train_one_epoch_distill(
                model,
                teacher,
                teacher_extractor,
                distill_head,
                train_loader,
                optimizer,
                criterion,
                cfg,
                lambda_scheduler.value(epoch - 1),
                device,
            )
        else:
            train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, cfg, device)

        val_metrics = evaluate(model, val_loader, criterion, cfg, device)
        elapsed = datetime.now() - start

        latest_metrics = {f"train_{k}": v for k, v in train_metrics.items()}
        latest_metrics.update({f"val_{k}": v for k, v in val_metrics.items()})
        latest_metrics["epoch"] = epoch
        latest_metrics["elapsed_seconds"] = elapsed.total_seconds()

        _append_history(run_dir / "history.csv", latest_metrics)
        _save_checkpoint(run_dir / "latest.pth", model, optimizer, epoch, val_metrics, cfg)
        if val_metrics["iou"] > best_val_iou:
            best_val_iou = val_metrics["iou"]
            best_metrics = val_metrics
            _save_checkpoint(run_dir / "best.pth", model, optimizer, epoch, val_metrics, cfg)

        print(
            f"Epoch [{epoch}/{cfg.epochs}] {elapsed} "
            f"train_loss={train_metrics['loss']:.6f} val_loss={val_metrics['loss']:.6f} "
            f"val_iou={val_metrics['iou']:.6f} val_f1={val_metrics['f1']:.6f}"
        )

    if teacher_extractor is not None:
        teacher_extractor.remove()

    prediction_metrics = {}
    prediction_checkpoint = None
    prediction_checkpoint_epoch = None
    if cfg.save_predictions:
        best_checkpoint = torch.load(run_dir / "best.pth", map_location=device, weights_only=False)
        model.load_state_dict(best_checkpoint["model"])
        prediction_checkpoint = "best.pth"
        prediction_checkpoint_epoch = best_checkpoint["epoch"]
        image_dir, mask_dir = cfg.test_images, cfg.test_masks
        prediction_metrics = save_predictions(model, image_dir, mask_dir, run_dir / "predictions", cfg, device)

    summary = {
        "experiment_name": cfg.experiment_name,
        "model_name": cfg.model_name,
        "prediction_checkpoint": prediction_checkpoint,
        "prediction_checkpoint_epoch": prediction_checkpoint_epoch,
        "best_val_metrics": best_metrics,
        "prediction_metrics": prediction_metrics,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return best_metrics

