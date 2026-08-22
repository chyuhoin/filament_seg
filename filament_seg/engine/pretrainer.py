"""Training loop for Mamba corrupted-to-clean restoration pretraining."""

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ..data import build_pretrain_dataloaders
from ..models.advanced_unets import LMambaUNet
from .pretrain_config import PretrainConfig, save_pretrain_config_snapshot
from .restoration_losses import RestorationLoss
from .runtime import choose_device, ensure_dir, set_seed


def _run_epoch(
    model: torch.nn.Module,
    loader,
    criterion: RestorationLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip_norm: float | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals: dict[str, float] = {}
    sample_count = 0

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for corrupted, clean in loader:
            corrupted = corrupted.to(device, non_blocking=True)
            clean = clean.to(device, non_blocking=True)
            batch_size = clean.shape[0]

            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            reconstruction = model(corrupted)
            components = criterion.component_losses(reconstruction, clean)
            loss = components["total"]

            if optimizer is not None:
                loss.backward()
                if grad_clip_norm is not None and grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                optimizer.step()

            for name, value in components.items():
                totals[name] = totals.get(name, 0.0) + value.detach().item() * batch_size
            sample_count += batch_size

    return {name: value / max(sample_count, 1) for name, value in totals.items()}


def _save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    metrics: dict[str, float],
    best_val_loss: float,
    best_epoch: int,
    best_metrics: dict[str, float],
    cfg: PretrainConfig,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "metrics": metrics,
            "best_val_loss": best_val_loss,
            "best_epoch": best_epoch,
            "best_metrics": best_metrics,
            "config": asdict(cfg),
        },
        path,
    )


def _append_history(path: Path, row: dict[str, float | int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _tensor_to_uint8(image: torch.Tensor, clean_reference: torch.Tensor) -> np.ndarray:
    """Map a normalized tensor to uint8 using the clean image display range."""

    image = image.detach().float().cpu().squeeze(0)
    reference = clean_reference.detach().float().cpu().squeeze(0)
    low = torch.quantile(reference, 0.005)
    high = torch.quantile(reference, 0.995)
    if (high - low).abs() < 1e-8:
        low = reference.min()
        high = reference.max()
    scaled = (image - low) / (high - low + 1e-8)
    return (scaled.clamp(0.0, 1.0).numpy() * 255.0).astype(np.uint8)


@torch.no_grad()
def save_restoration_samples(
    model: torch.nn.Module,
    loader,
    out_dir: Path,
    epoch: int,
    sample_count: int,
    device: torch.device,
) -> None:
    """Save clean/corrupted/reconstruction triplets from validation data."""

    model.eval()
    corrupted, clean = next(iter(loader))
    count = min(sample_count, clean.shape[0])
    reconstruction = model(corrupted[:count].to(device)).cpu()
    out_dir.mkdir(parents=True, exist_ok=True)

    for index in range(count):
        prefix = f"epoch_{epoch:04d}_{index:03d}"
        reference = clean[index]
        Image.fromarray(_tensor_to_uint8(clean[index], reference), mode="L").save(
            out_dir / f"{prefix}_clean.png"
        )
        Image.fromarray(_tensor_to_uint8(corrupted[index], reference), mode="L").save(
            out_dir / f"{prefix}_corrupted.png"
        )
        Image.fromarray(_tensor_to_uint8(reconstruction[index], reference), mode="L").save(
            out_dir / f"{prefix}_recon.png"
        )


def _resume_if_requested(
    cfg: PretrainConfig,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, float, int, dict[str, float]]:
    if not cfg.resume_from:
        return 1, float("inf"), 0, {}

    checkpoint_path = Path(cfg.resume_from).expanduser()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(checkpoint, dict) or "model" not in checkpoint:
        raise ValueError(f"Not a resumable pretraining checkpoint: {checkpoint_path}")
    model.load_state_dict(checkpoint["model"])
    if "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    completed_epoch = int(checkpoint.get("epoch", 0))
    best_val_loss = float(checkpoint.get("best_val_loss", checkpoint.get("metrics", {}).get("total", float("inf"))))
    best_epoch = int(checkpoint.get("best_epoch", completed_epoch))
    checkpoint_metrics = {
        key: float(value)
        for key, value in checkpoint.get("best_metrics", checkpoint.get("metrics", {})).items()
    }
    print(f"Resumed pretraining from {checkpoint_path} at epoch {completed_epoch}")
    return completed_epoch + 1, best_val_loss, best_epoch, checkpoint_metrics


def run_pretraining(
    cfg: PretrainConfig,
) -> dict[str, float | int | str | dict[str, float]]:
    """Run a full restoration-pretraining experiment."""

    set_seed(cfg.seed)
    device = choose_device(cfg.device)
    run_dir = cfg.run_dir()
    existing_artifacts = [
        path
        for path in (
            run_dir / "history.csv",
            run_dir / "latest.pth",
            run_dir / "best.pth",
            run_dir / "summary.json",
        )
        if path.exists()
    ]
    if existing_artifacts and not cfg.resume_from:
        raise FileExistsError(
            f"Pretraining run {run_dir} already contains outputs. "
            "Use --resume with latest.pth or choose a new experiment_name."
        )
    if cfg.resume_from:
        checkpoint_path = Path(cfg.resume_from).expanduser().resolve()
        if checkpoint_path.parent != run_dir.resolve():
            raise ValueError(
                "Resume checkpoint must belong to the configured run directory so history "
                f"and best.pth stay consistent: checkpoint={checkpoint_path}, run_dir={run_dir.resolve()}"
            )
    ensure_dir(run_dir)
    save_pretrain_config_snapshot(cfg, run_dir / "resolved_config.json")

    train_loader, val_loader = build_pretrain_dataloaders(cfg)
    model = LMambaUNet(
        in_channels=cfg.in_channels,
        num_classes=cfg.num_classes,
        base_channels=cfg.base_channels,
    ).to(device)
    criterion = RestorationLoss(
        l1_weight=cfg.l1_weight,
        edge_weight=cfg.edge_weight,
        laplacian_weight=cfg.laplacian_weight,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay
    )
    start_epoch, best_val_loss, best_epoch, best_metrics = _resume_if_requested(
        cfg, model, optimizer, device
    )
    if start_epoch > cfg.epochs:
        raise ValueError(
            f"Checkpoint already completed epoch {start_epoch - 1}, but configured epochs={cfg.epochs}"
        )

    for epoch in range(start_epoch, cfg.epochs + 1):
        start = datetime.now()
        train_metrics = _run_epoch(
            model, train_loader, criterion, device, optimizer, cfg.grad_clip_norm
        )
        val_metrics = _run_epoch(model, val_loader, criterion, device)
        elapsed_seconds = (datetime.now() - start).total_seconds()

        history_row: dict[str, float | int] = {
            "epoch": epoch,
            "elapsed_seconds": elapsed_seconds,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history_row.update({f"train_{key}": value for key, value in train_metrics.items()})
        history_row.update({f"val_{key}": value for key, value in val_metrics.items()})
        _append_history(run_dir / "history.csv", history_row)

        improved = val_metrics["total"] < best_val_loss
        if improved:
            best_val_loss = val_metrics["total"]
            best_epoch = epoch
            best_metrics = val_metrics.copy()

        _save_checkpoint(
            run_dir / "latest.pth",
            model,
            optimizer,
            epoch,
            val_metrics,
            best_val_loss,
            best_epoch,
            best_metrics,
            cfg,
        )
        if improved:
            _save_checkpoint(
                run_dir / "best.pth",
                model,
                optimizer,
                epoch,
                val_metrics,
                best_val_loss,
                best_epoch,
                best_metrics,
                cfg,
            )

        if epoch == 1 or epoch % cfg.sample_interval == 0 or epoch == cfg.epochs:
            save_restoration_samples(
                model, val_loader, run_dir / "samples", epoch, cfg.sample_count, device
            )

        print(
            f"Epoch [{epoch}/{cfg.epochs}] {elapsed_seconds:.1f}s "
            f"train_loss={train_metrics['total']:.6f} "
            f"val_loss={val_metrics['total']:.6f} "
            f"val_l1={val_metrics['raw_l1']:.6f} "
            f"val_edge={val_metrics['raw_edge']:.6f}"
        )

    summary: dict[str, float | int | str | dict[str, float]] = {
        "experiment_name": cfg.experiment_name,
        "model_name": cfg.model_name,
        "best_checkpoint": "best.pth",
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_metrics": best_metrics,
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
