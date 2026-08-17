"""Metric utilities for binary segmentation."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class BinarySegmentationStats:
    """Accumulate binary segmentation metrics.

    IoU is tracked as per-image IoU and then averaged.  Other metrics keep the
    previous pixel-count aggregation to avoid changing unrelated reporting.
    """

    tp: float = 0.0
    fp: float = 0.0
    fn: float = 0.0
    tn: float = 0.0
    iou_sum: float = 0.0
    iou_count: int = 0

    def update(self, logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.0) -> None:
        """Update counts and per-image IoU from raw logits and binary targets."""

        preds = (logits > threshold).float()
        targets = (targets > 0.5).float()

        self.tp += (preds * targets).sum().item()
        self.fp += (preds * (1 - targets)).sum().item()
        self.fn += ((1 - preds) * targets).sum().item()
        self.tn += ((1 - preds) * (1 - targets)).sum().item()

        batch_size = preds.shape[0]
        preds_flat = preds.view(batch_size, -1)
        targets_flat = targets.view(batch_size, -1)
        intersection = (preds_flat * targets_flat).sum(dim=1)
        union = preds_flat.sum(dim=1) + targets_flat.sum(dim=1) - intersection
        per_image_iou = intersection / (union + 1e-8)
        self.iou_sum += per_image_iou.sum().item()
        self.iou_count += batch_size

    def as_dict(self) -> dict[str, float]:
        """Return IoU, precision, recall, F1, and accuracy."""

        eps = 1e-8
        iou = self.iou_sum / max(self.iou_count, 1)
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        accuracy = (self.tp + self.tn) / (self.tp + self.fp + self.fn + self.tn + eps)
        return {
            "iou": iou,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": accuracy,
        }

