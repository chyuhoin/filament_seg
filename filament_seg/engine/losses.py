"""Loss functions for binary filament segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """Soft Dice loss on logits."""

    def __init__(self, smoothing: float = 1e-6) -> None:
        super().__init__()
        self.smoothing = smoothing

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(inputs)
        probs = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)
        intersection = (probs * targets).sum(dim=1)
        dice = (2.0 * intersection + self.smoothing) / (
            probs.sum(dim=1) + targets.sum(dim=1) + self.smoothing
        )
        return 1.0 - dice.mean()


class FocalLoss(nn.Module):
    """Binary focal loss on logits.

    ``alpha`` is interpreted as the positive-class weight, matching the intent
    of the old scripts where solar filaments are sparse foreground pixels.
    """

    def __init__(self, gamma: float = 3.0, alpha: float = 0.995, smoothing: float = 1e-6) -> None:
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.smoothing = smoothing

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(inputs)
        probs = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        pos_loss = -self.alpha * targets * (1 - probs) ** self.gamma * torch.log(probs + self.smoothing)
        neg_loss = -(1 - self.alpha) * (1 - targets) * probs ** self.gamma * torch.log(
            1 - probs + self.smoothing
        )
        return (pos_loss + neg_loss).mean()


class CompositeSegmentationLoss(nn.Module):
    """BCE + Dice + Focal loss used by the old experiments.

    The weights below should be treated as scale calibration constants, not as
    claims that one loss is semantically more important than another.  Scalar
    loss magnitudes and gradient magnitudes can differ a lot, so the training
    loop and diagnostic scripts log both raw and weighted components.
    """

    def __init__(
        self,
        pos_weight: float = 0.995,
        focal_gamma: float = 3.0,
        focal_alpha: float = 0.995,
        bce_weight: float = 2.0,
        dice_weight: float = 1.0,
        focal_weight: float = 10.0,
    ) -> None:
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float32))
        self.dice = DiceLoss()
        self.focal = FocalLoss(gamma=focal_gamma, alpha=focal_alpha)
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.focal_weight = focal_weight

    def component_losses(self, inputs: torch.Tensor, targets: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return raw, weighted, and total loss tensors.

        Keys prefixed with ``raw_`` are the unscaled component values.  Keys
        prefixed with ``weighted_`` include the calibration weights configured
        for the experiment.
        """

        bce = nn.functional.binary_cross_entropy_with_logits(inputs, targets, pos_weight=self.pos_weight)
        dice = self.dice(inputs, targets)
        focal = self.focal(inputs, targets)
        weighted_bce = self.bce_weight * bce
        weighted_dice = self.dice_weight * dice
        weighted_focal = self.focal_weight * focal
        total = weighted_bce + weighted_dice + weighted_focal
        return {
            "raw_bce": bce,
            "raw_dice": dice,
            "raw_focal": focal,
            "weighted_bce": weighted_bce,
            "weighted_dice": weighted_dice,
            "weighted_focal": weighted_focal,
            "total": total,
        }

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.component_losses(inputs, targets)["total"]

