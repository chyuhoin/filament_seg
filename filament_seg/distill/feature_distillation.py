"""Feature distillation utilities.

This module preserves the old distillation attempt in a cleaner form.  Current
evidence suggests it is not the best direction for filament segmentation, but
keeping it runnable is useful for controlled ablations.

The teacher is an AMAE/NoR-MAE ViT.  The student is expected to be Swin-UNet
and to support ``forward(x, return_features=True)``.  The distillation loss
aligns teacher token features to student skip features with 1x1 projections.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models.models_nor_mae import amae_vit_base_patch16


class TeacherFeatureExtractor:
    """Capture intermediate teacher features through forward hooks."""

    def __init__(self, model: nn.Module, layer_names: Iterable[str]) -> None:
        self.model = model
        self.layer_names = list(layer_names)
        self.features: dict[str, torch.Tensor] = {}
        self._hooks = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        for name, module in self.model.named_modules():
            if name in self.layer_names:
                self._hooks.append(module.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output):
            self.features[name] = output.detach()

        return hook

    def ordered_features(self) -> list[torch.Tensor]:
        return [self.features[name] for name in self.layer_names]

    def clear(self) -> None:
        self.features.clear()

    def remove(self) -> None:
        for hook in self._hooks:
            hook.remove()
        self._hooks.clear()


class AttentionAlignment(nn.Module):
    """Optional cross-attention alignment from teacher features to student size."""

    def __init__(self, student_dim: int, teacher_dim: int) -> None:
        super().__init__()
        hidden_dim = max(student_dim // 8, 1)
        self.query = nn.Conv2d(student_dim, hidden_dim, kernel_size=1)
        self.key = nn.Conv2d(teacher_dim, hidden_dim, kernel_size=1)
        self.value = nn.Conv2d(teacher_dim, teacher_dim, kernel_size=1)
        self.out_conv = nn.Conv2d(teacher_dim, student_dim, kernel_size=1)

    def forward(self, student_feat: torch.Tensor, teacher_feat: torch.Tensor) -> torch.Tensor:
        b, _, h, w = student_feat.shape
        q = self.query(student_feat).view(b, -1, h * w).permute(0, 2, 1)
        k = self.key(teacher_feat).view(b, -1, h * w)
        v = self.value(teacher_feat).view(b, -1, h * w).permute(0, 2, 1)
        attn = torch.softmax(torch.bmm(q, k), dim=-1)
        attended = torch.bmm(attn, v).permute(0, 2, 1).reshape(b, -1, h, w)
        return self.out_conv(attended)


class FeatureDistillHead(nn.Module):
    """Project teacher feature maps and compare them to student skip features."""

    def __init__(self, teacher_dims: list[int], student_dims: list[int], use_attention: bool = False) -> None:
        super().__init__()
        if len(teacher_dims) != len(student_dims):
            raise ValueError("teacher_dims and student_dims must have the same length")
        self.use_attention = use_attention
        self.alignments = nn.ModuleList()
        for teacher_dim, student_dim in zip(teacher_dims, student_dims):
            if use_attention:
                self.alignments.append(AttentionAlignment(student_dim, teacher_dim))
            else:
                self.alignments.append(nn.Conv2d(teacher_dim, student_dim, kernel_size=1))

    def forward(self, teacher_feats: list[torch.Tensor], student_feats: list[torch.Tensor]) -> torch.Tensor:
        losses = []
        for align, teacher_feat, student_feat in zip(self.alignments, teacher_feats, student_feats):
            teacher_feat = F.interpolate(teacher_feat, size=student_feat.shape[-2:], mode="bilinear", align_corners=False)
            if self.use_attention:
                aligned = align(student_feat, teacher_feat)
            else:
                aligned = align(teacher_feat)
            losses.append(F.mse_loss(aligned, student_feat))
        return sum(losses)


class LambdaScheduler:
    """Distillation weight schedule."""

    def __init__(self, initial_lambda: float, total_epochs: int, schedule_type: str = "constant") -> None:
        self.initial_lambda = initial_lambda
        self.total_epochs = total_epochs
        self.schedule_type = schedule_type

    def value(self, epoch: int) -> float:
        if self.schedule_type == "cosine":
            return self.initial_lambda * (1 + math.cos(math.pi * epoch / self.total_epochs)) / 2
        if self.schedule_type == "constant":
            return self.initial_lambda
        raise ValueError(f"Unknown distillation lambda schedule: {self.schedule_type}")


def build_teacher_model(checkpoint_path: str, device: torch.device) -> nn.Module:
    """Load the frozen AMAE/NoR-MAE teacher used in the old experiments."""

    teacher = amae_vit_base_patch16()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    teacher.load_state_dict(checkpoint["model"] if "model" in checkpoint else checkpoint)
    teacher.to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False
    return teacher


def teacher_tokens_to_feature_map(tokens: torch.Tensor) -> torch.Tensor:
    """Convert ViT tokens ``(B, L, D)`` to feature maps ``(B, D, H, W)``."""

    if tokens.ndim != 3:
        return tokens
    b, length, dim = tokens.shape
    grid = int(length**0.5)
    if grid * grid != length:
        # Common ViT case: first token is CLS.
        tokens = tokens[:, 1:, :]
        length = tokens.shape[1]
        grid = int(length**0.5)
    if grid * grid != length:
        raise ValueError(f"Cannot reshape token sequence of length {length} into a square feature map")
    return tokens.permute(0, 2, 1).reshape(b, dim, grid, grid)


def prepare_teacher_input(images: torch.Tensor, teacher_img_size: int) -> torch.Tensor:
    """Match grayscale segmentation images to the teacher's RGB 224x224 input."""

    teacher_input = images.repeat(1, 3, 1, 1) if images.shape[1] == 1 else images
    return F.interpolate(teacher_input, size=(teacher_img_size, teacher_img_size), mode="bilinear", align_corners=False)


def extract_teacher_features(
    teacher: nn.Module,
    extractor: TeacherFeatureExtractor,
    images: torch.Tensor,
    teacher_img_size: int,
) -> list[torch.Tensor]:
    """Run teacher encoder and return hooked feature maps."""

    extractor.clear()
    teacher_input = prepare_teacher_input(images, teacher_img_size)
    token_features = teacher.patch_embed(teacher_input)
    if hasattr(teacher, "pos_embed"):
        token_features = token_features + teacher.pos_embed[:, 1:, :]
    teacher.fwd_encoder(token_features)
    return [teacher_tokens_to_feature_map(feat) for feat in extractor.ordered_features()]


def select_student_skip_features(student_features: list[torch.Tensor], count: int) -> list[torch.Tensor]:
    """Select Swin-UNet encoder features and convert ``BHWC`` to ``BCHW``.

    ``SwinUnet.forward(..., return_features=True)`` returns the four encoder
    stage outputs in shallow-to-deep order.  The distillation configs map
    teacher blocks `[2, 5, 8, 11]` to these four stages.
    """

    selected = []
    for feat in student_features[:count]:
        selected.append(feat.permute(0, 3, 1, 2).contiguous())
    return selected

