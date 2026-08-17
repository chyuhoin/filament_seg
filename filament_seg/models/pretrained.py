"""Checkpoint loading helpers.

These helpers keep the transfer-learning rules out of training scripts.  The
Swin-MAE -> Swin-UNet case is intentionally permissive: only parameters that
exist in the target model and have matching shapes are loaded.  Decoder-only
MAE parameters, mask tokens, and incompatible tensors are skipped.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import torch
import torch.nn as nn


def load_checkpoint_state(checkpoint_path: str | Path) -> dict[str, torch.Tensor]:
    """Load a checkpoint and return its model state dict."""

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict):
        for key in ("model", "state_dict", "model_state_dict"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise TypeError(f"Unsupported checkpoint format: {type(checkpoint)!r}")


def load_matching_weights(model: nn.Module, checkpoint_path: str | Path, skip_keywords: tuple[str, ...] = ()) -> int:
    """Load matching parameters from a checkpoint into ``model``.

    Args:
        model: Target model.
        checkpoint_path: Checkpoint path.
        skip_keywords: Parameter names containing any of these strings are
            ignored before shape matching.

    Returns:
        Number of tensors copied into the target model.
    """

    checkpoint_state = load_checkpoint_state(checkpoint_path)
    model_state = model.state_dict()
    filtered = OrderedDict()

    for key, value in checkpoint_state.items():
        if any(skip in key for skip in skip_keywords):
            continue
        if key in model_state and model_state[key].shape == value.shape:
            filtered[key] = value

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(
        f"Loaded {len(filtered)} tensors from {checkpoint_path}; "
        f"missing={len(missing)}, unexpected={len(unexpected)}"
    )
    return len(filtered)


def load_swin_mae_into_swin_unet(model: nn.Module, checkpoint_path: str | Path) -> int:
    """Load encoder-compatible Swin-MAE weights into Swin-UNet."""

    return load_matching_weights(
        model,
        checkpoint_path,
        # skip_keywords=("mask_token", "decoder", "layers_up", "first_patch_expanding", "norm_up", "head"),
        skip_keywords=("mask_token", "decoder", "layers_up"),
    )


def freeze_swin_encoder_stages(model: nn.Module, num_stages: int) -> None:
    """Freeze the first ``num_stages`` encoder stages of a Swin-UNet model."""

    if num_stages <= 0:
        return
    if not hasattr(model, "layers"):
        raise AttributeError("Expected a Swin-style model with a 'layers' attribute")

    for stage in list(model.layers)[:num_stages]:
        for param in stage.parameters():
            param.requires_grad = False

