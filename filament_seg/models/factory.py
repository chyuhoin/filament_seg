"""Build segmentation models from experiment config."""

from __future__ import annotations

from typing import Any

from .advanced_unets import AttentionUNet, ConvNeXtUNet, LMambaUNet
from .baselines import DeepLabV3Small, SegFormerSmall, SegNet, UNet
from .pretrained import (
    freeze_swin_encoder_stages,
    load_mamba_restoration_weights,
    load_swin_mae_into_swin_unet,
)


def build_model(cfg) -> Any:
    """Create a model from ``cfg.model_name`` and optional model params.

    Supported names:

    - ``unet``;
    - ``segformer``;
    - ``deeplab``;
    - ``segnet``;
    - ``mamba_unet``;
    - ``attention_unet``;
    - ``convnext_unet``;
    - ``swin_unet``.

    The same Swin-UNet constructor is used for direct training, MAE fine-tuning,
    and distillation.  Transfer learning is controlled by ``cfg.pretrained_path``.
    """

    model_name = cfg.model_name.lower()
    in_channels = cfg.in_channels
    num_classes = cfg.num_classes
    base_channels = cfg.base_channels

    if model_name == "unet":
        return UNet(in_channels=in_channels, num_classes=num_classes, base_channels=base_channels)
    if model_name == "segformer":
        return SegFormerSmall(in_channels=in_channels, num_classes=num_classes)
    if model_name == "deeplab":
        return DeepLabV3Small(in_channels=in_channels, num_classes=num_classes, base_channels=base_channels)
    if model_name == "segnet":
        return SegNet(in_channels=in_channels, num_classes=num_classes, base_channels=base_channels)
    if model_name == "mamba_unet":
        model = LMambaUNet(
            in_channels=in_channels, num_classes=num_classes, base_channels=base_channels
        )
        if cfg.pretrained_path:
            load_mamba_restoration_weights(
                model, cfg.pretrained_path, scope=getattr(cfg, "pretrained_scope", None) or "encoder"
            )
        return model
    if model_name == "attention_unet":
        return AttentionUNet(in_channels=in_channels, num_classes=num_classes, base_channels=base_channels)
    if model_name == "convnext_unet":
        return ConvNeXtUNet(in_channels=in_channels, num_classes=num_classes, base_channels=base_channels)
    if model_name == "swin_unet":
        from .swin_unet import swin_unet

        model = swin_unet()
        if cfg.pretrained_path:
            load_swin_mae_into_swin_unet(model, cfg.pretrained_path)
        freeze_swin_encoder_stages(model, cfg.freeze_encoder_stages)
        return model

    raise ValueError(f"Unknown model_name: {cfg.model_name}")

