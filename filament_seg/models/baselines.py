"""Baseline segmentation models.

The baseline group is deliberately self-contained.  The old experiments used
custom local model code, so these implementations avoid hidden dependencies on
large external segmentation frameworks.  They are meant to provide clean,
repeatable references for:

- U-Net;
- SegNet;
- DeepLab-style encoder with ASPP;
- SegFormer-style transformer encoder with MLP decoder.

All models return raw logits of shape ``(B, 1, H, W)`` or a lower-resolution
logit map that the training loop upsamples to the mask size before computing
loss.  Keeping logits raw is important because ``BCEWithLogitsLoss`` expects
un-sigmoided predictions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    """Two 3x3 convolutions with batch norm and ReLU."""

    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Classic encoder-decoder U-Net for binary segmentation."""

    def __init__(self, in_channels: int = 1, num_classes: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        self.enc1 = _conv_block(in_channels, base_channels)
        self.enc2 = _conv_block(base_channels, base_channels * 2)
        self.enc3 = _conv_block(base_channels * 2, base_channels * 4)
        self.enc4 = _conv_block(base_channels * 4, base_channels * 8)
        self.bottleneck = _conv_block(base_channels * 8, base_channels * 16)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.up4 = nn.ConvTranspose2d(base_channels * 16, base_channels * 8, kernel_size=2, stride=2)
        self.dec4 = _conv_block(base_channels * 16, base_channels * 8)
        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4, kernel_size=2, stride=2)
        self.dec3 = _conv_block(base_channels * 8, base_channels * 4)
        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec2 = _conv_block(base_channels * 4, base_channels * 2)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec1 = _conv_block(base_channels * 2, base_channels)
        self.head = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, e4], dim=1))
        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, e3], dim=1))
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)


class SegNet(nn.Module):
    """SegNet-style encoder-decoder with pooling indices.

    SegNet differs from U-Net mainly by unpooling with saved max-pool indices
    rather than concatenating encoder features into the decoder.
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        self.enc1 = _conv_block(in_channels, base_channels)
        self.enc2 = _conv_block(base_channels, base_channels * 2)
        self.enc3 = _conv_block(base_channels * 2, base_channels * 4)
        self.enc4 = _conv_block(base_channels * 4, base_channels * 8)

        self.pool = nn.MaxPool2d(kernel_size=2, stride=2, return_indices=True)
        self.unpool = nn.MaxUnpool2d(kernel_size=2, stride=2)

        self.dec4 = _conv_block(base_channels * 8, base_channels * 4)
        self.dec3 = _conv_block(base_channels * 4, base_channels * 2)
        self.dec2 = _conv_block(base_channels * 2, base_channels)
        self.dec1 = _conv_block(base_channels, base_channels)
        self.head = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.enc1(x)
        size1 = x.size()
        x, idx1 = self.pool(x)

        x = self.enc2(x)
        size2 = x.size()
        x, idx2 = self.pool(x)

        x = self.enc3(x)
        size3 = x.size()
        x, idx3 = self.pool(x)

        x = self.enc4(x)
        size4 = x.size()
        x, idx4 = self.pool(x)

        x = self.unpool(x, idx4, output_size=size4)
        x = self.dec4(x)
        x = self.unpool(x, idx3, output_size=size3)
        x = self.dec3(x)
        x = self.unpool(x, idx2, output_size=size2)
        x = self.dec2(x)
        x = self.unpool(x, idx1, output_size=size1)
        x = self.dec1(x)
        return self.head(x)


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling used by DeepLab-style models."""

    def __init__(self, in_channels: int, out_channels: int, rates: tuple[int, ...] = (1, 6, 12, 18)) -> None:
        super().__init__()
        branches = []
        for rate in rates:
            kernel_size = 1 if rate == 1 else 3
            padding = 0 if rate == 1 else rate
            branches.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, dilation=rate, bias=False),
                    nn.BatchNorm2d(out_channels),
                    nn.ReLU(inplace=True),
                )
            )
        self.branches = nn.ModuleList(branches)
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * len(rates), out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.project(torch.cat([branch(x) for branch in self.branches], dim=1))


class DeepLabV3Small(nn.Module):
    """Compact DeepLabV3-like baseline with a local CNN encoder."""

    def __init__(self, in_channels: int = 1, num_classes: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        self.stem = _conv_block(in_channels, base_channels)
        self.layer1 = _conv_block(base_channels, base_channels * 2)
        self.layer2 = _conv_block(base_channels * 2, base_channels * 4)
        self.layer3 = nn.Sequential(
            nn.Conv2d(base_channels * 4, base_channels * 8, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels * 8, base_channels * 8, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool2d(2)
        self.aspp = ASPP(base_channels * 8, base_channels * 4)
        self.head = nn.Conv2d(base_channels * 4, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        x = self.stem(x)
        x = self.layer1(self.pool(x))
        x = self.layer2(self.pool(x))
        x = self.layer3(self.pool(x))
        x = self.aspp(x)
        x = self.head(x)
        return F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)


class OverlapPatchEmbed(nn.Module):
    """Overlapping patch embedding used by the compact SegFormer baseline."""

    def __init__(self, in_channels: int, embed_dim: int, kernel_size: int, stride: int, padding: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=kernel_size, stride=stride, padding=padding)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        h, w = x.shape[-2:]
        tokens = x.flatten(2).transpose(1, 2)
        tokens = self.norm(tokens)
        return tokens, h, w


class MixFFN(nn.Module):
    """Feed-forward block with depthwise convolution for local context."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1, groups=hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, _, _ = x.shape
        x = self.fc1(x)
        x = x.transpose(1, 2).reshape(b, -1, h, w)
        x = self.dwconv(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.act(x)
        return self.fc2(x)


class EfficientSelfAttention(nn.Module):
    """SegFormer-style attention with optional spatial reduction."""

    def __init__(self, dim: int, num_heads: int, sr_ratio: int = 1) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, dim * 2)
        self.sr_ratio = sr_ratio
        self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio) if sr_ratio > 1 else None
        self.norm = nn.LayerNorm(dim) if sr_ratio > 1 else nn.Identity()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, c = x.shape
        q = self.q(x).reshape(b, n, self.num_heads, c // self.num_heads).permute(0, 2, 1, 3)

        if self.sr is not None:
            reduced = x.transpose(1, 2).reshape(b, c, h, w)
            reduced = self.sr(reduced).flatten(2).transpose(1, 2)
            reduced = self.norm(reduced)
        else:
            reduced = x

        kv = self.kv(reduced).reshape(b, -1, 2, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(x)


class SegFormerBlock(nn.Module):
    """One encoder block in the compact SegFormer baseline."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: int = 4, sr_ratio: int = 1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EfficientSelfAttention(dim, num_heads=num_heads, sr_ratio=sr_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = MixFFN(dim, dim * mlp_ratio)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), h, w)
        x = x + self.ffn(self.norm2(x), h, w)
        return x


class SegFormerSmall(nn.Module):
    """Small SegFormer-style segmentation baseline.

    This is intentionally closer to the SegFormer idea than to an exact MiT
    checkpoint configuration.  It is a pure local model suitable for controlled
    baseline training on grayscale solar images.
    """

    def __init__(self, in_channels: int = 1, num_classes: int = 1, embed_dims: tuple[int, ...] = (32, 64, 160, 256)) -> None:
        super().__init__()
        self.patch_embeds = nn.ModuleList(
            [
                OverlapPatchEmbed(in_channels, embed_dims[0], kernel_size=7, stride=4, padding=3),
                OverlapPatchEmbed(embed_dims[0], embed_dims[1], kernel_size=3, stride=2, padding=1),
                OverlapPatchEmbed(embed_dims[1], embed_dims[2], kernel_size=3, stride=2, padding=1),
                OverlapPatchEmbed(embed_dims[2], embed_dims[3], kernel_size=3, stride=2, padding=1),
            ]
        )
        self.blocks = nn.ModuleList(
            [
                nn.ModuleList([SegFormerBlock(embed_dims[0], num_heads=1, sr_ratio=8)]),
                nn.ModuleList([SegFormerBlock(embed_dims[1], num_heads=2, sr_ratio=4)]),
                nn.ModuleList([SegFormerBlock(embed_dims[2], num_heads=5, sr_ratio=2)]),
                nn.ModuleList([SegFormerBlock(embed_dims[3], num_heads=8, sr_ratio=1)]),
            ]
        )
        decoder_dim = 128
        self.projections = nn.ModuleList([nn.Conv2d(dim, decoder_dim, kernel_size=1) for dim in embed_dims])
        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_dim * 4, decoder_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(decoder_dim),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(decoder_dim, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        features = []
        current = x

        for patch_embed, blocks in zip(self.patch_embeds, self.blocks):
            tokens, h, w = patch_embed(current)
            for block in blocks:
                tokens = block(tokens, h, w)
            current = tokens.transpose(1, 2).reshape(x.shape[0], -1, h, w)
            features.append(current)

        target_size = features[0].shape[-2:]
        projected = [
            F.interpolate(proj(feat), size=target_size, mode="bilinear", align_corners=False)
            for proj, feat in zip(self.projections, features)
        ]
        logits = self.head(self.fuse(torch.cat(projected, dim=1)))
        return F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)

