"""Additional U-Net style segmentation models.

The project keeps model implementations local so experiment JSON files can
switch architectures without pulling in a second training framework.  The
MambaUNet class follows the VSSM/Mamba-UNet encoder-decoder layout from the
local reference repository, but uses a dependency-free directional scan block
instead of the original CUDA selective-scan extension.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _match_spatial(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Resize ``x`` to the spatial shape of ``ref`` when skip sizes differ."""

    if x.shape[-2:] == ref.shape[-2:]:
        return x
    return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)


class ConvBNAct(nn.Sequential):
    """3x3 convolution followed by batch norm and ReLU."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class DoubleConv(nn.Sequential):
    """Two local convolution blocks used by U-Net style encoders."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            ConvBNAct(in_channels, out_channels),
            ConvBNAct(out_channels, out_channels),
        )


class DirectionalScan2D(nn.Module):
    """Lightweight four-direction scan mixer.

    The official Mamba-UNet VSS block scans flattened image tokens in four
    directions and combines the resulting state-space features.  This local
    block keeps that directional mixing idea while avoiding custom compiled
    selective-scan kernels: cumulative directional averages provide long-range
    context, and learnable per-channel weights decide how much each direction
    contributes.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.direction_logits = nn.Parameter(torch.zeros(4, channels))
        self.skip_scale = nn.Parameter(torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, channels, height, width = x.shape
        dtype = x.dtype
        device = x.device

        w_denom = torch.arange(1, width + 1, device=device, dtype=dtype).view(1, 1, 1, width)
        h_denom = torch.arange(1, height + 1, device=device, dtype=dtype).view(1, 1, height, 1)

        left = x.cumsum(dim=-1) / w_denom
        right = torch.flip(torch.flip(x, dims=[-1]).cumsum(dim=-1) / w_denom, dims=[-1])
        top = x.cumsum(dim=-2) / h_denom
        bottom = torch.flip(torch.flip(x, dims=[-2]).cumsum(dim=-2) / h_denom, dims=[-2])

        weights = self.direction_logits.softmax(dim=0).view(4, 1, channels, 1, 1)
        mixed = left * weights[0]
        mixed = mixed + right * weights[1]
        mixed = mixed + top * weights[2]
        mixed = mixed + bottom * weights[3]
        return mixed + x * self.skip_scale.view(1, channels, 1, 1)


class LMambaBlock2D(nn.Module):
    """Dependency-free visual Mamba style block for feature maps."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.BatchNorm2d(channels)
        self.in_proj = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.depthwise = nn.Conv2d(channels, channels, kernel_size=3, padding=1, groups=channels)
        self.scan = DirectionalScan2D(channels)
        self.out_proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.out_norm = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x, gate = self.in_proj(self.norm(x)).chunk(2, dim=1)
        x = F.silu(self.depthwise(x))
        x = self.scan(x) * F.silu(gate)
        x = self.out_norm(self.out_proj(x))
        return residual + x


class DecoderBlock(nn.Module):
    """Upsample, concatenate with a skip tensor, then refine."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.refine = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = _match_spatial(self.up(x), skip)
        return self.refine(torch.cat([x, skip], dim=1))


class LMambaUNet(nn.Module):
    """Mamba-UNet style encoder-decoder for binary filament segmentation."""

    def __init__(self, in_channels: int = 1, num_classes: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        widths = [base_channels * (2**i) for i in range(5)]
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc1 = DoubleConv(in_channels, widths[0])
        self.enc2 = DoubleConv(widths[0], widths[1])
        self.enc3 = nn.Sequential(DoubleConv(widths[1], widths[2]), LMambaBlock2D(widths[2]))
        self.enc4 = nn.Sequential(DoubleConv(widths[2], widths[3]), LMambaBlock2D(widths[3]))
        self.bottleneck = nn.Sequential(
            DoubleConv(widths[3], widths[4]),
            LMambaBlock2D(widths[4]),
            LMambaBlock2D(widths[4]),
        )

        self.dec4 = DecoderBlock(widths[4], widths[3], widths[3])
        self.dec3 = DecoderBlock(widths[3], widths[2], widths[2])
        self.dec2 = DecoderBlock(widths[2], widths[1], widths[1])
        self.dec1 = DecoderBlock(widths[1], widths[0], widths[0])
        self.head = nn.Conv2d(widths[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        return self.head(d1)


class AttentionGate(nn.Module):
    """Attention U-Net gate that filters encoder skip features."""

    def __init__(self, skip_channels: int, gate_channels: int, inter_channels: int) -> None:
        super().__init__()
        self.skip_proj = nn.Sequential(
            nn.Conv2d(skip_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.gate_proj = nn.Sequential(
            nn.Conv2d(gate_channels, inter_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_channels),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, skip: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        gate = _match_spatial(gate, skip)
        attention = self.psi(self.act(self.skip_proj(skip) + self.gate_proj(gate)))
        return skip * attention


class AttentionDecoderBlock(nn.Module):
    """Attention-gated U-Net decoder stage."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.attention = AttentionGate(skip_channels, out_channels, max(out_channels // 2, 1))
        self.refine = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = _match_spatial(self.up(x), skip)
        skip = self.attention(skip, x)
        return self.refine(torch.cat([x, skip], dim=1))


class AttentionUNet(nn.Module):
    """2D Attention U-Net adapted from the local Mamba-UNet reference."""

    def __init__(self, in_channels: int = 1, num_classes: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        widths = [base_channels * (2**i) for i in range(5)]
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc1 = DoubleConv(in_channels, widths[0])
        self.enc2 = DoubleConv(widths[0], widths[1])
        self.enc3 = DoubleConv(widths[1], widths[2])
        self.enc4 = DoubleConv(widths[2], widths[3])
        self.bottleneck = DoubleConv(widths[3], widths[4])

        self.dec4 = AttentionDecoderBlock(widths[4], widths[3], widths[3])
        self.dec3 = AttentionDecoderBlock(widths[3], widths[2], widths[2])
        self.dec2 = AttentionDecoderBlock(widths[2], widths[1], widths[1])
        self.dec1 = AttentionDecoderBlock(widths[1], widths[0], widths[0])
        self.head = nn.Conv2d(widths[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        return self.head(d1)


class LayerNorm2d(nn.Module):
    """LayerNorm over channels for NCHW tensors."""

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        return x.permute(0, 3, 1, 2).contiguous()


class ConvNeXtBlock(nn.Module):
    """ConvNeXt residual block with depthwise convolution and MLP mixing."""

    def __init__(self, channels: int, layer_scale_init: float = 1e-6) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.norm = nn.LayerNorm(channels, eps=1e-6)
        self.pointwise1 = nn.Linear(channels, channels * 4)
        self.act = nn.GELU()
        self.pointwise2 = nn.Linear(channels * 4, channels)
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.depthwise(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pointwise2(self.act(self.pointwise1(x)))
        x = x * self.gamma
        x = x.permute(0, 3, 1, 2).contiguous()
        return residual + x


class ConvNeXtStage(nn.Sequential):
    """Stack of ConvNeXt blocks."""

    def __init__(self, channels: int, depth: int = 2) -> None:
        super().__init__(*[ConvNeXtBlock(channels) for _ in range(depth)])


class ConvNeXtDecoderBlock(nn.Module):
    """ConvNeXt decoder stage with skip fusion."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.fuse = nn.Conv2d(out_channels + skip_channels, out_channels, kernel_size=1)
        self.blocks = ConvNeXtStage(out_channels, depth=2)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = _match_spatial(self.up(x), skip)
        x = self.fuse(torch.cat([x, skip], dim=1))
        return self.blocks(x)


class ConvNeXtUNet(nn.Module):
    """U-Net decoder paired with a compact ConvNeXt encoder."""

    def __init__(self, in_channels: int = 1, num_classes: int = 1, base_channels: int = 32) -> None:
        super().__init__()
        widths = [base_channels * (2**i) for i in range(5)]

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, widths[0], kernel_size=3, padding=1),
            LayerNorm2d(widths[0]),
        )
        self.enc1 = ConvNeXtStage(widths[0], depth=2)
        self.down1 = nn.Sequential(LayerNorm2d(widths[0]), nn.Conv2d(widths[0], widths[1], kernel_size=2, stride=2))
        self.enc2 = ConvNeXtStage(widths[1], depth=2)
        self.down2 = nn.Sequential(LayerNorm2d(widths[1]), nn.Conv2d(widths[1], widths[2], kernel_size=2, stride=2))
        self.enc3 = ConvNeXtStage(widths[2], depth=2)
        self.down3 = nn.Sequential(LayerNorm2d(widths[2]), nn.Conv2d(widths[2], widths[3], kernel_size=2, stride=2))
        self.enc4 = ConvNeXtStage(widths[3], depth=2)
        self.down4 = nn.Sequential(LayerNorm2d(widths[3]), nn.Conv2d(widths[3], widths[4], kernel_size=2, stride=2))
        self.bottleneck = ConvNeXtStage(widths[4], depth=2)

        self.dec4 = ConvNeXtDecoderBlock(widths[4], widths[3], widths[3])
        self.dec3 = ConvNeXtDecoderBlock(widths[3], widths[2], widths[2])
        self.dec2 = ConvNeXtDecoderBlock(widths[2], widths[1], widths[1])
        self.dec1 = ConvNeXtDecoderBlock(widths[1], widths[0], widths[0])
        self.norm = LayerNorm2d(widths[0])
        self.head = nn.Conv2d(widths[0], num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(self.stem(x))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        e4 = self.enc4(self.down3(e3))
        b = self.bottleneck(self.down4(e4))

        d4 = self.dec4(b, e4)
        d3 = self.dec3(d4, e3)
        d2 = self.dec2(d3, e2)
        d1 = self.dec1(d2, e1)
        return self.head(self.norm(d1))

