"""Edge-aware losses for corrupted-to-clean solar-image restoration."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RestorationLoss(nn.Module):
    """Combine image L1, Sobel-edge L1, and Laplacian L1 losses."""

    def __init__(
        self, l1_weight: float = 1.0, edge_weight: float = 0.5, laplacian_weight: float = 0.2
    ) -> None:
        super().__init__()
        self.l1_weight = float(l1_weight)
        self.edge_weight = float(edge_weight)
        self.laplacian_weight = float(laplacian_weight)

        sobel_x = torch.tensor(
            [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
        ) / 8.0
        sobel_y = sobel_x.t().contiguous()
        laplacian = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]) / 4.0
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))
        self.register_buffer("laplacian", laplacian.view(1, 1, 3, 3))

    @staticmethod
    def _depthwise_filter(image: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
        channels = image.shape[1]
        expanded = kernel.expand(channels, 1, 3, 3)
        return F.conv2d(image, expanded, padding=1, groups=channels)

    def component_losses(
        self, reconstruction: torch.Tensor, clean: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        raw_l1 = F.l1_loss(reconstruction, clean)
        recon_sobel_x = self._depthwise_filter(reconstruction, self.sobel_x)
        clean_sobel_x = self._depthwise_filter(clean, self.sobel_x)
        recon_sobel_y = self._depthwise_filter(reconstruction, self.sobel_y)
        clean_sobel_y = self._depthwise_filter(clean, self.sobel_y)
        raw_edge = 0.5 * (
            F.l1_loss(recon_sobel_x, clean_sobel_x)
            + F.l1_loss(recon_sobel_y, clean_sobel_y)
        )
        raw_laplacian = F.l1_loss(
            self._depthwise_filter(reconstruction, self.laplacian),
            self._depthwise_filter(clean, self.laplacian),
        )

        weighted_l1 = self.l1_weight * raw_l1
        weighted_edge = self.edge_weight * raw_edge
        weighted_laplacian = self.laplacian_weight * raw_laplacian
        total = weighted_l1 + weighted_edge + weighted_laplacian
        return {
            "total": total,
            "raw_l1": raw_l1,
            "raw_edge": raw_edge,
            "raw_laplacian": raw_laplacian,
            "weighted_l1": weighted_l1,
            "weighted_edge": weighted_edge,
            "weighted_laplacian": weighted_laplacian,
        }

    def forward(self, reconstruction: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
        return self.component_losses(reconstruction, clean)["total"]
