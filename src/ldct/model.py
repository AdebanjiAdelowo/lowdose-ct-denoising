"""Residual image-domain CNN for denoising FBP images in HU."""

import torch
from torch import nn


class ResidualDenoiser(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.residual = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 1, 3, padding=1),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, hu: torch.Tensor) -> torch.Tensor:
        return hu + 100.0 * self.residual(hu / 100.0)
