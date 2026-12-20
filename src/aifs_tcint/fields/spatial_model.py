"""Multiscale convolutional correction of physical AIFS forecast fields."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConditionedBlock(nn.Module):
    """Residual spatial filters with context-dependent scaling and offset.

    Parameters
    ----------
    width : int
        Number of spatial channels, divisible by eight.
    context : int
        Width of the encoded storm and time representation.
    dropout : float
        Probability of dropping each hidden feature map.
    """

    def __init__(self, width: int, context: int, dropout: float):
        """Define two local filters and a storm-dependent affine transform."""
        super().__init__()
        self.first = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1)
        )
        self.norm = nn.GroupNorm(8, width, affine=False)
        self.affine = nn.Linear(context, 2 * width)
        self.second = nn.Sequential(
            nn.SiLU(), nn.Dropout2d(dropout), nn.Conv2d(width, width, 3, padding=1)
        )

    def forward(self, image: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Modulate the features of each forecast at a single resolution.

        Parameters
        ----------
        image : torch.Tensor
            Spatial features with shape (batch, width, height, longitude).
        context : torch.Tensor
            Encoded storm metadata, one vector per forecast.

        Returns
        -------
        torch.Tensor
            Spatial features with the same shape as the input.
        """
        scale, bias = self.affine(context).chunk(2, dim=1)
        hidden = self.norm(self.first(image))
        hidden = hidden * (1 + scale[:, :, None, None]) + bias[:, :, None, None]
        return image + self.second(hidden)


class SpatialUNet(nn.Module):
    """Predict normalized AIFS errors on three nested spatial resolutions.

    Parameters
    ----------
    channels : int
        Input forecast, gradient and history planes.
    context : int
        Number of causal scalar features.
    width : int, optional
        Channel count at full resolution.
    dropout : float, optional
        Probability of dropping hidden feature maps during training.
    depth : int, optional
        Number of residual blocks in the coarsest representation.
    """

    def __init__(
        self,
        channels: int,
        context: int,
        width: int = 64,
        dropout: float = 0.1,
        depth: int = 3,
    ):
        """Set up a shallow-to-deep hierarchy with direct full-resolution skips."""
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(context, 2 * width), nn.SiLU(), nn.Linear(2 * width, width), nn.SiLU()
        )
        self.stem = nn.Conv2d(channels, width, 1)
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.compress = nn.ModuleList()
        self.merge = nn.ModuleList()
        for index in range(2):
            size = width * (index + 1)
            self.down.append(ConditionedBlock(size, width, dropout))
            self.compress.append(nn.Conv2d(size, size + width, 4, 2, 1))
            self.merge.append(nn.Conv2d(2 * size + width, size, 1))
            self.up.append(ConditionedBlock(size, width, dropout))
        self.middle = nn.ModuleList(
            ConditionedBlock(3 * width, width, dropout) for _ in range(depth)
        )
        self.head = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, 28, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, planes: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        """Predict a full-resolution correction in training error units.

        Parameters
        ----------
        planes : torch.Tensor
            Four-dimensional batch of normalized spatial inputs.
        scalars : torch.Tensor
            Two-dimensional batch of storm, location and time inputs.

        Returns
        -------
        torch.Tensor
            Signed residuals for all 28 variables on the original grid.
        """
        context = self.encoder(scalars)
        state = self.stem(planes)
        skip = []
        for block, compress in zip(self.down, self.compress, strict=True):
            skip.append(block(state, context))
            state = compress(skip[-1])
        for block in self.middle:
            state = block(state, context)
        for level in (1, 0):
            fine = skip[level]
            coarse = F.interpolate(
                state, fine.shape[-2:], mode="bilinear", align_corners=False
            )
            state = self.merge[level](torch.cat([fine, coarse], dim=1))
            state = self.up[level](state, context)
        return self.head(state).float()
