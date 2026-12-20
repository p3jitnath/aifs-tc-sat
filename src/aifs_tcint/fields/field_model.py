"""Conditional displacement and spatial residuals for AIFS cyclone forecasts."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .field_data import CHANNELS, OUTPUTS


def translate(fields: torch.Tensor, displacement: torch.Tensor) -> torch.Tensor:
    """Translate all channels by the same continuous horizontal displacement.

    Parameters
    ----------
    fields : torch.Tensor
        Forecasts in native units, shape (batch, channel, height, width).
    displacement : torch.Tensor
        Eastward and northward shifts in cells, shape (batch, 2).

    Returns
    -------
    torch.Tensor
        Shifted forecast on the original grid, with border replication.
    """
    h, w = fields.shape[-2:]
    x, y = (torch.linspace(-1, 1, n, device=fields.device) for n in (w, h))
    grid = torch.stack(torch.meshgrid(x, y, indexing="xy"), -1)
    coords = grid - displacement[:, None, None, :] / fields.new_tensor(
        [(w - 1) / 2, (h - 1) / 2]
    )
    return F.grid_sample(
        fields, coords, mode="bilinear", padding_mode="border", align_corners=True
    )


def _conv(inputs: int, outputs: int, stride: int = 1) -> nn.Sequential:
    """Apply a spatial filter with batch normalization and a smooth activation."""
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.SiLU(),
    )


class FieldAdapter(nn.Module):
    """Predict a storm displacement, channel updates and intensity diagnostics.

    Parameters
    ----------
    features : int
        Size of the normalized causal context, including missingness flags.
    transport : bool
        Permit learned translation before adding spatial residuals.
    ordered : bool, optional
        Return six extra spacings for the wind-change distribution.
    multiscale : bool, optional
        Learn separate local weights for two scales of spatial variation.
    """

    def __init__(
        self,
        features: int,
        transport: bool = True,
        ordered: bool = False,
        multiscale: bool = False,
    ):
        """Initialize the correction layers at the identity forecast."""
        super().__init__()
        self.transport = transport
        self.multiscale = multiscale
        self.register_buffer("center", torch.zeros(1, len(CHANNELS), 1, 1))
        self.register_buffer("scale", torch.ones_like(self.center))
        self.register_buffer("errors", torch.ones(1, len(OUTPUTS), 1, 1))
        coord = torch.linspace(-1, 1, 32)
        x, y = torch.meshgrid(coord, coord, indexing="xy")
        self.register_buffer("grid", torch.stack([x, y, (x * x + y * y).sqrt()])[None])
        extra = 2 * len(OUTPUTS) if multiscale else 0
        self.encode = (
            nn.Sequential(_conv(2 * len(CHANNELS) + 3 + extra, 48), _conv(48, 32))
            if multiscale
            else nn.Sequential(_conv(2 * len(CHANNELS) + 3, 32), _conv(32, 32))
        )
        self.spatial = nn.Sequential(
            _conv(32, 48, 2), _conv(48, 64, 2), _conv(64, 64, 2), nn.AvgPool2d(2), nn.Flatten()
        )
        self.tabular = nn.Sequential(
            nn.Linear(features, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.18),
            nn.Linear(96, 64),
            nn.SiLU(),
        )
        self.joint = nn.Sequential(
            nn.Linear(320, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 96),
            nn.SiLU(),
        )
        self.shift = nn.Linear(96, 2)
        self.mixing = nn.Parameter(torch.zeros(1, len(OUTPUTS), 1, 1))
        self.condition = nn.Linear(96, 64)
        self.update = nn.Sequential(
            _conv(32, 32), _conv(32, 32), nn.Conv2d(32, len(OUTPUTS) + extra, 1)
        )
        self.readout = nn.Sequential(
            nn.Linear(100, 64), nn.SiLU(), nn.Linear(64, 10 if ordered else 4)
        )
        for layer in (self.shift, self.update[-1], self.readout[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.readout[-1].bias.data[2] = -2.5

    def forward(
        self, raw: torch.Tensor, initial: torch.Tensor, context: torch.Tensor
    ) -> tuple:
        """Refine the spatial forecast and diagnose cyclone evolution.

        Parameters
        ----------
        raw, initial : torch.Tensor
            AIFS forecast and initialization, shape (batch, 29, 32, 32),
            each centered on its own tracker position.
        context : torch.Tensor
            Normalized issue-time observations and forecast summaries.

        Returns
        -------
        torch.Tensor
            Corrected 28-channel grid in original physical units.
        torch.Tensor
            Scaled wind and pressure residuals, RI logit and 24 h wind change.
        torch.Tensor
            Predicted eastward and northward displacements in grid cells.
        """
        standardized = (raw - self.center) / self.scale
        evolution = (raw - initial) / self.scale
        features = torch.cat(
            [standardized, evolution, self.grid.expand(len(raw), -1, -1, -1)], 1
        )
        if self.multiscale:
            anomaly = raw[:, : len(OUTPUTS)] - self.center[:, : len(OUTPUTS)]
            bands = [
                (F.avg_pool2d(anomaly, k, 1, k // 2, count_include_pad=False) - anomaly)
                / self.errors
                for k in (3, 7)
            ]
            features = torch.cat([features, *(band.clamp(-4, 4) for band in bands)], 1)
        local = self.encode(features.contiguous(memory_format=torch.channels_last))
        joint = self.joint(torch.cat([self.spatial(local), self.tabular(context)], 1))
        shift = 4 * torch.tanh(self.shift(joint).float() / 4)
        gain, bias = self.condition(joint).chunk(2, dim=1)
        modulated = local * (1 + gain[:, :, None, None]) + bias[:, :, None, None]
        residual = self.update(modulated).float()
        base = raw[:, : len(OUTPUTS)]
        if self.transport:
            # Interpolate anomalies to preserve precision for pressure and geopotential.
            anomaly = base - self.center[:, : len(OUTPUTS)]
            moved = translate(anomaly, shift) - anomaly
            base = base + self.mixing.sigmoid() * moved
        if self.multiscale:
            additive, fine, broad = residual.chunk(3, 1)
            residual = additive + torch.tanh(fine) * bands[0] + torch.tanh(broad) * bands[1]
        corrected = base + residual * self.errors
        wind = corrected[:, 20:22].square().sum(1).clamp_min(1e-6).sqrt()
        pressure = (corrected[:, 22] - 100000) / 1000
        extrema = torch.stack(
            [
                wind.amax((1, 2)) / 20,
                wind.mean((1, 2)) / 10,
                pressure.amin((1, 2)),
                pressure.mean((1, 2)),
            ],
            1,
        )
        return corrected, self.readout(torch.cat([joint, extrema], 1)).float(), shift
