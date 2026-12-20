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
    operators : bool, optional
        Estimate local translation and smoothing coefficients per variable.
    """

    def __init__(
        self,
        channels: int,
        context: int,
        width: int = 64,
        dropout: float = 0.1,
        depth: int = 3,
        operators: bool = False,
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
        self.operators = operators
        output = 140 if operators else 28
        self.head = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv2d(width, output, 1)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self, planes: torch.Tensor, scalars: torch.Tensor, stencils: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Predict a full-resolution correction in training error units.

        Parameters
        ----------
        planes : torch.Tensor
            Four-dimensional batch of normalized spatial inputs.
        scalars : torch.Tensor
            Two-dimensional batch of storm, location and time inputs.
        stencils : torch.Tensor, optional
            Signed spatial differences in training error units. Required
            when the network uses adaptive spatial operators.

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
        output = self.head(state).float()
        if not self.operators:
            return output
        if stencils is None:
            raise ValueError("Local spatial differences are required")
        increment, coefficients = output[:, :28], output[:, 28:].unflatten(1, (4, 28))
        return increment + (coefficients.tanh() * stencils).sum(1)


def local_operators(fields: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Construct signed spatial corrections for small translations and smoothing.

    Parameters
    ----------
    fields : torch.Tensor
        Unmodified forecasts in batch, channel, latitude and longitude order.
    scales : torch.Tensor
        Fitting-period raw RMS errors in the physical units of the fields.

    Returns
    -------
    torch.Tensor
        Two centered horizontal differences and two mean-filter increments
        of shape (batch, 4, 28, latitude, longitude).
    """
    padded = F.pad(fields, (1, 1, 1, 1), mode="replicate")
    east = (padded[:, :, 1:-1, :-2] - padded[:, :, 1:-1, 2:]) * 0.5
    north = (padded[:, :, :-2, 1:-1] - padded[:, :, 2:, 1:-1]) * 0.5
    means = [
        F.avg_pool2d(fields, k, stride=1, padding=k // 2, count_include_pad=False) - fields
        for k in (3, 7)
    ]
    return torch.stack([east, north, *means], 1) / scales


class LocalFilter(nn.Module):
    """Predict local weather increments without normalizing across each storm.

    Parameters
    ----------
    channels, context : int
        Widths of the image and scalar inputs.
    width : int, optional
        Number of hidden filters.
    dropout : float, optional
        Probability of temporarily dropping a filter during fitting.
    depth : int, optional
        Number of pairs of spatial convolutions.
    operators : bool, optional
        Learn local adjustments of gradients and smoothing.
    """

    def __init__(
        self,
        channels: int,
        context: int,
        width: int = 64,
        dropout: float = 0.1,
        depth: int = 2,
        operators: bool = True,
    ):
        """Share a compact spatial filter over the entire forecast."""
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(channels, width, 1, bias=False), nn.BatchNorm2d(width)
        )
        self.scalar = nn.Sequential(
            nn.Linear(context, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.SiLU(),
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.SiLU(),
                nn.Dropout2d(dropout),
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
            )
            for _ in range(depth)
        )
        self.operators = operators
        self.head = nn.Sequential(nn.SiLU(), nn.Conv2d(width, 140 if operators else 28, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(
        self, planes: torch.Tensor, scalars: torch.Tensor, stencils: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Estimate field corrections using local spatial features and issue context.

        Parameters
        ----------
        planes, scalars : torch.Tensor
            Aligned images and context vectors for the same forecast rows.
        stencils : torch.Tensor, optional
            Finite differences and filter increments in normalized units.

        Returns
        -------
        torch.Tensor
            Signed increments for the 28 physical fields.
        """
        state = self._encode(planes, scalars)
        output = self.head(state).float()
        if not self.operators:
            return output
        if stencils is None:
            raise ValueError("Local spatial differences are required")
        return output[:, :28] + (output[:, 28:].unflatten(1, (4, 28)).tanh() * stencils).sum(1)

    def _encode(self, planes, scalars):
        """Fuse the issue context with each spatial location."""
        state = self.stem(planes) + self.scalar(scalars)[:, :, None, None]
        for block in self.blocks:
            state = state + block(state)
        return state


class VortexFilter(LocalFilter):
    """Combine local weather corrections with a coherent vortex displacement.

    Parameters
    ----------
    channels, context : int
        Number of spatial predictors and scalar context entries.
    width, depth : int, optional
        Filter width and number of convolutional blocks.
    dropout : float, optional
        Hidden channel dropout used while fitting.
    operators : bool, optional
        Spatial operators are required for coherent transport.
    """

    def __init__(
        self,
        channels: int,
        context: int,
        width: int = 64,
        dropout: float = 0.1,
        depth: int = 2,
        operators: bool = True,
    ):
        """Summarize the core and its azimuthal asymmetry for storm motion."""
        if not operators:
            raise ValueError("Vortex transport requires spatial operators")
        super().__init__(channels, context, width, dropout, depth, operators)
        self.head = nn.Sequential(nn.SiLU(), nn.Conv2d(width, 4 * 28, 1))
        self.pool = nn.Sequential(nn.Conv2d(width, 32, 1), nn.SiLU())
        self.shift = nn.Sequential(
            nn.Linear(context + 32 * 4, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, 2),
        )
        axis = torch.arange(32) - 15.5
        x, y = torch.meshgrid(axis, axis, indexing="xy")
        radius = x.square() + y.square()
        core = torch.exp(-radius / 40)
        kernel = torch.stack((torch.ones_like(core), core, x * core, y * core))
        self.register_buffer(
            "kernel", (kernel / kernel.abs().sum((1, 2), keepdim=True)).flatten(1)
        )
        for readout in (self.head[-1], self.shift[-1]):
            nn.init.zeros_(readout.weight)
            nn.init.zeros_(readout.bias)

    def forward(
        self, planes: torch.Tensor, scalars: torch.Tensor, stencils: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Adjust the displacement response locally for each state variable.

        Parameters
        ----------
        planes, scalars : torch.Tensor
            Predictor images and scalar issue features.
        stencils : torch.Tensor, optional
            East and north gradients, and two mean filter differences.

        Returns
        -------
        torch.Tensor
            Predicted signed increments on the original forecast grid.
        """
        return self._transport(self._encode(planes, scalars), scalars, stencils)

    def _transport(self, state, scalars, stencils):
        """Resolve a shared displacement with local physical responses."""
        if stencils is None:
            raise ValueError("Vortex transport requires spatial operators")
        summary = (self.pool(state).flatten(2) @ self.kernel.T).flatten(1)
        vector = self.shift(torch.cat([scalars, summary], 1)).float()
        movement = 2 * torch.tanh(vector / 2)
        gradient = (stencils[:, :2] * movement[:, :, None, None, None]).sum(1)
        residual, fine, broad, response = self.head(state).float().chunk(4, 1)
        return (
            residual
            + fine.tanh() * stencils[:, 2]
            + broad.tanh() * stencils[:, 3]
            + gradient * response.sigmoid()
        )


class PathFilter(VortexFilter):
    """Propagate an operational update along the forecast in six-hour steps.

    Parameters
    ----------
    channels, context : int
        Number of spatial predictors and scalar context entries.
    width, depth : int, optional
        Local filter width and number of convolutional blocks.
    dropout : float, optional
        Hidden channel dropout used while fitting.
    operators : bool, optional
        Spatial operators are required for coherent transport.
    """

    def __init__(
        self,
        channels: int,
        context: int,
        width: int = 64,
        dropout: float = 0.1,
        depth: int = 2,
        operators: bool = True,
    ):
        """Share the same convolutional gates between successive AIFS updates."""
        super().__init__(channels, context, width, dropout, depth, operators)
        latent = 32
        self.frame = nn.Sequential(
            nn.Conv2d(57, latent, 1, bias=False),
            nn.BatchNorm2d(latent),
            nn.SiLU(),
            nn.Conv2d(latent, latent, 3, padding=1),
        )
        self.obs = nn.Sequential(
            nn.Conv2d(34, latent, 3, padding=1, bias=False),
            nn.SiLU(),
            nn.Conv2d(latent, latent, 1, bias=False),
        )
        self.flow = nn.Conv2d(4 * latent, 2 * latent, 3, padding=1)
        self.output = nn.Sequential(nn.BatchNorm2d(latent), nn.Conv2d(latent, width, 1))

    def forward(
        self, planes: torch.Tensor, scalars: torch.Tensor, stencils: torch.Tensor, path: tuple
    ) -> torch.Tensor:
        """Recurrently update the state up to the requested AIFS forecast lead.

        Parameters
        ----------
        planes, scalars : torch.Tensor
            Predictor images and scalar issue features.
        stencils : torch.Tensor
            East and north gradients and two mean filter differences.
        path : tuple
            Five fields from one AIFS run, forecast step and fractional reissue step.

        Returns
        -------
        torch.Tensor
            Signed corrections in training error units.
        """
        fields, step, issue = path
        frames = self.frame(fields.flatten(0, 1)).unflatten(0, (-1, 5))
        observation = self.obs(planes[:, -34:])
        state = torch.zeros_like(frames[:, 0])
        for t in range(4):
            timing = (issue >= t) & (issue < t + 1)
            update = observation * timing[:, None, None, None]
            inputs = torch.cat(
                [frames[:, t], frames[:, t + 1] - frames[:, t], state, update], 1
            )
            gate, candidate = self.flow(inputs).chunk(2, 1)
            evolved = state + (candidate.tanh() - state) * gate.sigmoid()
            state = torch.where((step > t)[:, None, None, None], evolved, state)
        hidden = self._encode(planes, scalars) + self.output(state)
        return self._transport(hidden, scalars, stencils)


class RingFilter(VortexFilter):
    """Exchange information around the forecast center in concentric rings.

    Parameters
    ----------
    channels, context : int
        Image and context dimensions in the environmental crop layout.
    width, depth : int, optional
        Width and number of local convolutional blocks.
    dropout : float, optional
        Channel dropout during fitting.
    operators : bool, optional
        Use the local gradients for coherent vortex transport.
    """

    def __init__(
        self,
        channels: int,
        context: int,
        width: int = 64,
        dropout: float = 0.1,
        depth: int = 2,
        operators: bool = True,
    ):
        """Encode tangential wind and the azimuthal mean and first harmonic."""
        super().__init__(channels, context, width, dropout, depth, operators)
        if channels != 325:
            raise ValueError("Expected the environmental crop feature layout")
        # Raw winds and changes at the five verification levels, followed by
        # the CARQ vortex winds. Each first component is followed by north.
        east = [
            start + i
            for start in (0, 57, 85, 113, 147, 175, 204, 233, 262)
            for i in (0, 5, 10, 15, 20)
        ]
        self.register_buffer("east", torch.tensor([*east, 292]))
        self.register_buffer("radii", torch.arange(0.0, 26.0, 2.0))
        self.convert = nn.Conv2d(2 * len(self.east), width, 1)
        self.summary = nn.Conv2d(width, 16, 1)
        self.modulate = nn.Sequential(
            nn.Conv2d(48, width, 1, bias=False), nn.BatchNorm2d(width), nn.SiLU()
        )
        self.polar = nn.Conv2d(width, 10, 1)
        nn.init.zeros_(self.polar.weight)
        nn.init.zeros_(self.polar.bias)

    def _moments(self, planes, state, x, y):
        """Pool the hidden state over soft radial bins around the forecast center."""
        radius = planes[:, 143:144].float().flatten(2) * 16
        kernel = torch.exp(-0.5 * ((radius - self.radii[:, None]) / 1.4).square())
        weight = kernel / kernel.sum(-1, keepdim=True).clamp_min(1.0e-5)
        projection = kernel / kernel.sum(1, keepdim=True).clamp_min(1.0e-5)
        local = self.summary(state)
        values = torch.cat((local, local * x, local * y), 1).flatten(2)
        rings = values @ weight.transpose(1, 2)
        fields = (rings @ projection).unflatten(2, (32, 32))
        mean, cosine, sine = fields.chunk(3, 1)
        return self.modulate(
            torch.cat((mean, cosine * x + sine * y, sine * x - cosine * y), 1)
        )

    def forward(
        self, planes: torch.Tensor, scalars: torch.Tensor, stencils: torch.Tensor
    ) -> torch.Tensor:
        """Predict localized increments and radial and tangential wind changes.

        Parameters
        ----------
        planes, scalars : torch.Tensor
            Spatial inputs and issue-specific context.
        stencils : torch.Tensor
            Horizontal changes in training error units.

        Returns
        -------
        torch.Tensor
            Full-resolution corrections in geographic component order.
        """
        x, y = planes[:, 144:145], planes[:, 145:146]
        u, v = planes[:, self.east], planes[:, self.east + 1]
        projected = torch.cat([x * u + y * v, x * v - y * u], 1)
        state = (
            self.stem(planes)
            + self.convert(projected)
            + self.scalar(scalars)[:, :, None, None]
        )
        for i, block in enumerate(self.blocks):
            state = state + block(state)
            if i == 0:
                state = state + self._moments(planes, state, x, y)
        increments = self._transport(state, scalars, stencils)
        radial, tangent = self.polar(state).float().chunk(2, 1)
        east = self.east[:5]
        increments[:, east] += radial * x - tangent * y
        increments[:, east + 1] += radial * y + tangent * x
        return increments


class InnovationFilter(VortexFilter):
    """Condition the forecast response on a local observation innovation.

    Parameters
    ----------
    channels, context : int
        Input channels and scalar context dimensions.
    width, depth : int, optional
        Number of filters and local blocks.
    dropout : float, optional
        Training dropout for spatial features.
    operators : bool, optional
        Use local displacement and smoothing operators.
    """

    def __init__(
        self,
        channels: int,
        context: int,
        width: int = 96,
        dropout: float = 0.24,
        depth: int = 2,
        operators: bool = True,
    ):
        """Project each sensor and the issue-time background to common features."""
        super().__init__(channels, context, width, dropout, depth, operators)
        self.sensor = nn.ModuleList(
            nn.Conv2d(n, 8, 3, padding=1, bias=False) for n in (8, 8, 8, 8, 2)
        )
        self.background = nn.Sequential(
            nn.Conv2d(57, 48, 1), nn.SiLU(), nn.Conv2d(48, 40, 3, padding=1)
        )
        self.innovation = nn.Sequential(
            nn.Conv2d(40, 48, 1, bias=False),
            nn.SiLU(),
            nn.Conv2d(48, width, 3, padding=1, bias=False),
        )
        self.gain = nn.Conv2d(width, width, 1)
        self.spread = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=2, dilation=2, bias=False),
            nn.SiLU(),
            nn.Conv2d(width, width, 1, bias=False),
        )

    def _observed(self, planes, scalars, fields, issue):
        """Zero innovations wherever an eligible measurement is unavailable."""
        fix, geo, prior, pmw, radar = planes[:, -34:].split((8, 8, 8, 8, 2), 1)
        support = torch.stack(
            [
                scalars[:, 34 + 47, None, None].expand_as(fix[:, 0]),
                geo[:, 7],
                prior[:, 7],
                pmw[:, 1::2].mean(1),
                radar[:, 1],
            ],
            1,
        )
        source = (fix, geo, prior, pmw, radar)
        encoded = torch.cat(
            [layer(image) for layer, image in zip(self.sensor, source, strict=True)], 1
        )
        row = torch.arange(len(planes), device=planes.device)
        step = issue.long().clamp(0, 3)
        alpha = (issue - step).float().clamp(0, 1)[:, None, None, None]
        initial = torch.lerp(fields[row, step].float(), fields[row, step + 1].float(), alpha)
        expected = self.background(initial)
        residual = encoded - expected * support.repeat_interleave(8, dim=1)
        return self.innovation(residual)

    def forward(
        self, planes: torch.Tensor, scalars: torch.Tensor, stencils: torch.Tensor, path: tuple
    ) -> torch.Tensor:
        """Propagate local mismatches into the forecast through a learned gain.

        Parameters
        ----------
        planes, scalars : torch.Tensor
            Predictor images and issue features.
        stencils : torch.Tensor
            Original field gradients and local smoothing increments.
        path : tuple
            Co-moving AIFS states from one run, target step and issue step.

        Returns
        -------
        torch.Tensor
            Predicted normalized field increments.
        """
        fields, _, issue = path
        evidence = self._observed(planes, scalars, fields, issue)
        state = self.stem(planes) + self.scalar(scalars)[:, :, None, None]
        signal = evidence * self.gain(state).sigmoid()
        state = state + signal + self.spread(signal)
        for block in self.blocks:
            state = state + block(state)
        return self._transport(state, scalars, stencils)


ARCHITECTURES = {
    "multiscale": SpatialUNet,
    "local": LocalFilter,
    "vortex": VortexFilter,
    "path": PathFilter,
    "ring": RingFilter,
    "innovation": InnovationFilter,
}
