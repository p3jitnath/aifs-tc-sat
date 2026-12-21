"""Transport forecast structure and learn local changes in strength and shape."""

import torch
from torch import nn
from torch.nn import functional as F

from ..spatial.rotation import WINDS

# A common displacement couples neighbouring variables at each pressure level.
# The last two channels, column water and vertical motion, use 700 and 500 hPa.
LEVELS = (0,) * 5 + (1,) * 5 + (2,) * 5 + (3,) * 5 + (4,) * 6 + (1, 2)
OUTPUT_PAIRS = (*WINDS, 28, 30, 32, 34, 36)


def orientations(channels, pairs, device):
    """Construct four signed channel permutations for east and north vectors.

    Parameters
    ----------
    channels : int
        Total number of planes.
    pairs : tuple of int
        First component indices of two-channel horizontal vectors.
    device : torch.device or str
        Device on which to store the indices.

    Returns
    -------
    list
        One index and sign vector per torch.rot90 orientation. Grid rows
        increase northwards, so a quarter turn maps (u, v) to (v, -u).
    """
    mappings = []
    for k, signs in enumerate(((1, 1), (1, -1), (-1, -1), (-1, 1))):
        order = list(range(channels))
        gain = [1.0] * channels
        for j in pairs:
            if k % 2:
                order[j : j + 2] = [j + 1, j]
            gain[j : j + 2] = signs
        mappings.append(
            (
                torch.tensor(order, device=device),
                torch.tensor(gain, device=device)[None, :, None, None],
            )
        )
    return mappings


def rotate(values, k, mappings):
    """Turn the map and its physical vectors together.

    Parameters
    ----------
    values : torch.Tensor
        Scalar and paired vector planes.
    k : int
        Number of quarter turns.
    mappings : list
        Signed permutations from orientations.

    Returns
    -------
    torch.Tensor
        Rotated batch with the same channel ordering.
    """
    if k % 4 == 0:
        return values
    order, gain = mappings[k % 4]
    return torch.rot90(values, k, (-2, -1))[:, order] * gain.to(values.dtype)


class _Block(nn.Module):
    """Residual convolution with a dilated spatial stencil."""

    def __init__(self, width, dilation, dropout):
        """Keep the spatial resolution of the original forecast."""
        super().__init__()
        self.layers = nn.Sequential(
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(width),
            nn.SiLU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(width, width, 1, bias=False),
        )

    def forward(self, values):
        """Add a learned local correction to the input features."""
        return values + self.layers(values)


class Adaptor(nn.Module):
    """Estimate spatial displacements, residual fields and fine-scale gains.

    Parameters
    ----------
    channels : int
        Width of the paired predictor tensor.
    width : int, optional
        Hidden channels in each convolutional block.
    depth : int, optional
        Number of residual blocks.
    dropout : float, optional
        Fraction of hidden feature maps dropped during fitting.
    reconstruct_at : int, optional
        One-based block at which to learn the observation-time error.
        This extra projection is discarded after training.
    """

    def __init__(self, channels, width=64, depth=5, dropout=0.20, reconstruct_at=None):
        """Initialise the final projection at zero for an identity forecast."""
        super().__init__()
        dilations = (1, 2, 3, 1, 2, 1)
        self.encoder = nn.Conv2d(channels, width, 1, bias=False)
        self.blocks = nn.Sequential(
            *[_Block(width, dilations[i % len(dilations)], dropout) for i in range(depth)]
        )
        self.head = nn.Sequential(nn.BatchNorm2d(width), nn.SiLU(), nn.Conv2d(width, 64, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.reconstruct_at = reconstruct_at
        self.auxiliary = None
        if reconstruct_at is not None:
            if not 1 <= reconstruct_at <= depth:
                raise ValueError("Reconstruction requires a valid residual block")
            self.auxiliary = nn.Sequential(
                nn.BatchNorm2d(width), nn.SiLU(), nn.Conv2d(width, 32, 1)
            )
            nn.init.zeros_(self.auxiliary[-1].weight)
            nn.init.zeros_(self.auxiliary[-1].bias)

    def forward(self, values):
        """Predict transport and intensity coefficients on the forecast grid.

        Parameters
        ----------
        values : torch.Tensor
            Rotated feature tensor in image coordinates.

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Residuals, displacements, motion weights and detail gains.
            Training may also return a projection of the earlier forecast
            error. Projection widths use multiples of eight for mixed precision.
        """
        hidden = self.encoder(values)
        if self.auxiliary is None or not self.training:
            return self.head(self.blocks(hidden)).float()
        for index, block in enumerate(self.blocks, start=1):
            hidden = block(hidden)
            if index == self.reconstruct_at:
                earlier = self.auxiliary(hidden).float()
        return self.head(hidden).float(), earlier


def _smooth(field, width):
    """Exclude padding when smoothing displacements or estimating detail."""
    return F.avg_pool2d(field, width, 1, width // 2, count_include_pad=False)


def transport(field, displacement):
    """Sample the upstream field with a separate displacement at each level.

    Parameters
    ----------
    field : torch.Tensor
        Mean-centred maps in normalized units, shaped (batch, 28, y, x).
    displacement : torch.Tensor
        Eastward and northward motion in cells, shaped (batch, 5, 2, y, x).

    Returns
    -------
    torch.Tensor
        Shifted maps. Values at the boundary continue to the edge of the crop.
    """
    height, width = field.shape[-2:]
    axis_y = torch.arange(height, device=field.device) - (height - 1) / 2
    axis_x = torch.arange(width, device=field.device) - (width - 1) / 2
    x, y = torch.meshgrid(axis_x, axis_y, indexing="xy")
    source = torch.stack(
        [
            (x - displacement[:, :, 0]) * (2 / (width - 1)),
            (y - displacement[:, :, 1]) * (2 / (height - 1)),
        ],
        dim=-1,
    )
    locations = source[:, LEVELS].flatten(0, 1)
    return F.grid_sample(
        field.reshape(-1, 1, height, width),
        locations,
        align_corners=True,
        padding_mode="border",
    ).view_as(field)


def correction(coefficients, updates, reference, detail):
    """Combine displacement of existing structures with local field changes.

    Parameters
    ----------
    coefficients : torch.Tensor
        Network output after rotation to geographic coordinates.
    updates : torch.Tensor
        Unrotated predictor maps with potentially masked observation blocks.
    reference, detail : torch.Tensor
        Mean-centred control and raw high-frequency component, both expressed
        in training-error units with a shared scale for each wind pair.

    Returns
    -------
    torch.Tensor
        Normalized corrections to all 28 variables.
    """
    batch, _, height, width = coefficients.shape
    motion = updates[:, :16, 0, 0].float().reshape(batch, 8, 2)[:, [0, 1, 2, 4]]
    offsets = coefficients[:, 28:38].reshape(batch, 5, 2, height, width)
    weights = coefficients[:, 38:58].reshape(batch, 5, 4, height, width)
    shift = torch.einsum("bgvhw,bvd->bgdhw", weights, motion)
    movement = 0.6 * offsets + 0.4 * shift
    smooth = _smooth(movement.flatten(1, 2), 7).view_as(movement)
    advected = transport(reference, smooth.clamp(-5, 5)) - reference
    gain = coefficients[:, 58:63][:, LEVELS]
    return 0.22 * coefficients[:, :28] + advected.clamp(-8, 8) + 0.4 * gain * detail


class Geometry:
    """Hold shared forecast inputs for the two observation conditions.

    Parameters
    ----------
    raw, control : torch.Tensor
        Original and AIFS-only forecasts in physical units.
    scales : torch.Tensor
        Training RMS error per output field.
    predictors : Predictors
        Observation and forecast planes prepared by features.build.
    """

    def __init__(self, raw, control, scales, predictors):
        """Fix all forecast geometry before enabling any updated measurement."""
        self.scale = scales.reshape(1, 28, 1, 1).clone()
        for j in WINDS:
            self.scale[:, j : j + 2] = self.scale[:, j : j + 2].mean()
        self.reference = (control - control.mean((2, 3), keepdim=True)) / self.scale
        self.detail = ((raw - _smooth(raw, 3)) / self.scale).bfloat16()
        self.maps = predictors.maps
        self.boundary = predictors.boundary
        self.inputs = orientations(self.maps.size(1), predictors.vectors, raw.device)
        self.outputs = orientations(64, OUTPUT_PAIRS, raw.device)
        self.intermediate = orientations(32, WINDS, raw.device)

    def predict(self, model, indices, k, fixes=1.0, satellite=1.0):
        """Compute an increment with independently switchable observation streams.

        Parameters
        ----------
        model : Adaptor
            The same network for held and updated observations.
        indices : torch.Tensor
            Batch indices in forecast order.
        k : int
            Quarter turns for augmentation or prediction averaging.
        fixes, satellite : float or torch.Tensor, optional
            Scalar or one binary mask per example, shaped (batch, 1, 1, 1).

        Returns
        -------
        torch.Tensor or tuple of torch.Tensor
            Physical increments and, during supervised reconstruction only,
            estimated errors in fitting RMS units on the intermediate grid.
        """
        values = self.maps.index_select(0, indices)
        values[:, :32] *= fixes
        values[:, 32 : self.boundary] *= satellite
        inputs = rotate(values, k, self.inputs).contiguous(memory_format=torch.channels_last)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=values.is_cuda):
            outputs = model(inputs if values.is_cuda else inputs.float())
        earlier = None
        if isinstance(outputs, tuple):
            outputs, auxiliary = outputs
            earlier = rotate(auxiliary, -k, self.intermediate)[:, :28] * 0.35
        estimate = rotate(outputs, -k, self.outputs)
        increment = correction(estimate, values, self.reference[indices], self.detail[indices])
        if earlier is not None:
            return increment * self.scale, earlier
        return increment * self.scale
