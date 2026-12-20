"""Rotate physical vectors, operational quadrants and scalar image channels together."""

from __future__ import annotations

import numpy as np
import torch

WINDS = (0, 5, 10, 15, 20)


def _transform(turns, mean, scale, pairs, permutations, device):
    """Express a signed permutation in each channel's own normalized units."""
    source = np.arange(len(scale))
    sign = np.ones_like(scale)
    for first in pairs:
        if turns % 2:
            source[first : first + 2] = [first + 1, first]
        sign[first : first + 2] = ((1, 1), (-1, 1), (-1, -1), (1, -1))[turns]
    for first, n in permutations:
        source[first : first + n] = np.roll(np.arange(first, first + n), -turns)
    gain = sign * scale[source] / scale
    offset = (sign * mean[source] - mean) / scale
    return tuple(torch.as_tensor(a, device=device) for a in (source, gain, offset))


def _image(values, params, turns):
    """Apply quarter turns in a coordinate system with latitude increasing northwards."""
    index, gain, bias = params
    rotated = torch.rot90(values, turns, (-1, -2))[:, index]
    return (
        rotated * gain.to(values.dtype)[:, None, None] + bias.to(values.dtype)[:, None, None]
    )


class Rotation:
    """Map forecasts to rotated coordinates and residuals back to geographic coordinates.

    Parameters
    ----------
    tiles : ForecastTiles
        Forecast-only statistics and feature widths.
    families : tuple of str
        Ordered spatial predictor groups.
    channels, features : int
        Total spatial and scalar dimensions, including the observation planes.
    """

    def __init__(self, tiles, families, channels, features):
        """Build fixed signed permutations and affine transforms for each orientation."""
        device = tiles.device
        scales = tiles.scales.flatten().cpu().numpy()
        means = np.zeros(channels, np.float32)
        std = np.ones(channels, np.float32)
        pairs = []
        begin = 0
        for name in families:
            width = tiles.planes[name].shape[1]
            if name == "state":
                means[begin : begin + width], std[begin : begin + width] = (
                    value.flatten().cpu().numpy() for value in tiles.stats["grid"]
                )
                vector = (*WINDS, 32, 37, 42, 49)
            elif name == "position":
                vector = (0, 3)
            else:
                vector = WINDS
                std[begin : begin + 28] = scales
                if name == "texture":
                    vector = (*WINDS, *(28 + i for i in WINDS))
                    std[begin + 28 : begin + 56] = scales
            pairs.extend(begin + i for i in vector)
            begin += width
        # The sole vector among the observation images is the CARQ vortex wind.
        pairs.append(begin + 1)
        shift = np.zeros(features, np.float32)
        spread = np.ones(features, np.float32)
        for target, value in zip((shift, spread), tiles.stats["context"], strict=True):
            target[8:10] = value.flatten()[8:10].cpu().numpy()
        start = tiles.context.shape[1]
        movement = [8, *[start + i for i in (0, 2, 23, 25, 31, 35, 39, 43)]]
        groups = [(start + i, 4) for i in (11, 15, 19)]
        self.images = {}
        self.context = {}
        self.wind = {}
        for k in (1, 2, 3):
            self.images[k] = _transform(k, means, std, pairs, [], device)
            self.context[k] = _transform(k, shift, spread, movement, groups, device)
            self.wind[k] = _transform(k, np.zeros_like(scales), scales, WINDS, [], device)

    def augment(self, planes, context, stencils, k):
        """Rotate a batch in quarter turns, preserving physical component directions.

        Parameters
        ----------
        planes, context : torch.Tensor
            Model images and issue vectors in geographic coordinates.
        stencils : torch.Tensor or None
            Normalized east and north derivatives and local smoothing operators.
        k : int
            One, two or three quarter turns from east towards north.

        Returns
        -------
        tuple
            Rotated images, context and finite differences.
        """
        images = _image(planes, self.images[k], k)
        index, gain, offset = self.context[k]
        meta = context[:, index] * gain + offset
        if k % 2:
            # Availability flags follow the corresponding raw motion components.
            meta[:, 25:27] = context[:, [26, 25]]
        if stencils is not None:
            rotated = _image(stencils.flatten(0, 1), self.wind[k], k).unflatten(0, (-1, 4))
            east, north = rotated[:, 0], rotated[:, 1]
            du, dv = ((-north, east), (-east, -north), (north, -east))[k - 1]
            stencils = torch.stack((du, dv, rotated[:, 2], rotated[:, 3]), 1)
        return images, meta, stencils

    def sequence(self, fields, k):
        """Rotate a sequence of AIFS state planes from one forecast issue.

        Parameters
        ----------
        fields : torch.Tensor
            Five normalized co-moving states for each storm.
        k : int
            Quarter turns from east to north.

        Returns
        -------
        torch.Tensor
            The same physical state in the rotated reference frame.
        """
        # Path experiments always start the feature list with the 57 raw state planes.
        params = tuple(item[:57] for item in self.images[k])
        value = _image(fields.flatten(0, 1), params, k).unflatten(0, (-1, 5))
        value[:, 0, 47:] = 0
        return value

    def restore(self, correction, k):
        """Return the predicted increments to geographic coordinates.

        Parameters
        ----------
        correction : torch.Tensor
            Model output in the rotated frame and normalized error units.
        k : int
            Number of quarter turns used in the forward transform.

        Returns
        -------
        torch.Tensor
            Increments in the original AIFS grid and units of training error.
        """
        return _image(correction, self.wind[4 - k], 4 - k)
