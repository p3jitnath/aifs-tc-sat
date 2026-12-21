"""Losses that retain local structure while scoring the same analysis cells.

Subich et al. (ICML 2025, https://proceedings.mlr.press/v267/subich25a.html)
separate amplitude and coherence in adjusted MSE. Here that adjustment applies
to cosine bands on a regional grid, or to masked Haar detail coefficients.
The latter is inspired by Chappell et al. (https://arxiv.org/abs/2610.37325),
who use a dual-tree complex transform. The gradient comparison adapts the
gradient-difference objective of Mathieu et al. (https://arxiv.org/abs/1511.05440).
"""

import math

import torch
from torch import nn


def _adjustment(power, reference, product):
    """Compute adjusted MSE minus MSE in each frequency or orientation band."""
    # Adding the same tiny constant coefficient to both vectors keeps zero
    # power and constant fields differentiable, including under a sparse mask.
    eps = 1.0e-6
    norm = ((power + eps) * (reference + eps)).sqrt()
    distance = (1 - (product + eps) / norm).clamp(0, 2)
    return 2 * (torch.maximum(power, reference) + eps - norm).clamp_min(0) * distance


def _haar(x):
    """Return block averages and three directional details of a two-by-two stencil."""
    nw, ne = x[..., ::2, ::2], x[..., ::2, 1::2]
    sw, se = x[..., 1::2, ::2], x[..., 1::2, 1::2]
    top, bottom = nw + ne, sw + se
    left, right = nw - ne, sw - se
    return (top + bottom) / 4, torch.stack(
        [top - bottom, left + right, left - right], dim=-3
    ) / 4


def wavelet_penalty(prediction, truth, mask, levels=3):
    """Measure excess smoothing through directional Haar details.

    Parameters
    ----------
    prediction, truth : torch.Tensor
        Comparable fields in training-error units, shaped (batch, channels, y, x).
    mask : torch.Tensor
        Shared valid analysis cells, shaped (batch, 1, y, x).
    levels : int, optional
        Number of dyadic scales. Spatial dimensions must be divisible by 2**levels.

    Returns
    -------
    torch.Tensor
        Additional cost per example and channel. Only fully covered wavelet
        stencils contribute, so coverage edges cannot become training targets.
    """
    valid = mask
    cost = 0
    for level in range(levels):
        prediction, a = _haar(prediction)
        truth, b = _haar(truth)
        valid = valid.unfold(-2, 2, 2).unfold(-2, 2, 2).all((-1, -2))
        support = valid.unsqueeze(-3)
        power = (a.square() * support).sum((-1, -2))
        reference = (b.square() * support).sum((-1, -2))
        product = (a * b * support).sum((-1, -2))
        cost = cost + 4 ** (level + 1) * _adjustment(power, reference, product).sum(-1)
    return cost / mask.sum((-1, -2)).clamp_min(1)


def gradient_penalty(prediction, truth, mask):
    """Penalise errors in the magnitude of neighbouring pixel differences.

    Parameters
    ----------
    prediction, truth : torch.Tensor
        Forecast and verifying fields in training-error units.
    mask : torch.Tensor
        Boolean analysis support shared by the forecast and target.

    Returns
    -------
    torch.Tensor
        Mean squared gradient-magnitude error per example and field.
    """
    cost = 0
    count = 0
    for axis in (-1, -2):
        edge = mask.unfold(axis, 2, 1).all(-1)
        delta = prediction.diff(dim=axis).abs() - truth.diff(dim=axis).abs()
        cost = cost + (delta.square() * edge).sum((-1, -2))
        count = count + edge.sum((-1, -2))
    return cost / count.clamp_min(1)


def extremes(fields, mask, count=8):
    """Return strongest near-surface winds and lowest sea-level pressures.

    Parameters
    ----------
    fields : torch.Tensor
        Physical fields in the order of the AIFS export.
    mask : torch.Tensor
        Common valid grid cells, shape (batch, 1, y, x).
    count : int, optional
        Number of upper order statistics for each quantity.

    Returns
    -------
    torch.Tensor
        Wind speed in m/s and negated pressure in hPa sorted strongest first.
        Empty ranks are zero for both prediction and target.
    """
    wind = torch.linalg.vector_norm(fields[:, 20:22], dim=1)
    variables = torch.stack([wind, -fields[:, 22] / 100], dim=1)
    ranked = variables.masked_fill(~mask, -torch.inf).flatten(2).topk(count).values
    return ranked.masked_fill(~ranked.isfinite(), 0)


class FieldLoss(nn.Module):
    """Combine normalised pixel error, a structural term and an optional tail loss.

    Parameters
    ----------
    scales : torch.Tensor
        Fitting-period raw RMS error for each physical variable.
    objective : str, optional
        One of mse, gradient, cosine or wavelet.
    detail : float, optional
        Weight of the additional gradient or adjusted-MSE term.
    tail : float, optional
        Weight of the matched upper wind and lower pressure order statistics.
    side : int, optional
        Forecast width and height for the regional cosine transform.
    """

    def __init__(self, scales, objective="mse", detail=0.0, tail=0.0, side=32):
        """Construct an orthonormal cosine basis with radial spectral bands."""
        super().__init__()
        if objective not in ("mse", "gradient", "cosine", "wavelet"):
            raise ValueError("Unknown spatial objective")
        if min(detail, tail) < 0:
            raise ValueError("Loss weights must be nonnegative")
        self.objective = objective
        self.detail = detail
        self.tail = tail
        self.register_buffer("scales", scales.reshape(1, -1, 1, 1))
        if objective == "cosine":
            axis = torch.arange(side, dtype=torch.float64)
            basis = torch.cos(math.pi / side * axis[:, None] * (axis[None] + 0.5))
            basis[0] /= math.sqrt(2)
            self.register_buffer("basis", (basis * math.sqrt(2 / side)).float())
            radius = torch.hypot(axis[None], axis[:, None]).round().long()
            self.register_buffer("bins", torch.nn.functional.one_hot(radius.flatten()).float())

    def _cosine(self, forecast, analysis, mask):
        """Apply spectral AMSE to masked demeaned maps, avoiding periodic seams."""
        support = mask.sum((-1, -2)).clamp_min(1)

        def transform(values):
            """Separate spatial means from structure on the same common area."""
            mean = (values * mask).sum((-1, -2)) / support
            field = (values - mean[..., None, None]) * mask
            return (self.basis @ field @ self.basis.T).flatten(-2)

        a, b = transform(forecast), transform(analysis)
        penalty = _adjustment(
            a.square() @ self.bins, b.square() @ self.bins, (a * b) @ self.bins
        )
        return penalty.sum(-1) / support

    def forward(self, fields, truth, mask):
        """Calculate the paired loss on physical fields.

        Parameters
        ----------
        fields, truth : torch.Tensor
            Physical forecast and analysis, each shaped (batch, 28, y, x).
        mask : torch.Tensor
            Boolean analysis support with one channel per example.

        Returns
        -------
        torch.Tensor
            One loss per example, before any storm or forecast weighting.
        """
        x = fields.masked_fill(~mask, 0)
        y = truth.masked_fill(~mask, 0)
        support = mask.sum((-1, -2)).clamp_min(1)
        loss = ((x - y) / self.scales).square().sum((-1, -2)) / support
        if self.detail and self.objective != "mse":
            function = dict(
                gradient=gradient_penalty, cosine=self._cosine, wavelet=wavelet_penalty
            )[self.objective]
            loss = loss + self.detail * function(x / self.scales, y / self.scales, mask)
        value = loss.mean(1)
        if self.tail:
            diff = extremes(x, mask) - extremes(y, mask)
            value = value + self.tail * torch.nn.functional.smooth_l1_loss(
                diff, torch.zeros_like(diff), reduction="none"
            ).mean((1, 2))
        return value
