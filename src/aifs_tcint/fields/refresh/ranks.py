"""Estimate peak winds and pressure on the original forecast grid."""

import torch
from torch.nn import functional as F

from .losses import extremes


def _top(fields):
    """Use the entire predicted crop, irrespective of future verification coverage."""
    support = torch.ones_like(fields[:, :1], dtype=torch.bool)
    return extremes(fields, support).mean(2)


def _covariates(raw, initial):
    """Describe wind and pressure distributions before spatial correction."""
    speeds = [torch.linalg.vector_norm(raw[:, j : j + 2], dim=1) for j in (20, 0, 5, 10, 15)]
    upper = torch.stack([*speeds, -raw[:, 22] / 100], 1)
    ranks = upper.flatten(2).sort(descending=True).values
    profile = ranks[:, :, [0, 2, 7, 19, 49, 99, 255, 511, 768]]
    spread = profile[:, :, :1] - profile[:, :, 1:]
    local = upper - F.avg_pool2d(upper, 3, 1, 1, count_include_pad=False)
    return torch.cat(
        [
            profile.flatten(1),
            spread.flatten(1),
            upper.std((2, 3)),
            local.square().mean((2, 3)).sqrt(),
            initial,
        ],
        dim=1,
    )


def _design(features, mean, scale):
    """Include weak quadratic terms with bounded leverage."""
    scaled = ((features - mean) / scale).clamp(-8, 8)
    return torch.cat(
        [torch.ones_like(scaled[:, :1]), scaled, 0.25 * scaled.square().clamp_max(12)], dim=1
    )


def fit_ranks(raw, initial, truth, mask):
    """Estimate changes in the mean of the eight most extreme values.

    Parameters
    ----------
    raw, initial : torch.Tensor
        Fitting forecasts and storm profiles. The initial-only and satellite
        estimates use separate fits with the same penalty.
    truth, mask : torch.Tensor
        Aligned fitting analyses and their shared verification footprint.

    Returns
    -------
    dict
        Standardisation constants and ridge coefficients for wind and pressure.
    """
    keep = mask.sum((1, 2, 3)) >= 8
    if keep.sum() < 2:
        raise ValueError("Insufficient fitting support for ranked extremes")
    features = _covariates(raw[keep], initial[keep])
    mean, scale = features.mean(0), features.std(0).clamp_min(0.05)
    design = _design(features, mean, scale)
    target = extremes(truth[keep], mask[keep]).mean(2) - _top(raw[keep])
    penalty = torch.eye(design.size(1), device=raw.device) * 1100
    coefficients = torch.linalg.solve(design.T @ design + penalty, design.T @ target)
    return dict(mean=mean, scale=scale, coefficients=coefficients)


def rank_targets(raw, initial, state):
    """Estimate the strength of the wind and pressure extremes at issue time.

    Parameters
    ----------
    raw, initial : torch.Tensor
        Original forecasts and the selected observation profiles.
    state : dict
        Frozen coefficients from fit_ranks.

    Returns
    -------
    torch.Tensor
        Top-eight means of wind speed in m/s and negative pressure in hPa.
    """
    features = _covariates(raw, initial)
    design = _design(features, state["mean"], state["scale"])
    return _top(raw) + (design @ state["coefficients"]).clamp(-5, 5)


def restore(fields, targets, wind_gain=1.0, pressure_gain=0.6):
    """Taper the rank correction away from the predicted wind and pressure extrema.

    Parameters
    ----------
    fields : torch.Tensor
        Physical forecast maps with wind components in m/s and pressure in Pa.
    targets : torch.Tensor
        Predicted top-eight strengths from rank_targets.
    wind_gain, pressure_gain : float, optional
        Fractions of the missing strength to restore at each extremum.

    Returns
    -------
    torch.Tensor
        Revised maps. Wind vectors retain their direction, calm cells remain
        calm, and atmospheric levels outside the surface layer are unchanged.
    """
    dw, dp = (targets - _top(fields)).clamp(-5, 5).unbind(1)
    wind = torch.linalg.vector_norm(fields[:, 20:22], dim=1)
    relative = wind / wind.amax((1, 2), keepdim=True).clamp_min(0.01)
    factor = 1 + wind_gain * relative.pow(20) * dw[:, None, None] / wind.clamp_min(1)
    pressure = fields[:, 22] / 100
    low = pressure - pressure.amin((1, 2), keepdim=True)
    width = (0.5 * pressure.std((1, 2), keepdim=True)).clamp(1.5, 6)
    updated = fields.clone()
    updated[:, 20:22] *= factor.clamp_min(0)[:, None]
    updated[:, 22] -= 100 * pressure_gain * torch.exp(-low / width) * dp[:, None, None]
    return updated
