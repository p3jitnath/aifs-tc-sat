"""Calibrate the residual magnitude by forecast lead and distance from the center."""

from __future__ import annotations

import numpy as np
import torch

from .spatial_rotation import WINDS

ANCHOR = np.array([1.0, 0.0, 0.0, 0.0, 0.0])


def basis(increment, operators, step):
    """Construct per-variable calibration terms without reference fields.

    Parameters
    ----------
    increment : torch.Tensor
        Mean predicted error in fitting-period error units.
    operators : torch.Tensor
        Displacement and local averaging terms on the forecast grid.
    step : torch.Tensor
        AIFS lead in six-hour steps.

    Returns
    -------
    torch.Tensor
        Forecast correction, two scales of smoothing and two modifiers of
        the forecast correction with shape (batch, channels, 5, y, x).
    """
    axis = torch.arange(32, device=increment.device) - 15.5
    core = torch.exp(-(axis.square() + axis[:, None].square()) / 72)
    phase = (step.float() - 2.5)[:, None, None, None] / 1.5
    return torch.stack(
        [
            increment,
            operators[:, 2].float(),
            operators[:, 3].float(),
            increment * core,
            increment * phase,
        ],
        2,
    )


def moments(terms, target, mask):
    """Calculate masked calibration products independently for each reissue.

    Parameters
    ----------
    terms : torch.Tensor
        Five deterministic correction terms for every grid variable.
    target : torch.Tensor
        The normalized difference between the analysis and raw forecast.
    mask : torch.Tensor
        Common valid spatial support of both fields.

    Returns
    -------
    torch.Tensor
        Joint Gram matrix of each set of predictors and its target. Rows
        without verification support contain NaNs.
    """
    stack = (
        torch.cat([terms, target[:, :, None]], 2).masked_fill(~mask[:, :, None], 0).flatten(3)
    )
    return (stack @ stack.transpose(-1, -2)) / mask.sum((2, 3))[:, :, None, None]


def _fit(gram, penalty):
    """Shrink gains towards a unit neural correction and tie the wind components."""
    gram = gram.copy()
    for east in WINDS:
        block = gram[..., east : east + 2, :, :]
        block[...] = block.mean(-3, keepdims=True)
    matrix = gram[..., :-1, :-1]
    diagonal = matrix.diagonal(axis1=-2, axis2=-1)
    ridge = penalty * (diagonal + diagonal.mean(-1, keepdims=True) * 0.25) + 1.0e-10
    lhs = matrix + np.eye(len(ANCHOR)) * ridge[..., None, :]
    rhs = gram[..., :-1, -1] + ridge * ANCHOR
    coef = np.linalg.solve(lhs, rhs[..., None])[..., 0]
    return coef.clip([0.3, -0.35, -0.2, -0.5, -0.35], [1.6, 0.75, 0.35, 0.5, 0.35])


def _score(gram, coef):
    """Use sufficient statistics to compute exact pre-constraint squared errors."""
    v = np.concatenate([coef, -np.ones_like(coef[..., :1])], -1)
    return float(np.einsum("...i,...ij,...j->...", v, gram, v).mean())


def calibrate(by_storm: np.ndarray) -> tuple[np.ndarray, dict]:
    """Choose shrinkage by withholding one complete calibration storm at a time.

    Parameters
    ----------
    by_storm : numpy.ndarray
        Within-storm average of query Gram matrices with shape
        (storms, 28, 6, 6). All storms carry the same total weight.

    Returns
    -------
    tuple
        Fitted gains and a leave-one-storm-out diagnostic. This diagnostic
        concerns postprocessing only. The year is also used for early stopping.
    """
    if (
        len(by_storm) < 2
        or by_storm.shape[1:] != (28, 6, 6)
        or not np.isfinite(by_storm).all()
    ):
        raise ValueError("Expected finite per-storm calibration products")
    mean = by_storm.mean(0)
    folds = (by_storm.sum(0) - by_storm) / (len(by_storm) - 1)
    gains = np.broadcast_to(ANCHOR, (28, 5)).copy()
    initial = _score(mean, gains)
    best, selected = initial, None
    for penalty in (2.0, 0.5, 0.125, 0.03):
        score = _score(by_storm, _fit(folds, penalty))
        if score < best:
            best, selected = score, penalty
            gains = _fit(mean, penalty)
    return gains, dict(
        storms=len(by_storm),
        penalty=selected,
        uncalibrated=initial,
        out_of_fold=best,
        refitted=_score(mean, gains),
    )
