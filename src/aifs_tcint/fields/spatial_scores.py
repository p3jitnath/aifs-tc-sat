"""Compare identical AIFS reissues with paired resampling of whole storms."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .field_data import OUTPUTS

ARMS = ("raw", "control", "corrected")
ROOT_METRICS = ("wind_ms", "pressure_hpa")


def paired_reductions(storms: np.ndarray, root: bool = False) -> dict:
    """Estimate percentage error reductions with a paired cyclone bootstrap.

    Parameters
    ----------
    storms : numpy.ndarray
        One row per cyclone. Columns give raw, control and updated MSE.
    root : bool, optional
        Take square roots after averaging when reporting physical RMSE.

    Returns
    -------
    dict
        Scores, percentage differences, win counts and percentile intervals
        from 10,000 resamples with the same cyclone draws in all arms.
    """
    if storms.ndim != 2 or storms.shape[1] != 3 or not len(storms):
        raise ValueError("Expected a nonempty set of cyclone triplets")
    if not np.isfinite(storms).all() or (storms < 0).any():
        raise ValueError("Invalid paired mean squared error")
    draws = np.random.default_rng(42).integers(0, len(storms), size=(10000, len(storms)))
    samples = storms[draws].mean(1)
    means = storms.mean(0)
    if root:
        samples, means = np.sqrt(samples), np.sqrt(means)
    report = dict(storms=len(storms), **dict(zip(ARMS, means.tolist(), strict=True)))
    for key, base, updated in (
        ("control_vs_raw", 0, 1),
        ("corrected_vs_raw", 0, 2),
        ("corrected_vs_control", 1, 2),
    ):
        if means[base] == 0:
            raise ValueError("Reduction undefined for a zero-error reference")
        valid = samples[:, base] > 0
        changes = 100 * (1 - samples[valid, updated] / samples[valid, base])
        report[key] = dict(
            reduction_pct=100 * (1 - means[updated] / means[base]),
            ci95_pct=np.quantile(changes, [0.025, 0.975]).tolist(),
            improved_storms=int(np.sum(storms[:, updated] < storms[:, base])),
        )
    return report


def _per_storm(errors, frame):
    """Average within each storm, excluding only the common unmatched issues."""
    return pd.DataFrame(errors).groupby(frame.storm_id).mean().dropna().to_numpy()


def _metrics(frame, arrays, prefix=""):
    """Compute normalized MSE, physical RMSE and rapid intensification subsets."""
    errors = np.stack([arrays[prefix + k] for k in ARMS], axis=1).astype(float)
    if errors.shape != (len(frame), len(ARMS), len(OUTPUTS)):
        raise ValueError("Unexpected error shape")
    missing = np.isnan(errors)
    if not np.all(missing == missing[:, :1, :1]) or np.isinf(errors).any():
        raise ValueError("Unpaired verification support")
    matched = ~missing[:, 0, 0]
    normalized = errors / np.asarray(arrays["scales"], float) ** 2
    ri = frame.ri_label.eq(1).to_numpy()
    scores = dict(
        all=normalized.mean(2),
        surface=normalized[:, :, 20:23].mean(2),
        wind_ms=errors[:, :, 20] + errors[:, :, 21],
        pressure_hpa=errors[:, :, 22] / 10000,
    )
    result = dict(
        queries=int(matched.sum()),
        forecasts=int(frame.sample_id[matched].nunique()),
        ri_queries=int((ri & matched).sum()),
    )
    for key, metric in scores.items():
        result[key] = paired_reductions(_per_storm(metric, frame), key in ROOT_METRICS)
        if np.any(ri & matched):
            subset = np.where(ri[:, None], metric, np.nan)
            result["ri_" + key] = paired_reductions(
                _per_storm(subset, frame), key in ROOT_METRICS
            )
    return result


def summarize(frame: pd.DataFrame, arrays: dict) -> dict:
    """Score field corrections on the original grid and a fixed cyclone core.

    Parameters
    ----------
    frame : pandas.DataFrame
        Reissue metadata in the original prediction order.
    arrays : dict
        Native MSE for the three methods, including their core counterparts,
        baseline error scales, snapshot identifiers and sample identifiers.

    Returns
    -------
    dict
        Matched storm scores and resampling intervals for the complete grid,
        the inner 150 kilometres and the individual meteorological variables.
    """
    frame = frame.reset_index(drop=True)
    if tuple(arrays["channels"]) != OUTPUTS or np.any(np.asarray(arrays["scales"]) <= 0):
        raise ValueError("Invalid field order or scales")
    if frame.duplicated(["snapshot_id", "sample_id"]).any():
        raise ValueError("Duplicate issue identities")
    for key in ("snapshot_id", "sample_id"):
        if not np.array_equal(arrays[key], frame[key].to_numpy()):
            raise ValueError("Query ordering changed")
    if np.any(np.isfinite(arrays["core_raw"]) & ~np.isfinite(arrays["raw"])):
        raise ValueError("Core outside the verification domain")
    full = _metrics(frame, arrays)
    core = _metrics(frame, arrays, "core_")
    channels = {}
    for i, field in enumerate(OUTPUTS):
        errors = np.stack([arrays[key][:, i].astype(float) for key in ARMS], 1)
        channels[field] = paired_reductions(_per_storm(errors, frame))
    return dict(
        issued_queries=len(frame),
        issued_storms=frame.storm_id.nunique(),
        full_grid=full,
        core_150km=core,
        channel_mse=channels,
    )
