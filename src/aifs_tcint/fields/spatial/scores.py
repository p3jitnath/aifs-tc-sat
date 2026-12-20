"""Compare identical AIFS reissues with paired resampling of whole storms."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..field_data import OUTPUTS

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


def _revision_pairs(frame, records):
    """Compare first and last issues only when a new observation reached the latter."""
    if not records.index.is_unique:
        raise ValueError("Ambiguous observation snapshots")
    time = pd.to_datetime(frame.as_of_time, format="mixed", utc=True)
    by_sample = time.groupby(frame.sample_id)
    first = by_sample.idxmin().to_numpy()
    last = by_sample.idxmax().to_numpy()
    for key in ("storm_id", "valid_time"):
        if not np.array_equal(frame[key].iloc[first], frame[key].iloc[last]):
            raise ValueError("A revision changed storms or forecast validity")
    sensors = records[["fix", "geo", "pmw", "sar"]].fillna("")
    before = sensors.loc[frame.snapshot_id.iloc[first]].to_numpy()
    after = sensors.loc[frame.snapshot_id.iloc[last]].to_numpy()
    changed = ((after != "") & (before != after)).any(1)
    later = time.iloc[last].to_numpy() > time.iloc[first].to_numpy()
    keep = changed & later
    return first, first[keep], last[keep]


def _revision_scores(frame, arrays, records):
    """Count forecasts once and compare new evidence within the very same model."""
    first, before, after = _revision_pairs(frame, records)
    report = {}
    scales = np.asarray(arrays["scales"], float)
    for prefix, label in (("", "full_grid"), ("core_", "core_150km")):
        scores = {}
        per_field = {key: arrays[prefix + key].astype(float) / scales**2 for key in ARMS}
        for key in ("raw", "control"):
            np.testing.assert_allclose(
                per_field[key][before], per_field[key][after], rtol=1e-6
            )
        for columns, metric in ((slice(None), "all"), (slice(20, 23), "surface")):
            values = np.stack([per_field[k][:, columns].mean(1) for k in ARMS], axis=1)
            initial = _per_storm(values[first], frame.iloc[first].reset_index(drop=True))
            scores["first_" + metric] = paired_reductions(initial)
            if not len(after):
                continue
            delta = np.column_stack((values[before, 0], values[before, 2], values[after, 2]))
            eligible = _per_storm(delta, frame.iloc[before].reset_index(drop=True))
            if len(eligible):
                paired = paired_reductions(eligible)
                scores["revision_" + metric] = dict(
                    storms=len(eligible),
                    forecasts=int(np.isfinite(delta[:, 0]).sum()),
                    raw=paired["raw"],
                    first=paired["control"],
                    last=paired["corrected"],
                    last_vs_first=paired["corrected_vs_control"],
                )
        report[label] = scores
    return report


def sensitivity(frame: pd.DataFrame, arrays: dict, mask: np.ndarray) -> dict:
    """Repeat the full-grid comparison at shorter and longer leads and high coverage.

    Parameters
    ----------
    frame : pandas.DataFrame
        Test issues with original sample indices and remaining forecast lead.
    arrays : dict
        Matched errors in the same order as the test issues.
    mask : numpy.ndarray
        Common analysis support in the original forecast order.

    Returns
    -------
    dict
        Storm-weighted estimates on three prespecified subsets.
    """
    for key in ("snapshot_id", "sample_id"):
        np.testing.assert_array_equal(frame[key], arrays[key])
    overlap = mask.reshape(len(mask), -1).mean(axis=1)[frame.sample_index]
    lead = frame.lead_from_as_of_hours.to_numpy()
    if not np.all((lead >= 6) & (lead <= 24)):
        raise ValueError("Unexpected lead in the 6–24 hour comparison")
    result = {}
    for name, keep in (
        ("lead_6_to_12h", lead <= 12),
        ("lead_above_12_to_24h", lead > 12),
        ("overlap_at_least_80pct", overlap >= 0.8),
    ):
        if not (keep & (overlap > 0)).any():
            continue
        selected = {key: arrays[key][keep] for key in ARMS}
        selected["scales"] = arrays["scales"]
        result[name] = _metrics(frame[keep].reset_index(drop=True), selected)
    return result


def coverage(queries: pd.DataFrame, mask: np.ndarray) -> dict:
    """Count cyclones, reissues and distinct matched grids for each temporal split.

    Parameters
    ----------
    queries : pandas.DataFrame
        Reissue keys, original forecast indices and temporal roles.
    mask : numpy.ndarray
        Available verification cells for each distinct forecast.

    Returns
    -------
    dict
        Coverage before and after requiring at least one valid analysis cell.
    """
    if queries.groupby("storm_id").storm_temporal_role.nunique().max() != 1:
        raise ValueError("A cyclone spans multiple temporal splits")
    available = mask.reshape(len(mask), -1).any(axis=1)
    result = {}
    for role, group in queries.groupby("storm_temporal_role"):
        matched = group[available[group.sample_index]]
        result[role] = dict(
            issued_storms=group.storm_id.nunique(),
            issued_queries=len(group),
            cycles=group.task_id.nunique(),
            storms=matched.storm_id.nunique(),
            queries=len(matched),
            forecasts=matched.sample_id.nunique(),
            unmatched_storms=sorted(set(group.storm_id) - set(matched.storm_id)),
        )
    return result


def summarize(frame: pd.DataFrame, arrays: dict, records: pd.DataFrame | None = None) -> dict:
    """Score field corrections on the original grid and a fixed cyclone core.

    Parameters
    ----------
    frame : pandas.DataFrame
        Reissue metadata in the original prediction order.
    arrays : dict
        Native MSE for the three methods, including their core counterparts,
        baseline error scales, snapshot identifiers and sample identifiers.
    records : pandas.DataFrame, optional
        Issue-time event identifiers indexed by snapshot. Enables once-per-forecast
        sensitivity and first-to-last comparisons when new observations arrived.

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
    report = dict(
        issued_queries=len(frame),
        issued_storms=frame.storm_id.nunique(),
        full_grid=full,
        core_150km=core,
        channel_mse=channels,
    )
    if records is not None:
        report["reissues"] = _revision_scores(frame, arrays, records)
    return report
