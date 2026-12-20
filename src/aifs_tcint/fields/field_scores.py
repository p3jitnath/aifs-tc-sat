"""Verify the frozen reissue recipe and evaluate cyclones as independent blocks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from ..paths import confine
from .field_archive import ROOT, digest

KEYS = ["snapshot_id", "sample_id"]
RECIPE = Path("configs/field_adapter.json")
PRIOR = Path("outputs/correction-replay/2024-2025-exploratory-convex-seed42-v1")
ORIGINAL = Path("outputs/updater-replay/2024-2025-frozen-seed42-v1")


def match(frame: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Align complete verification pairs and require identical labels.

    Parameters
    ----------
    frame, other : pandas.DataFrame
        Two systems' issue and forecast identities, observations and RI labels.

    Returns
    -------
    pandas.DataFrame
        Second system in the order of the first.
    """
    if (
        len(frame) != len(other)
        or frame.duplicated(KEYS).any()
        or other.duplicated(KEYS).any()
    ):
        raise ValueError("Incomplete or duplicated reissue pairs")
    aligned = other.set_index(KEYS).loc[pd.MultiIndex.from_frame(frame[KEYS])].reset_index()
    for column in ("storm_id", "valid_time"):
        if not frame[column].equals(aligned[column]):
            raise ValueError("Verification keys changed")
    for column in ("target_wind_kt", "target_pressure_hpa", "ri_label"):
        np.testing.assert_allclose(
            frame[column], aligned[column], equal_nan=True, rtol=0, atol=0
        )
    return aligned


def forecasts(config: dict) -> pd.DataFrame:
    """Combine frozen scalar predictions without consulting any targets.

    Parameters
    ----------
    config : dict
        Preselected member hashes, field coefficients and scalar weights.

    Returns
    -------
    pandas.DataFrame
        One combined row per matched reissue with reference forecasts.
    """
    root = confine(ROOT / "replay" / "test", must_exist=True)
    gains = confine(ROOT / "replay/development/maps/gains.npy", must_exist=True)
    if digest(gains) != config["grid_coefficients_sha256"]:
        raise ValueError("Grid calibration changed")
    frame = pd.read_csv(root / "maps/predictions.csv")
    for name, expected in config["ensembles"].items():
        if json.loads((root / name / "audit.json").read_text()) != expected:
            raise ValueError("Model schedule changed")
        pred = match(frame, pd.read_csv(root / name / "predictions.csv"))
        for value in ("wind", "pressure", "ri"):
            frame[f"{name}_{value}"] = pred[value]
    for source, name in ((PRIOR, "prior"), (ORIGINAL, "original")):
        path = confine(source, must_exist=True)
        audit = json.loads((path / "audit.json").read_text())
        expected = (
            audit["artifacts"]["predictions.csv"]
            if source == PRIOR
            else audit["predictions_sha256"]
        )
        if digest(path / "predictions.csv") != expected:
            raise ValueError("Archived predictions changed")
        reference = pd.read_csv(path / "predictions.csv").rename(
            columns={
                "observed_wind_kt": "target_wind_kt",
                "observed_pressure_hpa": "target_pressure_hpa",
            }
        )
        reference = match(frame, reference)
        for key, unit in (("wind", "kt"), ("pressure", "hpa"), ("ri", "probability")):
            frame[f"{name}_{key}"] = reference[f"full_{key}_{unit}"]
            if source == ORIGINAL and key != "ri":
                frame[f"raw_{key}"] = reference[f"raw_aifs_{key}_{unit}"]
    for metric, systems in config["weighting"].items():
        columns = [f"{system}_{metric}" for system in systems]
        frame[metric] = frame[columns].mean(axis=1, skipna=False)
    return frame


def alert_scores(storms, label, prob, threshold):
    """Measure RI detection with equal total weight per cyclone.

    Parameters
    ----------
    storms, label, prob : pandas.Series
        Cyclone identifier, binary outcome and probability for each issue.
        Missing outcomes are excluded from all alert statistics.
    threshold : float
        Minimum probability for a positive alert.

    Returns
    -------
    dict
        Cyclone-weighted discrimination and threshold scores, and unweighted
        reissue counts for hits, false alarms and misses.
    """
    if not prob.between(0, 1).all():
        raise ValueError("Invalid RI probability")
    subset = label.notna()
    weights = 1 / storms[subset].value_counts()
    w = storms[subset].map(weights).to_numpy()
    w = w / w.sum()
    y, p = label[subset].to_numpy(), prob[subset].to_numpy()
    positive = p >= threshold
    hits = w[positive & (y == 1)].sum()
    alerts = dict(
        ap=average_precision_score(y, p, sample_weight=w),
        auc=roc_auc_score(y, p, sample_weight=w),
        prevalence=np.dot(y, w),
        mean_probability=np.dot(p, w),
        recall=hits / w[y == 1].sum(),
        precision=hits / w[positive].sum() if positive.any() else None,
        csi=hits / w[positive | (y == 1)].sum(),
        hits=int((positive & (y == 1)).sum()),
        false_alarms=int((positive & (y == 0)).sum()),
        misses=int((~positive & (y == 1)).sum()),
    )
    return alerts


def scalar_scores(frame: pd.DataFrame, prefix: str, threshold: float):
    """Measure cyclone-weighted intensity errors and RI alert performance.

    Parameters
    ----------
    frame : pandas.DataFrame
        Aligned forecasts and truth.
    prefix : str
        Forecast column prefix, empty for the frozen ensemble.
    threshold : float
        Predeclared RI alert probability.

    Returns
    -------
    tuple
        Per-cyclone errors and pooled event statistics with equal storm weight.
    """
    storms = frame.storm_id
    wind = (frame[prefix + "wind"] - frame.target_wind_kt).abs()
    pressure = (frame[prefix + "pressure"] - frame.target_pressure_hpa).abs()
    label = frame.ri_label
    errors = pd.DataFrame(
        dict(
            wind=wind,
            pressure=pressure,
            ri_wind=wind.where(label == 1),
            ri_pressure=pressure.where(label == 1),
        )
    )
    alerts = {}
    if prefix + "ri" in frame:
        prob = frame[prefix + "ri"]
        alerts = alert_scores(storms, label, prob, threshold)
        errors["brier"] = (prob - label) ** 2
    return errors.groupby(storms).mean(), alerts


def spatial_scores(frame: pd.DataFrame, arrays: dict, method: str):
    """Average spatial errors within each storm, retaining native units.

    Parameters
    ----------
    frame : pandas.DataFrame
        Query and storm identities in array order.
    arrays : dict
        Squared errors on the shared verification domain, scales and labels.
    method : str
        Raw, local averaging or corrected field key.

    Returns
    -------
    tuple
        Aggregate and per-channel cyclone MSE tables before square roots.
    """
    errors = arrays[method].astype(float)
    mse = pd.DataFrame(errors, columns=arrays["channels"])
    normalized = errors / arrays["scales"].astype(float) ** 2
    vector = mse["10u"] + mse["10v"]
    pressure = mse["msl"] / 10000
    combined = pd.DataFrame(
        dict(
            all=normalized.mean(1),
            surface=normalized[:, 20:23].mean(1),
            wind=vector,
            pressure=pressure,
            ri_wind=vector.where(frame.ri_label == 1),
            ri_pressure=pressure.where(frame.ri_label == 1),
        )
    )
    return combined.groupby(frame.storm_id).mean(), mse.groupby(frame.storm_id).mean()


def compare(left, right, roots=()):
    """Estimate paired uncertainty by resampling whole cyclones 10,000 times.

    Parameters
    ----------
    left, right : pandas.DataFrame
        Storm means of the corrected and reference errors, respectively.
    roots : tuple of str, optional
        MSE columns to transform to RMSE after averaging storms.

    Returns
    -------
    dict
        Estimates, differences, 95 percent percentile intervals and storm counts.
        A negative error difference favors the correction.
    """
    records = {}
    for key in left.columns.intersection(right.columns):
        pair = pd.concat([left[key], right[key]], axis=1).dropna().to_numpy()
        if not len(pair):
            continue
        idx = np.random.default_rng(42).integers(0, len(pair), (10000, len(pair)))
        samples = pair[idx].mean(axis=1)
        avg = pair.mean(0)
        if key in roots:
            samples, avg = np.sqrt(samples), np.sqrt(avg)
        lower, upper = np.quantile(samples[:, 0] - samples[:, 1], [0.025, 0.975])
        records[key] = dict(
            storms=len(pair),
            estimate=avg[0],
            reference=avg[1],
            difference=avg[0] - avg[1],
            lower=lower,
            upper=upper,
            improved=int((pair[:, 0] < pair[:, 1]).sum()),
        )
    return records


def evaluate(recipe: Path = RECIPE) -> None:
    """Score the predeclared test systems and publish matched storm tables.

    Parameters
    ----------
    recipe : pathlib.Path, optional
        Model identities and fixed ensemble rules recorded before testing.
    """
    config = json.loads(confine(recipe, must_exist=True).read_text())
    frame = forecasts(config)
    root = confine(ROOT / "replay/test/maps", must_exist=True)
    with np.load(root / "field_errors.npz") as obj:
        arrays = dict(obj)
    valid = np.isfinite(arrays["raw"]).all(1)
    ri = frame.ri_label.eq(1)
    if not np.isfinite(arrays["increment_sd"]).all() or arrays["increment_sd"].min() <= 0:
        raise ValueError("An output field has no spatially varying increment")
    out = confine(ROOT / "scores")
    out.mkdir(parents=True, exist_ok=True)
    frame["verified_grid"] = valid
    counts = {}
    for name, rows in (
        ("all", frame),
        ("labeled", frame[frame.ri_label.notna()]),
        ("ri", frame[ri]),
        ("grid", frame[valid]),
        ("grid_ri", frame[ri & valid]),
    ):
        counts[name] = dict(
            queries=len(rows),
            storms=rows.storm_id.nunique(),
            forecasts=rows.sample_id.nunique(),
            valid_times=len(rows.drop_duplicates(["storm_id", "valid_time"])),
        )
    scalar, alerts = {}, {}
    for system in ("raw", "original", "prior", "maps", "focus", "path", "final"):
        scalar[system], alerts[system] = scalar_scores(
            frame, "" if system == "final" else system + "_", config["threshold"]
        )
    spatial, channels = {}, {}
    for system in ("raw", "blur", "corrected"):
        spatial[system], channels[system] = spatial_scores(frame, arrays, system)
    record = dict(
        counts=counts,
        alerts=alerts,
        scalar={
            key: compare(scalar["final"], table)
            for key, table in scalar.items()
            if key != "final"
        },
        grid={
            key: compare(
                spatial["corrected"],
                spatial[key],
                ("wind", "pressure", "ri_wind", "ri_pressure"),
            )
            for key in ("raw", "blur")
        },
        channels=compare(
            channels["corrected"], channels["raw"], tuple(channels["raw"].columns)
        ),
    )
    for prefix, tables in (("scalar", scalar), ("fields", spatial), ("channels", channels)):
        pd.concat(tables, names=["system"]).to_csv(out / f"{prefix}.csv")
    frame.to_csv(out / "forecasts.csv", index=False)
    (out / "scores.json").write_text(json.dumps(record, allow_nan=False, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    evaluate()
