"""Causal tabular features for intensity correction with intermittent observations."""

from __future__ import annotations

import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..baseline.baseline_dataset import BASELINE_FEATURE_NAMES
from ..data.preprocessing import PreprocessingError
from ..paths import confine
from ..updater.multimodal_updater import MODALITY_CHANNELS
from ..updater.updater_data import _raw_event, load_updater_episode_data

CORRECTION_FEATURE_SCHEMA = "aifs_tcint.causal_correction_features.v1"
SATELLITE_MODALITIES = ("geo", "pmw", "sar")
SATELLITE_STATISTICS = (
    "coverage",
    "mean",
    "std",
    "p10",
    "median",
    "p90",
    "inner_mean",
    "outer_mean",
)
FIX_FEATURE_NAMES = (
    "effective_lead_hours",
    "issue_age_hours",
    "latest_fix_wind_kt",
    "latest_fix_pressure_hpa",
    "latest_fix_wind_available",
    "latest_fix_pressure_available",
    "fix_age_hours",
    "fix_latency_hours",
    "lead_from_fix_hours",
    "fix_wind_change_kt",
    "fix_pressure_change_hpa",
    "fix_wind_tendency_6h",
    "fix_pressure_tendency_6h",
    "fix_minus_aifs_wind_kt",
    "fix_minus_aifs_pressure_hpa",
)
CORRECTION_FEATURE_NAMES = (
    *BASELINE_FEATURE_NAMES,
    *FIX_FEATURE_NAMES,
    *(
        name
        for modality in SATELLITE_MODALITIES
        for name in (
            f"sat_{modality}_count",
            f"sat_{modality}_age_hours",
            f"sat_{modality}_latency_hours",
            *(
                f"sat_{modality}_{channel}_{statistic}"
                for channel in range(MODALITY_CHANNELS[modality])
                for statistic in SATELLITE_STATISTICS
            ),
            *(
                f"sat_{modality}_{channel}_mean_tendency_6h"
                for channel in range(MODALITY_CHANNELS[modality])
            ),
        )
    ),
)


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _time(value: str) -> datetime:
    """Parse a timestamp for chronological comparison."""
    timestamp = datetime.fromisoformat(value)
    if timestamp.utcoffset() is None:
        raise PreprocessingError("correction timestamps must be timezone-aware")
    return timestamp


def _satellite_summary(event: dict[str, Any]) -> np.ndarray:
    """Summarize verified masked 32-by-32 crops, retaining missing channels."""
    values, mask = _raw_event(event)
    if values.shape[0] != MODALITY_CHANNELS[event["modality"]]:
        raise PreprocessingError("correction satellite channel count is invalid")
    coordinate = np.linspace(-1.0, 1.0, values.shape[-1])
    radius = np.hypot(coordinate[:, None], coordinate[None, :])
    inner = radius <= 0.5
    summary = np.full((len(values), len(SATELLITE_STATISTICS)), np.nan)
    for channel, (pixels, valid) in enumerate(zip(values, mask, strict=True)):
        summary[channel, 0] = valid.mean()
        if not valid.any():
            continue
        selected = pixels[valid]
        summary[channel, 1:6] = [
            selected.mean(),
            selected.std(),
            *np.quantile(selected, [0.1, 0.5, 0.9]),
        ]
        for column, region in ((6, inner), (7, ~inner)):
            supported = valid & region
            if supported.any():
                summary[channel, column] = pixels[supported].mean()
    return summary.astype(np.float32)


def _query_features(
    query: dict[str, str],
    snapshot: dict[str, Any],
    baseline_features: np.ndarray,
    events: dict[str, dict[str, Any]],
    satellite_summaries: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Construct predictors without accessing any query target value."""
    as_of = _time(query["as_of_time"])
    anchor = _time(snapshot["anchor_issue_time"])
    valid_time = _time(query["valid_time"])
    effective_lead = (valid_time - as_of).total_seconds() / 3600.0
    if (
        _time(snapshot["as_of_time"]) != as_of
        or query["storm_id"] != snapshot["storm_id"]
        or query["storm_temporal_role"] != snapshot["temporal_role"]
        or as_of < anchor
        or effective_lead < 6.0
        or not np.isclose(effective_lead, float(query["lead_from_as_of_hours"]))
        or not np.isclose(
            (valid_time - anchor).total_seconds() / 3600.0,
            baseline_features[0],
        )
    ):
        raise PreprocessingError("correction query identity or timing is inconsistent")
    available = []
    for event_id in snapshot["event_ids"]:
        event = events[event_id]
        acquisition, delivery = _time(event["acquisition_end"]), _time(event["available_at"])
        if (
            event["storm_id"] != query["storm_id"]
            or event["temporal_role"] != query["storm_temporal_role"]
            or acquisition > as_of
            or delivery > as_of
            or delivery < acquisition
        ):
            raise PreprocessingError("future or mismatched event entered correction features")
        available.append((acquisition, delivery, event_id, event))
    available.sort(key=lambda item: item[:3])

    initial_wind, initial_pressure = baseline_features[10:12]
    fixes = {
        anchor: (initial_wind, initial_pressure, *baseline_features[12:14], anchor),
    }
    for acquisition, delivery, _, event in available:
        if event["modality"] == "fix":
            fixes[acquisition] = (
                event["max_wind_kt"],
                event["min_pressure_hpa"],
                1.0,
                1.0,
                delivery,
            )
    fix_times = sorted(fixes)
    fix_time = fix_times[-1]
    wind, pressure, wind_available, pressure_available, delivery = fixes[fix_time]
    tendencies = np.full(2, np.nan)
    if len(fix_times) > 1:
        previous_time = fix_times[-2]
        previous = fixes[previous_time]
        hours = (fix_time - previous_time).total_seconds() / 3600.0
        supported = np.asarray([wind_available, pressure_available]) * previous[2:4]
        tendencies = np.where(
            supported,
            (np.asarray([wind, pressure]) - previous[:2]) * 6.0 / hours,
            np.nan,
        )
    extras = [
        effective_lead,
        (as_of - anchor).total_seconds() / 3600.0,
        wind,
        pressure,
        wind_available,
        pressure_available,
        (as_of - fix_time).total_seconds() / 3600.0,
        (delivery - fix_time).total_seconds() / 3600.0,
        (valid_time - fix_time).total_seconds() / 3600.0,
        wind - initial_wind,
        pressure - initial_pressure,
        *tendencies,
        wind - baseline_features[1],
        pressure - baseline_features[2],
    ]
    for modality in SATELLITE_MODALITIES:
        selected = [item for item in available if item[3]["modality"] == modality]
        channels = MODALITY_CHANNELS[modality]
        if not selected:
            extras.extend([0.0, *([np.nan] * (2 + channels * 9))])
            continue
        acquisition, delivery, event_id, _ = selected[-1]
        summary = satellite_summaries[event_id]
        trend = np.full(channels, np.nan)
        earlier = [item for item in selected if item[0] < acquisition]
        if earlier:
            previous_time, _, previous_id, _ = earlier[-1]
            hours = (acquisition - previous_time).total_seconds() / 3600.0
            trend = (summary[:, 1] - satellite_summaries[previous_id][:, 1]) * 6.0 / hours
        extras.extend(
            [
                float(len(selected)),
                (as_of - acquisition).total_seconds() / 3600.0,
                (delivery - acquisition).total_seconds() / 3600.0,
                *summary.ravel(),
                *trend,
            ]
        )
    predictors = np.concatenate((baseline_features, extras)).astype(np.float32)
    if len(predictors) != len(CORRECTION_FEATURE_NAMES) or np.isinf(predictors).any():
        raise PreprocessingError("correction feature dimensions or values are invalid")
    return predictors, np.asarray([wind, pressure], dtype=np.float32)


def prepare_correction_features(
    *,
    episode_dir: str | Path,
    baseline_dataset_dir: str | Path,
    output_dir: str | Path,
    workers: int = 8,
    allow_test: bool = False,
) -> dict[str, Any]:
    """Publish aligned causal features, references, and source hashes.

    Parameters
    ----------
    episode_dir
        Existing audited intermittent-event episodes; never modified.
    baseline_dataset_dir
        Matching baseline sample table and unnormalised AIFS features.
    output_dir
        New workspace directory. Existing results cannot be overwritten.
    workers
        Number of threads reading and summarising verified satellite crops.
    allow_test
        Permit evaluation-only test preparation, never mixed with fitting roles.

    Returns
    -------
    dict
        Artifact audit including complete-storm roles and source hashes.

    Raises
    ------
    PreprocessingError
        If inputs, roles, hashes, timing, or sample identities are inconsistent.
    """
    episodes = load_updater_episode_data(episode_dir)
    roles = {row["storm_temporal_role"] for row in episodes.queries}
    if roles not in ({"fit", "calibration"}, {"test"}) or ("test" in roles and not allow_test):
        raise PreprocessingError("correction preparation has unsupported temporal roles")
    baseline_root = confine(baseline_dataset_dir, must_exist=True)
    baseline_audit = json.loads((baseline_root / "audit.json").read_text())
    for name in ("samples", "features"):
        path = baseline_root / ("samples.csv" if name == "samples" else "features.npy")
        if _sha256(path) != baseline_audit["artifacts"][f"{name}_sha256"]:
            raise PreprocessingError("correction baseline source hash mismatch")
    with (baseline_root / "samples.csv").open(newline="") as stream:
        baseline_rows = list(csv.DictReader(stream))
    base_features = np.load(baseline_root / "features.npy", allow_pickle=False)
    if (
        baseline_audit["feature_names"] != list(BASELINE_FEATURE_NAMES)
        or base_features.shape != (len(baseline_rows), len(BASELINE_FEATURE_NAMES))
        or not np.isfinite(base_features).all()
    ):
        raise PreprocessingError("correction baseline feature schema is inconsistent")
    snapshots = {row["snapshot_id"]: row for row in episodes.snapshots}
    query_snapshots = {row["snapshot_id"] for row in episodes.queries}
    referenced = sorted(
        {
            event_id
            for snapshot_id in query_snapshots
            for event_id in snapshots[snapshot_id]["event_ids"]
            if episodes.events[event_id]["modality"] in SATELLITE_MODALITIES
        }
    )
    print(
        f"Summarising {len(referenced)} satellite events for {len(query_snapshots)} "
        "query-bearing snapshots",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=workers) as executor:
        summaries = dict(
            zip(
                referenced,
                executor.map(_satellite_summary, (episodes.events[key] for key in referenced)),
                strict=True,
            )
        )
    predictors = np.empty((len(episodes.queries), len(CORRECTION_FEATURE_NAMES)), np.float32)
    persistence = np.empty((len(episodes.queries), 2), np.float32)
    for index, query in enumerate(episodes.queries):
        sample_index = int(query["sample_index"])
        sample = baseline_rows[sample_index]
        if (
            sample["sample_id"] != query["sample_id"]
            or sample["task_id"] != query["task_id"]
            or sample["storm_id"] != query["storm_id"]
            or sample["temporal_role"] != query["storm_temporal_role"]
            or _time(sample["valid_time"]) != _time(query["valid_time"])
        ):
            raise PreprocessingError("correction query does not match its baseline sample")
        predictors[index], persistence[index] = _query_features(
            query,
            snapshots[query["snapshot_id"]],
            base_features[sample_index],
            episodes.events,
            summaries,
        )
    frame = pd.DataFrame(episodes.queries)
    if frame.duplicated(["snapshot_id", "sample_id"]).any():
        raise PreprocessingError("correction query keys are not unique")
    indices = frame["sample_index"].to_numpy(dtype=np.int64)
    baseline = episodes.baselines["temporal"]
    target_columns = ("target_wind_kt", "target_pressure_hpa", "ri_label")
    targets = frame[list(target_columns)].replace("", np.nan).to_numpy(dtype=np.float64)
    blend = np.column_stack(
        [
            np.asarray(baseline["blend_wind"])[indices],
            np.asarray(baseline["blend_pressure"])[indices],
            np.full(len(frame), baseline["ri_climatology"]),
        ]
    )
    destination = confine(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    frame.to_csv(destination / "queries.csv", index=False)
    np.savez(
        destination / "features.npz",
        predictors=predictors,
        persistence=persistence,
        targets=targets,
        blend=blend,
    )
    audit = {
        "schema": CORRECTION_FEATURE_SCHEMA,
        "queries": len(frame),
        "feature_names": list(CORRECTION_FEATURE_NAMES),
        "roles": sorted(roles),
        "satellite_events": len(summaries),
        "storms_by_role": {
            role: sorted(frame.loc[frame["storm_temporal_role"] == role, "storm_id"].unique())
            for role in sorted(roles)
        },
        "target_values_used_as_features": False,
        "learned_blend_used_as_feature_or_training_offset": False,
        "availability": "unchanged audited acquisition-time event sets; initial CARQ "
        "uses the baseline same-cycle assumption",
        "satellite_statistics": list(SATELLITE_STATISTICS),
        "sources": {
            str(path): _sha256(path)
            for path in (
                episodes.root / "audit.json",
                baseline_root / "audit.json",
                Path(__file__),
                Path(__file__).parents[1] / "updater" / "updater_data.py",
            )
        },
        "artifacts": {
            name: _sha256(destination / name) for name in ("queries.csv", "features.npz")
        },
    }
    (destination / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(destination),
                "queries": len(frame),
                "features": predictors.shape[1],
                "roles": sorted(roles),
            }
        ),
        flush=True,
    )
    return audit


def load_correction_features(
    directory: str | Path,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, Any]]:
    """Load a feature cache after checking its artifact hashes.

    Parameters
    ----------
    directory
        Workspace directory published by ``prepare_correction_features``.

    Returns
    -------
    tuple
        Query metadata, numeric arrays, and the source/role audit.

    Raises
    ------
    PreprocessingError
        If the schema or cached artifact hashes do not match.
    """
    root = confine(directory, must_exist=True)
    audit = json.loads((root / "audit.json").read_text())
    if audit["schema"] != CORRECTION_FEATURE_SCHEMA:
        raise PreprocessingError("correction feature schema is unsupported")
    for name, expected in audit["artifacts"].items():
        if _sha256(confine(root / name, must_exist=True)) != expected:
            raise PreprocessingError("correction feature artifact hash mismatch")
    frame = pd.read_csv(root / "queries.csv", keep_default_na=False)
    with np.load(root / "features.npz", allow_pickle=False) as payload:
        arrays = {name: payload[name].copy() for name in payload.files}
    return frame, arrays, audit
