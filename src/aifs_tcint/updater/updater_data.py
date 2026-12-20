"""Verified event loading and fit-storm normalization for updater training."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..data.preprocessing import PreprocessingError
from ..paths import confine, workspace_root
from .multimodal_updater import MODALITY_CHANNELS, UpdaterEvent
from .updater_episodes import MULTIYEAR_UPDATER_EPISODE_SCHEMA, UPDATER_EPISODE_SCHEMA


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class UpdaterEpisodeData:
    """Verified immutable snapshots, queries, events, and fold baselines."""

    root: Path
    snapshots: tuple[dict[str, Any], ...]
    queries: tuple[dict[str, str], ...]
    events: dict[str, dict[str, Any]]
    baselines: dict[int | str, dict[str, np.ndarray | float | int | str]]
    audit: dict[str, Any]


def load_updater_episode_data(path: str | Path) -> UpdaterEpisodeData:
    """Load immutable episodes after verifying hashes and temporal roles.

    Parameters
    ----------
    path
        Workspace directory containing the episode tables and audit.

    Returns
    -------
    UpdaterEpisodeData
        Verified snapshots, queries, events, and aligned baseline predictions.
        Snapshots without labelled queries remain available as metadata.

    Raises
    ------
    PreprocessingError
        If artifact hashes, counts, or storm roles are inconsistent, or test
        episodes lack a valid model-selection freeze.
    """
    root = confine(path, must_exist=True)
    audit_path = root / "audit.json"
    if audit_path.is_symlink() or not audit_path.is_file():
        raise PreprocessingError("updater episode audit is missing")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    schema = audit.get("schema")
    if schema not in {UPDATER_EPISODE_SCHEMA, MULTIYEAR_UPDATER_EPISODE_SCHEMA}:
        raise PreprocessingError("updater episode schema is unsupported")
    if audit.get("model_selection_freeze") is not None:
        from ..corrections.model_selection import verify_temporal_roles

        verify_temporal_roles({}, audit["model_selection_freeze"])
    artifacts = audit.get("artifacts")
    if not isinstance(artifacts, dict):
        raise PreprocessingError("updater episode artifact hashes are missing")
    for name, digest in artifacts.items():
        artifact = confine(root / name, must_exist=True)
        if artifact.is_symlink() or not artifact.is_file() or _sha256(artifact) != digest:
            raise PreprocessingError(f"updater episode artifact is invalid: {name}")
    snapshots = tuple(
        json.loads(line)
        for line in (root / "snapshots.jsonl").read_text(encoding="utf-8").splitlines()
    )
    with (root / "queries.csv").open(encoding="utf-8", newline="") as stream:
        queries = tuple(csv.DictReader(stream))
    if schema == MULTIYEAR_UPDATER_EPISODE_SCHEMA:
        from ..corrections.model_selection import verify_temporal_roles

        roles_by_storm = {}
        for row in queries:
            role = roles_by_storm.setdefault(row["storm_id"], row["storm_temporal_role"])
            if role != row["storm_temporal_role"]:
                raise PreprocessingError("updater storm has conflicting temporal roles")
        for snapshot in snapshots:
            roles_by_storm.setdefault(snapshot["storm_id"], snapshot.get("temporal_role"))
        verify_temporal_roles(
            roles_by_storm, audit.get("model_selection_freeze"),
        )
        if any(
            snapshot.get("temporal_role") != roles_by_storm.get(snapshot["storm_id"])
            for snapshot in snapshots
        ):
            raise PreprocessingError("updater snapshots disagree with query temporal roles")
    events = json.loads((root / "events.json").read_text(encoding="utf-8"))
    if (
        len(snapshots) != audit.get("snapshots")
        or len(queries) != audit.get("queries")
        or len(events) != audit.get("events")
    ):
        raise PreprocessingError("updater episode counts do not reconcile")
    baselines: dict[int | str, dict[str, np.ndarray | float | int | str]] = {}
    if schema == MULTIYEAR_UPDATER_EPISODE_SCHEMA:
        with np.load(root / "baseline-temporal.npz", allow_pickle=False) as payload:
            baselines["temporal"] = {
                **{
                    name: payload[name].copy()
                    for name in (
                        "gbm_wind", "cnn_wind", "blend_wind",
                        "gbm_pressure", "cnn_pressure", "blend_pressure",
                    )
                },
                **{
                    name: payload[name].copy()
                    for name in ("raw_wind", "raw_pressure") if name in payload
                },
                "ri_climatology": float(payload["ri_climatology"]),
                "fit_role": str(payload["fit_role"]),
                "calibration_role": str(payload["calibration_role"]),
            }
    else:
        for fold in range(5):
            with np.load(root / f"baseline-fold-{fold}.npz", allow_pickle=False) as payload:
                baselines[fold] = {
                    name: payload[name].copy()
                    for name in (
                        "blend_wind",
                        "blend_pressure",
                        "fit_folds",
                    )
                }
                baselines[fold]["ri_climatology"] = float(payload["ri_climatology"])
                baselines[fold]["validation_fold"] = int(payload["validation_fold"])
    return UpdaterEpisodeData(root, snapshots, queries, events, baselines, audit)


def _downsample(values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reduce spatial resolution while retaining valid measurements."""
    if values.shape != mask.shape or values.ndim != 3:
        raise PreprocessingError("event values and mask are inconsistent")
    if values.shape[1:] == (1, 1):
        return values.astype(np.float32), mask.astype(bool)
    height, width = values.shape[1:]
    if height % 32 or width % 32:
        raise PreprocessingError("satellite event cannot be downsampled to 32x32")
    block_y, block_x = height // 32, width // 32
    reshaped_values = values.reshape(values.shape[0], 32, block_y, 32, block_x)
    reshaped_mask = mask.reshape(mask.shape[0], 32, block_y, 32, block_x)
    counts = reshaped_mask.sum(axis=(2, 4))
    sums = (reshaped_values * reshaped_mask).sum(axis=(2, 4))
    output_mask = counts > 0
    output = np.zeros_like(sums, dtype=np.float32)
    np.divide(sums, counts, out=output, where=output_mask)
    return output, output_mask


def _raw_event(event: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Load the values and validity mask of a single observation."""
    if event["modality"] == "fix":
        values = np.asarray(
            [
                event["max_wind_kt"],
                event["min_pressure_hpa"],
                event["center_lat"],
                event["center_lon"],
            ],
            dtype=np.float32,
        ).reshape(4, 1, 1)
        return values, np.ones_like(values, dtype=bool)
    crop_path = confine(workspace_root() / event["artifact_uri"], must_exist=True)
    if crop_path.is_symlink() or not crop_path.is_file():
        raise PreprocessingError("updater crop is not a regular workspace file")
    if _sha256(crop_path) != event["artifact_sha256"]:
        raise PreprocessingError("updater crop hash mismatch")
    with np.load(crop_path, allow_pickle=False) as payload:
        values = np.asarray(payload["values"], dtype=np.float32)
        mask = np.asarray(payload["mask"], dtype=bool)
    return _downsample(values, mask)


def compute_fold_normalizations(
    data: UpdaterEpisodeData,
    modalities: frozenset[str] = frozenset(MODALITY_CHANNELS),
) -> dict[int | str, dict[str, dict[str, list[float]]]]:
    """Compute channel statistics from fit storms with labelled queries.

    Parameters
    ----------
    data
        Verified episode tables with complete-storm assignments.
    modalities
        Non-empty subset of modalities required by the updater.

    Returns
    -------
    dict
        Per-model, per-modality means, scales, and valid-value counts. Events
        from storms without labelled queries do not contribute.

    Raises
    ------
    PreprocessingError
        If modalities or channel counts are invalid, or a required channel
        has no observed fit values.
    """
    if not modalities or not modalities <= set(MODALITY_CHANNELS):
        raise PreprocessingError("normalization modalities are invalid")
    multiyear = data.audit.get("schema") == MULTIYEAR_UPDATER_EPISODE_SCHEMA
    storm_assignments: dict[str, int | str] = {
        row["storm_id"]: (
            row["storm_temporal_role"]
            if multiyear
            else int(row["storm_outer_fold"])
        )
        for row in data.queries
    }
    fit_assignments_by_model: dict[int | str, list[int | str]] = {
        model_assignment: (
            [str(baseline["fit_role"])]
            if multiyear
            else [int(value) for value in baseline["fit_folds"]]
        )
        for model_assignment, baseline in data.baselines.items()
    }
    all_fit_assignments = {
        assignment
        for assignments in fit_assignments_by_model.values()
        for assignment in assignments
    }
    referenced_ids = {
        event_id for snapshot in data.snapshots for event_id in snapshot["event_ids"]
    }
    accumulators: dict[int | str, dict[str, dict[str, np.ndarray]]] = defaultdict(dict)
    for event_id in sorted(referenced_ids):
        event = data.events[event_id]
        assignment = storm_assignments.get(event["storm_id"])
        modality = event["modality"]
        if assignment not in all_fit_assignments or modality not in modalities:
            continue
        values, mask = _raw_event(event)
        channels = MODALITY_CHANNELS[modality]
        if values.shape[0] != channels:
            raise PreprocessingError("event channel count disagrees with modality")
        if modality not in accumulators[assignment]:
            accumulators[assignment][modality] = {
                "count": np.zeros(channels, dtype=np.int64),
                "sum": np.zeros(channels, dtype=np.float64),
                "sum_square": np.zeros(channels, dtype=np.float64),
            }
        accumulator = accumulators[assignment][modality]
        axes = tuple(range(1, values.ndim))
        accumulator["count"] += mask.sum(axis=axes)
        accumulator["sum"] += (values * mask).sum(axis=axes, dtype=np.float64)
        accumulator["sum_square"] += ((values * mask) ** 2).sum(axis=axes, dtype=np.float64)
    output: dict[int | str, dict[str, dict[str, list[float]]]] = {}
    for model_assignment in data.baselines:
        output[model_assignment] = {}
        fit_assignments = fit_assignments_by_model[model_assignment]
        for modality in sorted(modalities):
            channels = MODALITY_CHANNELS[modality]
            count = np.zeros(channels, dtype=np.int64)
            total = np.zeros(channels, dtype=np.float64)
            total_square = np.zeros(channels, dtype=np.float64)
            for assignment in fit_assignments:
                if modality not in accumulators[assignment]:
                    continue
                count += accumulators[assignment][modality]["count"]
                total += accumulators[assignment][modality]["sum"]
                total_square += accumulators[assignment][modality]["sum_square"]
            if np.any(count == 0):
                raise PreprocessingError(
                    f"model assignment {model_assignment} has an unseen {modality} channel"
                )
            mean = total / count
            variance = np.maximum(total_square / count - mean**2, 0.0)
            scale = np.sqrt(variance)
            scale[scale < 1e-6] = 1.0
            output[model_assignment][modality] = {
                "mean": mean.tolist(),
                "scale": scale.tolist(),
                "count": count.tolist(),
            }
    return output


class EventLoader:
    """Load normalized updater events with a bounded in-memory crop cache."""

    def __init__(
        self,
        events: dict[str, dict[str, Any]],
        normalization: dict[str, dict[str, list[float]]],
        *,
        cache_size: int = 256,
    ) -> None:
        """Initialize the instance with its configured inputs."""
        self.events = events
        self.normalization = normalization
        self.cache_size = cache_size
        self.cache: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()

    def _values(self, event_id: str) -> tuple[np.ndarray, np.ndarray]:
        """Return event values in model channel order."""
        if event_id in self.cache:
            values = self.cache.pop(event_id)
            self.cache[event_id] = values
            return values
        event = self.events[event_id]
        values, mask = _raw_event(event)
        statistics = self.normalization[event["modality"]]
        mean = np.asarray(statistics["mean"], dtype=np.float32)[:, None, None]
        scale = np.asarray(statistics["scale"], dtype=np.float32)[:, None, None]
        normalized = np.zeros_like(values, dtype=np.float32)
        np.divide(values - mean, scale, out=normalized, where=mask)
        normalized[~mask] = 0.0
        cached = (normalized, mask)
        self.cache[event_id] = cached
        if len(self.cache) > self.cache_size:
            self.cache.popitem(last=False)
        return cached

    def load(self, event_ids: list[str]) -> list[UpdaterEvent]:
        """Load one complete causal set in its canonical event-ID order."""
        output = []
        for event_id in sorted(set(event_ids)):
            event = self.events[event_id]
            values, mask = self._values(event_id)
            output.append(
                UpdaterEvent(
                    event_id=event_id,
                    modality=event["modality"],
                    acquisition_end=datetime.fromisoformat(event["acquisition_end"]),
                    available_at=datetime.fromisoformat(event["available_at"]),
                    values=values,
                    mask=mask,
                )
            )
        return output


__all__ = [
    "EventLoader",
    "UpdaterEpisodeData",
    "compute_fold_normalizations",
    "load_updater_episode_data",
]
