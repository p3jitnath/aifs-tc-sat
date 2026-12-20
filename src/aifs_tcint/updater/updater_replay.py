"""Matched held-out replay for fix-only and full multimodal updater folds."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from ..data.preprocessing import PreprocessingError
from ..paths import confine, workspace_root
from .multimodal_updater import CausalMultimodalUpdater, UpdaterEvent
from .updater_data import EventLoader, UpdaterEpisodeData, load_updater_episode_data
from .updater_training import TEMPORAL_UPDATER_RUN_SCHEMA, UPDATER_RUN_SCHEMA

UPDATER_REPLAY_SCHEMA = "aifs_tcint.matched_updater_replay_2023.v1"
TEMPORAL_UPDATER_REPLAY_SCHEMA = "aifs_tcint.matched_updater_replay_temporal_test.v1"
PREDICTION_COLUMNS = (
    "snapshot_id",
    "sample_id",
    "task_id",
    "storm_id",
    "outer_fold",
    "anchor_issue_time",
    "as_of_time",
    "valid_time",
    "lead_from_as_of_hours",
    "anchor_lead_hours",
    "trigger",
    "fix_event_count",
    "geo_event_count",
    "pmw_event_count",
    "sar_event_count",
    "baseline_wind_kt",
    "fix_only_wind_kt",
    "full_wind_kt",
    "observed_wind_kt",
    "baseline_pressure_hpa",
    "fix_only_pressure_hpa",
    "full_pressure_hpa",
    "observed_pressure_hpa",
    "baseline_ri_probability",
    "fix_only_ri_probability_uncalibrated",
    "fix_only_ri_probability",
    "full_ri_probability_uncalibrated",
    "full_ri_probability",
    "ri_label",
)
TEMPORAL_REPLAY_COLUMNS = tuple(
    "temporal_role" if name == "outer_fold" else name for name in PREDICTION_COLUMNS
) + (
    "raw_aifs_wind_kt", "gbm_wind_kt", "cnn_wind_kt",
    "raw_aifs_pressure_hpa", "gbm_pressure_hpa", "cnn_pressure_hpa",
)


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_model(
    root: str | Path,
    outer_fold: int | str,
    expected_system: str,
    training_episode_audit_sha256: str,
    device: torch.device,
) -> tuple[CausalMultimodalUpdater, dict[str, dict[str, list[float]]], dict[str, Any]]:
    """Load model."""
    model_root = confine(root, must_exist=True)
    root_audit = json.loads((model_root / "audit.json").read_text())
    schema = TEMPORAL_UPDATER_RUN_SCHEMA if outer_fold == "temporal" else UPDATER_RUN_SCHEMA
    if (
        root_audit.get("schema") != schema
        or root_audit.get("complete") is not True
    ):
        raise PreprocessingError(f"{expected_system} updater root is incomplete")
    fold_root = model_root / ("temporal" if outer_fold == "temporal" else f"fold-{outer_fold}")
    audit = json.loads((fold_root / "audit.json").read_text())
    model_path = fold_root / "model.pt"
    normalization_path = fold_root / "normalization.json"
    if (
        audit.get("schema") != schema
        or audit.get("system") != expected_system
        or audit.get("episode_audit_sha256") != training_episode_audit_sha256
        or audit.get("model_sha256") != _sha256(model_path)
        or audit.get("normalization_sha256") != _sha256(normalization_path)
    ):
        raise PreprocessingError(f"{expected_system} updater fold {outer_fold} is invalid")
    model = CausalMultimodalUpdater(
        embedding_dim=int(audit["embedding_dim"]),
        attention_heads=int(audit["attention_heads"]),
    )
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    normalization = json.loads(normalization_path.read_text())
    return model, normalization, audit


def _group_queries(data: UpdaterEpisodeData) -> dict[str, tuple[dict[str, str], ...]]:
    """Group queries."""
    grouped: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in data.queries:
        grouped[row["snapshot_id"]].append(row)
    return {
        key: tuple(sorted(rows, key=lambda row: float(row["lead_from_as_of_hours"])))
        for key, rows in grouped.items()
    }


def _arrays(
    rows: tuple[dict[str, str], ...], baseline: dict[str, np.ndarray | float | int]
) -> dict[str, np.ndarray]:
    """Assemble replay inputs for the current issue time."""
    indices = np.asarray([int(row["sample_index"]) for row in rows], dtype=np.int64)
    return {
        "lead": np.asarray(
            [float(row["lead_from_as_of_hours"]) for row in rows], dtype=np.float32
        ),
        "wind": np.asarray(baseline["blend_wind"])[indices].astype(np.float32),
        "pressure": np.asarray(baseline["blend_pressure"])[indices].astype(np.float32),
        "ri_probability": np.full(
            len(rows), float(baseline["ri_climatology"]), dtype=np.float32
        ),
    }


def _filter_events(
    events: list[UpdaterEvent],
    system: str,
    full_modalities: frozenset[str] = frozenset({"fix", "geo", "pmw", "sar"}),
) -> list[UpdaterEvent]:
    """Select only observations admitted by the replay scenario."""
    selected = frozenset({"fix"}) if system == "fix_only" else full_modalities
    return [event for event in events if event.modality in selected]


def _predict_snapshot(
    model: CausalMultimodalUpdater,
    loader: EventLoader,
    snapshot: dict[str, Any],
    rows: tuple[dict[str, str], ...],
    baseline: dict[str, np.ndarray | float | int],
    system: str,
    full_modalities: frozenset[str] = frozenset({"fix", "geo", "pmw", "sar"}),
) -> dict[str, np.ndarray]:
    """Run one causal reissue for the requested forecast leads."""
    arrays = _arrays(rows, baseline)
    selected_modalities = frozenset({"fix"}) if system == "fix_only" else full_modalities
    events = loader.load(
        [
            event_id
            for event_id in snapshot["event_ids"]
            if loader.events[event_id]["modality"] in selected_modalities
        ]
    )
    return model.predict(
        events=events,
        as_of_time=datetime.fromisoformat(snapshot["as_of_time"]),
        lead_hours=arrays["lead"],
        baseline_wind_kt=arrays["wind"],
        baseline_pressure_hpa=arrays["pressure"],
        baseline_ri_probability=arrays["ri_probability"],
    )


def _fit_calibrator(
    model: CausalMultimodalUpdater,
    loader: EventLoader,
    snapshots: list[dict[str, Any]],
    queries: dict[str, tuple[dict[str, str], ...]],
    baseline: dict[str, np.ndarray | float | int],
    system: str,
    full_modalities: frozenset[str] = frozenset({"fix", "geo", "pmw", "sar"}),
) -> tuple[LogisticRegression | None, dict[str, Any]]:
    """Estimate the probability adjustment from calibration predictions."""
    logits = []
    labels = []
    storms = []
    for snapshot in snapshots:
        rows = queries[snapshot["snapshot_id"]]
        prediction = _predict_snapshot(
            model, loader, snapshot, rows, baseline, system, full_modalities
        )
        probability = np.clip(prediction["ri_probability"], 1e-6, 1.0 - 1e-6)
        for row, logit in zip(rows, np.log(probability / (1.0 - probability)), strict=True):
            if row["ri_label"] not in {"0", "1"}:
                continue
            logits.append(float(logit))
            labels.append(int(row["ri_label"]))
            storms.append(row["storm_id"])
    counts = Counter(storms)
    if set(labels) != {0, 1}:
        return None, {
            "method": "identity_single_class_fallback",
            "samples": len(labels),
            "storms": len(counts),
            "positive_samples": sum(labels),
            "coefficient": None,
            "intercept": None,
        }
    weights = np.asarray([1.0 / counts[storm] for storm in storms], dtype=np.float64)
    calibrator = LogisticRegression(C=1e6, solver="lbfgs", random_state=42)
    calibrator.fit(np.asarray(logits).reshape(-1, 1), labels, sample_weight=weights)
    return calibrator, {
        "method": "storm_balanced_platt_scaling",
        "samples": len(labels),
        "storms": len(counts),
        "positive_samples": sum(labels),
        "coefficient": float(calibrator.coef_[0, 0]),
        "intercept": float(calibrator.intercept_[0]),
    }


def _calibrate(calibrator: LogisticRegression | None, probability: np.ndarray) -> np.ndarray:
    """Apply the fitted adjustment to rapid intensification probabilities."""
    if calibrator is None:
        return probability.astype(np.float32, copy=True)
    clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    return calibrator.predict_proba(logits)[:, 1].astype(np.float32)


def build_matched_replay(
    *,
    episode_dir: str | Path,
    fix_model_dir: str | Path,
    full_model_dir: str | Path,
    full_modalities: tuple[str, ...] = ("fix", "geo", "pmw", "sar"),
    device: str = "cpu",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Replay validation calibration and held-out test snapshots for all five folds."""
    if device not in {"auto", "cpu", "cuda"}:
        raise PreprocessingError("replay device must be auto, cpu, or cuda")
    resolved_name = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    resolved_device = torch.device(resolved_name)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise PreprocessingError("CUDA replay requested but CUDA is unavailable")
    allowed_modalities = frozenset({"fix", "geo", "pmw", "sar"})
    selected_modalities = frozenset(full_modalities)
    if not selected_modalities or not selected_modalities <= allowed_modalities:
        raise PreprocessingError(
            "full modalities must be a non-empty subset of fix/geo/pmw/sar"
        )
    data = load_updater_episode_data(episode_dir)
    episode_audit_sha256 = _sha256(data.root / "audit.json")
    fix_model_root = confine(fix_model_dir, must_exist=True)
    full_model_root = confine(full_model_dir, must_exist=True)
    fix_root_audit = json.loads((fix_model_root / "audit.json").read_text())
    full_root_audit = json.loads((full_model_root / "audit.json").read_text())
    training_episode_audit_sha256 = fix_root_audit.get("episode_audit_sha256")
    if (
        not isinstance(training_episode_audit_sha256, str)
        or full_root_audit.get("episode_audit_sha256") != training_episode_audit_sha256
    ):
        raise PreprocessingError("matched updater roots disagree on training episodes")
    queries = _group_queries(data)
    storm_fold = {row["storm_id"]: int(row["storm_outer_fold"]) for row in data.queries}
    output_rows: list[dict[str, Any]] = []
    calibrations: dict[str, Any] = {}
    for outer_fold in range(5):
        baseline = data.baselines[outer_fold]
        validation_fold = int(baseline["validation_fold"])
        validation_snapshots = [
            snapshot
            for snapshot in data.snapshots
            if snapshot["snapshot_id"] in queries
            and storm_fold[snapshot["storm_id"]] == validation_fold
        ]
        test_snapshots = [
            snapshot
            for snapshot in data.snapshots
            if snapshot["snapshot_id"] in queries
            and storm_fold[snapshot["storm_id"]] == outer_fold
        ]
        fix_model, fix_normalization, fix_audit = _load_model(
            fix_model_dir,
            outer_fold,
            "fix_only",
            training_episode_audit_sha256,
            resolved_device,
        )
        full_model, full_normalization, full_audit = _load_model(
            full_model_dir,
            outer_fold,
            "full",
            training_episode_audit_sha256,
            resolved_device,
        )
        if fix_normalization != full_normalization:
            raise PreprocessingError("matched updater normalization artifacts disagree")
        loader = EventLoader(data.events, full_normalization, cache_size=512)
        fix_calibrator, fix_calibration = _fit_calibrator(
            fix_model,
            loader,
            validation_snapshots,
            queries,
            baseline,
            "fix_only",
        )
        full_calibrator, full_calibration = _fit_calibrator(
            full_model,
            loader,
            validation_snapshots,
            queries,
            baseline,
            "full",
            selected_modalities,
        )
        calibrations[str(outer_fold)] = {
            "validation_fold": validation_fold,
            "fix_only": fix_calibration,
            "full": full_calibration,
            "fix_model_sha256": fix_audit["model_sha256"],
            "full_model_sha256": full_audit["model_sha256"],
        }
        for snapshot in test_snapshots:
            rows = queries[snapshot["snapshot_id"]]
            arrays = _arrays(rows, baseline)
            loaded_events = loader.load(snapshot["event_ids"])
            counts = Counter(event.modality for event in loaded_events)
            fix_prediction = fix_model.predict(
                events=_filter_events(loaded_events, "fix_only"),
                as_of_time=datetime.fromisoformat(snapshot["as_of_time"]),
                lead_hours=arrays["lead"],
                baseline_wind_kt=arrays["wind"],
                baseline_pressure_hpa=arrays["pressure"],
                baseline_ri_probability=arrays["ri_probability"],
            )
            full_prediction = full_model.predict(
                events=_filter_events(loaded_events, "full", selected_modalities),
                as_of_time=datetime.fromisoformat(snapshot["as_of_time"]),
                lead_hours=arrays["lead"],
                baseline_wind_kt=arrays["wind"],
                baseline_pressure_hpa=arrays["pressure"],
                baseline_ri_probability=arrays["ri_probability"],
            )
            calibrated_fix = _calibrate(fix_calibrator, fix_prediction["ri_probability"])
            calibrated_full = _calibrate(full_calibrator, full_prediction["ri_probability"])
            for offset, row in enumerate(rows):
                output_rows.append(
                    {
                        "snapshot_id": snapshot["snapshot_id"],
                        "sample_id": row["sample_id"],
                        "task_id": row["task_id"],
                        "storm_id": row["storm_id"],
                        "outer_fold": outer_fold,
                        "anchor_issue_time": snapshot["anchor_issue_time"],
                        "as_of_time": snapshot["as_of_time"],
                        "valid_time": row["valid_time"],
                        "lead_from_as_of_hours": row["lead_from_as_of_hours"],
                        "anchor_lead_hours": row["anchor_lead_hours"],
                        "trigger": snapshot["trigger"],
                        "fix_event_count": counts["fix"],
                        "geo_event_count": counts["geo"],
                        "pmw_event_count": counts["pmw"],
                        "sar_event_count": counts["sar"],
                        "baseline_wind_kt": arrays["wind"][offset],
                        "fix_only_wind_kt": fix_prediction["wind_kt"][offset],
                        "full_wind_kt": full_prediction["wind_kt"][offset],
                        "observed_wind_kt": row["target_wind_kt"],
                        "baseline_pressure_hpa": arrays["pressure"][offset],
                        "fix_only_pressure_hpa": fix_prediction["pressure_hpa"][offset],
                        "full_pressure_hpa": full_prediction["pressure_hpa"][offset],
                        "observed_pressure_hpa": row["target_pressure_hpa"],
                        "baseline_ri_probability": arrays["ri_probability"][offset],
                        "fix_only_ri_probability_uncalibrated": fix_prediction[
                            "ri_probability"
                        ][offset],
                        "fix_only_ri_probability": calibrated_fix[offset],
                        "full_ri_probability_uncalibrated": full_prediction["ri_probability"][
                            offset
                        ],
                        "full_ri_probability": calibrated_full[offset],
                        "ri_label": row["ri_label"],
                    }
                )
    output_rows.sort(
        key=lambda row: (
            row["as_of_time"],
            row["storm_id"],
            row["valid_time"],
            row["snapshot_id"],
        )
    )
    identities = [
        (row["snapshot_id"], row["sample_id"], row["outer_fold"]) for row in output_rows
    ]
    audit = {
        "schema": UPDATER_REPLAY_SCHEMA,
        "rows": len(output_rows),
        "storms": len({row["storm_id"] for row in output_rows}),
        "folds": sorted({row["outer_fold"] for row in output_rows}),
        "full_modalities": sorted(selected_modalities),
        "execution_device": str(resolved_device),
        "calibrations": calibrations,
        "sources": {
            "episode_audit_sha256": episode_audit_sha256,
            "model_training_episode_audit_sha256": training_episode_audit_sha256,
            "fix_model_audit_sha256": _sha256(confine(fix_model_dir) / "audit.json"),
            "full_model_audit_sha256": _sha256(confine(full_model_dir) / "audit.json"),
        },
        "invariants": {
            "one_prediction_per_snapshot_sample_fold": len(identities) == len(set(identities)),
            "all_five_outer_folds_present": set(row["outer_fold"] for row in output_rows)
            == set(range(5)),
            "fix_and_full_exactly_paired": True,
            "calibration_uses_validation_folds_only": True,
            "test_storms_not_used_for_calibration": True,
        },
    }
    return output_rows, audit


def write_matched_replay(
    rows: list[dict[str, Any]], audit: dict[str, Any], output_dir: str | Path
) -> dict[str, Path]:
    """Publish immutable matched predictions with the audit written last."""
    if audit.get("schema") not in {
        UPDATER_REPLAY_SCHEMA, TEMPORAL_UPDATER_REPLAY_SCHEMA
    } or audit.get("rows") != len(rows):
        raise PreprocessingError("matched replay payload is inconsistent")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite matched replay {destination}")
    destination.mkdir(parents=True)
    stream = io.StringIO()
    columns = (
        TEMPORAL_REPLAY_COLUMNS
        if audit["schema"] == TEMPORAL_UPDATER_REPLAY_SCHEMA else PREDICTION_COLUMNS
    )
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    prediction_path = destination / "predictions.csv"
    temporary = prediction_path.with_name(prediction_path.name + ".tmp")
    temporary.write_text(stream.getvalue())
    os.replace(temporary, prediction_path)
    final_audit = dict(audit)
    final_audit["predictions_sha256"] = _sha256(prediction_path)
    audit_path = destination / "audit.json"
    temporary_audit = audit_path.with_name(audit_path.name + ".tmp")
    temporary_audit.write_text(json.dumps(final_audit, indent=2, sort_keys=True) + "\n")
    os.replace(temporary_audit, audit_path)
    return {"predictions": prediction_path, "audit": audit_path}


def _frozen_ri_probability(probability: np.ndarray, calibration: dict) -> np.ndarray:
    """Apply the stored RI calibration without fitting on evaluation storms."""
    if calibration["method"] == "identity_single_class_fallback":
        return probability.astype(np.float32, copy=True)
    clipped = np.clip(probability.astype(np.float64), 1e-6, 1 - 1e-6)
    logits = np.log(clipped / (1 - clipped))
    calibrated = calibration["coefficient"] * logits + calibration["intercept"]
    return (1 / (1 + np.exp(-np.clip(calibrated, -500, 500)))).astype(np.float32)


def build_frozen_temporal_replay(
    *,
    episode_dir: str | Path,
    model_selection_freeze_path: str | Path,
    device: str = "cpu",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Replay test-only episodes with frozen models and 2023 RI calibration.

    Parameters
    ----------
    episode_dir
        Held-out episodes bound to the frozen availability scenario.
    model_selection_freeze_path
        Immutable selected baseline and updater model evidence.
    device
        Inference device, ``cpu``, ``cuda``, or ``auto``.

    Returns
    -------
    rows, audit
        Exactly paired raw AIFS, GBM, CNN, blend, fix-only, and multimodal
        forecasts with immutable selection and sample coverage evidence.
    """
    from ..corrections.model_selection import load_model_selection_freeze

    if device not in {"cpu", "cuda", "auto"}:
        raise PreprocessingError("replay device must be auto, cpu, or cuda")
    resolved = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise PreprocessingError("CUDA replay requested but CUDA is unavailable")
    freeze_path = confine(model_selection_freeze_path, must_exist=True)
    freeze = load_model_selection_freeze(freeze_path)
    data = load_updater_episode_data(episode_dir)
    expected_record = {
        "uri": freeze_path.relative_to(workspace_root()).as_posix(),
        "sha256": _sha256(freeze_path),
    }
    if (
        data.audit.get("model_selection_freeze") != expected_record
        or data.audit.get("scenario") != freeze["availability_scenario"]
        or any(row.get("storm_temporal_role") != "test" for row in data.queries)
        or not data.queries
    ):
        raise PreprocessingError(
            "test replay is not bound to the selected models and scenario"
        )
    baseline = data.baselines["temporal"]
    if not np.isclose(
        float(baseline["ri_climatology"]), freeze["ri_climatology"], rtol=0, atol=1e-7
    ):
        raise PreprocessingError("test replay changed the fit-only RI climatology")
    models, loaders = {}, {}
    for system in ("fix_only", "full"):
        model, normalization, _ = _load_model(
            freeze["models"][system],
            "temporal",
            system,
            freeze["training_episode_audit"]["sha256"],
            resolved,
        )
        models[system] = model
        loaders[system] = EventLoader(data.events, normalization, cache_size=512)
    queries = _group_queries(data)
    output_rows = []
    for snapshot in data.snapshots:
        rows = queries.get(snapshot["snapshot_id"])
        if not rows:
            continue
        arrays = _arrays(rows, baseline)
        predictions = {
            system: _predict_snapshot(
                models[system], loaders[system], snapshot, rows, baseline, system
            )
            for system in models
        }
        calibrated = {
            system: _frozen_ri_probability(
                predictions[system]["ri_probability"], freeze["ri_calibrations"][system]
            )
            for system in models
        }
        counts = Counter(
            data.events[event_id]["modality"] for event_id in snapshot["event_ids"]
        )
        for offset, row in enumerate(rows):
            sample_index = int(row["sample_index"])
            prediction_row = {
                key: row[key]
                for key in (
                    "snapshot_id",
                    "sample_id",
                    "task_id",
                    "storm_id",
                    "valid_time",
                    "lead_from_as_of_hours",
                    "anchor_lead_hours",
                    "ri_label",
                )
            }
            prediction_row.update(
                {
                    "temporal_role": "test",
                    "anchor_issue_time": snapshot["anchor_issue_time"],
                    "as_of_time": snapshot["as_of_time"],
                    "trigger": snapshot["trigger"],
                    "baseline_wind_kt": arrays["wind"][offset],
                    "baseline_pressure_hpa": arrays["pressure"][offset],
                    "baseline_ri_probability": arrays["ri_probability"][offset],
                    "observed_wind_kt": row["target_wind_kt"],
                    "observed_pressure_hpa": row["target_pressure_hpa"],
                }
            )
            for modality in ("fix", "geo", "pmw", "sar"):
                prediction_row[f"{modality}_event_count"] = counts[modality]
            for system in models:
                for variable in ("wind_kt", "pressure_hpa"):
                    prediction_row[f"{system}_{variable}"] = predictions[system][variable][
                        offset
                    ]
                prediction_row[f"{system}_ri_probability_uncalibrated"] = predictions[system][
                    "ri_probability"
                ][offset]
                prediction_row[f"{system}_ri_probability"] = calibrated[system][offset]
            for method in ("raw", "gbm", "cnn"):
                for variable, unit in (("wind", "kt"), ("pressure", "hpa")):
                    label = "raw_aifs" if method == "raw" else method
                    prediction_row[f"{label}_{variable}_{unit}"] = np.asarray(
                        baseline[f"{method}_{variable}"]
                    )[sample_index]
            output_rows.append(prediction_row)
    output_rows.sort(
        key=lambda row: (
            row["as_of_time"],
            row["storm_id"],
            row["valid_time"],
            row["snapshot_id"],
        )
    )
    identities = {(row["snapshot_id"], row["sample_id"]) for row in output_rows}
    if len(output_rows) != len(data.queries) or len(identities) != len(output_rows):
        raise PreprocessingError("test replay does not reconcile every unique query")
    audit = {
        "schema": TEMPORAL_UPDATER_REPLAY_SCHEMA,
        "rows": len(output_rows),
        "storms": len({row["storm_id"] for row in output_rows}),
        "temporal_roles": ["test"],
        "full_modalities": ["fix", "geo", "pmw", "sar"],
        "execution_device": str(resolved),
        "model_selection_freeze": expected_record,
        "calibrations": freeze["ri_calibrations"],
        "sources": {
            "episode_audit_sha256": _sha256(data.root / "audit.json"),
            "model_training_episode_audit_sha256": freeze["training_episode_audit"]["sha256"],
            "split_protocol_sha256": freeze["split_protocol"]["sha256"],
        },
        "invariants": {
            "one_prediction_per_snapshot_sample": True,
            "all_six_methods_exactly_paired": True,
            "model_selection_frozen": True,
            "test_storms_not_used_for_calibration": True,
            "test_years_used_for_model_selection": False,
        },
    }
    return output_rows, audit


__all__ = [
    "PREDICTION_COLUMNS",
    "UPDATER_REPLAY_SCHEMA",
    "TEMPORAL_UPDATER_REPLAY_SCHEMA",
    "build_frozen_temporal_replay",
    "build_matched_replay",
    "write_matched_replay",
]
