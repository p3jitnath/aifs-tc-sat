"""Held-out same-issuance counterfactuals for newly arrived satellite events."""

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
import pandas as pd
import torch

from ..data.preprocessing import PreprocessingError
from ..evaluation.input_ablation_evaluation import _paired_summary, _storm_metric_rows
from ..paths import confine
from .updater_data import EventLoader, load_updater_episode_data
from .updater_replay import _arrays, _group_queries, _load_model

ARRIVAL_REPLAY_SCHEMA = "aifs_tcint.satellite_arrival_counterfactual_2023.v1"
ARRIVAL_EVALUATION_SCHEMA = "aifs_tcint.satellite_arrival_evaluation_2023.v1"
ARRIVAL_COLUMNS = (
    "snapshot_id",
    "sample_id",
    "task_id",
    "storm_id",
    "outer_fold",
    "anchor_issue_time",
    "as_of_time",
    "valid_time",
    "lead_from_as_of_hours",
    "satellite_arrival_index",
    "added_satellite_event_ids_json",
    "added_geo_count",
    "added_pmw_count",
    "added_sar_count",
    "without_arrival_wind_kt",
    "with_arrival_wind_kt",
    "observed_wind_kt",
    "without_arrival_pressure_hpa",
    "with_arrival_pressure_hpa",
    "observed_pressure_hpa",
    "without_arrival_ri_probability",
    "with_arrival_ri_probability",
    "ri_label",
)


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _calibrate_saved(probability: np.ndarray, specification: dict[str, Any]) -> np.ndarray:
    """Apply probability calibration to the archived forecasts."""
    if specification["method"] == "identity_single_class_fallback":
        return probability.astype(np.float32, copy=True)
    if specification["method"] != "storm_balanced_platt_scaling":
        raise PreprocessingError("arrival replay calibration method is unsupported")
    clipped = np.clip(probability, 1e-6, 1.0 - 1e-6)
    logits = np.log(clipped / (1.0 - clipped))
    calibrated_logit = np.clip(
        float(specification["coefficient"]) * logits + float(specification["intercept"]),
        -80.0,
        80.0,
    )
    calibrated = 1.0 / (1.0 + np.exp(-calibrated_logit))
    return calibrated.astype(np.float32)


def _arrival_snapshots(
    snapshots: tuple[dict[str, Any], ...], events: dict[str, dict[str, Any]]
) -> list[tuple[dict[str, Any], tuple[str, ...], int]]:
    """Group available events by the time of forecast revision."""
    by_task: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for snapshot in snapshots:
        by_task[snapshot["task_id"]].append(snapshot)
    selected = []
    for task_id in sorted(by_task):
        previous_ids: set[str] = set()
        satellite_arrival_index = 0
        for snapshot in sorted(
            by_task[task_id], key=lambda row: (row["as_of_time"], row["snapshot_id"])
        ):
            current_ids = set(snapshot["event_ids"])
            added_satellite_ids = tuple(
                sorted(
                    event_id
                    for event_id in current_ids - previous_ids
                    if events[event_id]["modality"] in {"geo", "pmw", "sar"}
                )
            )
            if "event_arrival" in snapshot["trigger"] and added_satellite_ids:
                satellite_arrival_index += 1
                selected.append((snapshot, added_satellite_ids, satellite_arrival_index))
            previous_ids = current_ids
    return selected


def build_arrival_counterfactual(
    *,
    episode_dir: str | Path,
    full_model_dir: str | Path,
    canonical_replay_dir: str | Path,
    device: str = "cpu",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Predict with and without newly selected satellites at the same held-out issuance."""
    if device not in {"auto", "cpu", "cuda"}:
        raise PreprocessingError("arrival replay device must be auto, cpu, or cuda")
    resolved_name = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    resolved_device = torch.device(resolved_name)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise PreprocessingError("CUDA arrival replay requested but CUDA is unavailable")
    data = load_updater_episode_data(episode_dir)
    episode_audit_sha256 = _sha256(data.root / "audit.json")
    model_root = confine(full_model_dir, must_exist=True)
    model_root_audit_path = model_root / "audit.json"
    model_root_audit = json.loads(model_root_audit_path.read_text())
    training_episode_audit_sha256 = model_root_audit.get("episode_audit_sha256")
    replay_root = confine(canonical_replay_dir, must_exist=True)
    replay_audit_path = replay_root / "audit.json"
    replay_audit = json.loads(replay_audit_path.read_text())
    if replay_audit.get("sources", {}).get(
        "episode_audit_sha256"
    ) != episode_audit_sha256 or replay_audit.get("sources", {}).get(
        "full_model_audit_sha256"
    ) != _sha256(model_root_audit_path):
        raise PreprocessingError("arrival inputs disagree with canonical replay")
    queries = _group_queries(data)
    storm_fold = {row["storm_id"]: int(row["storm_outer_fold"]) for row in data.queries}
    arrivals = _arrival_snapshots(data.snapshots, data.events)
    output_rows = []
    fold_model_hashes = {}
    for outer_fold in range(5):
        model, normalization, model_audit = _load_model(
            model_root,
            outer_fold,
            "full",
            training_episode_audit_sha256,
            resolved_device,
        )
        fold_model_hashes[str(outer_fold)] = model_audit["model_sha256"]
        loader = EventLoader(data.events, normalization, cache_size=512)
        calibration = replay_audit["calibrations"][str(outer_fold)]["full"]
        baseline = data.baselines[outer_fold]
        for snapshot, added_satellite_ids, arrival_index in arrivals:
            if (
                storm_fold[snapshot["storm_id"]] != outer_fold
                or snapshot["snapshot_id"] not in queries
            ):
                continue
            query_rows = queries[snapshot["snapshot_id"]]
            arrays = _arrays(query_rows, baseline)
            current_events = loader.load(snapshot["event_ids"])
            added_set = set(added_satellite_ids)
            counterfactual_events = [
                event for event in current_events if event.event_id not in added_set
            ]
            prediction_arguments = {
                "as_of_time": datetime.fromisoformat(snapshot["as_of_time"]),
                "lead_hours": arrays["lead"],
                "baseline_wind_kt": arrays["wind"],
                "baseline_pressure_hpa": arrays["pressure"],
                "baseline_ri_probability": arrays["ri_probability"],
            }
            without_arrival = model.predict(
                events=counterfactual_events, **prediction_arguments
            )
            with_arrival = model.predict(events=current_events, **prediction_arguments)
            without_probability = _calibrate_saved(
                without_arrival["ri_probability"], calibration
            )
            with_probability = _calibrate_saved(with_arrival["ri_probability"], calibration)
            added_counts = Counter(
                data.events[event_id]["modality"] for event_id in added_satellite_ids
            )
            event_ids_json = json.dumps(added_satellite_ids, separators=(",", ":"))
            for offset, query in enumerate(query_rows):
                output_rows.append(
                    {
                        "snapshot_id": snapshot["snapshot_id"],
                        "sample_id": query["sample_id"],
                        "task_id": snapshot["task_id"],
                        "storm_id": snapshot["storm_id"],
                        "outer_fold": outer_fold,
                        "anchor_issue_time": snapshot["anchor_issue_time"],
                        "as_of_time": snapshot["as_of_time"],
                        "valid_time": query["valid_time"],
                        "lead_from_as_of_hours": query["lead_from_as_of_hours"],
                        "satellite_arrival_index": arrival_index,
                        "added_satellite_event_ids_json": event_ids_json,
                        "added_geo_count": added_counts["geo"],
                        "added_pmw_count": added_counts["pmw"],
                        "added_sar_count": added_counts["sar"],
                        "without_arrival_wind_kt": without_arrival["wind_kt"][offset],
                        "with_arrival_wind_kt": with_arrival["wind_kt"][offset],
                        "observed_wind_kt": query["target_wind_kt"],
                        "without_arrival_pressure_hpa": without_arrival["pressure_hpa"][
                            offset
                        ],
                        "with_arrival_pressure_hpa": with_arrival["pressure_hpa"][offset],
                        "observed_pressure_hpa": query["target_pressure_hpa"],
                        "without_arrival_ri_probability": without_probability[offset],
                        "with_arrival_ri_probability": with_probability[offset],
                        "ri_label": query["ri_label"],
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
    represented_storms = {row["storm_id"] for row in output_rows}
    audit = {
        "schema": ARRIVAL_REPLAY_SCHEMA,
        "rows": len(output_rows),
        "arrival_snapshots": len({row["snapshot_id"] for row in output_rows}),
        "storms": len(represented_storms),
        "storms_without_eligible_satellite_arrivals": sorted(
            set(storm_fold) - represented_storms
        ),
        "folds": sorted({row["outer_fold"] for row in output_rows}),
        "execution_device": str(resolved_device),
        "fold_model_sha256": fold_model_hashes,
        "sources": {
            "episode_audit_sha256": episode_audit_sha256,
            "model_root_audit_sha256": _sha256(model_root_audit_path),
            "canonical_replay_audit_sha256": _sha256(replay_audit_path),
        },
        "invariants": {
            "one_row_per_snapshot_sample_fold": len(identities) == len(set(identities)),
            "all_five_outer_folds_present": {row["outer_fold"] for row in output_rows}
            == set(range(5)),
            "every_counterfactual_removes_new_satellite_events": all(
                row["added_geo_count"] + row["added_pmw_count"] + row["added_sar_count"] > 0
                for row in output_rows
            ),
            "same_issuance_valid_time_and_target": True,
            "identical_model_weights_and_calibration": True,
        },
        "scope": "frozen_model_marginal_arrival_sensitivity_not_causal_attribution",
    }
    if not output_rows or not all(audit["invariants"].values()):
        raise PreprocessingError("arrival counterfactual invariants failed")
    return output_rows, audit


def write_arrival_counterfactual(
    rows: list[dict[str, Any]], audit: dict[str, Any], output_dir: str | Path
) -> dict[str, Path]:
    """Publish immutable arrival-counterfactual predictions and audit."""
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite arrival replay {destination}")
    destination.mkdir(parents=True)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=ARRIVAL_COLUMNS, lineterminator="\n")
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


def evaluate_arrival_counterfactual(
    *, prediction_path: str | Path, bootstrap_replicates: int = 10_000, seed: int = 20260804
) -> dict[str, Any]:
    """Score with-arrival minus without-arrival error on identical held-out forecasts."""
    source = confine(prediction_path, must_exist=True)
    audit_path = source.parent / "audit.json"
    audit = json.loads(audit_path.read_text())
    if audit.get("schema") != ARRIVAL_REPLAY_SCHEMA or audit.get(
        "predictions_sha256"
    ) != _sha256(source):
        raise PreprocessingError("arrival counterfactual replay is invalid")
    frame = pd.read_csv(source)
    if len(frame) != audit.get("rows"):
        raise PreprocessingError("arrival counterfactual row count disagrees")
    renamed = frame.rename(
        columns={
            "without_arrival_wind_kt": "reference_wind_kt",
            "with_arrival_wind_kt": "candidate_wind_kt",
            "without_arrival_pressure_hpa": "reference_pressure_hpa",
            "with_arrival_pressure_hpa": "candidate_pressure_hpa",
            "without_arrival_ri_probability": "reference_ri_probability",
            "with_arrival_ri_probability": "candidate_ri_probability",
        }
    )
    reference_scores = _storm_metric_rows(renamed, "reference")
    candidate_scores = _storm_metric_rows(renamed, "candidate")
    by_modality = {}
    for modality in ("geo", "pmw", "sar"):
        group = renamed[renamed[f"added_{modality}_count"] > 0]
        if len(group):
            by_modality[modality] = {
                "rows": len(group),
                "arrival_snapshots": int(group["snapshot_id"].nunique()),
                "storm_balanced": _paired_summary(
                    _storm_metric_rows(group, "reference"),
                    _storm_metric_rows(group, "candidate"),
                    replicates=bootstrap_replicates,
                    seed=seed + {"geo": 1, "pmw": 2, "sar": 3}[modality],
                ),
            }
    arrival_group = pd.cut(
        renamed["satellite_arrival_index"],
        bins=[0, 1, 2, 3, 4, 5, 10, 20, np.inf],
        labels=["1", "2", "3", "4", "5", "6-10", "11-20", "21+"],
    )
    by_arrival_index = {}
    for group_index, (label, group) in enumerate(
        renamed.assign(arrival_group=arrival_group).groupby(
            "arrival_group", observed=True, sort=True
        )
    ):
        by_arrival_index[str(label)] = {
            "rows": len(group),
            "arrival_snapshots": int(group["snapshot_id"].nunique()),
            "storm_balanced": _paired_summary(
                _storm_metric_rows(group, "reference"),
                _storm_metric_rows(group, "candidate"),
                replicates=bootstrap_replicates,
                seed=seed + 100 + group_index,
            ),
        }
    return {
        "schema": ARRIVAL_EVALUATION_SCHEMA,
        "rows": len(frame),
        "arrival_snapshots": int(frame["snapshot_id"].nunique()),
        "storms": int(frame["storm_id"].nunique()),
        "storm_balanced": _paired_summary(
            reference_scores,
            candidate_scores,
            replicates=bootstrap_replicates,
            seed=seed,
        ),
        "by_added_modality": by_modality,
        "by_satellite_arrival_index": by_arrival_index,
        "sources": {
            "predictions_sha256": _sha256(source),
            "replay_audit_sha256": _sha256(audit_path),
        },
        "scope": "frozen_model_marginal_arrival_sensitivity_not_causal_attribution",
    }


def write_arrival_evaluation(diagnostics: dict[str, Any], output_dir: str | Path) -> Path:
    """Publish immutable arrival diagnostics."""
    if diagnostics.get("schema") != ARRIVAL_EVALUATION_SCHEMA:
        raise PreprocessingError("arrival evaluation schema is unsupported")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite arrival evaluation {destination}")
    destination.mkdir(parents=True)
    path = destination / "diagnostics.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)
    return path


__all__ = [
    "ARRIVAL_EVALUATION_SCHEMA",
    "ARRIVAL_REPLAY_SCHEMA",
    "build_arrival_counterfactual",
    "evaluate_arrival_counterfactual",
    "write_arrival_counterfactual",
    "write_arrival_evaluation",
]
