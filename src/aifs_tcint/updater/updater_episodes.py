"""Fold-safe updater episode index for the 2023 intermittent replay."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..baseline.baseline_dataset import MULTIYEAR_BASELINE_DATASET_SCHEMA
from ..baseline.baseline_models import (
    _float_column,
    load_baseline_data,
    predict_baseline_fold_all,
    predict_baseline_temporal_all,
    predict_frozen_temporal_baseline,
)
from ..data.multiyear_splits import MULTIYEAR_SPLIT_SCHEMA
from ..data.preprocessing import PreprocessingError
from ..data.splits_2023 import FOLD_SCHEMA
from ..fixes.fix_events import FIX_EVENT_SCHEMA, MULTIYEAR_FIX_EVENT_SCHEMA
from ..observations.satellite_crops import (
    CROP_WORKLIST_SCHEMA,
    MULTIYEAR_CROP_WORKLIST_SCHEMA,
    SATELLITE_CROP_SCHEMA,
)
from ..observations.satellite_events import (
    MULTIYEAR_SATELLITE_EVENT_SCHEMA,
    SATELLITE_EVENT_SCHEMA,
)
from ..paths import confine, workspace_root
from .intermittent_replay import (
    MULTIYEAR_REPLAY_SCHEDULE_SCHEMA,
    REPLAY_SCHEDULE_SCHEMA,
    IntermittentAvailabilityScenario,
)

UPDATER_EPISODE_SCHEMA = "aifs_tcint.updater_episodes_2023.v2"
MULTIYEAR_UPDATER_EPISODE_SCHEMA = "aifs_tcint.updater_episodes_multiyear.v1"
QUERY_COLUMNS = (
    "snapshot_id",
    "sample_index",
    "sample_id",
    "task_id",
    "storm_id",
    "storm_outer_fold",
    "as_of_time",
    "valid_time",
    "lead_from_as_of_hours",
    "anchor_lead_hours",
    "target_wind_kt",
    "target_pressure_hpa",
    "ri_label",
)
MULTIYEAR_QUERY_COLUMNS = tuple(
    "storm_temporal_role" if name == "storm_outer_fold" else name
    for name in QUERY_COLUMNS
)


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular_file(path: str | Path, label: str) -> Path:
    """Resolve a file and reject inputs that violate the workspace contract."""
    source = confine(path, must_exist=True)
    if source.is_symlink() or not source.is_file():
        raise PreprocessingError(f"{label} must be a regular workspace file")
    return source


def _json(path: Path, label: str) -> Any:
    """Read the JSON payload associated with an artifact."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreprocessingError(f"{label} is not valid JSON") from exc


def _time(value: object, label: str) -> datetime:
    """Parse a timestamp for chronological comparison."""
    if not isinstance(value, str):
        raise PreprocessingError(f"{label} is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PreprocessingError(f"{label} is invalid") from exc
    if parsed.tzinfo is None:
        raise PreprocessingError(f"{label} must be timezone-aware")
    return parsed.astimezone(UTC)


def _verified_catalog(path: str | Path, schema: str, label: str) -> tuple[Path, list[dict]]:
    """Check catalog integrity before exposing the event inventory."""
    source = _regular_file(path, label)
    audit_path = _regular_file(source.parent / "audit.json", f"{label} audit")
    audit = _json(audit_path, f"{label} audit")
    payload = _json(source, label)
    if (
        not isinstance(payload, list)
        or audit.get("schema") != schema
        or audit.get("events_sha256") != _sha256(source)
    ):
        raise PreprocessingError(f"{label} is incomplete")
    return source, payload


def _load_crop_events(
    *,
    worklist_path: str | Path,
    crop_root: str | Path,
    additional_crop_roots: tuple[str | Path, ...] = (),
) -> tuple[dict[str, dict[str, Any]], dict[str, int], Path]:
    """Load crop events."""
    worklist_source = _regular_file(worklist_path, "satellite crop worklist")
    worklist = _json(worklist_source, "satellite crop worklist")
    if not isinstance(worklist, dict) or worklist.get("schema") not in {
        CROP_WORKLIST_SCHEMA,
        MULTIYEAR_CROP_WORKLIST_SCHEMA,
    }:
        raise PreprocessingError("satellite crop worklist is unsupported")
    multiyear = worklist["schema"] == MULTIYEAR_CROP_WORKLIST_SCHEMA
    if multiyear:
        from ..corrections.model_selection import verify_temporal_roles

        verify_temporal_roles(
            {task["storm_id"]: task["temporal_role"] for task in worklist.get("tasks", [])},
            worklist.get("model_selection_freeze"),
        )
    roots = (confine(crop_root, must_exist=True),) + tuple(
        confine(path, must_exist=True) for path in additional_crop_roots
    )
    if any(root.is_symlink() or not root.is_dir() for root in roots):
        raise PreprocessingError("satellite crop roots must be regular directories")
    crop_events: dict[str, dict[str, Any]] = {}
    exclusions: Counter[str] = Counter()
    for task in worklist.get("tasks", []):
        if not isinstance(task, dict):
            raise PreprocessingError("satellite crop task is invalid")
        event_id = str(task["event_id"])
        task_role = task.get("temporal_role")
        if multiyear and task_role not in {"fit", "calibration", "test"}:
            raise PreprocessingError("multiyear crop task has an invalid temporal role")
        candidates: list[tuple[Path, dict[str, Any]]] = []
        invalid_found = False
        for root in roots:
            manifest_path = root / str(task["modality"]) / event_id / "manifest.json"
            crop_path = manifest_path.with_name("crop.npz")
            if not manifest_path.is_file() and not crop_path.is_file():
                continue
            if not manifest_path.is_file() or not crop_path.is_file():
                invalid_found = True
                continue
            manifest = _json(manifest_path, "satellite crop manifest")
            if (
                manifest.get("schema") != SATELLITE_CROP_SCHEMA
                or manifest.get("event_id") != event_id
                or manifest.get("contract_sha256") != task.get("contract_sha256")
                or (
                    manifest.get("temporal_role")
                    not in ({None, task_role} if multiyear else {None})
                )
                or manifest.get("artifact_sha256") != _sha256(crop_path)
            ):
                invalid_found = True
                continue
            candidates.append((crop_path, manifest))
        if not candidates:
            if invalid_found:
                exclusions["invalid_artifact"] += 1
            else:
                exclusions["missing_artifact"] += 1
            continue
        if len({manifest["artifact_sha256"] for _, manifest in candidates}) != 1:
            raise PreprocessingError(f"satellite crop roots conflict for {event_id}")
        crop_path, manifest = candidates[0]
        if invalid_found:
            exclusions["invalid_duplicate_artifact"] += 1
        crop_events[event_id] = {
            "artifact_uri": crop_path.relative_to(workspace_root()).as_posix(),
            "artifact_sha256": manifest["artifact_sha256"],
            "contract_sha256": manifest["contract_sha256"],
            **({"temporal_role": task_role} if multiyear else {}),
        }
    return crop_events, dict(sorted(exclusions.items())), worklist_source


def _storm_balanced_ri_climatology(
    rows: tuple[dict[str, str], ...], fit_folds: set[int]
) -> float:
    """Average within-storm RI frequencies over the training cohort."""
    by_storm: dict[str, list[float]] = {}
    for row in rows:
        if int(row["outer_fold"]) in fit_folds and row["ri_label"] in {"0", "1"}:
            by_storm.setdefault(row["storm_id"], []).append(float(row["ri_label"]))
    if not by_storm:
        raise PreprocessingError("updater fit partition has no RI labels")
    probability = float(np.mean([np.mean(values) for values in by_storm.values()]))
    return float(np.clip(probability, 1e-6, 1.0 - 1e-6))


def _temporal_ri_climatology(rows: tuple[dict[str, str], ...]) -> float:
    """Compute storm-balanced RI climatology from fit-role samples only."""
    by_storm: dict[str, list[float]] = {}
    for row in rows:
        if row["temporal_role"] == "fit" and row["ri_label"] in {"0", "1"}:
            by_storm.setdefault(row["storm_id"], []).append(float(row["ri_label"]))
    if not by_storm:
        raise PreprocessingError("temporal updater fit partition has no RI labels")
    probability = float(np.mean([np.mean(values) for values in by_storm.values()]))
    return float(np.clip(probability, 1e-6, 1.0 - 1e-6))


def build_updater_episode_index(
    *,
    baseline_dataset_dir: str | Path,
    baseline_model_dir: str | Path,
    fold_protocol_path: str | Path,
    schedule_path: str | Path,
    satellite_event_catalog_path: str | Path,
    fix_event_catalog_path: str | Path,
    crop_worklist_path: str | Path,
    crop_root: str | Path,
    additional_crop_roots: tuple[str | Path, ...] = (),
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[str, dict[str, Any]],
    dict[int | str, dict[str, Any]],
    dict[str, Any],
]:
    """Build snapshots, targets, event pointers, and protocol-bound baseline arrays."""
    data = load_baseline_data(baseline_dataset_dir)
    multiyear = data.audit.get("schema") == MULTIYEAR_BASELINE_DATASET_SCHEMA
    freeze_record = data.audit.get("model_selection_freeze")
    freeze = None
    if multiyear:
        from ..corrections.model_selection import verify_temporal_roles

        freeze = verify_temporal_roles(
            {row["storm_id"]: row["temporal_role"] for row in data.rows}, freeze_record
        )
    episode_schema = (
        MULTIYEAR_UPDATER_EPISODE_SCHEMA if multiyear else UPDATER_EPISODE_SCHEMA
    )
    protocol_source = _regular_file(fold_protocol_path, "split protocol")
    protocol = _json(protocol_source, "split protocol")
    if not isinstance(protocol, dict):
        raise PreprocessingError("split protocol is unsupported")
    protocols = protocol.get("outer_protocols")
    if multiyear:
        boundary = protocol.get("causal_boundary")
        if (
            protocol.get("schema") != MULTIYEAR_SPLIT_SCHEMA
            or not isinstance(boundary, dict)
            or boundary.get("test_years_used_for_model_selection") is not False
            or data.audit.get("sources", {}).get("fold_protocol_sha256")
            != _sha256(protocol_source)
        ):
            raise PreprocessingError("multiyear split protocol is unsupported")
    elif protocol.get("schema") != FOLD_SCHEMA or not isinstance(protocols, list):
        raise PreprocessingError("2023 fold protocol is unsupported")

    schedule_source = _regular_file(schedule_path, "replay schedule")
    schedule_audit_path = _regular_file(
        schedule_source.parent / "audit.json", "schedule audit"
    )
    schedule_audit = _json(schedule_audit_path, "schedule audit")
    schedule = _json(schedule_source, "replay schedule")
    if (
        not isinstance(schedule, list)
        or schedule_audit.get("schema")
        != (
            MULTIYEAR_REPLAY_SCHEDULE_SCHEMA if multiyear else REPLAY_SCHEDULE_SCHEMA
        )
        or schedule_audit.get("schedule_sha256") != _sha256(schedule_source)
    ):
        raise PreprocessingError("replay schedule is incomplete")
    scenario_payload = schedule_audit.get("scenario", {})
    scenario = IntermittentAvailabilityScenario(
        name=str(scenario_payload.get("name")),
        mode=str(scenario_payload.get("mode")),
        pmw_sar_delay_hours=float(scenario_payload.get("pmw_sar_delay_hours", 0.0)),
    )

    satellite_source, satellite_events = _verified_catalog(
        satellite_event_catalog_path,
        MULTIYEAR_SATELLITE_EVENT_SCHEMA if multiyear else SATELLITE_EVENT_SCHEMA,
        "satellite event catalog",
    )
    fix_source, fix_events = _verified_catalog(
        fix_event_catalog_path,
        MULTIYEAR_FIX_EVENT_SCHEMA if multiyear else FIX_EVENT_SCHEMA,
        "CARQ event catalog",
    )
    crop_events, crop_exclusions, worklist_source = _load_crop_events(
        worklist_path=crop_worklist_path,
        crop_root=crop_root,
        additional_crop_roots=additional_crop_roots,
    )
    if multiyear:
        crop_worklist = _json(worklist_source, "satellite crop worklist")
        fix_audit = _json(fix_source.parent / "audit.json", "CARQ event audit")
        if any(
            source.get("model_selection_freeze") != freeze_record
            for source in (schedule_audit, crop_worklist, fix_audit)
        ):
            raise PreprocessingError("updater sources disagree on the model-selection freeze")
        if freeze is not None:
            if confine(baseline_model_dir) != confine(freeze["models"]["baseline"]):
                raise PreprocessingError("test episodes select a different baseline model")
            frozen_scenario = IntermittentAvailabilityScenario(
                **freeze["availability_scenario"]
            )
            if scenario.sha256 != frozen_scenario.sha256:
                raise PreprocessingError("test episode scenario differs from frozen selection")
    satellite_by_id = {str(event["event_id"]): event for event in satellite_events}
    fix_by_id = {str(event["event_id"]): event for event in fix_events}
    usable_events: dict[str, dict[str, Any]] = {}
    for event_id, crop in crop_events.items():
        event = satellite_by_id.get(event_id)
        if event is None:
            raise PreprocessingError("crop event is absent from satellite catalog")
        usable_events[event_id] = {
            "event_id": event_id,
            "storm_id": event["storm_id"],
            "modality": event["modality"],
            "acquisition_end": event["acquisition_end"],
            "available_at": scenario.available_at(event).isoformat(),
            **({"temporal_role": event["temporal_role"]} if multiyear else {}),
            **crop,
        }
    for event_id, event in fix_by_id.items():
        usable_events[event_id] = {
            "event_id": event_id,
            "storm_id": event["storm_id"],
            "modality": "fix",
            "acquisition_end": event["acquisition_end"],
            "available_at": event["available_at"],
            "max_wind_kt": event["max_wind_kt"],
            "min_pressure_hpa": event["min_pressure_hpa"],
            "center_lat": event["center_lat"],
            "center_lon": event["center_lon"],
            **({"temporal_role": event["temporal_role"]} if multiyear else {}),
        }

    sample_lookup = {
        (row["task_id"], row["valid_time"]): (index, row)
        for index, row in enumerate(data.rows)
    }
    if len(sample_lookup) != len(data.rows):
        raise PreprocessingError("baseline samples are not unique by task and valid time")
    role_by_storm = (
        {row["storm_id"]: row["temporal_role"] for row in data.rows}
        if multiyear
        else {}
    )
    snapshots: list[dict[str, Any]] = []
    queries: list[dict[str, Any]] = []
    unavailable_occurrences: Counter[str] = Counter()
    unavailable_event_ids: set[str] = set()
    query_exclusions: Counter[str] = Counter()
    for row in schedule:
        if multiyear and row.get("temporal_role") != role_by_storm.get(row.get("storm_id")):
            raise PreprocessingError("updater schedule temporal role is inconsistent")
        as_of = _time(row.get("as_of_time"), "schedule as-of time")
        snapshot_key = f"{row['episode_id']}|{as_of.isoformat()}"
        snapshot_id = "snapshot-" + hashlib.sha256(snapshot_key.encode()).hexdigest()[:24]
        selected_ids = []
        for event_id in row.get("available_event_ids", []):
            event = usable_events.get(str(event_id))
            if event is None:
                unavailable_occurrences["selected_event_without_usable_input"] += 1
                unavailable_event_ids.add(str(event_id))
                continue
            if (
                event["storm_id"] != row["storm_id"]
                or (
                    multiyear
                    and event.get("temporal_role") != row.get("temporal_role")
                )
                or _time(event["acquisition_end"], "event acquisition") > as_of
                or _time(event["available_at"], "event availability") > as_of
            ):
                raise PreprocessingError(
                    "updater snapshot contains a future or cross-storm event"
                )
            selected_ids.append(str(event_id))
        snapshots.append(
            {
                "schema": episode_schema,
                "snapshot_id": snapshot_id,
                "episode_id": row["episode_id"],
                "task_id": row["task_id"],
                "storm_id": row["storm_id"],
                "anchor_issue_time": row["anchor_issue_time"],
                "as_of_time": as_of.isoformat(),
                "trigger": row["trigger"],
                "event_ids": selected_ids,
                **(
                    {"temporal_role": row["temporal_role"]}
                    if multiyear
                    else {}
                ),
            }
        )
        for valid_time_value in row.get("forecast_valid_times", []):
            key = (row["task_id"], valid_time_value)
            if key not in sample_lookup:
                query_exclusions["no_baseline_target_sample"] += 1
                continue
            sample_index, sample = sample_lookup[key]
            valid_time = _time(valid_time_value, "query valid time")
            lead_from_as_of = (valid_time - as_of).total_seconds() / 3600.0
            if lead_from_as_of < 6.0:
                raise PreprocessingError("updater query is less than 6 h after reissue")
            queries.append(
                {
                    "snapshot_id": snapshot_id,
                    "sample_index": sample_index,
                    "sample_id": sample["sample_id"],
                    "task_id": sample["task_id"],
                    "storm_id": sample["storm_id"],
                    (
                        "storm_temporal_role" if multiyear else "storm_outer_fold"
                    ): (
                        sample["temporal_role"]
                        if multiyear
                        else int(sample["outer_fold"])
                    ),
                    "as_of_time": as_of.isoformat(),
                    "valid_time": valid_time.isoformat(),
                    "lead_from_as_of_hours": lead_from_as_of,
                    "anchor_lead_hours": float(sample["lead_hours"]),
                    "target_wind_kt": float(sample["target_wind_kt"]),
                    "target_pressure_hpa": float(sample["target_pressure_hpa"]),
                    "ri_label": sample["ri_label"],
                }
            )
    if len({snapshot["snapshot_id"] for snapshot in snapshots}) != len(snapshots):
        raise PreprocessingError("updater snapshot identities are not unique")

    baseline_root = confine(baseline_model_dir, must_exist=True)
    baseline_predictions: dict[int | str, dict[str, Any]] = {}
    if multiyear:
        baseline_predictions["temporal"] = {
            **(
                predict_baseline_temporal_all(data, baseline_root)
                if freeze is None
                else predict_frozen_temporal_baseline(data, freeze_record["uri"])
            ),
            "ri_climatology": (
                _temporal_ri_climatology(data.rows)
                if freeze is None
                else freeze["ri_climatology"]
            ),
            "raw_wind": _float_column(data.rows, "raw_aifs_wind_kt"),
            "raw_pressure": _float_column(data.rows, "raw_aifs_pressure_hpa"),
            "fit_role": "fit",
            "calibration_role": "calibration",
        }
    else:
        for outer_protocol in protocols:
            outer_fold = int(outer_protocol["outer_test_fold"])
            predictions = predict_baseline_fold_all(
                data, baseline_root / f"fold-{outer_fold}", outer_fold
            )
            baseline_predictions[outer_fold] = {
                **predictions,
                "ri_climatology": _storm_balanced_ri_climatology(
                    data.rows, set(int(value) for value in outer_protocol["fit_folds"])
                ),
                "fit_folds": np.asarray(outer_protocol["fit_folds"], dtype=np.int8),
                "validation_fold": int(outer_protocol["validation_calibration_fold"]),
            }
    audit = {
        "schema": episode_schema,
        "scenario": {
            "name": scenario.name,
            "mode": scenario.mode,
            "pmw_sar_delay_hours": scenario.pmw_sar_delay_hours,
        },
        "snapshots": len(snapshots),
        "queries": len(queries),
        "storms": len({snapshot["storm_id"] for snapshot in snapshots}),
        "events": len(usable_events),
        "events_by_modality": dict(
            sorted(Counter(event["modality"] for event in usable_events.values()).items())
        ),
        "snapshots_without_events": sum(not row["event_ids"] for row in snapshots),
        "unavailable_event_occurrences": dict(sorted(unavailable_occurrences.items())),
        "unavailable_unique_event_ids": sorted(unavailable_event_ids),
        "query_exclusions": dict(sorted(query_exclusions.items())),
        "crop_artifact_exclusions": crop_exclusions,
        (
            "baseline_ri_climatology" if multiyear else "fold_ri_climatology"
        ): {
            str(assignment): payload["ri_climatology"]
            for assignment, payload in sorted(
                baseline_predictions.items(), key=lambda item: str(item[0])
            )
        },
        "sources": {
            "baseline_dataset_audit_sha256": _sha256(
                _regular_file(Path(baseline_dataset_dir) / "audit.json", "baseline audit")
            ),
            "baseline_model_audit_sha256": _sha256(
                _regular_file(baseline_root / "audit.json", "baseline model audit")
            ),
            "fold_protocol_sha256": _sha256(protocol_source),
            "schedule_sha256": _sha256(schedule_source),
            "schedule_audit_sha256": _sha256(schedule_audit_path),
            "satellite_event_catalog_sha256": _sha256(satellite_source),
            "fix_event_catalog_sha256": _sha256(fix_source),
            "crop_worklist_sha256": _sha256(worklist_source),
        },
        "invariants": {
            (
                "baseline_models_match_protocol"
                if multiyear
                else "one_outer_model_per_fold"
            ): (
                set(baseline_predictions) == {"temporal"}
                if multiyear
                else set(baseline_predictions) == set(range(5))
            ),
            "all_scheduled_queries_reconciled": len(queries) + sum(query_exclusions.values())
            == sum(len(row.get("forecast_valid_times", [])) for row in schedule),
            "future_events_excluded": True,
            (
            "storm_assignment_attached_before_training"
                if multiyear
                else "storm_fold_attached_before_training"
            ): True,
            "fit_only_ri_climatology": True,
            (
                (
                    "unfrozen_temporal_baseline_bound"
                    if freeze is None else "frozen_temporal_baseline_bound"
                )
                if multiyear
                else "pooled_oof_baseline_not_used_for_training"
            ): True,
        },
    }
    if freeze_record is not None:
        audit["model_selection_freeze"] = freeze_record
    return snapshots, queries, usable_events, baseline_predictions, audit


def _json_lines(rows: list[dict[str, Any]]) -> str:
    """Serialize one record per line for streaming access."""
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)


def _query_csv(rows: list[dict[str, Any]], schema: str) -> str:
    """Serialize forecast queries in the declared column order."""
    stream = io.StringIO()
    columns = (
        MULTIYEAR_QUERY_COLUMNS
        if schema == MULTIYEAR_UPDATER_EPISODE_SCHEMA
        else QUERY_COLUMNS
    )
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _atomic_text(path: Path, content: str) -> None:
    """Publish the complete text through an atomic rename."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def write_updater_episode_index(
    snapshots: list[dict[str, Any]],
    queries: list[dict[str, Any]],
    events: dict[str, dict[str, Any]],
    fold_predictions: dict[int | str, dict[str, Any]],
    audit: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Publish immutable episode tables and aligned fold-specific baselines."""
    if (
        audit.get("schema")
        not in {UPDATER_EPISODE_SCHEMA, MULTIYEAR_UPDATER_EPISODE_SCHEMA}
        or audit.get("snapshots") != len(snapshots)
        or audit.get("queries") != len(queries)
    ):
        raise PreprocessingError("updater episode payload is inconsistent")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite updater episodes {destination}")
    destination.mkdir(parents=True)
    paths = {
        "snapshots": destination / "snapshots.jsonl",
        "queries": destination / "queries.csv",
        "events": destination / "events.json",
    }
    _atomic_text(paths["snapshots"], _json_lines(snapshots))
    _atomic_text(paths["queries"], _query_csv(queries, audit["schema"]))
    _atomic_text(paths["events"], json.dumps(events, indent=2, sort_keys=True) + "\n")
    for assignment, payload in sorted(
        fold_predictions.items(), key=lambda item: str(item[0])
    ):
        path = destination / (
            "baseline-temporal.npz"
            if assignment == "temporal"
            else f"baseline-fold-{assignment}.npz"
        )
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("wb") as stream:
            np.savez(
                stream,
                gbm_wind=payload["gbm_wind"],
                cnn_wind=payload["cnn_wind"],
                blend_wind=payload["blend_wind"],
                gbm_pressure=payload["gbm_pressure"],
                cnn_pressure=payload["cnn_pressure"],
                blend_pressure=payload["blend_pressure"],
                ri_climatology=np.asarray(payload["ri_climatology"], dtype=np.float32),
                **(
                    {"raw_wind": payload["raw_wind"], "raw_pressure": payload["raw_pressure"]}
                    if "raw_wind" in payload else {}
                ),
                **(
                    {
                        "fit_role": np.asarray(payload["fit_role"]),
                        "calibration_role": np.asarray(payload["calibration_role"]),
                    }
                    if assignment == "temporal"
                    else {
                        "fit_folds": payload["fit_folds"],
                        "validation_fold": np.asarray(
                            payload["validation_fold"], dtype=np.int8
                        ),
                    }
                ),
            )
        os.replace(temporary, path)
        paths[
            "baseline_temporal"
            if assignment == "temporal"
            else f"baseline_fold_{assignment}"
        ] = path
    final_audit = dict(audit)
    final_audit["artifacts"] = {
        path.relative_to(destination).as_posix(): _sha256(path) for path in paths.values()
    }
    audit_path = destination / "audit.json"
    _atomic_text(audit_path, json.dumps(final_audit, indent=2, sort_keys=True) + "\n")
    paths["audit"] = audit_path
    return paths


__all__ = [
    "QUERY_COLUMNS",
    "MULTIYEAR_QUERY_COLUMNS",
    "MULTIYEAR_UPDATER_EPISODE_SCHEMA",
    "UPDATER_EPISODE_SCHEMA",
    "build_updater_episode_index",
    "write_updater_episode_index",
]
