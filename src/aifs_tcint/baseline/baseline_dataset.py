"""Build samples for the AIFS-TC baseline described by Allen et al. (2026).

See https://arxiv.org/abs/2608.09959 for the original method. This dataset
uses the local tracker, operational CARQ reports and matched IBTrACS targets.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset

from ..data.multiyear_splits import (
    CALIBRATION_YEARS,
    FIT_YEARS,
    MULTIYEAR_SPLIT_SCHEMA,
    TEST_YEARS,
)
from ..data.preprocessing import AIFS_TC_PATCH_VARIABLES, PreprocessingError
from ..data.splits_2023 import FOLD_SCHEMA
from ..fixes.operational_fixes import OperationalFixError, parse_atcf_a_deck
from ..forecast.forecast_patches import PATCH_ARTIFACT_SCHEMA
from ..paths import confine, workspace_root

BASELINE_DATASET_SCHEMA = "aifs_tcint.clean_room_baseline_dataset_2023.v2"
MULTIYEAR_BASELINE_DATASET_SCHEMA = "aifs_tcint.clean_room_baseline_dataset_multiyear.v1"
KNOTS_PER_METRE_PER_SECOND = 1.9438444924406
_BASE_FEATURES = (
    "lead_hours",
    "raw_aifs_wind_kt",
    "raw_aifs_pressure_hpa",
    "aifs_wind_change_kt",
    "aifs_pressure_change_hpa",
    "aifs_latitude_deg",
    "aifs_longitude_sin",
    "aifs_longitude_cos",
    "aifs_motion_east_kmh",
    "aifs_motion_north_kmh",
    "initial_carq_wind_kt",
    "initial_carq_pressure_hpa",
    "initial_carq_wind_available",
    "initial_carq_pressure_available",
    "initial_carq_minus_aifs_wind_kt",
    "initial_carq_minus_aifs_pressure_hpa",
)
BASELINE_FEATURE_NAMES = _BASE_FEATURES + tuple(
    f"{channel}_{statistic}"
    for channel in AIFS_TC_PATCH_VARIABLES
    for statistic in ("mean", "std", "min", "max")
)
BASELINE_SCALAR_FEATURE_COUNT = len(_BASE_FEATURES)
SAMPLE_COLUMNS = (
    "sample_id",
    "task_id",
    "storm_id",
    "outer_fold",
    "initialization_time",
    "valid_time",
    "lead_hours",
    "patch_uri",
    "patch_time_index",
    "raw_aifs_wind_kt",
    "raw_aifs_pressure_hpa",
    "target_wind_kt",
    "target_pressure_hpa",
    "wind_residual_kt",
    "pressure_residual_hpa",
    "ri_label",
)
MULTIYEAR_SAMPLE_COLUMNS = (
    "sample_id",
    "task_id",
    "storm_id",
    "temporal_role",
    *SAMPLE_COLUMNS[4:],
)


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _regular_file(path: str | Path, label: str) -> Path:
    """Resolve a file and reject inputs that violate the workspace contract."""
    source = confine(path, must_exist=True)
    if source.is_symlink() or not source.is_file():
        raise PreprocessingError(f"{label} must be a regular workspace file")
    return source


def _read_json(path: Path, label: str) -> dict[str, Any]:
    """Decode the stored JSON document."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreprocessingError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise PreprocessingError(f"{label} is not a JSON object")
    return payload


def _parse_time(value: object, label: str) -> datetime:
    """Parse time."""
    if not isinstance(value, str):
        raise PreprocessingError(f"{label} is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PreprocessingError(f"{label} is invalid") from exc
    if parsed.tzinfo is None:
        raise PreprocessingError(f"{label} must be timezone-aware")
    return parsed.astimezone(UTC)


def _optional_float(value: str) -> float | None:
    """Convert present numeric values and preserve missing entries."""
    if value == "":
        return None
    try:
        parsed = float(value)
    except ValueError as exc:
        raise PreprocessingError(f"target value is not numeric: {value!r}") from exc
    if not math.isfinite(parsed):
        raise PreprocessingError("target value is not finite")
    return parsed


def _load_targets(
    path: Path, storm_seasons: dict[str, int]
) -> dict[tuple[str, datetime], dict[str, Any]]:
    """Load targets."""
    targets: dict[tuple[str, datetime], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "storm_id",
            "season",
            "iso_time",
            "target_wind_kt",
            "target_pressure_hpa",
            "ri_label",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise PreprocessingError("target CSV lacks baseline target columns")
        for row in reader:
            storm_id = row["storm_id"]
            if storm_id not in storm_seasons:
                continue
            if row["season"] != str(storm_seasons[storm_id]):
                raise PreprocessingError(
                    f"target season disagrees with protocol for {storm_id}"
                )
            valid_time = _parse_time(row["iso_time"], "target time")
            key = (storm_id, valid_time)
            if key in targets:
                raise PreprocessingError(f"duplicate target row for {storm_id} {valid_time}")
            ri_label = row["ri_label"]
            if ri_label not in {"", "0", "1"}:
                raise PreprocessingError(f"invalid RI label for {storm_id} {valid_time}")
            targets[key] = {
                "wind": _optional_float(row["target_wind_kt"]),
                "pressure": _optional_float(row["target_pressure_hpa"]),
                "ri_label": None if ri_label == "" else int(ri_label),
            }
    return targets


def _folds(path: Path) -> tuple[dict[str, int], dict[str, Any]]:
    """Recover cyclone assignments from the split protocol."""
    payload = _read_json(path, "2023 fold protocol")
    if payload.get("schema") != FOLD_SCHEMA:
        raise PreprocessingError("2023 fold protocol schema is not supported")
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise PreprocessingError("2023 fold protocol lacks rows")
    mapping: dict[str, int] = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("storm_id"), str):
            raise PreprocessingError("2023 fold protocol has a malformed row")
        fold = row.get("outer_fold")
        if type(fold) is not int or not 0 <= fold < 5 or row["storm_id"] in mapping:
            raise PreprocessingError("2023 fold protocol has an invalid assignment")
        mapping[row["storm_id"]] = fold
    return mapping, payload


def _protocol_assignments(
    path: Path,
    temporal_roles: tuple[str, ...] | None,
    *,
    model_selection_freeze_path: str | Path | None = None,
) -> tuple[dict[str, int | str], dict[str, int], dict[str, Any], str]:
    """Load selected storm assignments from a supported split protocol.

    Parameters
    ----------
    path
        Fixed 2023 fold or multiyear temporal split protocol.
    temporal_roles
        Multiyear roles to include. ``None`` selects ``fit`` only. Test samples
        require a verified model-selection freeze and cannot be mixed with fit
        or calibration samples. Roles do not apply to the legacy fold protocol.
    model_selection_freeze_path
        Immutable selection evidence required for the test role.

    Returns
    -------
    assignments, seasons, protocol, assignment_field
        Selected storm assignments, their seasons, the validated protocol, and
        the sample-table assignment column.
    """
    payload = _read_json(path, "split protocol")
    if payload.get("schema") == FOLD_SCHEMA:
        if temporal_roles is not None or model_selection_freeze_path is not None:
            raise PreprocessingError("temporal roles cannot select 2023 outer folds")
        assignments, payload = _folds(path)
        return assignments, dict.fromkeys(assignments, 2023), payload, "outer_fold"
    if payload.get("schema") != MULTIYEAR_SPLIT_SCHEMA:
        raise PreprocessingError("split protocol schema is not supported")
    boundary = payload.get("causal_boundary")
    if (
        not isinstance(boundary, dict)
        or boundary.get("future_information_used") is not False
        or boundary.get("target_values_used") is not False
        or boundary.get("best_track_centers_used") is not False
        or boundary.get("complete_storm_roles") is not True
        or boundary.get("test_years_used_for_model_selection") is not False
    ):
        raise PreprocessingError("multiyear split protocol violates its causal boundary")
    selected_roles = ("fit",) if temporal_roles is None else temporal_roles
    allowed_roles = {"fit", "calibration"}
    if model_selection_freeze_path is not None:
        from ..corrections.model_selection import load_model_selection_freeze

        freeze = load_model_selection_freeze(model_selection_freeze_path)
        if freeze["split_protocol"]["sha256"] != _sha256(path):
            raise PreprocessingError("model-selection freeze uses a different split protocol")
        if selected_roles != ("test",):
            raise PreprocessingError("frozen test samples must be materialized separately")
        allowed_roles = {"test"}
    if not selected_roles or len(set(selected_roles)) != len(selected_roles) or any(
        role not in allowed_roles for role in selected_roles
    ):
        raise PreprocessingError("multiyear temporal roles are invalid")
    expected_role = {
        **{year: "fit" for year in FIT_YEARS},
        **{year: "calibration" for year in CALIBRATION_YEARS},
        **{year: "test" for year in TEST_YEARS},
    }
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise PreprocessingError("multiyear split protocol lacks rows")
    all_storms: set[str] = set()
    assignments: dict[str, int | str] = {}
    seasons: dict[str, int] = {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("storm_id"), str)
            or type(row.get("season")) is not int
            or row.get("role") != expected_role.get(row.get("season"))
            or row["storm_id"] in all_storms
        ):
            raise PreprocessingError("multiyear split protocol has a malformed row")
        storm_id = row["storm_id"]
        all_storms.add(storm_id)
        if row["role"] in selected_roles:
            assignments[storm_id] = row["role"]
            seasons[storm_id] = row["season"]
    if not assignments:
        raise PreprocessingError("selected temporal roles contain no storms")
    return assignments, seasons, payload, "temporal_role"


def _association_points(manifest: dict[str, Any], storm_id: str) -> list[dict[str, Any]]:
    """Read the center positions used to associate the forecast track."""
    recovery = manifest.get("source_recovery")
    if isinstance(recovery, dict):
        recovery_path = _regular_file(recovery.get("uri"), "source recovery")
        if recovery.get("sha256") != _sha256(recovery_path):
            raise PreprocessingError("source recovery hash mismatch")
        payload = _read_json(recovery_path, "source recovery")
        if payload.get("storm_id") != storm_id or payload.get("admitted") is not True:
            raise PreprocessingError("source recovery is not admitted for the patch storm")
        points = payload.get("selected_track_points")
        if not isinstance(points, list) or not points:
            raise PreprocessingError("source recovery has no selected track points")
        return points
    record = manifest.get("source_association")
    if not isinstance(record, dict):
        raise PreprocessingError("patch manifest lacks association provenance")
    path = _regular_file(record.get("uri"), "source association")
    if record.get("sha256") != _sha256(path):
        raise PreprocessingError("source association hash mismatch")
    payload = _read_json(path, "source association")
    association = payload.get("association") if "association" in payload else payload
    if not isinstance(association, dict):
        raise PreprocessingError("source association payload is malformed")
    rows = association.get("storm_associations")
    if not isinstance(rows, list):
        raise PreprocessingError("source association has no storm rows")
    matches = [
        row for row in rows if isinstance(row, dict) and row.get("storm_id") == storm_id
    ]
    if len(matches) != 1 or not isinstance(matches[0].get("aifs_track_points"), list):
        raise PreprocessingError(f"source association lacks one track for {storm_id}")
    return matches[0]["aifs_track_points"]


def _motion(points: list[dict[str, Any]], index: int) -> tuple[float, float]:
    """Estimate storm motion from positions available at issue time."""
    if index == 0:
        return 0.0, 0.0
    previous = points[index - 1]
    current = points[index]
    previous_time = _parse_time(previous.get("valid_time"), "previous track time")
    current_time = _parse_time(current.get("valid_time"), "current track time")
    hours = (current_time - previous_time).total_seconds() / 3600.0
    if hours <= 0.0:
        raise PreprocessingError("forecast track times are not increasing")
    previous_lat = float(previous["lat"])
    current_lat = float(current["lat"])
    longitude_delta = (float(current["lon"]) - float(previous["lon"]) + 180.0) % 360.0 - 180.0
    mean_latitude = math.radians((previous_lat + current_lat) / 2.0)
    return (
        longitude_delta * 111.32 * math.cos(mean_latitude) / hours,
        (current_lat - previous_lat) * 111.32 / hours,
    )


def _features(
    patch_values: np.ndarray,
    points: list[dict[str, Any]],
    index: int,
    initialization_time: datetime,
    initial_fix: dict[str, float],
) -> tuple[np.ndarray, dict[str, float]]:
    """Assemble issue-time predictors in the published feature order."""
    point = points[index]
    valid_time = _parse_time(point.get("valid_time"), "forecast track time")
    lead_hours = (valid_time - initialization_time).total_seconds() / 3600.0
    raw_wind = float(point["wind"]) * KNOTS_PER_METRE_PER_SECOND
    raw_pressure = float(point["msl"]) / 100.0
    initial_wind = float(points[0]["wind"]) * KNOTS_PER_METRE_PER_SECOND
    initial_pressure = float(points[0]["msl"]) / 100.0
    latitude = float(point["lat"])
    longitude_radians = math.radians(float(point["lon"]))
    east_motion, north_motion = _motion(points, index)
    base = np.asarray(
        [
            lead_hours,
            raw_wind,
            raw_pressure,
            raw_wind - initial_wind,
            raw_pressure - initial_pressure,
            latitude,
            math.sin(longitude_radians),
            math.cos(longitude_radians),
            east_motion,
            north_motion,
            initial_fix["wind"],
            initial_fix["pressure"],
            initial_fix["wind_available"],
            initial_fix["pressure_available"],
            initial_fix["wind"] - initial_wind,
            initial_fix["pressure"] - initial_pressure,
        ],
        dtype=np.float32,
    )
    summaries = np.stack(
        (
            patch_values.mean(axis=(1, 2)),
            patch_values.std(axis=(1, 2)),
            patch_values.min(axis=(1, 2)),
            patch_values.max(axis=(1, 2)),
        ),
        axis=1,
    ).reshape(-1)
    return np.concatenate((base, summaries.astype(np.float32))), {
        "lead_hours": lead_hours,
        "raw_wind": raw_wind,
        "raw_pressure": raw_pressure,
    }


def _initial_carq_fix(
    manifest: dict[str, Any],
    storm_id: str,
    initialization_time: datetime,
    cache: dict[tuple[Path, str], tuple[Any, ...]],
    initial_aifs_point: dict[str, Any],
) -> dict[str, float]:
    """Find the operational CARQ report for the initialization time."""
    association = manifest.get("source_association")
    if not isinstance(association, dict):
        raise PreprocessingError("patch manifest lacks association provenance")
    association_path = _regular_file(association.get("uri"), "source association")
    payload = _read_json(association_path, "source association")
    body = payload.get("association") if "association" in payload else payload
    storm_rows = body.get("storm_associations") if isinstance(body, dict) else None
    matches = [
        row
        for row in storm_rows or []
        if isinstance(row, dict) and row.get("storm_id") == storm_id
    ]
    issue_positions = matches[0].get("issue_positions") if len(matches) == 1 else None
    if not isinstance(issue_positions, list) or len(issue_positions) != 1:
        raise PreprocessingError(f"source association lacks one issue position for {storm_id}")
    position = issue_positions[0]
    source_path = _regular_file(position.get("source_uri"), "CARQ source")
    source_hash = position.get("source_sha256")
    if source_hash != _sha256(source_path):
        raise PreprocessingError("CARQ source hash mismatch")
    cache_key = (source_path, storm_id)
    if cache_key not in cache:
        try:
            cache[cache_key] = parse_atcf_a_deck(
                source_path,
                expected_storm_id=storm_id,
                source_uri=source_path.relative_to(workspace_root()).as_posix(),
                source_sha256=source_hash,
                selected_techniques=("CARQ",),
            ).fixes
        except OperationalFixError as exc:
            raise PreprocessingError(f"cannot parse CARQ intensity for {storm_id}") from exc
    fixes = [
        fix
        for fix in cache[cache_key]
        if fix.cycle_time == initialization_time and fix.technique == "CARQ"
    ]
    if len(fixes) != 1:
        raise PreprocessingError(f"CARQ source lacks one same-cycle fix for {storm_id}")
    fix = fixes[0]
    initial_wind = float(initial_aifs_point["wind"]) * KNOTS_PER_METRE_PER_SECOND
    initial_pressure = float(initial_aifs_point["msl"]) / 100.0
    wind_available = fix.max_wind_kt > 0
    pressure_available = fix.min_pressure_hpa > 0
    return {
        "wind": float(fix.max_wind_kt) if wind_available else initial_wind,
        "pressure": float(fix.min_pressure_hpa) if pressure_available else initial_pressure,
        "wind_available": float(wind_available),
        "pressure_available": float(pressure_available),
    }


def build_baseline_dataset(
    *,
    patch_root: str | Path,
    fold_protocol_path: str | Path,
    target_csv: str | Path,
    additional_patch_roots: tuple[str | Path, ...] = (),
    temporal_roles: tuple[str, ...] | None = None,
    model_selection_freeze_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], np.ndarray, dict[str, Any]]:
    """Build metadata and frozen proxy features without fitting statistics.

    Parameters
    ----------
    patch_root
        Primary immutable forecast-patch root.
    fold_protocol_path
        Fixed storm-disjoint 2023 fold or multiyear temporal protocol.
    target_csv
        Target-only verification table.
    additional_patch_roots
        Separately versioned patch roots appended to the primary cohort.
    temporal_roles
        Multiyear roles to include. By default, only ``fit`` is included. The
        ``test`` role requires frozen selection evidence and a separate dataset.
        This argument is rejected for the legacy 2023 fold protocol.
    model_selection_freeze_path
        Verified immutable model selection, required before reading test targets.

    Returns
    -------
    rows, features, audit
        Sample metadata, frozen proxy features, and provenance audit.
    """
    root = confine(patch_root, must_exist=True)
    if root.is_symlink() or not root.is_dir():
        raise PreprocessingError("patch root must be a regular workspace directory")
    roots = [root]
    for additional_root in additional_patch_roots:
        resolved = confine(additional_root, must_exist=True)
        if resolved.is_symlink() or not resolved.is_dir() or resolved in roots:
            raise PreprocessingError("additional patch root must be a unique directory")
        roots.append(resolved)
    fold_source = _regular_file(fold_protocol_path, "split protocol")
    target_source = _regular_file(target_csv, "target CSV")
    assignment_by_storm, season_by_storm, fold_payload, assignment_field = (
        _protocol_assignments(
            fold_source,
            temporal_roles,
            model_selection_freeze_path=model_selection_freeze_path,
        )
    )
    targets = _load_targets(target_source, season_by_storm)
    rows: list[dict[str, Any]] = []
    features: list[np.ndarray] = []
    excluded_missing_target = 0
    fix_cache: dict[tuple[Path, str], tuple[Any, ...]] = {}
    discovered_manifests = sorted(
        manifest
        for patch_directory in roots
        for manifest in patch_directory.glob(
            "[0-9][0-9][0-9][0-9]-*/[A-Z][A-Z][0-9]*/manifest.json"
        )
    )
    discovered_manifests.extend(
        sorted(
            manifest
            for patch_directory in roots
            for manifest in patch_directory.glob(
                "[0-9][0-9][0-9][0-9]-*__[A-Z][A-Z][0-9]*/manifest.json"
            )
        )
    )
    manifests: list[Path] = []
    input_artifacts: dict[str, str] = {}
    excluded_temporal_role_manifests = 0
    seen_tasks: set[str] = set()
    protocol_rows = fold_payload.get("rows")
    protocol_storms = {
        row.get("storm_id")
        for row in protocol_rows or []
        if isinstance(row, dict) and isinstance(row.get("storm_id"), str)
    }
    for manifest_path in discovered_manifests:
        manifest = _read_json(manifest_path, "patch manifest")
        if manifest.get("schema") not in {
            PATCH_ARTIFACT_SCHEMA,
            "aifs_tcint.omitted_2023_patch.v1",
        }:
            raise PreprocessingError("patch manifest schema is not supported")
        storm_id = manifest.get("storm_id")
        if not isinstance(storm_id, str):
            raise PreprocessingError("patch manifest lacks a storm identity")
        if storm_id not in protocol_storms:
            raise PreprocessingError("patch storm is absent from the split protocol")
        if storm_id not in assignment_by_storm:
            excluded_temporal_role_manifests += 1
            continue
        manifest_role = manifest.get("temporal_role")
        if manifest_role is not None and manifest_role != assignment_by_storm[storm_id]:
            raise PreprocessingError("patch temporal role disagrees with split protocol")
        manifests.append(manifest_path)
        patch_record = manifest.get("patch")
        source_result = manifest.get("source_result")
        if not isinstance(patch_record, dict) or not isinstance(source_result, dict):
            raise PreprocessingError("patch manifest lacks artifact provenance")
        patch_path = _regular_file(patch_record.get("uri"), "forecast patch")
        if patch_record.get("sha256") != _sha256(patch_path):
            raise PreprocessingError("forecast patch hash mismatch")
        input_artifacts[patch_path.relative_to(workspace_root()).as_posix()] = patch_record[
            "sha256"
        ]
        input_artifacts[manifest_path.relative_to(workspace_root()).as_posix()] = _sha256(
            manifest_path
        )
        points = _association_points(manifest, storm_id)
        with Dataset(patch_path) as dataset:
            patch_values = np.asarray(dataset.variables["forecast_patch"][:], dtype=np.float32)
        if patch_values.shape != (len(points), 20, 32, 32):
            raise PreprocessingError("forecast patch and track dimensions disagree")
        initialization_time = _parse_time(points[0].get("valid_time"), "initialization time")
        initial_fix = _initial_carq_fix(
            manifest, storm_id, initialization_time, fix_cache, points[0]
        )
        task_id = str(
            manifest.get("task_id", f"{manifest_path.parent.parent.name}:{storm_id}")
        )
        if task_id in seen_tasks:
            raise PreprocessingError(f"duplicate baseline patch task {task_id}")
        seen_tasks.add(task_id)
        for index, point in enumerate(points):
            valid_time = _parse_time(point.get("valid_time"), "valid time")
            target = targets.get((storm_id, valid_time))
            if target is None or (target["wind"] is None and target["pressure"] is None):
                excluded_missing_target += 1
                continue
            feature_values, raw = _features(
                patch_values[index], points, index, initialization_time, initial_fix
            )
            sample_id = f"{task_id}:{valid_time:%Y%m%d%H%M}"
            target_wind = target["wind"]
            target_pressure = target["pressure"]
            rows.append(
                {
                    "sample_id": sample_id,
                    "task_id": task_id,
                    "storm_id": storm_id,
                    assignment_field: assignment_by_storm[storm_id],
                    "initialization_time": initialization_time.isoformat(),
                    "valid_time": valid_time.isoformat(),
                    "lead_hours": raw["lead_hours"],
                    "patch_uri": patch_path.relative_to(workspace_root()).as_posix(),
                    "patch_time_index": index,
                    "raw_aifs_wind_kt": raw["raw_wind"],
                    "raw_aifs_pressure_hpa": raw["raw_pressure"],
                    "target_wind_kt": target_wind,
                    "target_pressure_hpa": target_pressure,
                    "wind_residual_kt": (
                        None if target_wind is None else target_wind - raw["raw_wind"]
                    ),
                    "pressure_residual_hpa": (
                        None
                        if target_pressure is None
                        else target_pressure - raw["raw_pressure"]
                    ),
                    "ri_label": target["ri_label"],
                }
            )
            features.append(feature_values)
    if not rows:
        raise PreprocessingError("baseline dataset has no target-matched samples")
    feature_array = np.stack(features).astype(np.float32)
    if feature_array.shape != (len(rows), len(BASELINE_FEATURE_NAMES)):
        raise PreprocessingError("baseline feature matrix dimensions disagree")
    if not np.isfinite(feature_array).all():
        raise PreprocessingError("baseline feature matrix is not finite")
    multiyear = fold_payload["schema"] == MULTIYEAR_SPLIT_SCHEMA
    audit = {
        "schema": (
            MULTIYEAR_BASELINE_DATASET_SCHEMA if multiyear else BASELINE_DATASET_SCHEMA
        ),
        "rows": len(rows),
        "storms": len({row["storm_id"] for row in rows}),
        "patch_manifests": len(manifests),
        "input_artifacts": input_artifacts,
        "discovered_patch_manifests": len(discovered_manifests),
        "excluded_temporal_role_manifests": excluded_temporal_role_manifests,
        "excluded_missing_target": excluded_missing_target,
        "feature_count": len(BASELINE_FEATURE_NAMES),
        "feature_names": list(BASELINE_FEATURE_NAMES),
        "feature_schema_sha256": hashlib.sha256(
            json.dumps(BASELINE_FEATURE_NAMES, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "assignment_field": assignment_field,
        "assignment_counts": dict(
            sorted(Counter(row[assignment_field] for row in rows).items())
        ),
        "sources": {
            "patch_root": root.relative_to(workspace_root()).as_posix(),
            "additional_patch_roots": [
                path.relative_to(workspace_root()).as_posix() for path in roots[1:]
            ],
            "fold_protocol_uri": fold_source.relative_to(workspace_root()).as_posix(),
            "fold_protocol_sha256": _sha256(fold_source),
            "target_csv_uri": target_source.relative_to(workspace_root()).as_posix(),
            "target_csv_sha256": _sha256(target_source),
        },
        "fold_schema": fold_payload["schema"],
        "causal_boundary": {
            "best_track_centers_used": False,
            "future_information_used": False,
            "target_values_used_as_features": False,
            "carq_intensity_used": True,
            "carq_cycle_equals_initialization": True,
            "carq_realtime_dissemination_proven": False,
            "carq_availability_assumption": "cycle_time_pseudo_operational",
        },
    }
    if not multiyear:
        audit["fold_counts"] = audit["assignment_counts"]
    else:
        audit["temporal_roles"] = sorted(set(assignment_by_storm.values()))
    if model_selection_freeze_path is not None:
        freeze_source = _regular_file(model_selection_freeze_path, "model-selection freeze")
        audit["model_selection_freeze"] = {
            "uri": freeze_source.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256(freeze_source),
        }
    return rows, feature_array, audit


def _cell(value: Any) -> Any:
    """Extract a value for the requested forecast cell."""
    return "" if value is None else value


def write_baseline_dataset(
    rows: list[dict[str, Any]],
    features: np.ndarray,
    audit: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, Path]:
    """Publish the sample table and features immutably with audit JSON last."""
    schema = audit.get("schema")
    if schema not in {
        BASELINE_DATASET_SCHEMA,
        MULTIYEAR_BASELINE_DATASET_SCHEMA,
    } or len(rows) != len(features):
        raise PreprocessingError("baseline dataset payload is inconsistent")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite baseline dataset {destination}")
    destination.mkdir(parents=True)
    samples_path = destination / "samples.csv"
    features_path = destination / "features.npy"
    audit_path = destination / "audit.json"
    stream = io.StringIO()
    sample_columns = (
        MULTIYEAR_SAMPLE_COLUMNS
        if schema == MULTIYEAR_BASELINE_DATASET_SCHEMA
        else SAMPLE_COLUMNS
    )
    writer = csv.DictWriter(stream, fieldnames=sample_columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows({key: _cell(row[key]) for key in sample_columns} for row in rows)
    temporary_samples = samples_path.with_name("samples.csv.tmp")
    temporary_samples.write_text(stream.getvalue(), encoding="utf-8")
    os.replace(temporary_samples, samples_path)
    temporary_features = features_path.with_name("features.npy.tmp")
    with temporary_features.open("wb") as handle:
        np.save(handle, features, allow_pickle=False)
    os.replace(temporary_features, features_path)
    audit = dict(audit)
    audit["artifacts"] = {
        "samples_sha256": _sha256(samples_path),
        "features_sha256": _sha256(features_path),
    }
    temporary_audit = audit_path.with_name("audit.json.tmp")
    temporary_audit.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary_audit, audit_path)
    return {"samples": samples_path, "features": features_path, "audit": audit_path}


__all__ = [
    "BASELINE_DATASET_SCHEMA",
    "BASELINE_FEATURE_NAMES",
    "BASELINE_SCALAR_FEATURE_COUNT",
    "MULTIYEAR_BASELINE_DATASET_SCHEMA",
    "MULTIYEAR_SAMPLE_COLUMNS",
    "SAMPLE_COLUMNS",
    "build_baseline_dataset",
    "write_baseline_dataset",
]
