"""Reproducible causal AIFS forecast-patch artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from netCDF4 import Dataset

from ..data.multiyear_splits import (
    CALIBRATION_YEARS,
    FIT_YEARS,
    MULTIYEAR_SPLIT_SCHEMA,
    TEST_YEARS,
)
from ..data.preprocessing import (
    ForecastPatchSamplingContract,
    PreprocessingError,
    extract_aifs_tc_forecast_patch,
    write_aifs_tc_forecast_patch,
)
from ..paths import confine, workspace_root
from .aifs_bulk import AIFSBulkError, load_effective_bulk_result

PATCH_ARTIFACT_SCHEMA = "aifs_tcint.aifs_tc_forecast_patch_artifact.v1"
PATCH_WORKLIST_SCHEMA = "aifs_tcint.aifs_tc_forecast_patch_worklist.v3"
MULTIYEAR_PATCH_WORKLIST_SCHEMA = "aifs_tcint.aifs_tc_forecast_patch_worklist_multiyear.v1"


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _workspace_file(uri: object, label: str) -> Path:
    """Require a regular file inside the configured workspace."""
    if not isinstance(uri, (str, Path)) or not str(uri):
        raise PreprocessingError(f"{label} URI is missing")
    path = confine(uri, must_exist=True)
    if path.is_symlink() or not path.is_file():
        raise PreprocessingError(f"{label} must be a regular workspace file")
    return path


def _workspace_directory(path: str | Path, label: str) -> Path:
    """Require a directory inside the configured workspace."""
    directory = confine(path, must_exist=True)
    if directory.is_symlink() or not directory.is_dir():
        raise PreprocessingError(f"{label} must be a regular workspace directory")
    return directory


def _read_json(path: Path, label: str) -> dict[str, Any]:
    """Decode the stored JSON document."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreprocessingError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise PreprocessingError(f"{label} is not a JSON object")
    return payload


def _select_causal_track(
    association: Mapping[str, Any], storm_id: str
) -> tuple[dict[str, Any], ...]:
    """Choose the track using information available at forecast issue."""
    associations = association.get("storm_associations")
    if not isinstance(associations, list):
        raise PreprocessingError("storm association has no storm records")
    matches = [
        row
        for row in associations
        if isinstance(row, dict) and row.get("storm_id") == storm_id
    ]
    if len(matches) != 1:
        raise PreprocessingError(f"expected exactly one association for storm {storm_id}")
    selected = matches[0]
    if (
        selected.get("association_valid") is not True
        or selected.get("forecast_valid") is not True
    ):
        raise PreprocessingError(
            f"storm {storm_id} does not have a valid causal forecast track"
        )
    points = selected.get("aifs_track_points")
    if not isinstance(points, list) or not points:
        raise PreprocessingError(f"storm {storm_id} causal forecast track has no points")
    required = {"valid_time", "lat", "lon"}
    if any(not isinstance(point, dict) or not required.issubset(point) for point in points):
        raise PreprocessingError(f"storm {storm_id} causal forecast track is malformed")
    return tuple(points)


def _load_contract(config_path: Path) -> ForecastPatchSamplingContract:
    """Load contract."""
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise PreprocessingError("forecast-patch configuration is unreadable") from exc
    if not isinstance(payload, dict) or not isinstance(
        payload.get("forecast_patch_sampling"), dict
    ):
        raise PreprocessingError("configuration has no forecast_patch_sampling mapping")
    return ForecastPatchSamplingContract.from_dict(payload["forecast_patch_sampling"])


def _load_temporal_roles(protocol_path: Path) -> dict[str, str]:
    """Load temporal roles."""
    protocol = _read_json(protocol_path, "multiyear split protocol")
    if protocol.get("schema") != MULTIYEAR_SPLIT_SCHEMA:
        raise PreprocessingError("multiyear split protocol schema is unsupported")
    boundary = protocol.get("causal_boundary")
    if (
        not isinstance(boundary, dict)
        or boundary.get("future_information_used") is not False
        or boundary.get("target_values_used") is not False
        or boundary.get("best_track_centers_used") is not False
        or boundary.get("complete_storm_roles") is not True
        or boundary.get("test_years_used_for_model_selection") is not False
    ):
        raise PreprocessingError("multiyear split protocol violates its causal boundary")
    expected_role = {
        **{year: "fit" for year in FIT_YEARS},
        **{year: "calibration" for year in CALIBRATION_YEARS},
        **{year: "test" for year in TEST_YEARS},
    }
    rows = protocol.get("rows")
    if not isinstance(rows, list):
        raise PreprocessingError("multiyear split protocol has no storm rows")
    roles: dict[str, str] = {}
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("storm_id"), str)
            or type(row.get("season")) is not int
            or row.get("role") != expected_role.get(row.get("season"))
            or row["storm_id"] in roles
        ):
            raise PreprocessingError("multiyear split protocol contains malformed rows")
        roles[row["storm_id"]] = row["role"]
    return roles


def build_forecast_patch_worklist(
    *,
    bulk_output_dir: str | Path,
    config_path: str | Path,
    split_protocol_path: str | Path | None = None,
) -> dict[str, Any]:
    """Discover one immutable patch task per causally associated storm and cycle.

    Parameters
    ----------
    bulk_output_dir
        Resumable AIFS bulk output containing cycle result directories.
    config_path
        Forecast-patch sampling configuration.
    split_protocol_path
        Optional fixed multiyear storm-role protocol. When supplied, every task is
        bound to its temporal role and storms absent from the protocol fail closed.
    """
    bulk_root = _workspace_directory(bulk_output_dir, "bulk output")
    source_config_path = _workspace_file(config_path, "forecast-patch configuration")
    contract = _load_contract(source_config_path)
    protocol_source = (
        _workspace_file(split_protocol_path, "multiyear split protocol")
        if split_protocol_path is not None
        else None
    )
    temporal_roles = _load_temporal_roles(protocol_source) if protocol_source else None
    cycles_root = bulk_root / "cycles"
    if not cycles_root.is_dir() or cycles_root.is_symlink():
        raise PreprocessingError("bulk output has no regular cycles directory")
    cycle_directories = tuple(
        path
        for path in sorted(cycles_root.iterdir(), key=lambda candidate: candidate.name)
        if not path.is_symlink() and path.is_dir()
    )

    tasks: list[dict[str, Any]] = []
    exclusions: list[dict[str, str]] = []
    task_exclusions: list[dict[str, str]] = []
    for cycle_dir in cycle_directories:
        selected: tuple[Path, dict[str, Any]] | None = None
        association: dict[str, Any] | None = None
        selected_association_path: Path | None = None
        for result_path in sorted(cycle_dir.glob("attempt-*/result.json")):
            if result_path.is_symlink() or not result_path.is_file():
                continue
            result = _read_json(result_path, "bulk result candidate")
            if result.get("status") == "success":
                selected = (result_path, result)
                break
        if selected is None:
            for result_path in sorted(cycle_dir.glob("attempt-*/result.json")):
                if result_path.is_symlink() or not result_path.is_file():
                    continue
                result = _read_json(result_path, "bulk result candidate")
                if (
                    result.get("status") != "failure"
                    or result.get("forecast_artifact_valid") is not True
                    or not isinstance(result.get("tracker"), dict)
                ):
                    continue
                try:
                    effective = load_effective_bulk_result(result_path)
                except (AIFSBulkError, PreprocessingError):
                    continue
                candidate = effective.get("association")
                if not isinstance(candidate, dict):
                    continue
                rows = candidate.get("storm_associations")
                forecast = result.get("forecast")
                expected = forecast.get("time_steps") if isinstance(forecast, dict) else None
                if not isinstance(rows, list) or type(expected) is not int:
                    continue
                if any(
                    isinstance(row, dict)
                    and row.get("association_valid") is True
                    and row.get("forecast_valid") is True
                    and isinstance(row.get("aifs_track_points"), list)
                    and len(row["aifs_track_points"]) == expected
                    for row in rows
                ):
                    selected = (result_path, result)
                    association = candidate
                    selected_association_path = _workspace_file(
                        effective.get("association_uri"), "association"
                    )
                    break
        if selected is None:
            exclusions.append(
                {"initialization_id": cycle_dir.name, "reason": "no_successful_result"}
            )
            continue
        result_path, result = selected
        tracker = result.get("tracker")
        if not isinstance(tracker, dict):
            exclusions.append(
                {"initialization_id": cycle_dir.name, "reason": "missing_tracker_provenance"}
            )
            continue
        try:
            reclassification_path = result_path.with_name("association_reclassification.json")
            if association is not None:
                if selected_association_path is None:
                    raise PreprocessingError("selected association path is missing")
                association_path = selected_association_path
            elif reclassification_path.is_file() and not reclassification_path.is_symlink():
                effective = load_effective_bulk_result(result_path)
                association_path = _workspace_file(
                    effective["association_uri"], "association reclassification"
                )
                association = effective["association"]
            else:
                association_path = _workspace_file(
                    tracker.get("association_uri"), "association"
                )
                association = _read_json(association_path, "storm association")
        except (AIFSBulkError, PreprocessingError):
            exclusions.append(
                {"initialization_id": cycle_dir.name, "reason": "invalid_association_artifact"}
            )
            continue
        storm_rows = association.get("storm_associations")
        if not isinstance(storm_rows, list):
            exclusions.append(
                {"initialization_id": cycle_dir.name, "reason": "invalid_association_rows"}
            )
            continue
        forecast = result.get("forecast")
        expected_points = forecast.get("time_steps") if isinstance(forecast, dict) else None
        if type(expected_points) is not int or expected_points < 1:
            exclusions.append(
                {"initialization_id": cycle_dir.name, "reason": "invalid_forecast_time_count"}
            )
            continue
        eligible = []
        for row in storm_rows:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("storm_id"), str)
                or row.get("association_valid") is not True
                or row.get("forecast_valid") is not True
            ):
                continue
            points = row.get("aifs_track_points")
            if not isinstance(points, list) or len(points) != expected_points:
                task_exclusions.append(
                    {
                        "initialization_id": cycle_dir.name,
                        "storm_id": row["storm_id"],
                        "reason": "forecast_track_does_not_cover_all_forecast_times",
                    }
                )
                continue
            eligible.append(row["storm_id"])
        eligible.sort()
        if not eligible:
            exclusions.append(
                {"initialization_id": cycle_dir.name, "reason": "no_valid_causal_storm_track"}
            )
            continue
        result_uri = result_path.relative_to(workspace_root()).as_posix()
        result_sha256 = _sha256(result_path)
        cycle_tasks = []
        for storm_id in eligible:
            task = {
                "task_id": f"{cycle_dir.name}:{storm_id}",
                "initialization_id": cycle_dir.name,
                "storm_id": storm_id,
                "result_uri": result_uri,
                "result_sha256": result_sha256,
            }
            if temporal_roles is not None:
                if storm_id not in temporal_roles:
                    raise PreprocessingError(
                        f"storm {storm_id} is absent from the multiyear split protocol"
                    )
                task["temporal_role"] = temporal_roles[storm_id]
            cycle_tasks.append(task)
        tasks.extend(cycle_tasks)
    tasks.sort(key=lambda row: row["task_id"])
    worklist = {
        "schema": (
            MULTIYEAR_PATCH_WORKLIST_SCHEMA
            if protocol_source is not None
            else PATCH_WORKLIST_SCHEMA
        ),
        "bulk_output_uri": bulk_root.relative_to(workspace_root()).as_posix(),
        "sampling_config": {
            "uri": source_config_path.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256(source_config_path),
        },
        "sampling_contract_sha256": contract.sha256,
        "tasks": tasks,
        "exclusions": exclusions,
        "task_exclusions": task_exclusions,
        "counts": {
            "cycle_directories": len(cycle_directories),
            "eligible_patch_tasks": len(tasks),
            "excluded_cycles": len(exclusions),
            "excluded_storm_tasks": len(task_exclusions),
        },
        "causal_boundary": {
            "future_information_used": False,
            "target_values_used": False,
            "best_track_centers_used": False,
        },
    }
    if protocol_source is not None:
        worklist["split_protocol"] = {
            "uri": protocol_source.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256(protocol_source),
        }
        worklist["counts"]["tasks_by_temporal_role"] = {
            role: sum(task["temporal_role"] == role for task in tasks)
            for role in ("fit", "calibration", "test")
        }
        worklist["causal_boundary"].update(
            {
                "complete_storm_roles": True,
                "test_years_used_for_model_selection": False,
            }
        )
    return worklist


def write_forecast_patch_worklist(
    worklist: Mapping[str, Any], destination_path: str | Path
) -> Path:
    """Publish a patch worklist immutably after validating its schema."""
    if worklist.get("schema") not in {
        PATCH_WORKLIST_SCHEMA,
        MULTIYEAR_PATCH_WORKLIST_SCHEMA,
    }:
        raise PreprocessingError("forecast-patch worklist schema is not supported")
    destination = confine(destination_path)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(
            f"refusing to overwrite forecast-patch worklist {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps(dict(worklist), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def patch_task_shard_index(task_id: str, shard_count: int) -> int:
    """Map a stable patch task identity to one deterministic shard."""
    if not isinstance(task_id, str) or not task_id:
        raise PreprocessingError("forecast-patch task ID must be non-empty")
    if type(shard_count) is not int or shard_count < 1:
        raise PreprocessingError("forecast-patch shard count must be positive")
    return int(hashlib.sha256(task_id.encode("utf-8")).hexdigest(), 16) % shard_count


def _write_patch_state(path: Path, payload: Mapping[str, Any]) -> None:
    """Write patch state."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps(dict(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def run_forecast_patch_worklist(
    *,
    worklist_path: str | Path,
    output_dir: str | Path,
    existing_output_dirs: tuple[str | Path, ...] = (),
    max_tasks: int = 0,
    shard_count: int = 1,
    shard_index: int = 0,
) -> dict[str, Any]:
    """Resume deterministic patch extraction with verified read-only reuse roots.

    Parameters
    ----------
    existing_output_dirs
        Earlier immutable patch roots. A matching valid artifact satisfies its task
        without copying; conflicting duplicates fail closed.
    """
    if type(max_tasks) is not int or max_tasks < 0:
        raise PreprocessingError("forecast-patch max tasks must be non-negative")
    if (
        type(shard_count) is not int
        or type(shard_index) is not int
        or shard_count < 1
        or not 0 <= shard_index < shard_count
    ):
        raise PreprocessingError("forecast-patch shard arguments are invalid")
    worklist_source = _workspace_file(worklist_path, "forecast-patch worklist")
    worklist = _read_json(worklist_source, "forecast-patch worklist")
    if worklist.get("schema") not in {
        PATCH_WORKLIST_SCHEMA,
        MULTIYEAR_PATCH_WORKLIST_SCHEMA,
    }:
        raise PreprocessingError("forecast-patch worklist schema is not supported")
    tasks = worklist.get("tasks")
    config_record = worklist.get("sampling_config")
    if not isinstance(tasks, list) or not isinstance(config_record, dict):
        raise PreprocessingError("forecast-patch worklist is malformed")
    required_task_fields = {
        "task_id",
        "initialization_id",
        "storm_id",
        "result_uri",
        "result_sha256",
    }
    if any(
        not isinstance(task, dict)
        or not required_task_fields.issubset(task)
        or any(
            not isinstance(task[field], str) or not task[field]
            for field in required_task_fields
        )
        for task in tasks
    ):
        raise PreprocessingError("forecast-patch worklist contains malformed tasks")
    if worklist.get("schema") == MULTIYEAR_PATCH_WORKLIST_SCHEMA:
        split_record = worklist.get("split_protocol")
        boundary = worklist.get("causal_boundary")
        if not isinstance(split_record, dict) or not isinstance(boundary, dict):
            raise PreprocessingError("multiyear forecast-patch worklist is incomplete")
        if (
            boundary.get("future_information_used") is not False
            or boundary.get("target_values_used") is not False
            or boundary.get("best_track_centers_used") is not False
            or boundary.get("complete_storm_roles") is not True
            or boundary.get("test_years_used_for_model_selection") is not False
        ):
            raise PreprocessingError(
                "multiyear forecast-patch worklist violates its causal boundary"
            )
        split_path = _workspace_file(split_record.get("uri"), "multiyear split protocol")
        if split_record.get("sha256") != _sha256(split_path):
            raise PreprocessingError("multiyear split protocol hash mismatch")
        temporal_roles = _load_temporal_roles(split_path)
        if any(
            temporal_roles.get(task["storm_id"]) != task.get("temporal_role")
            for task in tasks
        ):
            raise PreprocessingError(
                "multiyear forecast-patch task disagrees with its temporal role"
            )
    config_path = _workspace_file(config_record.get("uri"), "sampling configuration")
    if config_record.get("sha256") != _sha256(config_path):
        raise PreprocessingError("forecast-patch worklist configuration hash mismatch")
    assigned = [
        task
        for task in tasks
        if patch_task_shard_index(task["task_id"], shard_count) == shard_index
    ]

    root = confine(output_dir)
    if root.is_symlink() or (root.exists() and not root.is_dir()):
        raise PreprocessingError("forecast-patch output must be a regular directory")
    root.mkdir(parents=True, exist_ok=True)
    existing_roots = tuple(confine(path, must_exist=True) for path in existing_output_dirs)
    if (
        len(set(existing_roots)) != len(existing_roots)
        or root in existing_roots
        or any(path.is_symlink() or not path.is_dir() for path in existing_roots)
    ):
        raise PreprocessingError(
            "existing forecast-patch roots must be unique read-only directories"
        )
    state_path = root / (
        "state.json"
        if shard_count == 1
        else f"state-shard-{shard_index:04d}-of-{shard_count:04d}.json"
    )
    results: list[dict[str, Any]] = []
    skipped = 0
    reused = 0
    for task in assigned:
        if max_tasks and len(results) >= max_tasks:
            break
        task_id = task["task_id"]
        destination = root / task["initialization_id"] / task["storm_id"]
        manifest_path = destination / "manifest.json"
        if destination.exists():
            if not manifest_path.is_file() or manifest_path.is_symlink():
                raise PreprocessingError(
                    f"incomplete forecast-patch artifact blocks resume for {task_id}"
                )
            manifest = load_forecast_patch_artifact(manifest_path)
            if (
                manifest.get("storm_id") != task["storm_id"]
                or manifest.get("source_result", {}).get("uri") != task["result_uri"]
            ):
                raise PreprocessingError(
                    f"forecast-patch artifact identity mismatch for {task_id}"
                )
            skipped += 1
            continue
        reusable_manifests = []
        for existing_root in existing_roots:
            existing_manifest_path = (
                existing_root
                / task["initialization_id"]
                / task["storm_id"]
                / "manifest.json"
            )
            if not existing_manifest_path.exists():
                continue
            manifest = load_forecast_patch_artifact(existing_manifest_path)
            if (
                manifest.get("storm_id") != task["storm_id"]
                or manifest.get("source_result", {}).get("uri") != task["result_uri"]
                or manifest.get("source_result", {}).get("sha256")
                != task["result_sha256"]
            ):
                raise PreprocessingError(
                    f"reused forecast-patch identity mismatch for {task_id}"
                )
            reusable_manifests.append(manifest)
        if reusable_manifests:
            artifact_hashes = {
                manifest["patch"]["sha256"] for manifest in reusable_manifests
            }
            if len(artifact_hashes) != 1:
                raise PreprocessingError(
                    f"existing forecast-patch roots conflict for {task_id}"
                )
            reused += 1
            continue
        result_path = _workspace_file(task.get("result_uri"), "bulk result")
        if task.get("result_sha256") != _sha256(result_path):
            raise PreprocessingError(
                f"forecast-patch source result hash mismatch for {task_id}"
            )
        try:
            paths = build_forecast_patch_artifact(
                result_path=result_path,
                storm_id=task["storm_id"],
                config_path=config_path,
                output_dir=destination,
            )
            task_result = {
                "task_id": task_id,
                "status": "success",
                "manifest_uri": paths["manifest"].relative_to(workspace_root()).as_posix(),
            }
        except (AIFSBulkError, PreprocessingError, OSError, ValueError) as exc:
            task_result = {
                "task_id": task_id,
                "status": "failure",
                "error": f"{type(exc).__name__}: {exc}",
            }
        results.append(task_result)
        state = {
            "schema": "aifs_tcint.aifs_tc_forecast_patch_state.v1",
            "worklist_uri": worklist_source.relative_to(workspace_root()).as_posix(),
            "worklist_sha256": _sha256(worklist_source),
            "shard_count": shard_count,
            "shard_index": shard_index,
            "assigned_tasks": len(assigned),
            "processed_this_invocation": len(results),
            "successes_this_invocation": sum(row["status"] == "success" for row in results),
            "failures_this_invocation": sum(row["status"] == "failure" for row in results),
            "skipped_valid_artifacts": skipped,
            "reused_existing_artifacts": reused,
            "existing_output_dirs": [
                path.relative_to(workspace_root()).as_posix()
                for path in existing_roots
            ],
            "results": results,
        }
        _write_patch_state(state_path, state)
    state = {
        "schema": "aifs_tcint.aifs_tc_forecast_patch_state.v1",
        "worklist_uri": worklist_source.relative_to(workspace_root()).as_posix(),
        "worklist_sha256": _sha256(worklist_source),
        "shard_count": shard_count,
        "shard_index": shard_index,
        "assigned_tasks": len(assigned),
        "processed_this_invocation": len(results),
        "successes_this_invocation": sum(row["status"] == "success" for row in results),
        "failures_this_invocation": sum(row["status"] == "failure" for row in results),
        "skipped_valid_artifacts": skipped,
        "reused_existing_artifacts": reused,
        "existing_output_dirs": [
            path.relative_to(workspace_root()).as_posix() for path in existing_roots
        ],
        "results": results,
    }
    _write_patch_state(state_path, state)
    return state


def build_forecast_patch_artifact(
    *,
    result_path: str | Path,
    storm_id: str,
    config_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Path]:
    """Extract a causal storm patch and publish its manifest last.

    Parameters
    ----------
    result_path
        Bulk result whose forecast and association evidence will be revalidated.
    storm_id
        Canonical storm identifier with an admissible causal track.
    config_path
        Forecast-patch sampling configuration.
    output_dir
        New immutable artifact directory.

    Returns
    -------
    dict[str, Path]
        Paths to the forecast patch and its manifest.

    Notes
    -----
    Legacy successful results may omit the forecast-validity flag. They still
    pass the effective-result loader's evidence checks before extraction.
    An explicitly invalid forecast is always rejected.
    """
    source_result_path = _workspace_file(result_path, "bulk result")
    effective = load_effective_bulk_result(source_result_path)
    result = effective["result"]
    if result.get("forecast_artifact_valid", result.get("status") == "success") is not True:
        raise PreprocessingError("bulk result has no validated forecast artifact")
    if storm_id not in result.get("storm_ids", []):
        raise PreprocessingError(f"storm {storm_id} is not in the bulk result")

    tracker = result.get("tracker")
    forecast = result.get("forecast")
    if not isinstance(tracker, dict) or not isinstance(forecast, dict):
        raise PreprocessingError("bulk result lacks forecast or tracker provenance")
    association_path = _workspace_file(effective.get("association_uri"), "association")
    forecast_path = _workspace_file(forecast.get("uri"), "forecast")
    association = effective["association"]
    points = _select_causal_track(association, storm_id)
    centers = tuple((float(point["lat"]), float(point["lon"])) for point in points)

    source_config_path = _workspace_file(config_path, "forecast-patch configuration")
    contract = _load_contract(source_config_path)
    patch = extract_aifs_tc_forecast_patch(forecast_path, centers, contract)

    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(
            f"refusing to overwrite forecast-patch directory {destination}"
        )
    destination.mkdir(parents=True)
    patch_path = write_aifs_tc_forecast_patch(patch, destination / "forecast_patch.nc")
    manifest_path = destination / "manifest.json"
    manifest = {
        "schema": PATCH_ARTIFACT_SCHEMA,
        "storm_id": storm_id,
        "source_result": {
            "uri": source_result_path.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256(source_result_path),
        },
        "source_forecast": {
            "uri": forecast_path.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256(forecast_path),
        },
        "source_association": {
            "uri": association_path.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256(association_path),
        },
        "sampling_config": {
            "uri": source_config_path.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256(source_config_path),
        },
        "sampling_contract": contract.to_dict(),
        "sampling_contract_sha256": contract.sha256,
        "track_centers": [
            {
                "valid_time": point["valid_time"],
                "lat": float(point["lat"]),
                "lon": float(point["lon"]),
            }
            for point in points
        ],
        "patch": {
            "uri": patch_path.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256(patch_path),
            "tensor_sha256": hashlib.sha256(patch.values.tobytes()).hexdigest(),
            "shape": list(patch.values.shape),
            "channel_names": list(patch.variable_names),
        },
        "causal_boundary": {
            "future_information_used": False,
            "target_values_used": False,
            "best_track_centers_used": False,
        },
    }
    temporary = manifest_path.with_name("manifest.json.tmp")
    try:
        temporary.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, manifest_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return {"patch": patch_path, "manifest": manifest_path}


def load_forecast_patch_artifact(manifest_path: str | Path) -> dict[str, Any]:
    """Independently reload hashes, tensor identity, contract, and causal boundary."""
    path = _workspace_file(manifest_path, "forecast-patch manifest")
    manifest = _read_json(path, "forecast-patch manifest")
    if manifest.get("schema") != PATCH_ARTIFACT_SCHEMA:
        raise PreprocessingError("forecast-patch manifest schema is not supported")
    boundary = manifest.get("causal_boundary")
    if not isinstance(boundary, dict) or any(
        boundary.get(name) is not False
        for name in (
            "future_information_used",
            "target_values_used",
            "best_track_centers_used",
        )
    ):
        raise PreprocessingError("forecast-patch manifest violates the causal boundary")

    for key, label in (
        ("source_result", "bulk result"),
        ("source_forecast", "forecast"),
        ("source_association", "association"),
        ("sampling_config", "sampling configuration"),
        ("patch", "forecast patch"),
    ):
        record = manifest.get(key)
        if not isinstance(record, dict):
            raise PreprocessingError(f"forecast-patch manifest lacks {key}")
        artifact = _workspace_file(record.get("uri"), label)
        if record.get("sha256") != _sha256(artifact):
            raise PreprocessingError(f"forecast-patch {label} hash mismatch")

    contract_payload = manifest.get("sampling_contract")
    if not isinstance(contract_payload, dict):
        raise PreprocessingError("forecast-patch manifest lacks its sampling contract")
    contract = ForecastPatchSamplingContract.from_dict(contract_payload)
    if manifest.get("sampling_contract_sha256") != contract.sha256:
        raise PreprocessingError("forecast-patch sampling-contract hash mismatch")

    patch_record = manifest["patch"]
    patch_path = _workspace_file(patch_record["uri"], "forecast patch")
    try:
        with Dataset(patch_path) as dataset:
            if dataset.schema != "aifs_tcint.aifs_tc_forecast_patch.v1":
                raise PreprocessingError("forecast-patch NetCDF schema is not supported")
            if dataset.contract_sha256 != contract.sha256:
                raise PreprocessingError("forecast-patch NetCDF contract hash mismatch")
            channel_names = json.loads(dataset.channel_names)
            values = np.asarray(dataset.variables["forecast_patch"][:], dtype=np.float32)
    except PreprocessingError:
        raise
    except (
        AttributeError,
        KeyError,
        OSError,
        RuntimeError,
        ValueError,
        json.JSONDecodeError,
    ) as exc:
        raise PreprocessingError("forecast-patch NetCDF cannot be reloaded") from exc
    if list(values.shape) != patch_record.get("shape"):
        raise PreprocessingError("forecast-patch tensor shape mismatch")
    if channel_names != patch_record.get("channel_names"):
        raise PreprocessingError("forecast-patch channel order mismatch")
    if hashlib.sha256(values.tobytes()).hexdigest() != patch_record.get("tensor_sha256"):
        raise PreprocessingError("forecast-patch tensor hash mismatch")
    return manifest


__all__ = [
    "MULTIYEAR_PATCH_WORKLIST_SCHEMA",
    "PATCH_ARTIFACT_SCHEMA",
    "PATCH_WORKLIST_SCHEMA",
    "build_forecast_patch_worklist",
    "build_forecast_patch_artifact",
    "load_forecast_patch_artifact",
    "patch_task_shard_index",
    "run_forecast_patch_worklist",
    "write_forecast_patch_worklist",
]
