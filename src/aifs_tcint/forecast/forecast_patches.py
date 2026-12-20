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


def build_forecast_patch_worklist(
    *, bulk_output_dir: str | Path, config_path: str | Path
) -> dict[str, Any]:
    """Discover one immutable patch task per causally associated storm and cycle."""
    bulk_root = _workspace_directory(bulk_output_dir, "bulk output")
    source_config_path = _workspace_file(config_path, "forecast-patch configuration")
    contract = _load_contract(source_config_path)
    cycles_root = bulk_root / "cycles"
    if not cycles_root.is_dir() or cycles_root.is_symlink():
        raise PreprocessingError("bulk output has no regular cycles directory")

    tasks: list[dict[str, Any]] = []
    exclusions: list[dict[str, str]] = []
    task_exclusions: list[dict[str, str]] = []
    for cycle_dir in sorted(cycles_root.iterdir(), key=lambda path: path.name):
        if cycle_dir.is_symlink() or not cycle_dir.is_dir():
            continue
        selected: tuple[Path, dict[str, Any]] | None = None
        for result_path in sorted(cycle_dir.glob("attempt-*/result.json")):
            if result_path.is_symlink() or not result_path.is_file():
                continue
            result = _read_json(result_path, "bulk result candidate")
            if result.get("status") == "success":
                selected = (result_path, result)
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
            if reclassification_path.is_file() and not reclassification_path.is_symlink():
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
        except PreprocessingError:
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
        tasks.extend(
            {
                "task_id": f"{cycle_dir.name}:{storm_id}",
                "initialization_id": cycle_dir.name,
                "storm_id": storm_id,
                "result_uri": result_uri,
                "result_sha256": result_sha256,
            }
            for storm_id in eligible
        )
    tasks.sort(key=lambda row: row["task_id"])
    return {
        "schema": PATCH_WORKLIST_SCHEMA,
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
            "cycle_directories": sum(1 for path in cycles_root.iterdir() if path.is_dir()),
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


def write_forecast_patch_worklist(
    worklist: Mapping[str, Any], destination_path: str | Path
) -> Path:
    """Publish a patch worklist immutably after validating its schema."""
    if worklist.get("schema") != PATCH_WORKLIST_SCHEMA:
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
    max_tasks: int = 0,
    shard_count: int = 1,
    shard_index: int = 0,
) -> dict[str, Any]:
    """Resume deterministic patch extraction while preserving per-task failures."""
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
    if worklist.get("schema") != PATCH_WORKLIST_SCHEMA:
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
    state_path = root / (
        "state.json"
        if shard_count == 1
        else f"state-shard-{shard_index:04d}-of-{shard_count:04d}.json"
    )
    results: list[dict[str, Any]] = []
    skipped = 0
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
    """Extract one storm patch from validated bulk evidence and publish provenance last."""
    source_result_path = _workspace_file(result_path, "bulk result")
    effective = load_effective_bulk_result(source_result_path)
    result = effective["result"]
    if effective.get("effective_status") != "success":
        raise PreprocessingError("bulk result is not successful")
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
    "PATCH_ARTIFACT_SCHEMA",
    "PATCH_WORKLIST_SCHEMA",
    "build_forecast_patch_worklist",
    "build_forecast_patch_artifact",
    "load_forecast_patch_artifact",
    "patch_task_shard_index",
    "run_forecast_patch_worklist",
    "write_forecast_patch_worklist",
]
