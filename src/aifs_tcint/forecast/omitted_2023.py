"""Versioned inventory of partial-track 2023 forecast-patch exclusions."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset, num2date

from ..data.preprocessing import (
    PreprocessingError,
    extract_aifs_tc_forecast_patch,
    write_aifs_tc_forecast_patch,
)
from ..paths import confine, workspace_root
from .aifs_bulk import load_effective_bulk_result
from .causal_track_association import CausalIssuePosition
from .forecast_patches import PATCH_WORKLIST_SCHEMA, _load_contract
from .tempest_tracker import (
    associate_tracks_to_storms,
    read_stitched_csv,
    run_tempest_tracker,
    sha256_file,
    write_json_artifact,
)

OMITTED_2023_SCHEMA = "aifs_tcint.omitted_2023_inventory.v1"
OMITTED_2023_RECOVERY_SCHEMA = "aifs_tcint.omitted_2023_recovery.v1"
OMITTED_2023_RECOVERY_SUMMARY_SCHEMA = "aifs_tcint.omitted_2023_recovery_summary.v1"
OMITTED_2023_PATCH_SCHEMA = "aifs_tcint.omitted_2023_patch.v1"
OMITTED_2023_PATCH_SUMMARY_SCHEMA = "aifs_tcint.omitted_2023_patch_summary.v1"
_PARTIAL_TRACK_REASON = "forecast_track_does_not_cover_all_forecast_times"

RECOVERY_DETECT_OPTIONS: dict[str, object] = {
    "searchbymin": "msl",
    "closedcontourcmd": "msl,100.0,5.5,0",
    "mergedist": 4.0,
    "outputcmd": "msl,min,0;_VECMAG(u_850,v_850),max,2;z_850,max,0",
    "latname": "latitude",
    "lonname": "longitude",
    "out_header": True,
    "verbosity": 0,
}
RECOVERY_STITCH_OPTIONS: dict[str, object] = {
    "in_fmt": "lon,lat,msl,wind,z_850",
    "range": 12.0,
    "mintime": "12h",
    "maxgap": 3,
    "threshold": "wind,>=,5,1;lat,<=,70,1;lat,>=,-70,1",
    "caltype": "standard",
    "out_file_format": "csv",
}


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    """Decode the stored JSON document."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreprocessingError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise PreprocessingError(f"{label} is not a JSON object")
    return payload


def _regular_file(uri: object, label: str) -> Path:
    """Resolve a file and reject inputs that violate the workspace contract."""
    if not isinstance(uri, str) or not uri:
        raise PreprocessingError(f"{label} URI is missing")
    path = confine(uri, must_exist=True)
    if path.is_symlink() or not path.is_file():
        raise PreprocessingError(f"{label} must be a regular workspace file")
    return path


def _iso_utc(value: object) -> str:
    """Format the time in UTC using ISO 8601."""
    if not isinstance(value, datetime):
        raise PreprocessingError("forecast time is not a datetime")
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    return value.astimezone(UTC).isoformat()


def _forecast_valid_times(path: Path) -> tuple[str, ...]:
    """Enumerate verification times for the requested forecast cycle."""
    try:
        with Dataset(path) as dataset:
            variable = dataset.variables["time"]
            units = variable.units
            calendar = getattr(variable, "calendar", "standard")
            decoded = num2date(
                np.asarray(variable[:]),
                units=units,
                calendar=calendar,
                only_use_cftime_datetimes=False,
            )
    except (KeyError, OSError, AttributeError, ValueError) as exc:
        raise PreprocessingError("source forecast has invalid time coordinates") from exc
    return tuple(_iso_utc(value) for value in np.atleast_1d(decoded).tolist())


def _selected_result(cycle_dir: Path) -> tuple[Path, dict[str, Any]]:
    """Locate the completed forecast for the requested cycle."""
    for result_path in sorted(cycle_dir.glob("attempt-*/result.json")):
        if result_path.is_symlink() or not result_path.is_file():
            continue
        result = _read_json(result_path, "bulk result")
        if result.get("status") == "success":
            return result_path, result
    raise PreprocessingError(f"{cycle_dir.name} has no successful bulk result")


def _association(result_path: Path, result: dict[str, Any]) -> tuple[dict[str, Any], Path]:
    """Read the track assignment for the requested forecast."""
    reclassification_path = result_path.with_name("association_reclassification.json")
    if reclassification_path.is_file() and not reclassification_path.is_symlink():
        effective = load_effective_bulk_result(result_path)
        association = effective.get("association")
        association_path = _regular_file(
            effective.get("association_uri"), "association reclassification"
        )
    else:
        tracker = result.get("tracker")
        if not isinstance(tracker, dict):
            raise PreprocessingError("bulk result lacks tracker provenance")
        association_path = _regular_file(tracker.get("association_uri"), "association")
        association = _read_json(association_path, "association")
    if not isinstance(association, dict):
        raise PreprocessingError("association is not a JSON object")
    return association, association_path


def _storm_track(association: dict[str, Any], storm_id: str) -> list[dict[str, Any]]:
    """Extract the track corresponding to the matched cyclone."""
    rows = association.get("storm_associations")
    if not isinstance(rows, list):
        raise PreprocessingError("association has no storm records")
    matches = [
        row
        for row in rows
        if isinstance(row, dict) and row.get("storm_id") == storm_id
    ]
    if len(matches) != 1:
        raise PreprocessingError(f"expected one association for {storm_id}")
    row = matches[0]
    if row.get("association_valid") is not True or row.get("forecast_valid") is not True:
        raise PreprocessingError(f"{storm_id} does not have a valid causal partial track")
    points = row.get("aifs_track_points")
    if not isinstance(points, list) or not points:
        raise PreprocessingError(f"{storm_id} causal track has no points")
    if any(
        not isinstance(point, dict) or not isinstance(point.get("valid_time"), str)
        for point in points
    ):
        raise PreprocessingError(f"{storm_id} causal track has malformed points")
    return points


def build_omitted_2023_inventory(*, source_worklist_path: str | Path) -> dict[str, Any]:
    """Build an immutable recovery inventory for incomplete 2023 causal tracks.

    Parameters
    ----------
    source_worklist_path
        Locked v3 forecast-patch worklist containing the task exclusions.

    Returns
    -------
    dict
        Versioned inventory. No excluded task is admitted for patch extraction.
    """
    worklist_path = _regular_file(str(source_worklist_path), "source worklist")
    worklist = _read_json(worklist_path, "source worklist")
    if worklist.get("schema") != PATCH_WORKLIST_SCHEMA:
        raise PreprocessingError("source worklist schema is not supported")
    bulk_root = confine(worklist.get("bulk_output_uri"), must_exist=True)
    if bulk_root.is_symlink() or not bulk_root.is_dir():
        raise PreprocessingError("bulk output must be a regular workspace directory")
    exclusions = worklist.get("task_exclusions")
    if not isinstance(exclusions, list):
        raise PreprocessingError("source worklist has no task exclusions")

    tasks: list[dict[str, Any]] = []
    for exclusion in sorted(
        exclusions,
        key=lambda row: (str(row.get("initialization_id")), str(row.get("storm_id"))),
    ):
        if not isinstance(exclusion, dict) or exclusion.get("reason") != _PARTIAL_TRACK_REASON:
            continue
        initialization_id = exclusion.get("initialization_id")
        storm_id = exclusion.get("storm_id")
        if (
            not isinstance(initialization_id, str)
            or not initialization_id.startswith("2023-")
            or not isinstance(storm_id, str)
            or not storm_id.endswith("2023")
        ):
            raise PreprocessingError("omitted task falls outside the 2023 release scope")
        result_path, result = _selected_result(bulk_root / "cycles" / initialization_id)
        association, association_path = _association(result_path, result)
        points = _storm_track(association, storm_id)
        forecast = result.get("forecast")
        if not isinstance(forecast, dict):
            raise PreprocessingError("bulk result lacks forecast provenance")
        forecast_path = _regular_file(forecast.get("uri"), "source forecast")
        expected_times = _forecast_valid_times(forecast_path)
        track_times = tuple(str(point["valid_time"]) for point in points)
        if len(set(track_times)) != len(track_times) or not set(track_times) < set(
            expected_times
        ):
            raise PreprocessingError("excluded track is not a strict subset of forecast times")
        missing_times = tuple(time for time in expected_times if time not in set(track_times))
        tasks.append(
            {
                "task_id": f"{initialization_id}:{storm_id}",
                "initialization_id": initialization_id,
                "storm_id": storm_id,
                "source_result": {
                    "uri": result_path.relative_to(workspace_root()).as_posix(),
                    "sha256": _sha256(result_path),
                },
                "source_association": {
                    "uri": association_path.relative_to(workspace_root()).as_posix(),
                    "sha256": _sha256(association_path),
                },
                "source_forecast": {
                    "uri": forecast_path.relative_to(workspace_root()).as_posix(),
                    "sha256": forecast.get("sha256"),
                },
                "expected_valid_times": list(expected_times),
                "causal_track_valid_times": list(track_times),
                "missing_valid_times": list(missing_times),
                "recovery_class": "tracking_only_full_coverage_required",
                "admitted": False,
            }
        )

    if len(tasks) != len(exclusions):
        raise PreprocessingError("source task exclusions include unsupported reasons")
    storms = sorted({task["storm_id"] for task in tasks})
    return {
        "schema": OMITTED_2023_SCHEMA,
        "scope": "post_release_2023_tracking_only_expansion",
        "source_worklist": {
            "uri": worklist_path.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256(worklist_path),
        },
        "tasks": tasks,
        "counts": {
            "tasks": len(tasks),
            "storms": len(storms),
            "missing_track_times": sum(len(task["missing_valid_times"]) for task in tasks),
            "admitted_tasks": 0,
        },
        "storms": storms,
        "admission_rule": (
            "Require a causally associated AIFS track centre at every source forecast "
            "valid time; do not extrapolate centres or use best-track positions."
        ),
        "causal_boundary": {
            "future_information_used": False,
            "best_track_centers_used": False,
            "target_values_used": False,
            "locked_2023_audit_modified": False,
        },
    }


def write_omitted_2023_inventory(payload: dict[str, Any], output_path: str | Path) -> Path:
    """Write a new omitted-task inventory without overwriting existing evidence.

    Parameters
    ----------
    payload
        Inventory returned by :func:`build_omitted_2023_inventory`.
    output_path
        New workspace-confined JSON path.

    Returns
    -------
    pathlib.Path
        Written inventory path.
    """
    destination = confine(output_path)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite omitted-task inventory {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def recovery_admission(
    association: dict[str, Any], *, storm_id: str, expected_valid_times: list[str]
) -> tuple[bool, str, list[dict[str, Any]]]:
    """Apply the fail-closed full-track admission rule to one recovered association.

    Parameters
    ----------
    association
        Output from causal issue-time track association.
    storm_id
        Canonical 2023 storm identifier.
    expected_valid_times
        Complete valid-time sequence from the source AIFS forecast.

    Returns
    -------
    admitted, reason, points
        Admission decision, stable reason, and selected causal track points.
    """
    rows = association.get("storm_associations")
    matches = (
        [row for row in rows if isinstance(row, dict) and row.get("storm_id") == storm_id]
        if isinstance(rows, list)
        else []
    )
    if len(matches) != 1 or matches[0].get("association_valid") is not True:
        return False, "no_unique_causal_issue_time_track", []
    points = matches[0].get("aifs_track_points")
    if not isinstance(points, list) or any(not isinstance(point, dict) for point in points):
        return False, "recovered_track_points_invalid", []
    recovered_times = [point.get("valid_time") for point in points]
    if recovered_times != expected_valid_times:
        return False, "recovered_track_does_not_cover_all_forecast_times", points
    return True, "full_causal_track_recovered", points


def _parse_datetime(value: object, label: str) -> datetime:
    """Parse datetime."""
    if not isinstance(value, str):
        raise PreprocessingError(f"{label} is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PreprocessingError(f"{label} is not ISO-8601") from exc
    if parsed.tzinfo is None:
        raise PreprocessingError(f"{label} must be timezone-aware")
    return parsed.astimezone(UTC)


def _issue_position(task: dict[str, Any]) -> CausalIssuePosition:
    """Find the cyclone center available at initialization."""
    source = task.get("source_association")
    if not isinstance(source, dict):
        raise PreprocessingError("recovery task lacks source association")
    path = _regular_file(source.get("uri"), "source association")
    payload = _read_json(path, "source association")
    association = payload.get("association", payload)
    rows = association.get("storm_associations") if isinstance(association, dict) else None
    matches = (
        [
            row
            for row in rows
            if isinstance(row, dict) and row.get("storm_id") == task.get("storm_id")
        ]
        if isinstance(rows, list)
        else []
    )
    positions = matches[0].get("issue_positions") if len(matches) == 1 else None
    if not isinstance(positions, list) or len(positions) != 1:
        raise PreprocessingError("recovery task lacks one causal issue position")
    position = positions[0]
    if not isinstance(position, dict):
        raise PreprocessingError("causal issue position is malformed")
    return CausalIssuePosition(
        storm_id=str(position.get("storm_id")),
        valid_time=_parse_datetime(position.get("valid_time"), "issue valid time"),
        available_at=_parse_datetime(position.get("available_at"), "issue availability"),
        lat=float(position.get("lat")),
        lon=float(position.get("lon")),
        source_uri=str(position.get("source_uri")),
        source_sha256=str(position.get("source_sha256")),
        source_bytes=int(position.get("source_bytes")),
        duplicate_rows=int(position.get("duplicate_rows")),
    )


def _recover_task(task: dict[str, Any], output_root: Path) -> dict[str, Any]:
    """Recover task."""
    task_id = str(task.get("task_id"))
    destination = output_root / task_id.replace(":", "__")
    recovery_path = destination / "recovery.json"
    if recovery_path.is_file() and not recovery_path.is_symlink():
        recovery = _read_json(recovery_path, "recovery artifact")
        if recovery.get("schema") != OMITTED_2023_RECOVERY_SCHEMA:
            raise PreprocessingError(f"{task_id} recovery schema is invalid")
        return recovery
    destination.mkdir(parents=True, exist_ok=True)

    result_source = task.get("source_result")
    if not isinstance(result_source, dict):
        raise PreprocessingError(f"{task_id} lacks source result provenance")
    result_path = _regular_file(result_source.get("uri"), "source result")
    result = _read_json(result_path, "source result")
    forecast = result.get("forecast")
    tracker = result.get("tracker")
    if not isinstance(forecast, dict) or not isinstance(tracker, dict):
        raise PreprocessingError(f"{task_id} lacks forecast or tracker provenance")
    forecast_path = _regular_file(forecast.get("uri"), "source forecast")
    connectivity_path = _regular_file(
        tracker.get("connectivity_uri"), "source connectivity"
    )
    tracker_dir = destination / "tempest-extremes"
    if tracker_dir.is_dir() and not tracker_dir.is_symlink():
        points = read_stitched_csv(tracker_dir / "stitch_nodes.csv")
    else:
        tracker_result = run_tempest_tracker(
            forecast_path=forecast_path,
            output_dir=tracker_dir,
            connectivity_path=connectivity_path,
            detect_executable="runtime/tempestextremes-v2.4.2-arm64/bin/DetectNodes",
            stitch_executable="runtime/tempestextremes-v2.4.2-arm64/bin/StitchNodes",
            detect_options=RECOVERY_DETECT_OPTIONS,
            stitch_options=RECOVERY_STITCH_OPTIONS,
        )
        points = tracker_result["points"]
    position = _issue_position(task)
    storm_id = str(task.get("storm_id"))
    association = associate_tracks_to_storms(
        points,
        issue_time=position.valid_time,
        storm_positions={storm_id: [position]},
    )
    expected_times = task.get("expected_valid_times")
    if not isinstance(expected_times, list) or any(
        not isinstance(value, str) for value in expected_times
    ):
        raise PreprocessingError(f"{task_id} expected valid times are invalid")
    admitted, reason, selected_points = recovery_admission(
        association, storm_id=storm_id, expected_valid_times=expected_times
    )
    recovery = {
        "schema": OMITTED_2023_RECOVERY_SCHEMA,
        "task_id": task_id,
        "storm_id": storm_id,
        "initialization_id": task.get("initialization_id"),
        "admitted": admitted,
        "reason": reason,
        "selected_track_points": selected_points,
        "source_result": result_source,
        "source_forecast": task.get("source_forecast"),
        "source_association": task.get("source_association"),
        "recovery_contract": {
            "detect": RECOVERY_DETECT_OPTIONS,
            "stitch": RECOVERY_STITCH_OPTIONS,
            "association": "unique_issue_time_position_within_600_km",
            "admission": "exact_full_source_forecast_valid_time_coverage",
        },
        "tracker_outputs": {
            "detect_uri": (tracker_dir / "detect_nodes.txt")
            .relative_to(workspace_root())
            .as_posix(),
            "detect_sha256": sha256_file(tracker_dir / "detect_nodes.txt"),
            "stitch_uri": (tracker_dir / "stitch_nodes.csv")
            .relative_to(workspace_root())
            .as_posix(),
            "stitch_sha256": sha256_file(tracker_dir / "stitch_nodes.csv"),
        },
        "association": association,
        "causal_boundary": {
            "future_information_used": False,
            "best_track_centers_used": False,
            "target_values_used": False,
            "locked_2023_audit_modified": False,
        },
    }
    write_json_artifact(recovery_path, recovery)
    return recovery


def run_omitted_2023_recovery(
    *, inventory_path: str | Path, output_dir: str | Path, max_tasks: int = 0
) -> dict[str, Any]:
    """Run resumable tracking-only recovery for the omitted 2023 task inventory.

    Parameters
    ----------
    inventory_path
        Inventory generated by :func:`build_omitted_2023_inventory`.
    output_dir
        New or resumable workspace-confined recovery directory.
    max_tasks
        Maximum tasks to process, or zero for all remaining tasks.

    Returns
    -------
    dict
        Immutable-run summary of admissions and fail-closed outcomes.
    """
    if max_tasks < 0:
        raise PreprocessingError("maximum recovery tasks must be non-negative")
    source_path = _regular_file(str(inventory_path), "omitted-task inventory")
    inventory = _read_json(source_path, "omitted-task inventory")
    if inventory.get("schema") != OMITTED_2023_SCHEMA:
        raise PreprocessingError("omitted-task inventory schema is not supported")
    destination = confine(output_dir)
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise PreprocessingError("recovery output must be a regular workspace directory")
    destination.mkdir(parents=True, exist_ok=True)
    tasks = inventory.get("tasks")
    if not isinstance(tasks, list):
        raise PreprocessingError("omitted-task inventory has no tasks")
    selected = tasks if max_tasks == 0 else tasks[:max_tasks]
    recoveries = [_recover_task(task, destination) for task in selected]
    reasons: dict[str, int] = {}
    for recovery in recoveries:
        reason = str(recovery["reason"])
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "schema": OMITTED_2023_RECOVERY_SUMMARY_SCHEMA,
        "source_inventory": {
            "uri": source_path.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256(source_path),
        },
        "processed_tasks": len(recoveries),
        "admitted_tasks": sum(recovery["admitted"] is True for recovery in recoveries),
        "failed_closed_tasks": sum(
            recovery["admitted"] is not True for recovery in recoveries
        ),
        "reasons": dict(sorted(reasons.items())),
        "recovery_uris": [
            (destination / str(recovery["task_id"]).replace(":", "__") / "recovery.json")
            .relative_to(workspace_root())
            .as_posix()
            for recovery in recoveries
        ],
        "causal_boundary": {
            "future_information_used": False,
            "best_track_centers_used": False,
            "target_values_used": False,
            "locked_2023_audit_modified": False,
        },
    }


def build_recovered_patch_artifact(
    *, recovery_path: str | Path, config_path: str | Path, output_dir: str | Path
) -> dict[str, Path]:
    """Extract one patch artifact from an admitted full-track recovery.

    Parameters
    ----------
    recovery_path
        Immutable recovery JSON with a successful admission decision.
    config_path
        Forecast-patch sampling configuration.
    output_dir
        New immutable artifact directory.

    Returns
    -------
    dict
        Paths to the recovered patch and its manifest.
    """
    source_recovery = _regular_file(str(recovery_path), "recovery artifact")
    recovery = _read_json(source_recovery, "recovery artifact")
    if recovery.get("schema") != OMITTED_2023_RECOVERY_SCHEMA:
        raise PreprocessingError("recovery artifact schema is not supported")
    if recovery.get("admitted") is not True:
        raise PreprocessingError("cannot extract a patch from a failed-closed recovery")
    points = recovery.get("selected_track_points")
    if not isinstance(points, list) or not points:
        raise PreprocessingError("admitted recovery has no track points")
    centers = []
    for point in points:
        if not isinstance(point, dict):
            raise PreprocessingError("recovered track point is malformed")
        try:
            centers.append((float(point["lat"]), float(point["lon"])))
        except (KeyError, TypeError, ValueError) as exc:
            raise PreprocessingError("recovered track point has invalid coordinates") from exc
    source_forecast = recovery.get("source_forecast")
    if not isinstance(source_forecast, dict):
        raise PreprocessingError("recovery lacks source forecast provenance")
    forecast_path = _regular_file(source_forecast.get("uri"), "source forecast")
    source_config = _regular_file(str(config_path), "forecast-patch configuration")
    contract = _load_contract(source_config)
    patch = extract_aifs_tc_forecast_patch(forecast_path, centers, contract)

    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite recovered patch {destination}")
    destination.mkdir(parents=True)
    patch_path = write_aifs_tc_forecast_patch(patch, destination / "forecast_patch.nc")
    manifest = {
        "schema": OMITTED_2023_PATCH_SCHEMA,
        "task_id": recovery.get("task_id"),
        "storm_id": recovery.get("storm_id"),
        "initialization_id": recovery.get("initialization_id"),
        "source_recovery": {
            "uri": source_recovery.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256(source_recovery),
        },
        "source_result": recovery.get("source_result"),
        "source_forecast": source_forecast,
        "source_association": recovery.get("source_association"),
        "sampling_config": {
            "uri": source_config.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256(source_config),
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
        "expansion_boundary": {
            "separately_versioned": True,
            "locked_2023_audit_modified": False,
        },
        "causal_boundary": {
            "future_information_used": False,
            "best_track_centers_used": False,
            "target_values_used": False,
        },
    }
    manifest_path = write_json_artifact(destination / "manifest.json", manifest)
    return {"patch": patch_path, "manifest": manifest_path}


def _validated_existing_patch(recovery_path: Path, destination: Path) -> bool:
    """Reuse an existing crop after verifying its provenance."""
    manifest_path = destination / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return False
    manifest = _read_json(manifest_path, "recovered patch manifest")
    source = manifest.get("source_recovery")
    patch = manifest.get("patch")
    if (
        manifest.get("schema") != OMITTED_2023_PATCH_SCHEMA
        or not isinstance(source, dict)
        or source.get("sha256") != _sha256(recovery_path)
        or not isinstance(patch, dict)
    ):
        raise PreprocessingError("existing recovered patch manifest is incompatible")
    patch_path = _regular_file(patch.get("uri"), "existing recovered patch")
    if patch.get("sha256") != _sha256(patch_path):
        raise PreprocessingError("existing recovered patch hash does not match")
    return True


def run_recovered_patch_expansion(
    *, recovery_summary_path: str | Path, config_path: str | Path, output_dir: str | Path
) -> dict[str, Any]:
    """Extract all admitted recovered patches with deterministic resumption.

    Parameters
    ----------
    recovery_summary_path
        Complete tracking-recovery summary.
    config_path
        Forecast-patch sampling configuration.
    output_dir
        New or resumable patch expansion directory.

    Returns
    -------
    dict
        Summary binding every admitted recovered patch manifest.
    """
    summary_path = _regular_file(str(recovery_summary_path), "recovery summary")
    recovery_summary = _read_json(summary_path, "recovery summary")
    if recovery_summary.get("schema") != OMITTED_2023_RECOVERY_SUMMARY_SCHEMA:
        raise PreprocessingError("recovery summary schema is not supported")
    recovery_uris = recovery_summary.get("recovery_uris")
    if not isinstance(recovery_uris, list):
        raise PreprocessingError("recovery summary has no artifact list")
    destination = confine(output_dir)
    if destination.is_symlink() or (destination.exists() and not destination.is_dir()):
        raise PreprocessingError("patch expansion output is invalid")
    destination.mkdir(parents=True, exist_ok=True)
    manifests: list[dict[str, str]] = []
    failed_closed = 0
    for recovery_uri in recovery_uris:
        recovery_path = _regular_file(recovery_uri, "recovery artifact")
        recovery = _read_json(recovery_path, "recovery artifact")
        if recovery.get("admitted") is not True:
            failed_closed += 1
            continue
        task_id = str(recovery.get("task_id"))
        task_destination = destination / task_id.replace(":", "__")
        if not _validated_existing_patch(recovery_path, task_destination):
            paths = build_recovered_patch_artifact(
                recovery_path=recovery_path,
                config_path=config_path,
                output_dir=task_destination,
            )
            manifest_path = paths["manifest"]
        else:
            manifest_path = task_destination / "manifest.json"
        manifests.append(
            {
                "task_id": task_id,
                "uri": manifest_path.relative_to(workspace_root()).as_posix(),
                "sha256": _sha256(manifest_path),
            }
        )
    return {
        "schema": OMITTED_2023_PATCH_SUMMARY_SCHEMA,
        "source_recovery_summary": {
            "uri": summary_path.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256(summary_path),
        },
        "patch_tasks": len(manifests),
        "failed_closed_tasks": failed_closed,
        "manifests": manifests,
        "expansion_boundary": {
            "separately_versioned": True,
            "locked_2023_audit_modified": False,
        },
        "causal_boundary": {
            "future_information_used": False,
            "best_track_centers_used": False,
            "target_values_used": False,
        },
    }


def build_unified_2023_worklist(
    *, source_worklist_path: str | Path, patch_summary_path: str | Path
) -> dict[str, Any]:
    """Combine locked and recovered tasks into one accepted 2023 worklist.

    Parameters
    ----------
    source_worklist_path
        Original version-3 forecast-patch worklist.
    patch_summary_path
        Verified recovered-patch summary.

    Returns
    -------
    dict
        Unified accepted-task worklist with failed recoveries retained as exclusions.
    """
    source_path = _regular_file(str(source_worklist_path), "source worklist")
    source = _read_json(source_path, "source worklist")
    if source.get("schema") != PATCH_WORKLIST_SCHEMA:
        raise PreprocessingError("source worklist schema is not supported")
    summary_path = _regular_file(str(patch_summary_path), "recovered-patch summary")
    summary = _read_json(summary_path, "recovered-patch summary")
    if summary.get("schema") != OMITTED_2023_PATCH_SUMMARY_SCHEMA:
        raise PreprocessingError("recovered-patch summary schema is not supported")
    original_tasks = source.get("tasks")
    manifests = summary.get("manifests")
    if not isinstance(original_tasks, list) or not isinstance(manifests, list):
        raise PreprocessingError("unified worklist sources have malformed task lists")
    tasks = [dict(task) for task in original_tasks if isinstance(task, dict)]
    if len(tasks) != len(original_tasks):
        raise PreprocessingError("source worklist contains a malformed task")
    task_ids = {task.get("task_id") for task in tasks}
    for item in manifests:
        if not isinstance(item, dict):
            raise PreprocessingError("recovered-patch summary has a malformed manifest")
        manifest_path = _regular_file(item.get("uri"), "recovered patch manifest")
        if item.get("sha256") != _sha256(manifest_path):
            raise PreprocessingError("recovered patch manifest hash mismatch")
        manifest = _read_json(manifest_path, "recovered patch manifest")
        task_id = manifest.get("task_id")
        if not isinstance(task_id, str) or task_id in task_ids:
            raise PreprocessingError("unified worklist has a duplicate recovered task")
        source_result = manifest.get("source_result")
        if not isinstance(source_result, dict):
            raise PreprocessingError("recovered patch lacks source result provenance")
        tasks.append(
            {
                "task_id": task_id,
                "initialization_id": manifest.get("initialization_id"),
                "storm_id": manifest.get("storm_id"),
                "result_uri": source_result.get("uri"),
                "result_sha256": source_result.get("sha256"),
                "recovered_patch_manifest_uri": item.get("uri"),
                "recovered_patch_manifest_sha256": item.get("sha256"),
            }
        )
        task_ids.add(task_id)
    tasks.sort(key=lambda task: str(task["task_id"]))

    recovery_summary_record = summary.get("source_recovery_summary")
    if not isinstance(recovery_summary_record, dict):
        raise PreprocessingError("patch summary lacks recovery-summary provenance")
    recovery_summary_path = _regular_file(
        recovery_summary_record.get("uri"), "recovery summary"
    )
    recovery_summary = _read_json(recovery_summary_path, "recovery summary")
    failed_exclusions = []
    for recovery_uri in recovery_summary.get("recovery_uris", []):
        recovery_path = _regular_file(recovery_uri, "recovery artifact")
        recovery = _read_json(recovery_path, "recovery artifact")
        if recovery.get("admitted") is not True:
            failed_exclusions.append(
                {
                    "initialization_id": recovery.get("initialization_id"),
                    "storm_id": recovery.get("storm_id"),
                    "reason": recovery.get("reason"),
                }
            )
    counts = source.get("counts")
    if not isinstance(counts, dict):
        raise PreprocessingError("source worklist lacks counts")
    return {
        **source,
        "tasks": tasks,
        "task_exclusions": sorted(
            failed_exclusions,
            key=lambda row: (str(row["initialization_id"]), str(row["storm_id"])),
        ),
        "counts": {
            **counts,
            "eligible_patch_tasks": len(tasks),
            "excluded_storm_tasks": len(failed_exclusions),
        },
        "unified_2023_processing": {
            "source_worklist": {
                "uri": source_path.relative_to(workspace_root()).as_posix(),
                "sha256": _sha256(source_path),
            },
            "recovered_patch_summary": {
                "uri": summary_path.relative_to(workspace_root()).as_posix(),
                "sha256": _sha256(summary_path),
            },
            "standard_tasks": len(original_tasks),
            "recovered_tasks": len(manifests),
            "failed_closed_tasks": len(failed_exclusions),
            "locked_audit_modified": False,
        },
    }
