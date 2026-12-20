"""Inventory-wide evidence checks before constructing forecast datasets."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..paths import workspace_root
from .aifs_bulk import (
    BULK_SCHEMA,
    AIFSBulkError,
    _check_safe_payload,
    _directory,
    _read_json,
    _regular_file,
    _sha256_file,
    _validate_bulk_forecast_evidence,
    _write_immutable_json,
    load_cycle_inventory,
    load_effective_bulk_result,
)

FORECAST_INTEGRITY_SCHEMA = "aifs_tcint.forecast_integrity.v1"


def audit_forecast_inventory(
    *, inventory_path: str | Path, bulk_output: str | Path
) -> dict[str, Any]:
    """Reconcile every inventory cycle and reload all available forecast evidence.

    Parameters
    ----------
    inventory_path
        Immutable date-only initialization inventory for one production year.
    bulk_output
        Production root containing immutable cycle attempts. Run the final audit
        after workers stop so the selected latest attempts form a stable snapshot.

    Returns
    -------
    dict
        Per-cycle evidence and coverage counts. ``integrity_passed`` applies to
        available artifacts, whereas ``complete`` also requires a validated
        forecast for every inventory cycle. Track failures remain scientific
        exclusions rather than failed atmospheric forecasts.
    """
    source = _regular_file(inventory_path, "cycle inventory")
    inventory = load_cycle_inventory(source)
    inventory_hash = _sha256_file(source)
    root = _directory(bulk_output, "bulk output", create=False)
    cycles_root = _directory(root / "cycles", "bulk cycles", create=False)
    inventory_ids = {cycle["initialization_id"] for cycle in inventory["cycles"]}
    unexpected = sorted(
        path.name
        for path in cycles_root.iterdir()
        if (path.is_dir() or path.is_symlink()) and path.name not in inventory_ids
    )
    artifact_hashes: dict[Path, str] = {}
    records = []
    for cycle in inventory["cycles"]:
        identity = cycle["initialization_id"]
        row: dict[str, Any] = {"initialization_id": identity}
        cycle_dir = cycles_root / identity
        try:
            if cycle_dir.is_symlink():
                raise AIFSBulkError("cycle directory must not be a symlink")
            attempts = sorted(cycle_dir.glob("attempt-*/result.json"))
            if not attempts:
                row["status"] = "missing"
                records.append(row)
                continue
            result_path = _regular_file(attempts[-1], "bulk result")
            result = _read_json(result_path, "bulk result")
            result_hash = _sha256_file(result_path)
            row.update(
                result_uri=result_path.relative_to(workspace_root()).as_posix(),
                result_sha256=result_hash,
            )
            if result.get("schema") != BULK_SCHEMA:
                raise AIFSBulkError("bulk result schema is unsupported")
            if result.get("status") not in {"success", "failure"}:
                raise AIFSBulkError("bulk result status is unsupported")
            _check_safe_payload(result, label="bulk result")
            if result.get("inventory_sha256") != inventory_hash:
                raise AIFSBulkError("result inventory hash mismatch")
            for field in ("initialization_id", "cycle_time", "storm_ids"):
                if result.get(field) != cycle[field]:
                    raise AIFSBulkError(f"result {field} disagrees with inventory")
            if "source_refs" in result and result["source_refs"] != cycle["source_refs"]:
                raise AIFSBulkError("result CARQ references disagree with inventory")
            boundary = result.get("causal_boundary", {})
            if not isinstance(boundary, dict):
                raise AIFSBulkError("bulk result causal boundary is malformed")
            for field in (
                "future_information_used",
                "target_values_used",
                "best_track_centers_used",
                "operational_availability_claim",
            ):
                if boundary.get(field) is not False:
                    raise AIFSBulkError(f"result boundary {field} is not false")
            if result.get("forecast_artifact_valid") is False:
                if result.get("status") != "failure":
                    raise AIFSBulkError("invalid forecast is marked successful")
                row.update(status="production_failure", error=result.get("error"))
                records.append(row)
                continue

            checkpoint = result["checkpoint"]
            runtime = result["runtime"]
            for uri, expected in (
                (checkpoint["local_uri"], checkpoint["sha256"]),
                (runtime["anemoi_uri"], runtime["anemoi_sha256"]),
                (runtime["lock_uri"], runtime["lock_sha256"]),
            ):
                artifact = _regular_file(uri, "forecast runtime artifact")
                if artifact not in artifact_hashes:
                    artifact_hashes[artifact] = _sha256_file(artifact)
                if artifact_hashes[artifact] != expected:
                    raise AIFSBulkError(f"runtime artifact hash mismatch: {uri}")
            if result.get("tracker") is None:
                if result.get("status") != "failure":
                    raise AIFSBulkError("successful result lacks tracking evidence")
                _validate_bulk_forecast_evidence(result_path, result)
                effective = {
                    "effective_status": "failure",
                    "association": {"storm_associations": []},
                }
                row["tracking_error"] = result.get("error")
            else:
                effective = load_effective_bulk_result(result_path)
            if _sha256_file(result_path) != result_hash:
                raise AIFSBulkError("result changed during the integrity audit")
            associations = effective["association"]["storm_associations"]
            expected_times = result["forecast"]["time_steps"]
            admitted = sorted(
                association["storm_id"]
                for association in associations
                if association.get("association_valid") is True
                and association.get("forecast_valid") is True
                and len(association.get("aifs_track_points", [])) == expected_times
            )
            row.update(
                status="validated",
                legacy_reclassified="forecast_artifact_valid" not in result,
                forecast_sha256=result["forecast"]["sha256"],
                effective_status=effective["effective_status"],
                complete_track_storms=admitted,
            )
        except (AIFSBulkError, OSError, ValueError, KeyError, TypeError) as exc:
            row.update(status="integrity_failure", error=f"{type(exc).__name__}: {exc}")
        records.append(row)
    counts = Counter(row["status"] for row in records)
    integrity_passed = not unexpected and not counts["integrity_failure"]
    return {
        "schema": FORECAST_INTEGRITY_SCHEMA,
        "completed_utc": datetime.now(UTC).isoformat(),
        "inventory_uri": source.relative_to(workspace_root()).as_posix(),
        "inventory_sha256": inventory_hash,
        "bulk_output_uri": root.relative_to(workspace_root()).as_posix(),
        "counts": {
            "inventory_cycles": len(records),
            **{
                status: counts[status]
                for status in (
                    "validated",
                    "missing",
                    "production_failure",
                    "integrity_failure",
                )
            },
            "complete_track_tasks": sum(
                len(row.get("complete_track_storms", [])) for row in records
            ),
            "validated_without_tracker": sum("tracking_error" in row for row in records),
        },
        "unexpected_cycle_directories": unexpected,
        "cycles": records,
        "integrity_passed": integrity_passed,
        "complete": integrity_passed and counts["validated"] == len(records),
    }


def write_forecast_integrity(audit: dict[str, Any], output_path: str | Path) -> Path:
    """Publish an immutable inventory-wide audit report.

    Parameters
    ----------
    audit
        Report returned by :func:`audit_forecast_inventory`.
    output_path
        New workspace-local JSON path. Existing reports are never overwritten.

    Returns
    -------
    pathlib.Path
        Published report path, including incomplete or failed audit findings.
    """
    if audit.get("schema") != FORECAST_INTEGRITY_SCHEMA:
        raise AIFSBulkError("forecast integrity schema is unsupported")
    return _write_immutable_json(Path(output_path), audit)
