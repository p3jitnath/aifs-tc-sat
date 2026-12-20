"""Inventory coverage must not conceal missing or corrupt forecast evidence."""

import hashlib
import json

import pytest

from aifs_tcint.forecast import forecast_integrity
from aifs_tcint.forecast.aifs_bulk import (
    BULK_SCHEMA,
    MULTIYEAR_INVENTORY_SCHEMA,
    AIFSBulkError,
)
from aifs_tcint.paths import workspace_root


def test_integrity_report_distinguishes_coverage_and_corruption(confined_tmp, monkeypatch):
    """Check integrity report distinguishes coverage and corruption."""
    cycles = [
        {
            "initialization_id": f"2025-20250101{hour:02d}",
            "cycle_time": f"2025-01-01T{hour:02d}:00:00+00:00",
            "storm_ids": ["AL012025"],
            "source_refs": [{"storm_id": "AL012025"}],
        }
        for hour in (0, 6, 12)
    ]
    source = confined_tmp / "inventory.json"
    source.write_text(
        json.dumps(
            {
                "schema": MULTIYEAR_INVENTORY_SCHEMA,
                "scope": {"season": 2025},
                "cycles": cycles,
                "causal_boundary": {
                    "future_information_used": False,
                    "target_values_used": False,
                    "best_track_centers_used": False,
                    "fields_after_atcf_tau_parsed": False,
                    "selection_is_date_only": True,
                },
            }
        )
    )
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    runtime_file = confined_tmp / "runtime.lock"
    runtime_file.write_text("pinned runtime")
    runtime_uri = runtime_file.relative_to(workspace_root()).as_posix()
    runtime_hash = hashlib.sha256(runtime_file.read_bytes()).hexdigest()
    root = confined_tmp / "bulk"
    paths = []
    records = []
    for index, cycle in enumerate(cycles[:2]):
        path = root / "cycles" / cycle["initialization_id"] / "attempt-0001/result.json"
        path.parent.mkdir(parents=True)
        record = {
            **cycle,
            "schema": BULK_SCHEMA,
            "inventory_sha256": source_hash,
            "status": "failure",
            "causal_boundary": {
                "future_information_used": False,
                "target_values_used": False,
                "best_track_centers_used": False,
                "operational_availability_claim": False,
            },
            "checkpoint": {"local_uri": runtime_uri, "sha256": runtime_hash},
            "runtime": {
                "anemoi_uri": runtime_uri,
                "anemoi_sha256": runtime_hash,
                "lock_uri": runtime_uri,
                "lock_sha256": runtime_hash,
            },
            "forecast": {"sha256": "f" * 64, "time_steps": 5},
            "tracker": {},
        }
        if index == 1:
            record.update(forecast_artifact_valid=False, error="CDS retrieval failed")
        path.write_text(json.dumps(record))
        paths.append(path)
        records.append(record)
    validated_paths = []

    def validate_evidence(path):
        """Validate evidence for the test case."""
        validated_paths.append(path)
        return {"association": {"storm_associations": []}, "effective_status": "failure"}

    monkeypatch.setattr(forecast_integrity, "load_effective_bulk_result", validate_evidence)
    audit = forecast_integrity.audit_forecast_inventory(
        inventory_path=source, bulk_output=root
    )
    assert audit["counts"] == {
        "inventory_cycles": 3,
        "validated": 1,
        "missing": 1,
        "production_failure": 1,
        "integrity_failure": 0,
        "complete_track_tasks": 0,
        "validated_without_tracker": 0,
    }
    assert audit["integrity_passed"] is True
    assert audit["complete"] is False
    assert audit["cycles"][0]["legacy_reclassified"] is True
    assert validated_paths == [paths[0]]
    report = confined_tmp / "report.json"
    forecast_integrity.write_forecast_integrity(audit, report)
    with pytest.raises(AIFSBulkError, match="refusing to overwrite"):
        forecast_integrity.write_forecast_integrity(audit, report)

    records[0].update(tracker=None, forecast_artifact_valid=True, error="No trajectories")
    paths[0].write_text(json.dumps(records[0]))
    monkeypatch.setattr(
        forecast_integrity,
        "_validate_bulk_forecast_evidence",
        lambda path, record: validated_paths.append(path),
    )
    atmospheric_only = forecast_integrity.audit_forecast_inventory(
        inventory_path=source, bulk_output=root
    )
    assert atmospheric_only["counts"]["validated"] == 1
    assert atmospheric_only["counts"]["validated_without_tracker"] == 1
    assert atmospheric_only["cycles"][0]["tracking_error"] == "No trajectories"
    assert validated_paths == [paths[0], paths[0]]

    records[0]["inventory_sha256"] = "0" * 64
    paths[0].write_text(json.dumps(records[0]))
    failed = forecast_integrity.audit_forecast_inventory(
        inventory_path=source, bulk_output=root
    )
    assert failed["integrity_passed"] is False
    assert failed["counts"]["integrity_failure"] == 1
    assert "inventory hash mismatch" in failed["cycles"][0]["error"]
    assert validated_paths == [paths[0], paths[0]]
