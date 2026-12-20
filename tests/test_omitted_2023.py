"""Tests for the separately versioned omitted-2023 inventory."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from netCDF4 import Dataset

from aifs_tcint.data.preprocessing import PreprocessingError
from aifs_tcint.forecast.forecast_patches import PATCH_WORKLIST_SCHEMA
from aifs_tcint.forecast.omitted_2023 import (
    OMITTED_2023_SCHEMA,
    build_omitted_2023_inventory,
    recovery_admission,
    write_omitted_2023_inventory,
)


def _sha256(path):
    """Compute the SHA-256 digest used to identify the input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_inventory_records_missing_times_without_admitting_task(confined_tmp):
    """Check inventory records missing times without admitting task."""
    bulk_root = confined_tmp / "bulk"
    attempt = bulk_root / "cycles" / "2023-2023080100" / "attempt-0001"
    attempt.mkdir(parents=True)
    forecast_path = attempt / "forecast.nc"
    with Dataset(forecast_path, "w") as dataset:
        dataset.createDimension("time", 5)
        time = dataset.createVariable("time", np.float64, ("time",))
        time.units = "hours since 2023-08-01 00:00:00"
        time[:] = [0, 6, 12, 18, 24]
    expected_times = [
        "2023-08-01T00:00:00+00:00",
        "2023-08-01T06:00:00+00:00",
        "2023-08-01T12:00:00+00:00",
        "2023-08-01T18:00:00+00:00",
    ]
    association_path = attempt / "association.json"
    association_path.write_text(
        json.dumps(
            {
                "storm_associations": [
                    {
                        "storm_id": "AL062023",
                        "association_valid": True,
                        "forecast_valid": True,
                        "aifs_track_points": [
                            {"valid_time": value, "lat": 20.0, "lon": -60.0}
                            for value in expected_times
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    result_path = attempt / "result.json"
    result_path.write_text(
        json.dumps(
            {
                "status": "success",
                "tracker": {"association_uri": str(association_path)},
                "forecast": {
                    "uri": str(forecast_path),
                    "sha256": _sha256(forecast_path),
                    "time_steps": 5,
                },
            }
        ),
        encoding="utf-8",
    )
    worklist_path = confined_tmp / "source-worklist.json"
    worklist_path.write_text(
        json.dumps(
            {
                "schema": PATCH_WORKLIST_SCHEMA,
                "bulk_output_uri": str(bulk_root),
                "task_exclusions": [
                    {
                        "initialization_id": "2023-2023080100",
                        "storm_id": "AL062023",
                        "reason": "forecast_track_does_not_cover_all_forecast_times",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    first = build_omitted_2023_inventory(source_worklist_path=worklist_path)
    second = build_omitted_2023_inventory(source_worklist_path=worklist_path)

    assert first == second
    assert first["schema"] == OMITTED_2023_SCHEMA
    assert first["counts"] == {
        "tasks": 1,
        "storms": 1,
        "missing_track_times": 1,
        "admitted_tasks": 0,
    }
    task = first["tasks"][0]
    assert task["missing_valid_times"] == ["2023-08-02T00:00:00+00:00"]
    assert task["admitted"] is False
    assert first["causal_boundary"]["locked_2023_audit_modified"] is False

    output = write_omitted_2023_inventory(first, confined_tmp / "inventory.json")
    assert json.loads(output.read_text(encoding="utf-8")) == first
    with pytest.raises(PreprocessingError, match="refusing to overwrite"):
        write_omitted_2023_inventory(first, output)


def test_recovery_admission_requires_unique_exact_full_time_coverage():
    """Check recovery admission requires unique exact full time coverage."""
    expected = [
        "2023-08-01T00:00:00+00:00",
        "2023-08-01T06:00:00+00:00",
    ]
    full = {
        "storm_associations": [
            {
                "storm_id": "AL062023",
                "association_valid": True,
                "aifs_track_points": [{"valid_time": value} for value in expected],
            }
        ]
    }
    admitted, reason, points = recovery_admission(
        full, storm_id="AL062023", expected_valid_times=expected
    )
    assert admitted is True
    assert reason == "full_causal_track_recovered"
    assert len(points) == 2

    partial = json.loads(json.dumps(full))
    partial["storm_associations"][0]["aifs_track_points"].pop()
    assert recovery_admission(
        partial, storm_id="AL062023", expected_valid_times=expected
    )[:2] == (False, "recovered_track_does_not_cover_all_forecast_times")

    ambiguous = json.loads(json.dumps(full))
    ambiguous["storm_associations"][0]["association_valid"] = False
    assert recovery_admission(
        ambiguous, storm_id="AL062023", expected_valid_times=expected
    )[:2] == (False, "no_unique_causal_issue_time_track")
