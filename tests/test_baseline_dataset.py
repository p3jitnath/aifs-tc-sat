"""Tests for the causal 2023 clean-room baseline dataset."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from aifs_tcint.baseline.baseline_dataset import (
    BASELINE_FEATURE_NAMES,
    KNOTS_PER_METRE_PER_SECOND,
    MULTIYEAR_BASELINE_DATASET_SCHEMA,
    MULTIYEAR_SAMPLE_COLUMNS,
    _features,
    _load_targets,
    _protocol_assignments,
    write_baseline_dataset,
)
from aifs_tcint.data.multiyear_splits import MULTIYEAR_SPLIT_SCHEMA
from aifs_tcint.data.preprocessing import PreprocessingError

DATASET_ROOT = Path("outputs/baseline-datasets/2023-unified-v1")


def _multiyear_protocol() -> dict[str, object]:
    """Prepare the multiyear protocol fixture."""
    return {
        "schema": MULTIYEAR_SPLIT_SCHEMA,
        "causal_boundary": {
            "future_information_used": False,
            "target_values_used": False,
            "best_track_centers_used": False,
            "complete_storm_roles": True,
            "test_years_used_for_model_selection": False,
        },
        "rows": [
            {"storm_id": "AL012016", "season": 2016, "role": "fit"},
            {"storm_id": "AL012023", "season": 2023, "role": "calibration"},
            {"storm_id": "AL012024", "season": 2024, "role": "test"},
        ],
    }


def test_multiyear_protocol_defaults_to_fit_without_reading_later_roles(tmp_path):
    """Check multiyear protocol defaults to fit without reading later roles."""
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(_multiyear_protocol()), encoding="utf-8")

    assignments, seasons, payload, field = _protocol_assignments(protocol_path, None)

    assert assignments == {"AL012016": "fit"}
    assert seasons == {"AL012016": 2016}
    assert payload["schema"] == MULTIYEAR_SPLIT_SCHEMA
    assert field == "temporal_role"


def test_multiyear_protocol_rejects_test_before_model_selection_is_frozen(tmp_path):
    """Check multiyear protocol rejects test before model selection is frozen."""
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(_multiyear_protocol()), encoding="utf-8")

    with pytest.raises(PreprocessingError, match="temporal roles are invalid"):
        _protocol_assignments(protocol_path, ("test",))


def test_target_loader_does_not_parse_unselected_role_values(tmp_path):
    """Check target loader does not parse unselected role values."""
    target_path = tmp_path / "targets.csv"
    target_path.write_text(
        "storm_id,season,iso_time,target_wind_kt,target_pressure_hpa,ri_label\n"
        "AL012016,2016,2016-01-01T00:00:00+00:00,50,990,1\n"
        "AL012024,2024,2024-01-01T00:00:00+00:00,UNTOUCHED,UNTOUCHED,UNTOUCHED\n",
        encoding="utf-8",
    )

    targets = _load_targets(target_path, {"AL012016": 2016})

    assert list(targets) == [("AL012016", datetime(2016, 1, 1, tzinfo=UTC))]


def test_multiyear_protocol_rejects_a_weakened_causal_boundary(tmp_path):
    """Check multiyear protocol rejects a weakened causal boundary."""
    protocol = _multiyear_protocol()
    protocol["causal_boundary"]["test_years_used_for_model_selection"] = True
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")

    with pytest.raises(PreprocessingError, match="causal boundary"):
        _protocol_assignments(protocol_path, None)


def test_multiyear_writer_uses_temporal_role_and_hashes_artifacts(confined_tmp):
    """Check multiyear writer uses temporal role and hashes artifacts."""
    row = dict.fromkeys(MULTIYEAR_SAMPLE_COLUMNS, "")
    row.update(
        {
            "sample_id": "2016-cycle:AL012016:201601010000",
            "task_id": "2016-cycle:AL012016",
            "storm_id": "AL012016",
            "temporal_role": "fit",
        }
    )
    paths = write_baseline_dataset(
        [row],
        np.zeros((1, len(BASELINE_FEATURE_NAMES)), dtype=np.float32),
        {"schema": MULTIYEAR_BASELINE_DATASET_SCHEMA},
        confined_tmp / "multiyear-baseline",
    )

    with paths["samples"].open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
    assert rows[0]["temporal_role"] == "fit"
    assert "outer_fold" not in rows[0]
    assert audit["artifacts"] == {
        "features_sha256": hashlib.sha256(paths["features"].read_bytes()).hexdigest(),
        "samples_sha256": hashlib.sha256(paths["samples"].read_bytes()).hexdigest(),
    }


def test_proxy_feature_order_and_raw_intensity_units_are_frozen():
    """Check proxy feature order and raw intensity units are frozen."""
    start = datetime(2023, 8, 1, tzinfo=UTC)
    points = [
        {
            "valid_time": (start + timedelta(hours=6 * index)).isoformat(),
            "lat": 10.0 + index,
            "lon": -50.0 + index,
            "wind": 20.0 + index,
            "msl": 100000.0 - 100.0 * index,
        }
        for index in range(2)
    ]
    patch = np.stack([np.full((32, 32), channel, dtype=np.float32) for channel in range(20)])

    initial_fix = {
        "wind": 50.0,
        "pressure": 990.0,
        "wind_available": 1.0,
        "pressure_available": 1.0,
    }
    values, raw = _features(patch, points, 1, start, initial_fix)

    assert len(BASELINE_FEATURE_NAMES) == 96
    assert values.shape == (96,)
    assert raw["lead_hours"] == 6.0
    assert raw["raw_wind"] == (21.0 * KNOTS_PER_METRE_PER_SECOND)
    assert raw["raw_pressure"] == 999.0
    np.testing.assert_array_equal(values[10:14], [50.0, 990.0, 1.0, 1.0])
    first_channel = values[16:20]
    np.testing.assert_array_equal(first_channel, [0.0, 0.0, 0.0, 0.0])
    second_channel = values[20:24]
    np.testing.assert_array_equal(second_channel, [1.0, 0.0, 1.0, 1.0])


@pytest.mark.skipif(
    not DATASET_ROOT.is_dir(),
    reason="requires the unified 2023 baseline dataset",
)
def test_real_dataset_reconciles_samples_features_folds_and_residuals():
    """Check real dataset reconciles samples features folds and residuals."""
    audit = json.loads((DATASET_ROOT / "audit.json").read_text(encoding="utf-8"))
    features = np.load(DATASET_ROOT / "features.npy", allow_pickle=False)
    with (DATASET_ROOT / "samples.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert audit["rows"] == len(rows) == features.shape[0] == 1_154
    assert audit["storms"] == len({row["storm_id"] for row in rows}) == 30
    assert features.shape[1] == audit["feature_count"] == 96
    assert np.isfinite(features).all()
    assert set(int(row["outer_fold"]) for row in rows) == set(range(5))
    assert audit["causal_boundary"] == {
        "best_track_centers_used": False,
        "future_information_used": False,
        "target_values_used_as_features": False,
        "carq_intensity_used": True,
        "carq_cycle_equals_initialization": True,
        "carq_realtime_dissemination_proven": False,
        "carq_availability_assumption": "cycle_time_pseudo_operational",
    }
    for row in rows:
        if row["target_wind_kt"]:
            expected = float(row["target_wind_kt"]) - float(row["raw_aifs_wind_kt"])
            assert np.isclose(float(row["wind_residual_kt"]), expected)
        if row["target_pressure_hpa"]:
            expected = float(row["target_pressure_hpa"]) - float(row["raw_aifs_pressure_hpa"])
            assert np.isclose(float(row["pressure_residual_hpa"]), expected)
