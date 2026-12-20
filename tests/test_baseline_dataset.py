"""Tests for the causal 2023 clean-room baseline dataset."""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from aifs_tcint.baseline.baseline_dataset import (
    BASELINE_FEATURE_NAMES,
    KNOTS_PER_METRE_PER_SECOND,
    _features,
)

DATASET_ROOT = Path("outputs/baseline-datasets/2023-unified-v1")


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
