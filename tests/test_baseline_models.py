"""Tests for the split-safe clean-room residual models."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest

from aifs_tcint.baseline.baseline_models import (
    BaselineData,
    load_baseline_data,
    predict_baseline_fold_all,
    train_baseline_fold,
)


def _synthetic_data() -> BaselineData:
    """Prepare the synthetic data fixture."""
    rows = []
    features = []
    patches = []
    for fold in range(5):
        for sample in range(3):
            raw_wind = 40.0 + fold + sample
            raw_pressure = 1000.0 - fold - sample
            rows.append(
                {
                    "sample_id": f"storm-{fold}:{sample}",
                    "storm_id": f"storm-{fold}",
                    "outer_fold": str(fold),
                    "valid_time": f"2023-08-{fold + 1:02d}T{sample * 6:02d}:00:00+00:00",
                    "lead_hours": str(sample * 6),
                    "target_wind_kt": str(raw_wind + 2.0),
                    "raw_aifs_wind_kt": str(raw_wind),
                    "wind_residual_kt": "2.0",
                    "target_pressure_hpa": str(raw_pressure - 1.0),
                    "raw_aifs_pressure_hpa": str(raw_pressure),
                    "pressure_residual_hpa": "-1.0",
                    "ri_label": "1" if sample == 2 else "0",
                }
            )
            features.append(np.linspace(0.0, 1.0, 90) + fold + sample)
            patches.append(np.full((20, 32, 32), fold + sample, dtype=np.float32))
    return BaselineData(
        tuple(rows),
        np.asarray(features, dtype=np.float32),
        np.asarray(patches, dtype=np.float32),
        {},
    )


def test_outer_fold_training_keeps_complete_storm_partitions_disjoint():
    """Check outer fold training keeps complete storm partitions disjoint."""
    protocol = {
        "outer_test_fold": 0,
        "validation_calibration_fold": 1,
        "fit_folds": [2, 3, 4],
    }

    predictions, _, diagnostics = train_baseline_fold(
        _synthetic_data(), protocol, seed=7, cnn_epochs=1
    )

    partition = diagnostics["partition"]
    assert partition["fit_storms"] == ["storm-2", "storm-3", "storm-4"]
    assert partition["validation_storms"] == ["storm-1"]
    assert partition["test_storms"] == ["storm-0"]
    assert len(predictions) == 3
    assert {row["storm_id"] for row in predictions} == {"storm-0"}
    for row in predictions:
        assert 5.0 <= row["blend_wind_kt"] <= 200.0
        assert 850.0 <= row["blend_pressure_hpa"] <= 1025.0


@pytest.mark.skipif(
    not Path("outputs/baseline-models/2023-unified-oof-v1").is_dir(),
    reason="requires the unified 2023 baseline weights and patches",
)
def test_frozen_fold_prediction_reproduces_saved_test_rows():
    """Check frozen fold prediction reproduces saved test rows."""
    data = load_baseline_data("outputs/baseline-datasets/2023-unified-v1")
    fold_dir = "outputs/baseline-models/2023-unified-oof-v1/fold-0"
    predictions = predict_baseline_fold_all(data, fold_dir, outer_fold=0)
    indices = {row["sample_id"]: index for index, row in enumerate(data.rows)}
    with open(f"{fold_dir}/predictions.csv", encoding="utf-8", newline="") as stream:
        saved = list(csv.DictReader(stream))

    for row in saved:
        index = indices[row["sample_id"]]
        np.testing.assert_allclose(
            predictions["blend_wind"][index], float(row["blend_wind_kt"]), rtol=1e-6
        )
        np.testing.assert_allclose(
            predictions["blend_pressure"][index],
            float(row["blend_pressure_hpa"]),
            rtol=1e-6,
        )
