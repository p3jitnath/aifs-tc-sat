"""Tests for the split-safe clean-room residual models."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from aifs_tcint.baseline import baseline_models
from aifs_tcint.baseline.baseline_dataset import MULTIYEAR_BASELINE_DATASET_SCHEMA
from aifs_tcint.baseline.baseline_models import (
    BaselineData,
    load_baseline_data,
    predict_baseline_fold_all,
    predict_baseline_temporal_all,
    train_baseline_fold,
    train_baseline_temporal,
)
from aifs_tcint.data.multiyear_splits import MULTIYEAR_SPLIT_SCHEMA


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


def test_temporal_training_predicts_calibration_without_materializing_test(
    confined_tmp, monkeypatch
):
    """Check temporal training predicts calibration without materializing test."""
    source = _synthetic_data()
    selected = np.arange(9)
    rows = []
    for row in source.rows[:9]:
        updated = dict(row)
        fold = int(updated.pop("outer_fold"))
        updated["temporal_role"] = "fit" if fold < 2 else "calibration"
        rows.append(updated)
    protocol_path = confined_tmp / "protocol.json"
    protocol = {
        "schema": MULTIYEAR_SPLIT_SCHEMA,
        "rows": [
            {
                "storm_id": f"storm-{fold}",
                "role": "fit" if fold < 2 else "calibration",
            }
            for fold in range(3)
        ],
        "causal_boundary": {"test_years_used_for_model_selection": False},
    }
    protocol_path.write_text(json.dumps(protocol), encoding="utf-8")
    protocol_hash = hashlib.sha256(protocol_path.read_bytes()).hexdigest()
    data = BaselineData(
        tuple(rows),
        source.features[selected],
        source.patches[selected],
        {
            "schema": MULTIYEAR_BASELINE_DATASET_SCHEMA,
            "artifacts": {
                "samples_sha256": "1" * 64,
                "features_sha256": "2" * 64,
            },
            "sources": {"fold_protocol_sha256": protocol_hash},
        },
    )
    dataset_dir = confined_tmp / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "audit.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(baseline_models, "load_baseline_data", lambda path: data)

    audit = train_baseline_temporal(
        dataset_dir=dataset_dir,
        split_protocol_path=protocol_path,
        output_dir=confined_tmp / "model",
        seed=42,
        cnn_epochs=1,
    )

    assert audit["rows"] == 3
    assert audit["diagnostics"]["partition"]["test_samples"] == 0
    assert audit["invariants"]["test_role_materialized"] is False
    with (confined_tmp / "model" / "predictions.csv").open(newline="") as stream:
        predictions = list(csv.DictReader(stream))
    assert {row["temporal_role"] for row in predictions} == {"calibration"}
    all_predictions = predict_baseline_temporal_all(data, confined_tmp / "model")
    assert set(all_predictions) == {
        "gbm_wind",
        "cnn_wind",
        "blend_wind",
        "gbm_pressure",
        "cnn_pressure",
        "blend_pressure",
    }
    assert all(values.shape == (9,) for values in all_predictions.values())
