"""Essential causality, split, and matched-score checks for correction experiments."""

from __future__ import annotations

import json
import tempfile
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from aifs_tcint.baseline.baseline_models import PatchResidualCNN, _standardize_cnn_inputs
from aifs_tcint.corrections.correction_crossfit import _fixed_epoch_cnn, assign_crossfit_storms
from aifs_tcint.corrections.correction_ensemble import select_correction_ensemble
from aifs_tcint.corrections.correction_evaluation import paired_correction_intervals
from aifs_tcint.corrections.correction_features import (
    CORRECTION_FEATURE_NAMES,
    CORRECTION_FEATURE_SCHEMA,
    _query_features,
    _sha256,
)
from aifs_tcint.corrections.correction_inference import (
    freeze_correction_recipe,
    predict_correction_recipe,
    verify_correction_recipe,
)
from aifs_tcint.corrections.correction_models import (
    GATE_METRICS,
    fit_tree_correction,
    score_correction,
)
from aifs_tcint.corrections.correction_neural import (
    NeuralIntensityCorrection,
    _predict_residuals,
    _transform_features,
    fit_neural_correction,
)
from aifs_tcint.corrections.correction_stacking import fit_stacked_correction
from aifs_tcint.data.preprocessing import PreprocessingError
from aifs_tcint.evaluation.updater_evaluation import _storm_scores, _summary


@pytest.fixture
def training_workspace(confined_tmp, monkeypatch):
    """Keep both the PyTorch scratch files and model artifacts inside the test run."""
    monkeypatch.setenv("TMPDIR", str(confined_tmp))
    monkeypatch.setattr(tempfile, "tempdir", str(confined_tmp))
    # PyTorch keeps a process-wide JIT directory from its first import.
    from torch.distributed.nn.jit import instantiator

    jit_cache = tempfile.TemporaryDirectory(dir=confined_tmp)
    monkeypatch.setattr(instantiator, "_TEMP_DIR", jit_cache)
    with jit_cache:
        yield confined_tmp


def test_causal_features_use_available_fixes_and_never_targets():
    """Check causal features use available fixes and never targets."""
    query = {
        "storm_id": "AL012023",
        "storm_temporal_role": "calibration",
        "as_of_time": "2023-08-01T06:00:00+00:00",
        "valid_time": "2023-08-01T12:00:00+00:00",
        "lead_from_as_of_hours": "6",
        "target_wind_kt": "65",
        "target_pressure_hpa": "980",
        "ri_label": "1",
    }
    snapshot = {
        "storm_id": "AL012023",
        "temporal_role": "calibration",
        "as_of_time": query["as_of_time"],
        "anchor_issue_time": "2023-08-01T00:00:00+00:00",
        "event_ids": ["fix"],
    }
    baseline = np.zeros(96, np.float32)
    baseline[0:3] = [12, 35, 1002]
    baseline[10:14] = [40, 1000, 1, 1]
    event = {
        "modality": "fix",
        "storm_id": "AL012023",
        "temporal_role": "calibration",
        "acquisition_end": query["as_of_time"],
        "available_at": query["as_of_time"],
        "max_wind_kt": 50,
        "min_pressure_hpa": 990,
    }
    predictors, offset = _query_features(query, snapshot, baseline, {"fix": event}, {})
    lookup = dict(zip(CORRECTION_FEATURE_NAMES, predictors, strict=True))
    np.testing.assert_array_equal(offset, [50, 990])
    assert lookup["fix_wind_tendency_6h"] == 10
    assert lookup["fix_pressure_tendency_6h"] == -10
    assert lookup["sat_geo_count"] == 0
    assert np.isnan(lookup["sat_geo_0_mean"])
    perturbed = {
        **query,
        "target_wind_kt": "195",
        "target_pressure_hpa": "855",
        "ri_label": "0",
    }
    changed, _ = _query_features(perturbed, snapshot, baseline, {"fix": event}, {})
    np.testing.assert_array_equal(predictors, changed)
    with pytest.raises(PreprocessingError, match="future or mismatched"):
        _query_features(
            query,
            snapshot,
            baseline,
            {
                "fix": {
                    **event,
                    "available_at": "2023-08-01T07:00:00+00:00",
                }
            },
            {},
        )
    with pytest.raises(PreprocessingError, match="future or mismatched"):
        _query_features(
            query,
            snapshot,
            baseline,
            {
                "fix": {
                    **event,
                    "storm_id": "EP012023",
                }
            },
            {},
        )


def test_correction_training_keeps_test_out_and_matches_canonical_scores(training_workspace):
    """Check correction training keeps test out and matches canonical scores."""
    rng = np.random.default_rng(42)
    storms = np.repeat(
        ["AL012016", "EP012017", "AL012018", "EP012022", "AL012023", "EP012023"], 100
    )
    roles = np.where(np.char.endswith(storms, "2023"), "calibration", "fit")
    predictors = rng.normal(size=(len(storms), 5)).astype(np.float32)
    predictors[roles == "fit", 4] = np.nan
    persistence = np.column_stack((50 + 5 * predictors[:, 0], 990 + predictors[:, 1]))
    labels = (predictors[:, 2] > 0.8).astype(float)
    targets = np.column_stack(
        (
            persistence[:, 0] + 4 * predictors[:, 1],
            persistence[:, 1] + 3 * predictors[:, 0],
            labels,
        )
    )
    blend = targets + [8.0, 5.0, 0.0]
    blend[:, 2] = 0.2
    cache = training_workspace / "features"
    cache.mkdir()
    frame = pd.DataFrame(
        {
            "storm_id": storms,
            "storm_temporal_role": roles,
            "sample_id": [f"sample-{index}" for index in range(len(storms))],
            "snapshot_id": np.arange(len(storms)),
        }
    )
    frame.to_csv(cache / "queries.csv", index=False)
    np.savez(
        cache / "features.npz",
        predictors=predictors,
        persistence=persistence,
        targets=targets,
        blend=blend,
    )
    audit = {
        "schema": CORRECTION_FEATURE_SCHEMA,
        "feature_names": [
            "fix_wind",
            "fix_pressure",
            "aifs_change",
            "sat_geo_0_mean",
            "sat_unseen",
        ],
        "storms_by_role": {role: sorted(set(storms[roles == role])) for role in set(roles)},
        "artifacts": {name: _sha256(cache / name) for name in ("queries.csv", "features.npz")},
    }
    (cache / "audit.json").write_text(json.dumps(audit))
    result = fit_tree_correction(
        feature_dir=cache,
        output_dir=training_workspace / "model",
        system="full",
        loss="squared_error",
        iterations=8,
    )
    assert result["test_rows_used"] == 0
    assert result["parameters"]["early_stopping"] is False
    assert result["seed"] == 42
    assert result["feature_count"] == 4
    assert result["dropped_unobserved_fit_features"] == ["sat_unseen"]
    assert (training_workspace / "model" / "model.joblib").is_file()
    validation = pd.read_csv(training_workspace / "model" / "validation-predictions.csv")
    canonical = validation.assign(
        temporal_role="calibration",
        observed_wind_kt=targets[roles == "calibration", 0],
        observed_pressure_hpa=targets[roles == "calibration", 1],
        ri_label=targets[roles == "calibration", 2],
    )
    for method in ("raw_aifs", "gbm", "cnn", "baseline", "fix_only", "full"):
        for variable in ("wind_kt", "pressure_hpa", "ri_probability"):
            canonical[f"{method}_{variable}"] = validation[f"selected_correction_{variable}"]
    expected = _summary(_storm_scores(canonical))
    for metric in GATE_METRICS:
        assert result["selected_diagnostics"][metric] == pytest.approx(
            expected[metric]["full"]
        )
    identical_scores = _storm_scores(canonical).rename(
        columns=lambda name: name.replace("_baseline", "_blend")
    )
    intervals = paired_correction_intervals(identical_scores, replicates=20)
    comparison = intervals["comparisons"]["full_vs_blend"]
    assert comparison["joint_gate_fraction"] == 0.0
    for metric in GATE_METRICS:
        assert comparison["metrics"][metric]["relative_improvement_pct_ci95"] == [0.0, 0.0]
    stack_cache = training_workspace / "stacking"
    stack_cache.mkdir()
    frame.to_csv(stack_cache / "queries.csv", index=False)
    offsets = persistence.astype(np.float64)
    offsets[roles == "calibration"] = blend[roles == "calibration", :2]
    np.savez(
        stack_cache / "features.npz",
        predictors=predictors,
        persistence=persistence,
        targets=targets,
        blend=blend,
        offset=offsets,
    )
    stack_audit = {
        **audit,
        "feature_kind": "crossfit_stacking",
        "intensity_offset": "synthetic test offset",
        "artifacts": {
            name: _sha256(stack_cache / name) for name in ("queries.csv", "features.npz")
        },
    }
    (stack_cache / "audit.json").write_text(json.dumps(stack_audit))
    stacked = fit_stacked_correction(
        feature_dir=stack_cache,
        ri_model_dir=training_workspace / "model",
        output_dir=training_workspace / "stacked-model",
        system="full",
        loss="absolute_error",
        iterations=8,
    )
    assert stacked["test_rows_used"] == 0
    assert stacked["ri_head_retrained_or_recalibrated"] is False
    stacked_predictions = pd.read_csv(
        training_workspace / "stacked-model" / "validation-predictions.csv"
    )
    np.testing.assert_allclose(
        stacked_predictions["selected_correction_ri_probability"],
        validation["selected_correction_ri_probability"],
        rtol=0,
        atol=1e-15,
    )
    neural = fit_neural_correction(
        feature_dir=stack_cache,
        ri_model_dir=training_workspace / "model",
        output_dir=training_workspace / "neural-model",
        system="full",
        ri_positive_weight=2,
        epochs=2,
        device="cpu",
    )
    assert neural["calibration_rows_used_for_optimization"] == 0
    assert neural["intermediate_checkpoints_saved"] == 0
    assert neural["feature_count"] == 4
    neural_predictions = pd.read_csv(
        training_workspace / "neural-model/validation-predictions.csv"
    )
    np.testing.assert_array_equal(
        neural_predictions["selected_correction_ri_probability"],
        stacked_predictions["selected_correction_ri_probability"],
    )
    with np.load(training_workspace / "neural-model/normalization.npz") as cache_statistics:
        statistics = {name: cache_statistics[name] for name in cache_statistics.files}
    payload = torch.load(training_workspace / "neural-model/intensity.pt", weights_only=True)
    reloaded = NeuralIntensityCorrection(neural["input_features_with_masks"])
    reloaded.load_state_dict(payload["state_dict"])
    residuals = _predict_residuals(
        reloaded,
        _transform_features(predictors[roles == "calibration"], statistics),
        torch.device("cpu"),
    )
    np.testing.assert_allclose(
        np.clip(offsets[roles == "calibration"] + residuals, [5, 850], [200, 1025]),
        neural_predictions[["raw_correction_wind_kt", "raw_correction_pressure_hpa"]],
        rtol=0,
        atol=1e-12,
    )
    ensemble_dirs = [
        training_workspace / name for name in ("model", "stacked-model", "neural-model")
    ]
    ensemble = select_correction_ensemble(
        feature_dir=cache,
        wind_model_dirs=ensemble_dirs,
        pressure_model_dirs=ensemble_dirs,
        ri_model_dir=training_workspace / "model",
        output_dir=training_workspace / "ensemble",
    )
    ensemble_predictions = pd.read_csv(
        training_workspace / "ensemble/validation-predictions.csv"
    )
    for column, variable in enumerate(("wind", "pressure")):
        unit = "kt" if variable == "wind" else "hpa"
        components = np.column_stack(
            [blend[roles == "calibration", column]]
            + [
                pd.read_csv(directory / "validation-predictions.csv")[
                    f"raw_correction_{variable}_{unit}"
                ]
                for directory in ensemble_dirs
            ]
        )
        weights = ensemble["recipe"][variable]["weights"]
        assert sum(weights) == 1.0
        assert min(weights) >= 0
        np.testing.assert_allclose(
            components @ weights,
            ensemble_predictions[f"selected_correction_{variable}_{unit}"],
            rtol=0,
            atol=1e-12,
        )
    np.testing.assert_array_equal(
        ensemble_predictions["selected_correction_ri_probability"],
        validation["selected_correction_ri_probability"],
    )
    freeze_path = training_workspace / "ensemble-freeze.json"
    freeze_correction_recipe(
        model_dir=training_workspace / "ensemble", output_path=freeze_path
    )
    freeze = verify_correction_recipe(freeze_path)
    replayed = predict_correction_recipe(
        recipe=freeze["recipes"]["full"],
        predictors=predictors[roles == "calibration"],
        persistence=persistence[roles == "calibration"],
        blend=blend[roles == "calibration"],
        feature_names=audit["feature_names"],
        device="cpu",
    )
    np.testing.assert_allclose(
        replayed,
        ensemble_predictions[
            [
                "selected_correction_wind_kt",
                "selected_correction_pressure_hpa",
                "selected_correction_ri_probability",
            ]
        ],
        rtol=0,
        atol=1e-10,
    )
    shifted_predictors, shifted_targets = predictors.copy(), targets.copy()
    shifted_predictors[roles == "calibration", 0] += 100
    shifted_targets[roles == "calibration", :2] += 100
    np.savez(
        stack_cache / "features.npz",
        predictors=shifted_predictors,
        persistence=persistence,
        targets=shifted_targets,
        blend=blend,
        offset=offsets,
    )
    stack_audit["artifacts"]["features.npz"] = _sha256(stack_cache / "features.npz")
    (stack_cache / "audit.json").write_text(json.dumps(stack_audit))
    with pytest.raises(PreprocessingError, match="artifact changed"):
        verify_correction_recipe(freeze_path)
    fit_neural_correction(
        feature_dir=stack_cache,
        ri_model_dir=training_workspace / "model",
        output_dir=training_workspace / "neural-perturbed",
        system="full",
        ri_positive_weight=2,
        epochs=2,
        device="cpu",
    )
    perturbed = torch.load(
        training_workspace / "neural-perturbed/intensity.pt", weights_only=True
    )
    for name, value in payload["state_dict"].items():
        torch.testing.assert_close(value, perturbed["state_dict"][name], rtol=0, atol=0)
    with np.load(
        training_workspace / "neural-perturbed/normalization.npz"
    ) as shifted_statistics:
        for name, value in statistics.items():
            np.testing.assert_array_equal(value, shifted_statistics[name])
    unlabelled = targets.copy()
    unlabelled[:, 2] = np.nan
    assert score_correction(storms, unlabelled, blend)["brier"] is None
    frame.loc[0, ["storm_id", "storm_temporal_role"]] = ["AL012024", "test"]
    frame.to_csv(cache / "queries.csv", index=False)
    audit["artifacts"]["queries.csv"] = _sha256(cache / "queries.csv")
    (cache / "audit.json").write_text(json.dumps(audit))
    with pytest.raises(PreprocessingError, match="fitting must use"):
        fit_tree_correction(
            feature_dir=cache,
            output_dir=training_workspace / "forbidden",
            system="full",
            loss="squared_error",
            iterations=8,
        )
    assert not (training_workspace / "forbidden").exists()
    with pytest.raises(PreprocessingError, match="no test"):
        select_correction_ensemble(
            feature_dir=cache,
            wind_model_dirs=ensemble_dirs,
            pressure_model_dirs=ensemble_dirs,
            ri_model_dir=training_workspace / "model",
            output_dir=training_workspace / "ensemble-forbidden",
        )
    assert not (training_workspace / "ensemble-forbidden").exists()
    frame.to_csv(stack_cache / "queries.csv", index=False)
    stack_audit["artifacts"]["queries.csv"] = _sha256(stack_cache / "queries.csv")
    (stack_cache / "audit.json").write_text(json.dumps(stack_audit))
    with pytest.raises(PreprocessingError, match="roles or calibration offsets"):
        fit_stacked_correction(
            feature_dir=stack_cache,
            ri_model_dir=training_workspace / "model",
            output_dir=training_workspace / "stacked-forbidden",
            system="full",
            loss="absolute_error",
            iterations=8,
        )
    assert not (training_workspace / "stacked-forbidden").exists()
    with pytest.raises(PreprocessingError, match="roles, offsets, or arrays"):
        fit_neural_correction(
            feature_dir=stack_cache,
            ri_model_dir=training_workspace / "model",
            output_dir=training_workspace / "neural-forbidden",
            system="full",
            epochs=2,
            device="cpu",
        )
    assert not (training_workspace / "neural-forbidden").exists()


def test_crossfit_excludes_complete_storms_targets_and_normalization(training_workspace):
    """Check crossfit excludes complete storms targets and normalization."""
    storms = np.repeat(["AL012016", "EP012016", "AL012017", "EP012017", "AL012018"], 2)
    frame = pd.DataFrame(
        {
            "storm_id": [*storms, "AL012023"],
            "temporal_role": [*(["fit"] * len(storms)), "calibration"],
        }
    )
    assignments = assign_crossfit_storms(frame)
    assert set(assignments) == set(storms)
    excluded = np.asarray([assignments[storm] == 0 for storm in storms])
    fitting = np.flatnonzero(~excluded)
    assert not set(storms[excluded]) & set(storms[fitting])
    rng = np.random.default_rng(42)
    patches = rng.normal(size=(len(storms), 20, 32, 32)).astype(np.float32)
    scalars = rng.normal(size=(len(storms), 16)).astype(np.float32)
    targets = rng.normal(size=len(storms)).astype(np.float32)
    weights = np.ones(len(storms), np.float32)
    scaled_patches, scaled_scalars, statistics = _standardize_cnn_inputs(
        patches, scalars, fitting
    )
    shifted_patches, shifted_scalars = patches.copy(), scalars.copy()
    shifted_patches[excluded] += 1000
    shifted_scalars[excluded] -= 1000
    _, _, shifted_statistics = _standardize_cnn_inputs(
        shifted_patches, shifted_scalars, fitting
    )
    for name in statistics:
        np.testing.assert_array_equal(statistics[name], shifted_statistics[name])
    first = _fixed_epoch_cnn(
        scaled_patches,
        scaled_scalars,
        targets,
        weights,
        fitting,
        epochs=1,
        device=torch.device("cpu"),
    )
    targets[excluded] += 1000
    second = _fixed_epoch_cnn(
        scaled_patches,
        scaled_scalars,
        targets,
        weights,
        fitting,
        epochs=1,
        device=torch.device("cpu"),
    )
    for name, value in first.state_dict().items():
        torch.testing.assert_close(value, second.state_dict()[name], rtol=0, atol=0)
    original = PatchResidualCNN(16).eval()
    fixed_pool = deepcopy(original)
    fixed_pool.encoder[5] = nn.AvgPool2d(kernel_size=4, stride=4)
    with torch.no_grad():
        inputs = (torch.from_numpy(patches), torch.from_numpy(scalars))
        torch.testing.assert_close(original(*inputs), fixed_pool(*inputs))
    with pytest.raises(PreprocessingError, match="cannot use test"):
        assign_crossfit_storms(
            pd.DataFrame({"storm_id": ["AL012024"], "temporal_role": ["test"]})
        )
