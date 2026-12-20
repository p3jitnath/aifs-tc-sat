"""Causal residual correction trained on excluded-storm first-stage forecasts."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..data.preprocessing import PreprocessingError
from ..paths import confine
from .correction_crossfit import CROSSFIT_FOLDS
from .correction_features import CORRECTION_FEATURE_SCHEMA, _sha256, load_correction_features
from .correction_models import (
    WEIGHT_GRID,
    _relative_scores,
    _storm_weights,
    score_correction,
)

STAGE_PREDICTION_NAMES = (
    "gbm_wind",
    "cnn_wind",
    "blend_wind",
    "gbm_pressure",
    "cnn_pressure",
    "blend_pressure",
)
STACKING_FEATURE_NAMES = (
    *(f"stack_{name}" for name in STAGE_PREDICTION_NAMES),
    "stack_blend_minus_fix_wind",
    "stack_blend_minus_fix_pressure",
    "stack_gbm_minus_cnn_wind",
    "stack_gbm_minus_cnn_pressure",
)


def prepare_stacking_features(
    *,
    feature_dir: str | Path,
    crossfit_dir: str | Path,
    episode_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Join cross-fitted forecasts to causal queries without changing their targets.

    Parameters
    ----------
    feature_dir
        Original fitting/calibration causal-feature cache.
    crossfit_dir
        Completed five-fold first-stage predictions and their fitting-only cache.
    episode_dir
        Original audited episodes supplying the unchanged 2023 GBM/CNN forecasts.
    output_dir
        New feature cache with explicit excluded-storm training offsets.

    Returns
    -------
    dict
        Artifact audit, complete cross-fitting coverage, and feature definitions.

    Raises
    ------
    PreprocessingError
        If model exclusion, temporal roles, hashes, or forecast alignment fail.
    """
    frame, arrays, feature_audit = load_correction_features(feature_dir)
    if set(frame["storm_temporal_role"]) != {"fit", "calibration"}:
        raise PreprocessingError("stacking preparation requires fitting/calibration rows only")
    crossfit_root = confine(crossfit_dir, must_exist=True)
    input_audit_path = crossfit_root / "input" / "audit.json"
    input_audit = json.loads(input_audit_path.read_text())
    sources = {str(input_audit_path): _sha256(input_audit_path)}
    tables = []
    for fold in range(CROSSFIT_FOLDS):
        fold_root = crossfit_root / f"fold-{fold}"
        audit_path = fold_root / "audit.json"
        fold_audit = json.loads(audit_path.read_text())
        if (
            fold_audit["schema"] != "aifs_tcint.correction_crossfit_fold.v1"
            or fold_audit["fold"] != fold
            or set(fold_audit["fit_storms"]) & set(fold_audit["excluded_storms"])
            or set(fold_audit["fit_storms"]) | set(fold_audit["excluded_storms"])
            != set(input_audit["storm_folds"])
            or fold_audit["normalization_fit_storms"] != fold_audit["fit_storms"]
            or fold_audit["held_out_targets_used_for_training_or_selection"]
            or fold_audit["calibration_samples_used"] != 0
            or fold_audit["test_samples_used"] != 0
            or fold_audit["sources"].get(str(input_audit_path)) != _sha256(input_audit_path)
        ):
            raise PreprocessingError(
                "first-stage predictions are not valid excluded-storm forecasts"
            )
        for name, expected in fold_audit["artifacts"].items():
            if _sha256(confine(fold_root / name, must_exist=True)) != expected:
                raise PreprocessingError("cross-fitting model or forecast hash mismatch")
        table = pd.read_csv(fold_root / "predictions.csv", keep_default_na=False)
        if (
            len(table) != fold_audit["excluded_samples"]
            or set(table["storm_id"]) != set(fold_audit["excluded_storms"])
            or not (table["crossfit_fold"] == fold).all()
            or any(
                input_audit["storm_folds"][storm] != fold
                for storm in table["storm_id"].unique()
            )
        ):
            raise PreprocessingError(
                "cross-fitting prediction rows disagree with storm exclusions"
            )
        tables.append(table)
        sources[str(audit_path)] = _sha256(audit_path)
    out_of_fold = pd.concat(tables, ignore_index=True).set_index("sample_id")
    if (
        not out_of_fold.index.is_unique
        or not out_of_fold["sample_index"].is_unique
        or len(out_of_fold) != input_audit["samples"]
        or set(out_of_fold["storm_id"]) != set(input_audit["storm_folds"])
    ):
        raise PreprocessingError("cross-fitting coverage is duplicated or incomplete")
    sample_path = crossfit_root / "input" / "samples.csv"
    if _sha256(sample_path) != input_audit["artifacts"]["samples.csv"]:
        raise PreprocessingError("cross-fitting sample metadata hash mismatch")
    identity_columns = ["sample_index", "sample_id", "storm_id", "crossfit_fold"]
    cached_samples = pd.read_csv(sample_path, keep_default_na=False)[identity_columns]
    forecast_samples = out_of_fold.reset_index()[identity_columns]
    if (
        not cached_samples.sort_values("sample_index")
        .reset_index(drop=True)
        .equals(forecast_samples.sort_values("sample_index").reset_index(drop=True))
    ):
        raise PreprocessingError("cross-fitting forecasts do not exactly cover cached samples")
    episode_root = confine(episode_dir, must_exist=True)
    episode_audit_path = episode_root / "audit.json"
    if feature_audit["sources"].get(str(episode_audit_path)) != _sha256(episode_audit_path):
        raise PreprocessingError("stacking episodes differ from the causal-feature source")
    episode_audit = json.loads(episode_audit_path.read_text())
    baseline_path = episode_root / "baseline-temporal.npz"
    if _sha256(baseline_path) != episode_audit["artifacts"]["baseline-temporal.npz"]:
        raise PreprocessingError("stacking baseline forecast hash mismatch")
    sample_indices = frame["sample_index"].to_numpy(dtype=np.int64)
    with np.load(baseline_path, allow_pickle=False) as baseline:
        stage_predictions = np.column_stack(
            [baseline[name][sample_indices] for name in STAGE_PREDICTION_NAMES]
        ).astype(np.float32)
    if not np.array_equal(stage_predictions[:, [2, 5]], arrays["blend"][:, :2]):
        raise PreprocessingError("stacking reference differs from the matched blend")
    fit = frame["storm_temporal_role"].to_numpy() == "fit"
    fitting_queries = frame.loc[fit]
    aligned = out_of_fold.loc[fitting_queries["sample_id"]]
    if not np.array_equal(
        aligned["sample_index"].to_numpy(), sample_indices[fit]
    ) or not np.array_equal(
        aligned["storm_id"].to_numpy(), fitting_queries["storm_id"].to_numpy()
    ):
        raise PreprocessingError("cross-fitted forecasts do not align with fitting queries")
    stage_predictions[fit] = aligned[list(STAGE_PREDICTION_NAMES)].to_numpy(dtype=np.float32)
    if not np.isfinite(stage_predictions).all():
        raise PreprocessingError("stacking first-stage forecasts are nonfinite")
    predictors = np.column_stack(
        (
            arrays["predictors"],
            stage_predictions,
            stage_predictions[:, [2, 5]] - arrays["persistence"],
            stage_predictions[:, [0, 3]] - stage_predictions[:, [1, 4]],
        )
    ).astype(np.float32)
    destination = confine(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    frame.to_csv(destination / "queries.csv", index=False)
    np.savez(
        destination / "features.npz",
        **{
            **arrays,
            "predictors": predictors,
            "offset": stage_predictions[:, [2, 5]],
        },
    )
    sources.update(
        {
            str(path): _sha256(path)
            for path in (
                confine(feature_dir) / "audit.json",
                episode_audit_path,
                baseline_path,
                Path(__file__),
            )
        }
    )
    audit = {
        "schema": CORRECTION_FEATURE_SCHEMA,
        "feature_kind": "crossfit_stacking",
        "queries": len(frame),
        "feature_names": [*feature_audit["feature_names"], *STACKING_FEATURE_NAMES],
        "storms_by_role": feature_audit["storms_by_role"],
        "roles": ["calibration", "fit"],
        "cross_fitted_samples": len(out_of_fold),
        "cross_fitted_storms": len(input_audit["storm_folds"]),
        "target_values_used_as_features": False,
        "intensity_offset": "excluded-storm blend for fitting; original blend for calibration",
        "sources": sources,
        "artifacts": {
            name: _sha256(destination / name) for name in ("queries.csv", "features.npz")
        },
    }
    (destination / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(destination),
                "queries": len(frame),
                "features": predictors.shape[1],
                "cross_fitted_samples": len(out_of_fold),
            }
        ),
        flush=True,
    )
    return audit


def fit_stacked_correction(
    *,
    feature_dir: str | Path,
    ri_model_dir: str | Path,
    output_dir: str | Path,
    system: str,
    loss: str,
    iterations: int = 400,
) -> dict[str, Any]:
    """Fit excluded-storm intensity residuals while retaining the first-screen RI head.

    Parameters
    ----------
    feature_dir
        Causal features augmented with excluded-storm first-stage predictions.
    ri_model_dir
        Verified first-screen model for the same modality system and storm roles.
        Its RI classifier and previously selected probability weight are unchanged.
    output_dir
        New directory for final models, validation predictions, and selection audit.
    system
        ``fix_only`` or ``full`` satellite-assisted correction.
    loss
        ``absolute_error`` or ``squared_error`` intensity loss.
    iterations
        Fixed boosting iteration count; no internal random validation.

    Returns
    -------
    dict
        Eight-metric validation results and all 25 intensity-weight combinations.

    Raises
    ------
    PreprocessingError
        If roles, source-model identity, or feature/forecast alignment is invalid.
    """
    if (
        system not in {"fix_only", "full"}
        or loss not in {"absolute_error", "squared_error"}
        or iterations < 1
    ):
        raise PreprocessingError("stacked correction arguments are invalid")
    frame, arrays, feature_audit = load_correction_features(feature_dir)
    roles, storms = frame["storm_temporal_role"].to_numpy(), frame["storm_id"].to_numpy()
    fit, calibration = roles == "fit", roles == "calibration"
    if (
        feature_audit.get("feature_kind") != "crossfit_stacking"
        or set(roles) != {"fit", "calibration"}
        or set(storms[fit]) & set(storms[calibration])
        or any(not 2016 <= int(storm[-4:]) <= 2022 for storm in set(storms[fit]))
        or any(not str(storm).endswith("2023") for storm in set(storms[calibration]))
        or not np.array_equal(arrays["offset"][calibration], arrays["blend"][calibration, :2])
    ):
        raise PreprocessingError("stacked correction roles or calibration offsets are invalid")
    ri_root = confine(ri_model_dir, must_exist=True)
    ri_audit = json.loads((ri_root / "audit.json").read_text())
    if (
        ri_audit["system"] != system
        or ri_audit["storms_by_role"] != feature_audit["storms_by_role"]
    ):
        raise PreprocessingError(
            "stacked correction RI head has different modalities or storms"
        )
    if _sha256(ri_root / "model.joblib") != ri_audit["artifacts"]["model.joblib"]:
        raise PreprocessingError("stacked correction RI model hash mismatch")
    ri_model = joblib.load(ri_root / "model.joblib")
    names = feature_audit["feature_names"]
    if names[: len(ri_model["feature_names"])] != ri_model["feature_names"]:
        raise PreprocessingError("stacked correction features do not match the frozen RI head")
    fitting_support = np.isfinite(arrays["predictors"][fit]).any(axis=0)
    columns = np.asarray(
        [
            index
            for index, name in enumerate(names)
            if fitting_support[index] and (system == "full" or not name.startswith("sat_"))
        ]
    )
    predictors = arrays["predictors"][:, columns]
    parameters = {
        "loss": loss,
        "learning_rate": 0.05,
        "max_iter": iterations,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 50,
        "l2_regularization": 10.0,
        "early_stopping": False,
        "random_state": 42,
    }
    raw_prediction = arrays["blend"][calibration].copy()
    models = []
    for column, variable, limits in (
        (0, "wind", (5.0, 200.0)),
        (1, "pressure", (850.0, 1025.0)),
    ):
        print(f"Fitting stacked {system} {loss} {variable}", flush=True)
        model = HistGradientBoostingRegressor(**parameters)
        model.fit(
            predictors[fit],
            arrays["targets"][fit, column] - arrays["offset"][fit, column],
            sample_weight=_storm_weights(storms[fit]),
        )
        raw_prediction[:, column] = np.clip(
            arrays["offset"][calibration, column] + model.predict(predictors[calibration]),
            *limits,
        )
        models.append(model)
    ri_weight = float(ri_model["weights"][2])
    probability = ri_model["ri_classifier"].predict_proba(
        arrays["predictors"][calibration][:, ri_model["ri_feature_columns"]]
    )[:, 1]
    raw_prediction[:, 2] = ri_weight * probability + (1.0 - ri_weight) * raw_prediction[:, 2]
    targets, baseline, validation_storms = (
        arrays["targets"][calibration],
        arrays["blend"][calibration],
        storms[calibration],
    )
    reference = score_correction(validation_storms, targets, baseline)
    grid = []
    for wind_weight, pressure_weight in itertools.product(WEIGHT_GRID, repeat=2):
        weights = np.asarray([wind_weight, pressure_weight, 1.0])
        prediction = weights * raw_prediction + (1.0 - weights) * baseline
        scores = score_correction(validation_storms, targets, prediction)
        ratios = _relative_scores(scores, reference)
        grid.append(
            {
                "wind_weight": wind_weight,
                "pressure_weight": pressure_weight,
                **scores,
                "worst_ratio": max(ratios.values()),
                "mean_ratio": float(np.mean(list(ratios.values()))),
                "metrics_improved_at_least_5pct": sum(
                    value <= 0.95 for value in ratios.values()
                ),
            }
        )
    selected = min(
        grid,
        key=lambda row: (
            row["worst_ratio"],
            row["mean_ratio"],
            row["wind_weight"],
            row["pressure_weight"],
        ),
    )
    weights = np.asarray([selected["wind_weight"], selected["pressure_weight"], 1.0])
    prediction = weights * raw_prediction + (1.0 - weights) * baseline
    validation_frame = frame.loc[calibration].copy()
    for column, variable in enumerate(("wind_kt", "pressure_hpa", "ri_probability")):
        validation_frame[f"raw_correction_{variable}"] = raw_prediction[:, column]
        validation_frame[f"selected_correction_{variable}"] = prediction[:, column]
        validation_frame[f"blend_{variable}"] = baseline[:, column]
    destination = confine(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    joblib.dump(
        {
            "intensity_models": models,
            "intensity_offset": "blend",
            "feature_columns": columns,
            "feature_names": names,
            "weights": weights,
            "ri_classifier": ri_model["ri_classifier"],
            "ri_feature_columns": ri_model["ri_feature_columns"],
            "ri_weight": ri_weight,
        },
        destination / "model.joblib",
    )
    validation_frame.to_csv(destination / "validation-predictions.csv", index=False)
    pd.DataFrame(grid).to_csv(destination / "validation-weight-grid.csv", index=False)
    report = {
        "schema": "aifs_tcint.stacked_correction.v1",
        "seed": 42,
        "system": system,
        "parameters": parameters,
        "intensity_offset": feature_audit["intensity_offset"],
        "selection_role": "calibration",
        "test_rows_used": 0,
        "feature_count": len(columns),
        "storms_by_role": feature_audit["storms_by_role"],
        "reference": reference,
        "raw_correction": score_correction(validation_storms, targets, raw_prediction),
        "selected": selected,
        "ri_probability_weight": ri_weight,
        "ri_head_retrained_or_recalibrated": False,
        "sources": {
            str(path): _sha256(path)
            for path in (
                confine(feature_dir) / "audit.json",
                ri_root / "audit.json",
                Path(__file__),
                Path(__file__).with_name("correction_models.py"),
            )
        },
        "artifacts": {
            name: _sha256(destination / name)
            for name in (
                "model.joblib",
                "validation-predictions.csv",
                "validation-weight-grid.csv",
            )
        },
    }
    (destination / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(destination), "selected": selected}), flush=True)
    return report
