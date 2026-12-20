"""Storm-separated tree correction experiments and matched validation metrics."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, roc_auc_score

from ..data.preprocessing import PreprocessingError
from ..paths import confine
from .correction_features import _sha256, load_correction_features

GATE_METRICS = (
    "wind_mae",
    "pressure_mae",
    "wind_rmse",
    "pressure_rmse",
    "wind_bias",
    "pressure_bias",
    "ri_positive_wind_mae",
    "brier",
)
WEIGHT_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def _storm_weights(storms: np.ndarray) -> np.ndarray:
    """Give each cyclone the same total influence across its queries."""
    _, inverse, counts = np.unique(storms, return_inverse=True, return_counts=True)
    return len(storms) / (len(counts) * counts[inverse])


def score_correction(
    storms: np.ndarray,
    targets: np.ndarray,
    predictions: np.ndarray,
) -> dict[str, float | int | None]:
    """Score matched predictions with equal total weight per supported storm.

    Parameters
    ----------
    storms
        Complete-storm identifiers aligned with each forecast query.
    targets
        Columns are wind in knots, pressure in hPa, and RI label (NaN if absent).
    predictions
        Columns are wind, pressure, and RI probability on the same queries.

    Returns
    -------
    dict
        Eight gate metrics, RI discrimination, and sample/support counts. Bias
        remains signed; comparison gates use its absolute magnitude. RMSE is
        the square root of the storm-balanced MSE, matching the frozen report.

    Raises
    ------
    PreprocessingError
        If inputs are empty, misaligned, nonfinite, or probabilities are invalid.
    """
    if (
        not len(storms)
        or targets.shape != (len(storms), 3)
        or predictions.shape != targets.shape
        or not np.isfinite(targets[:, :2]).all()
        or not np.isfinite(predictions).all()
        or np.any((predictions[:, 2] < 0.0) | (predictions[:, 2] > 1.0))
    ):
        raise PreprocessingError("correction scoring inputs are invalid")
    weights = _storm_weights(storms)
    scores: dict[str, float | int | None] = {
        "queries": len(storms),
        "storms": len(np.unique(storms)),
    }
    for column, variable in enumerate(("wind", "pressure")):
        error = predictions[:, column] - targets[:, column]
        scores[f"{variable}_mae"] = float(np.average(np.abs(error), weights=weights))
        scores[f"{variable}_bias"] = float(np.average(error, weights=weights))
        scores[f"{variable}_rmse"] = float(np.sqrt(np.average(error**2, weights=weights)))
    labelled = np.isfinite(targets[:, 2])
    positive = targets[:, 2] == 1.0
    scores.update(
        {
            "ri_labelled_queries": int(labelled.sum()),
            "ri_positive_queries": int(positive.sum()),
            "ri_positive_storms": len(np.unique(storms[positive])),
            "brier": None,
            "ri_positive_wind_mae": None,
            "ri_roc_auc": None,
            "ri_average_precision": None,
        }
    )
    if labelled.any():
        ri_weights = _storm_weights(storms[labelled])
        labels, probabilities = targets[labelled, 2], predictions[labelled, 2]
        if not np.isin(labels, [0.0, 1.0]).all():
            raise PreprocessingError("correction RI labels must be binary")
        scores["brier"] = float(np.average((probabilities - labels) ** 2, weights=ri_weights))
        if len(np.unique(labels)) == 2:
            scores["ri_roc_auc"] = float(
                roc_auc_score(
                    labels,
                    probabilities,
                    sample_weight=ri_weights,
                )
            )
            scores["ri_average_precision"] = float(
                average_precision_score(
                    labels,
                    probabilities,
                    sample_weight=ri_weights,
                )
            )
    if positive.any():
        scores["ri_positive_wind_mae"] = float(
            np.average(
                np.abs(predictions[positive, 0] - targets[positive, 0]),
                weights=_storm_weights(storms[positive]),
            )
        )
    return scores


def _relative_scores(
    scores: dict[str, Any],
    reference: dict[str, Any],
) -> dict[str, float]:
    """Express validation scores relative to the reference forecast."""
    ratios = {}
    for metric in GATE_METRICS:
        if scores[metric] is None or reference[metric] is None:
            raise PreprocessingError("validation does not support every correction metric")
        value, baseline = abs(scores[metric]), abs(reference[metric])
        ratios[metric] = value / max(baseline, 1e-12)
    return ratios


def fit_tree_correction(
    *,
    feature_dir: str | Path,
    output_dir: str | Path,
    system: str,
    loss: str,
    iterations: int = 400,
) -> dict[str, Any]:
    """Fit a seed-42 correction and select blend weights using 2023 only.

    Parameters
    ----------
    feature_dir
        Verified fitting/calibration feature cache. Test rows are forbidden.
    output_dir
        New directory for final models, validation predictions, and audits.
    system
        ``fix_only`` excludes satellite features; ``full`` retains them.
    loss
        Intensity loss: ``absolute_error`` or ``squared_error``.
    iterations
        Fixed number of boosting iterations, with no random internal validation.

    Returns
    -------
    dict
        Training contract, full validation trade-off grid, and chosen weights.

    Raises
    ------
    PreprocessingError
        If storm/year roles, feature dimensions, or training arguments are invalid.
    """
    if (
        system not in {"fix_only", "full"}
        or loss
        not in {
            "absolute_error",
            "squared_error",
        }
        or iterations < 1
    ):
        raise PreprocessingError("correction training arguments are invalid")
    frame, arrays, feature_audit = load_correction_features(feature_dir)
    roles = frame["storm_temporal_role"].to_numpy()
    storms = frame["storm_id"].to_numpy()
    fit, calibration = roles == "fit", roles == "calibration"
    if (
        set(roles) != {"fit", "calibration"}
        or set(storms[fit]) & set(storms[calibration])
        or any(not 2016 <= int(storm[-4:]) <= 2022 for storm in set(storms[fit]))
        or any(not str(storm).endswith("2023") for storm in set(storms[calibration]))
    ):
        raise PreprocessingError("correction fitting must use 2016–2022 and selection 2023")
    names = feature_audit["feature_names"]
    if arrays["predictors"].shape != (len(frame), len(names)):
        raise PreprocessingError("correction feature names and dimensions disagree")
    fitting_support = np.isfinite(arrays["predictors"][fit]).any(axis=0)
    columns = np.asarray(
        [
            index
            for index, name in enumerate(names)
            if fitting_support[index] and (system == "full" or not name.startswith("sat_"))
        ]
    )
    predictors = arrays["predictors"][:, columns]
    targets, persistence, blend = (
        arrays["targets"],
        arrays["persistence"],
        arrays["blend"],
    )
    if (
        predictors.shape[0] != len(frame)
        or persistence.shape != (len(frame), 2)
        or targets.shape != (len(frame), 3)
        or blend.shape != targets.shape
        or not np.isfinite(targets[:, :2]).all()
        or not np.isfinite(persistence).all()
        or np.isinf(predictors).any()
    ):
        raise PreprocessingError("correction training arrays are inconsistent")
    parameters = {
        "learning_rate": 0.05,
        "max_iter": iterations,
        "max_leaf_nodes": 15,
        "min_samples_leaf": 50,
        "l2_regularization": 10.0,
        "early_stopping": False,
        "random_state": 42,
    }
    models = []
    raw_prediction = np.empty((int(calibration.sum()), 3), dtype=np.float64)
    for column, variable, limits in (
        (0, "wind", (5.0, 200.0)),
        (1, "pressure", (850.0, 1025.0)),
    ):
        print(
            f"Fitting {system} {loss} {variable}: {int(fit.sum())} fitting queries", flush=True
        )
        model = HistGradientBoostingRegressor(loss=loss, **parameters)
        model.fit(
            predictors[fit],
            targets[fit, column] - persistence[fit, column],
            sample_weight=_storm_weights(storms[fit]),
        )
        raw_prediction[:, column] = np.clip(
            persistence[calibration, column] + model.predict(predictors[calibration]),
            *limits,
        )
        models.append(model)
    ri_fit = fit & np.isfinite(targets[:, 2])
    if set(targets[ri_fit, 2]) != {0.0, 1.0}:
        raise PreprocessingError("fitting storms must support both RI classes")
    ri_parameters = {
        **parameters,
        "max_iter": min(iterations, 200),
        "max_leaf_nodes": 7,
        "l2_regularization": 20.0,
    }
    classifier = HistGradientBoostingClassifier(**ri_parameters)
    ri_support = np.isfinite(predictors[ri_fit]).any(axis=0)
    classifier.fit(
        predictors[ri_fit][:, ri_support],
        targets[ri_fit, 2],
        sample_weight=_storm_weights(storms[ri_fit]),
    )
    raw_prediction[:, 2] = classifier.predict_proba(predictors[calibration][:, ri_support])[
        :, 1
    ]
    validation_storms, validation_targets = storms[calibration], targets[calibration]
    validation_blend = blend[calibration]
    by_weight = {
        weight: score_correction(
            validation_storms,
            validation_targets,
            weight * raw_prediction + (1.0 - weight) * validation_blend,
        )
        for weight in WEIGHT_GRID
    }
    reference = by_weight[0.0]
    grid = []
    for wind_weight, pressure_weight, ri_weight in itertools.product(WEIGHT_GRID, repeat=3):
        scores = {
            **{
                metric: by_weight[wind_weight][metric]
                for metric in (
                    "wind_mae",
                    "wind_rmse",
                    "wind_bias",
                    "ri_positive_wind_mae",
                )
            },
            **{
                metric: by_weight[pressure_weight][metric]
                for metric in (
                    "pressure_mae",
                    "pressure_rmse",
                    "pressure_bias",
                )
            },
            "brier": by_weight[ri_weight]["brier"],
        }
        ratios = _relative_scores(scores, reference)
        grid.append(
            {
                "wind_weight": wind_weight,
                "pressure_weight": pressure_weight,
                "ri_weight": ri_weight,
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
            row["ri_weight"],
        ),
    )
    weights = np.asarray(
        [selected[f"{variable}_weight"] for variable in ("wind", "pressure", "ri")]
    )
    selected_prediction = raw_prediction * weights + validation_blend * (1.0 - weights)
    validation_frame = frame.loc[calibration].copy()
    for column, variable in enumerate(("wind_kt", "pressure_hpa", "ri_probability")):
        validation_frame[f"raw_correction_{variable}"] = raw_prediction[:, column]
        validation_frame[f"selected_correction_{variable}"] = selected_prediction[:, column]
        validation_frame[f"blend_{variable}"] = validation_blend[:, column]
    destination = confine(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    joblib.dump(
        {
            "intensity_models": models,
            "ri_classifier": classifier,
            "feature_columns": columns,
            "ri_feature_columns": columns[ri_support],
            "feature_names": names,
            "weights": weights,
        },
        destination / "model.joblib",
    )
    validation_frame.to_csv(destination / "validation-predictions.csv", index=False)
    pd.DataFrame(grid).to_csv(destination / "validation-weight-grid.csv", index=False)
    audit = {
        "schema": "aifs_tcint.tree_correction.v1",
        "system": system,
        "loss": loss,
        "seed": 42,
        "parameters": parameters,
        "ri_parameters": ri_parameters,
        "intensity_offset": "latest causally available fix, baseline initial CARQ fallback",
        "selection_rule": "minimum worst absolute metric ratio to matched blend; "
        "tie-break by mean ratio then lower wind/pressure/RI correction weights",
        "selection_role": "calibration",
        "test_rows_used": 0,
        "feature_count": len(columns),
        "dropped_unobserved_fit_features": [
            name
            for index, name in enumerate(names)
            if not fitting_support[index] and (system == "full" or not name.startswith("sat_"))
        ],
        "dropped_unobserved_ri_fit_features": [names[index] for index in columns[~ri_support]],
        "storms_by_role": feature_audit["storms_by_role"],
        "queries_by_role": {"fit": int(fit.sum()), "calibration": int(calibration.sum())},
        "reference": reference,
        "raw_correction": by_weight[1.0],
        "selected": selected,
        "selected_diagnostics": score_correction(
            validation_storms, validation_targets, selected_prediction
        ),
        "sources": {
            str(path): _sha256(path)
            for path in (
                confine(feature_dir) / "audit.json",
                Path(__file__),
                Path(__file__).with_name("correction_features.py"),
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
    (destination / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(destination),
                "reference": reference,
                "raw_correction": by_weight[1.0],
                "selected": selected,
            }
        ),
        flush=True,
    )
    return audit
