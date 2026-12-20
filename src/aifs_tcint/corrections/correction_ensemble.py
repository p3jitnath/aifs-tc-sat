"""Validation-only convex combinations of complementary causal corrections."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.preprocessing import PreprocessingError
from ..paths import confine
from .correction_features import _sha256, load_correction_features
from .correction_models import GATE_METRICS, _relative_scores, score_correction


def _read_candidate(
    directory: str | Path, validation: pd.DataFrame, baseline: np.ndarray
) -> tuple[pd.DataFrame, Path]:
    """Require exact forecast identities and a hashed validation-only parent."""
    root = confine(directory, must_exist=True)
    audit_path = root / "audit.json"
    audit = json.loads(audit_path.read_text())
    prediction_path = root / "validation-predictions.csv"
    if (
        audit["seed"] != 42
        or audit["test_rows_used"] != 0
        or audit["selection_role"] != "calibration"
        or _sha256(prediction_path) != audit["artifacts"]["validation-predictions.csv"]
    ):
        raise PreprocessingError("ensemble parent is not an intact validation candidate")
    frame = pd.read_csv(prediction_path, keep_default_na=False)
    identity = ["sample_id", "snapshot_id", "storm_id", "storm_temporal_role"]
    if not validation[identity].equals(frame[identity]):
        raise PreprocessingError("ensemble forecast identities or row order disagree")
    reference = frame[
        ["blend_wind_kt", "blend_pressure_hpa", "blend_ri_probability"]
    ].to_numpy()
    if not np.allclose(reference, baseline, rtol=0.0, atol=1e-12):
        raise PreprocessingError("ensemble candidates do not share the matched blend")
    return frame, audit_path


def _variable_grid(
    forecasts: list[np.ndarray],
    *,
    column: int,
    baseline: np.ndarray,
    targets: np.ndarray,
    storms: np.ndarray,
    reference: dict[str, Any],
) -> list[dict[str, Any]]:
    """Score the preregistered quarter-step simplex without fitting predictors."""
    metrics = (
        ("wind_mae", "wind_rmse", "wind_bias", "ri_positive_wind_mae")
        if column == 0
        else ("pressure_mae", "pressure_rmse", "pressure_bias")
    )
    grid = []
    matrix = np.column_stack(forecasts)
    for quarters in itertools.product(range(5), repeat=len(forecasts)):
        if sum(quarters) != 4:
            continue
        weights = np.asarray(quarters, dtype=np.float64) / 4.0
        prediction = baseline.copy()
        prediction[:, column] = matrix @ weights
        scores = score_correction(storms, targets, prediction)
        ratios = _relative_scores(scores, reference)
        grid.append(
            {
                "weights": weights.tolist(),
                **{metric: scores[metric] for metric in metrics},
                "ratios": {metric: ratios[metric] for metric in metrics},
            }
        )
    return grid


def select_correction_ensemble(
    *,
    feature_dir: str | Path,
    wind_model_dirs: list[str | Path],
    pressure_model_dirs: list[str | Path],
    ri_model_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Select fixed convex weights on 2023, preserving every constituent model.

    Parameters
    ----------
    feature_dir
        Audited fitting/calibration features defining the exact matched queries.
    wind_model_dirs
        Three completed correction candidates supplying raw wind forecasts.
        The unchanged blend is an additional, implicit simplex component.
    pressure_model_dirs
        Three completed candidates supplying raw pressure forecasts.
    ri_model_dir
        Candidate supplying the unchanged, already selected RI probabilities.
    output_dir
        New directory for the recipe, all validation weight scores, and audit.

    Returns
    -------
    dict
        Selected weights, all eight matched metrics, and source hashes.

    Raises
    ------
    PreprocessingError
        If test rows, altered forecasts, or mismatched query identities are used.
    """
    if len(wind_model_dirs) != 3 or len(pressure_model_dirs) != 3:
        raise PreprocessingError("ensemble screen requires three candidates per variable")
    frame, arrays, feature_audit = load_correction_features(feature_dir)
    roles = frame["storm_temporal_role"].to_numpy()
    calibration = roles == "calibration"
    if (
        set(roles) != {"fit", "calibration"}
        or any(not storm.endswith("2023") for storm in frame.loc[calibration, "storm_id"])
        or any(
            not 2016 <= int(storm[-4:]) <= 2022
            for storm in frame.loc[roles == "fit", "storm_id"]
        )
    ):
        raise PreprocessingError("ensemble selection requires 2023 calibration, no test")
    validation = frame.loc[calibration].reset_index(drop=True)
    storms = validation["storm_id"].to_numpy()
    targets, baseline = arrays["targets"][calibration], arrays["blend"][calibration]
    candidates, sources = {}, {}
    for directory in dict.fromkeys([*wind_model_dirs, *pressure_model_dirs, ri_model_dir]):
        forecasts, audit_path = _read_candidate(directory, validation, baseline)
        candidates[str(directory)] = forecasts
        sources[str(audit_path)] = _sha256(audit_path)
    ri_probability = candidates[str(ri_model_dir)][
        "selected_correction_ri_probability"
    ].to_numpy()
    reference = score_correction(storms, targets, baseline)
    ri_predictions = baseline.copy()
    ri_predictions[:, 2] = ri_probability
    brier = score_correction(storms, targets, ri_predictions)["brier"]
    grids, components = [], []
    for column, variable, directories in (
        (0, "wind_kt", wind_model_dirs),
        (1, "pressure_hpa", pressure_model_dirs),
    ):
        forecasts = [baseline[:, column]] + [
            candidates[str(directory)][f"raw_correction_{variable}"].to_numpy()
            for directory in directories
        ]
        components.append(np.column_stack(forecasts))
        grids.append(
            _variable_grid(
                forecasts,
                column=column,
                baseline=baseline,
                targets=targets,
                storms=storms,
                reference=reference,
            )
        )
    combinations = []
    for wind_index, wind in enumerate(grids[0]):
        for pressure_index, pressure in enumerate(grids[1]):
            ratios = {
                **wind["ratios"],
                **pressure["ratios"],
                "brier": brier / reference["brier"],
            }
            combinations.append(
                {
                    "wind_index": wind_index,
                    "pressure_index": pressure_index,
                    "worst_ratio": max(ratios.values()),
                    "mean_ratio": float(np.mean([ratios[name] for name in GATE_METRICS])),
                    "metrics_improved_at_least_5pct": sum(v <= 0.95 for v in ratios.values()),
                }
            )
    chosen = min(
        combinations,
        key=lambda row: (
            row["worst_ratio"],
            row["mean_ratio"],
            row["wind_index"],
            row["pressure_index"],
        ),
    )
    weights = [
        grids[column][chosen[f"{variable}_index"]]["weights"]
        for column, variable in enumerate(("wind", "pressure"))
    ]
    prediction = np.column_stack(
        (components[0] @ weights[0], components[1] @ weights[1], ri_probability)
    )
    scores = score_correction(storms, targets, prediction)
    for column, variable in enumerate(("wind_kt", "pressure_hpa", "ri_probability")):
        validation[f"selected_correction_{variable}"] = prediction[:, column]
        validation[f"blend_{variable}"] = baseline[:, column]
    destination = confine(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    recipe = {
        "wind": {"sources": ["blend", *map(str, wind_model_dirs)], "weights": weights[0]},
        "pressure": {
            "sources": ["blend", *map(str, pressure_model_dirs)],
            "weights": weights[1],
        },
        "ri": {"source": str(ri_model_dir), "probability_recalibrated": False},
    }
    (destination / "recipe.json").write_text(json.dumps(recipe, indent=2) + "\n")
    (destination / "validation-variable-grids.json").write_text(
        json.dumps({"wind": grids[0], "pressure": grids[1]}, indent=2) + "\n"
    )
    pd.DataFrame(combinations).to_csv(destination / "validation-weight-grid.csv", index=False)
    validation.to_csv(destination / "validation-predictions.csv", index=False)
    sources.update(
        {
            str(path): _sha256(path)
            for path in (
                confine(feature_dir) / "audit.json",
                Path(__file__),
                Path(__file__).with_name("correction_models.py"),
            )
        }
    )
    audit = {
        "schema": "aifs_tcint.correction_ensemble.v1",
        "seed": 42,
        "selection_role": "calibration",
        "test_rows_used": 0,
        "constituent_models_retrained": False,
        "ri_head_retrained_or_recalibrated": False,
        "recipe": recipe,
        "storms_by_role": feature_audit["storms_by_role"],
        "reference": reference,
        "selected": {**scores, **chosen},
        "sources": sources,
        "artifacts": {
            name: _sha256(destination / name)
            for name in (
                "recipe.json",
                "validation-variable-grids.json",
                "validation-weight-grid.csv",
                "validation-predictions.csv",
            )
        },
    }
    (destination / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(
        json.dumps(
            {"output": str(destination), "selected": audit["selected"], "recipe": recipe}
        ),
        flush=True,
    )
    return audit
