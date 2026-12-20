"""Storm-balanced evaluation and paired bootstrap for matched updater replay."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.preprocessing import PreprocessingError
from ..paths import confine
from ..updater.updater_replay import TEMPORAL_UPDATER_REPLAY_SCHEMA, UPDATER_REPLAY_SCHEMA

UPDATER_EVALUATION_SCHEMA = "aifs_tcint.updater_evaluation_2023.v2"
TEMPORAL_UPDATER_EVALUATION_SCHEMA = "aifs_tcint.updater_evaluation_temporal.v1"
_PROBABILISTIC_METHODS = ("baseline", "fix_only", "full")
_TEMPORAL_METHODS = ("raw_aifs", "gbm", "cnn", *_PROBABILISTIC_METHODS)


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _storm_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute one set of errors per cyclone before resampling."""
    temporal = "temporal_role" in frame
    rows = []
    for storm_id, storm in frame.groupby("storm_id", sort=True):
        row: dict[str, Any] = {
            "storm_id": storm_id,
            "season" if temporal else "outer_fold": (
                int(storm_id[-4:]) if temporal else int(storm["outer_fold"].iloc[0])
            ),
            "basin": "NA" if storm_id.startswith("AL") else "EP",
        }
        for system in _TEMPORAL_METHODS if temporal else _PROBABILISTIC_METHODS:
            row[f"wind_mae_{system}"] = float(
                np.mean(np.abs(storm[f"{system}_wind_kt"] - storm["observed_wind_kt"]))
            )
            row[f"pressure_mae_{system}"] = float(
                np.mean(
                    np.abs(storm[f"{system}_pressure_hpa"] - storm["observed_pressure_hpa"])
                )
            )
            if temporal:
                for variable, unit in (("wind", "kt"), ("pressure", "hpa")):
                    error = storm[f"{system}_{variable}_{unit}"] - storm[
                        f"observed_{variable}_{unit}"
                    ]
                    row[f"{variable}_bias_{system}"] = float(error.mean())
                    row[f"{variable}_mse_{system}"] = float((error**2).mean())
            if system in _PROBABILISTIC_METHODS:
                ri = storm[storm["ri_label"].notna()]
                row[f"brier_{system}"] = (
                    float(np.mean((ri[f"{system}_ri_probability"] - ri["ri_label"]) ** 2))
                    if len(ri) else np.nan
                )
            ri_positive = storm[storm["ri_label"] == 1]
            row[f"ri_positive_wind_mae_{system}"] = (
                float(
                    np.mean(
                        np.abs(
                            ri_positive[f"{system}_wind_kt"] - ri_positive["observed_wind_kt"]
                        )
                    )
                )
                if len(ri_positive)
                else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _summary(scores: pd.DataFrame) -> dict[str, Any]:
    """Aggregate cyclone scores across the evaluation population."""
    output = {}
    temporal = "season" in scores
    methods = _TEMPORAL_METHODS if temporal else _PROBABILISTIC_METHODS
    metrics = ["wind_mae", "pressure_mae", "brier", "ri_positive_wind_mae"]
    if temporal:
        metrics.extend(("wind_bias", "pressure_bias", "wind_rmse", "pressure_rmse"))
    for metric in metrics:
        column_metric = metric.replace("rmse", "mse")
        output[metric] = {
            system: (
                float(scores[f"{column_metric}_{system}"].mean(skipna=True))
                if f"{column_metric}_{system}" in scores
                and scores[f"{column_metric}_{system}"].notna().any() else None
            )
            for system in (_PROBABILISTIC_METHODS if metric == "brier" else methods)
        }
        if metric.endswith("rmse"):
            output[metric] = {
                system: float(np.sqrt(value)) if value is not None else None
                for system, value in output[metric].items()
            }
        output[metric]["full_minus_fix_only"] = (
            output[metric]["full"] - output[metric]["fix_only"]
            if output[metric]["full"] is not None
            and output[metric]["fix_only"] is not None else None
        )
    return output


def _paired_bootstrap(scores: pd.DataFrame, *, replicates: int, seed: int) -> dict[str, Any]:
    """Resample entire storms together across forecast systems."""
    if replicates < 1:
        raise PreprocessingError("bootstrap replicate count must be positive")
    rng = np.random.default_rng(seed)
    assignment = "season" if "season" in scores else "outer_fold"
    strata = [group.index.to_numpy() for _, group in scores.groupby([assignment, "basin"])]
    metrics = ("wind_mae", "pressure_mae", "brier", "ri_positive_wind_mae")
    draws = {metric: np.empty(replicates, dtype=np.float64) for metric in metrics}
    for replicate in range(replicates):
        indices = np.concatenate(
            [rng.choice(stratum, size=len(stratum), replace=True) for stratum in strata]
        )
        sampled = scores.loc[indices]
        for metric in metrics:
            differences = (sampled[f"{metric}_full"] - sampled[f"{metric}_fix_only"]).dropna()
            draws[metric][replicate] = differences.mean() if len(differences) else np.nan
    output = {}
    for metric, values in draws.items():
        differences = (scores[f"{metric}_full"] - scores[f"{metric}_fix_only"]).dropna()
        finite = values[np.isfinite(values)]
        output[metric] = {
            "estimate_full_minus_fix_only": (
                float(differences.mean()) if len(differences) else None
            ),
            "ci_95": [
                float(np.quantile(values[np.isfinite(values)], 0.025)),
                float(np.quantile(values[np.isfinite(values)], 0.975)),
            ] if len(finite) else None,
            "replicates": replicates,
            "finite_replicates": len(finite),
            "resampling_unit": f"whole_storm_stratified_by_{assignment}_and_basin",
        }
    return output


def evaluate_updater_replay(
    *, prediction_path: str | Path, bootstrap_replicates: int = 10_000, seed: int = 20260804
) -> dict[str, Any]:
    """Evaluate matched OOF predictions without selecting or calibrating on test rows."""
    source = confine(prediction_path, must_exist=True)
    audit_path = source.parent / "audit.json"
    audit = json.loads(audit_path.read_text())
    if audit.get("schema") != UPDATER_REPLAY_SCHEMA or audit.get(
        "predictions_sha256"
    ) != _sha256(source):
        raise PreprocessingError("matched updater replay is incomplete")
    frame = pd.read_csv(source)
    if len(frame) != audit.get("rows"):
        raise PreprocessingError("matched updater replay row count disagrees")
    scores = _storm_scores(frame)
    by_basin = {basin: _summary(group) for basin, group in scores.groupby("basin", sort=True)}
    bootstrap_by_basin = {
        basin: _paired_bootstrap(group, replicates=bootstrap_replicates, seed=seed + index + 1)
        for index, (basin, group) in enumerate(scores.groupby("basin", sort=True))
    }
    satellite_count = frame[["geo_event_count", "pmw_event_count", "sar_event_count"]].sum(
        axis=1
    )
    modality_presence = {
        modality: {
            "rows": int((frame[f"{modality}_event_count"] > 0).sum()),
            "storm_balanced": _summary(
                _storm_scores(frame[frame[f"{modality}_event_count"] > 0])
            ),
        }
        for modality in ("geo", "pmw", "sar")
    }
    frame = frame.assign(
        issue_age_hours=(
            pd.to_datetime(frame["as_of_time"], utc=True, format="mixed")
            - pd.to_datetime(frame["anchor_issue_time"], utc=True, format="mixed")
        ).dt.total_seconds()
        / 3600.0
    )
    checkpoint_rows = frame[frame["trigger"].str.contains("fixed_checkpoint")]
    by_checkpoint = {
        str(float(checkpoint)): {
            "rows": len(group),
            "storm_balanced": _summary(_storm_scores(group)),
        }
        for checkpoint, group in checkpoint_rows.groupby("issue_age_hours", sort=True)
    }
    lead_bins = pd.cut(
        frame["lead_from_as_of_hours"],
        bins=[6.0 - 1e-6, 12.0, 18.0, 24.0],
        labels=["6-12", "12-18", "18-24"],
        include_lowest=True,
    )
    by_lead_bin = {
        str(lead_bin): {
            "rows": len(group),
            "storm_balanced": _summary(_storm_scores(group)),
        }
        for lead_bin, group in frame.assign(lead_bin=lead_bins).groupby(
            "lead_bin", observed=True, sort=True
        )
    }
    diagnostics = {
        "schema": UPDATER_EVALUATION_SCHEMA,
        "rows": len(frame),
        "storms": len(scores),
        "ri_positive_storms_in_scored_queries": int(
            scores["ri_positive_wind_mae_full"].notna().sum()
        ),
        "fraction_rows_with_satellite_events": float(np.mean(satellite_count > 0)),
        "storm_balanced": _summary(scores),
        "by_basin": by_basin,
        "paired_bootstrap_by_basin": bootstrap_by_basin,
        "by_modality_presence": modality_presence,
        "by_fixed_checkpoint_hours": by_checkpoint,
        "by_lead_from_reissue_bin_hours": by_lead_bin,
        "paired_bootstrap": _paired_bootstrap(
            scores, replicates=bootstrap_replicates, seed=seed
        ),
        "sources": {
            "predictions_sha256": _sha256(source),
            "replay_audit_sha256": _sha256(audit_path),
        },
        "scope": "retrospective_2023_storm_disjoint_out_of_fold_proof_of_concept",
        "external_test_claim": False,
        "available_anchor_horizon_hours": 24,
        "planned_48h_endpoint_tested": False,
    }
    return diagnostics


def evaluate_frozen_replay(
    *, prediction_path: str | Path, bootstrap_replicates: int = 10_000, seed: int = 42
) -> dict[str, Any]:
    """Score six frozen methods on exactly matched held-out forecast queries.

    Parameters
    ----------
    prediction_path
        Test-only replay CSV with an adjacent hash-bound audit.
    bootstrap_replicates
        Number of whole-storm paired draws, stratified by test season and basin.
    seed
        Reproducible bootstrap seed; this experiment uses 42 only.

    Returns
    -------
    dict
        Storm-balanced accuracy, RI reliability and discrimination, subgroup
        support, and paired uncertainty. No model or calibrator is fitted.
    """
    from sklearn.metrics import average_precision_score, roc_auc_score

    from ..corrections.model_selection import verify_temporal_roles

    if seed != 42:
        raise PreprocessingError("temporal evaluation uses seed 42")
    source = confine(prediction_path, must_exist=True)
    audit_path = source.parent / "audit.json"
    audit = json.loads(audit_path.read_text())
    if (
        audit.get("schema") != TEMPORAL_UPDATER_REPLAY_SCHEMA
        or audit.get("predictions_sha256") != _sha256(source)
        or audit.get("temporal_roles") != ["test"]
        or audit.get("model_selection_freeze") is None
    ):
        raise PreprocessingError("frozen replay is incomplete or lacks its model freeze")
    freeze = verify_temporal_roles({}, audit["model_selection_freeze"])
    frame = pd.read_csv(source)
    if (
        frame.empty or len(frame) != audit.get("rows")
        or set(frame["temporal_role"]) != {"test"}
        or frame.duplicated(["snapshot_id", "sample_id"]).any()
    ):
        raise PreprocessingError("held-out replay queries do not reconcile")
    verify_temporal_roles(
        dict.fromkeys(frame["storm_id"].unique(), "test"), audit["model_selection_freeze"]
    )
    for method in (*_TEMPORAL_METHODS, "observed"):
        for variable, unit in (("wind", "kt"), ("pressure", "hpa")):
            if not np.isfinite(frame[f"{method}_{variable}_{unit}"]).all():
                raise PreprocessingError("matched forecasts or observations are nonfinite")
    ri = frame[frame["ri_label"].notna()].copy()
    if not set(ri["ri_label"]) <= {0, 1}:
        raise PreprocessingError("RI labels must be binary or missing")
    for method in _PROBABILISTIC_METHODS:
        if not frame[f"{method}_ri_probability"].between(0, 1).all():
            raise PreprocessingError("frozen RI probabilities are invalid")
    scores = _storm_scores(frame)
    ri_diagnostics = {}
    if not ri.empty:
        weights = 1.0 / ri.groupby("storm_id")["storm_id"].transform("size")
        both_classes = ri["ri_label"].nunique() == 2
        for method in _PROBABILISTIC_METHODS:
            probabilities = ri[f"{method}_ri_probability"]
            bins = np.minimum((probabilities * 10).astype(int), 9)
            reliability = []
            for index in range(10):
                selected = bins == index
                if not selected.any():
                    continue
                reliability.append({
                    "bin_left": index / 10, "bin_right": (index + 1) / 10,
                    "queries": int(selected.sum()),
                    "storms": int(ri.loc[selected, "storm_id"].nunique()),
                    "weight": float(weights[selected].sum()),
                    "mean_probability": float(np.average(
                        probabilities[selected], weights=weights[selected]
                    )),
                    "observed_frequency": float(np.average(
                        ri.loc[selected, "ri_label"], weights=weights[selected]
                    )),
                })
            ri_diagnostics[method] = {
                "roc_auc": float(roc_auc_score(
                    ri["ri_label"], probabilities, sample_weight=weights
                )) if both_classes else None,
                "average_precision": float(average_precision_score(
                    ri["ri_label"], probabilities, sample_weight=weights
                )) if both_classes else None,
                "reliability_bins": reliability,
                "weighting": "each_storm_has_equal_total_weight",
            }
    frame["season"] = frame["storm_id"].str[-4:].astype(int)
    frame["basin"] = np.where(frame["storm_id"].str.startswith("AL"), "NA", "EP")
    frame["issue_age_hours"] = (
        pd.to_datetime(frame["as_of_time"], utc=True, format="mixed")
        - pd.to_datetime(frame["anchor_issue_time"], utc=True, format="mixed")
    ).dt.total_seconds() / 3600
    by_group = {}
    for column in ("season", "basin", "issue_age_hours", "lead_from_as_of_hours"):
        by_group[column] = {
            str(value): {
                "queries": len(group), "storms": int(group["storm_id"].nunique()),
                "storm_balanced": _summary(_storm_scores(group)),
            }
            for value, group in frame.groupby(column, sort=True)
        }
    return {
        "schema": TEMPORAL_UPDATER_EVALUATION_SCHEMA,
        "rows": len(frame), "storms": len(scores),
        "methods": list(_TEMPORAL_METHODS),
        "method_labels": {
            "raw_aifs": "Raw AIFS", "gbm": "AIFS-TC GBM reproduction",
            "cnn": "AIFS-TC CNN reproduction", "baseline": "AIFS-TC GBM-CNN blend",
            "fix_only": "Fix-only updater", "full": "Multimodal updater",
        },
        "ri_method_labels": {
            "baseline": "Fit-only storm-balanced RI climatology",
            "fix_only": "Fix-only updater with frozen 2023 calibration",
            "full": "Multimodal updater with frozen 2023 calibration",
        },
        "ri_queries": len(ri), "ri_positive_queries": int((ri["ri_label"] == 1).sum()),
        "ri_storms": int(ri["storm_id"].nunique()),
        "ri_positive_storms": int(ri.loc[ri["ri_label"] == 1, "storm_id"].nunique()),
        "storm_balanced": _summary(scores),
        "paired_bootstrap": _paired_bootstrap(
            scores, replicates=bootstrap_replicates, seed=seed
        ),
        "ri_probability_diagnostics": ri_diagnostics,
        "by_group": by_group,
        "model_selection_freeze": audit["model_selection_freeze"],
        "availability_scenario": freeze["availability_scenario"],
        "sources": {
            "predictions_sha256": _sha256(source),
            "replay_audit_sha256": _sha256(audit_path),
        },
        "scope": "retrospective_temporally_held_out_test_storms",
        "operational_delivery_verified": False,
        "test_years_used_for_model_selection": False,
    }


def write_updater_evaluation(diagnostics: dict[str, Any], output_dir: str | Path) -> Path:
    """Publish immutable updater diagnostics."""
    if diagnostics.get("schema") not in {
        UPDATER_EVALUATION_SCHEMA, TEMPORAL_UPDATER_EVALUATION_SCHEMA
    }:
        raise PreprocessingError("updater evaluation schema is unsupported")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite updater evaluation {destination}")
    destination.mkdir(parents=True)
    if diagnostics["schema"] == TEMPORAL_UPDATER_EVALUATION_SCHEMA:
        rows = [
            {
                "method": diagnostics["method_labels"][method],
                "ri_probability_source": diagnostics["ri_method_labels"].get(method),
                **{
                    metric: methods.get(method)
                    for metric, methods in diagnostics["storm_balanced"].items()
                },
            }
            for method in _TEMPORAL_METHODS
        ]
        accuracy_path = destination / "accuracy.csv"
        pd.DataFrame(rows).to_csv(accuracy_path, index=False, na_rep="")
        diagnostics = {**diagnostics, "accuracy_sha256": _sha256(accuracy_path)}
    path = destination / "diagnostics.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)
    return path


__all__ = [
    "UPDATER_EVALUATION_SCHEMA",
    "TEMPORAL_UPDATER_EVALUATION_SCHEMA",
    "evaluate_frozen_replay",
    "evaluate_updater_replay",
    "write_updater_evaluation",
]
