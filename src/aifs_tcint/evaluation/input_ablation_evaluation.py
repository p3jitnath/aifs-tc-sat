"""Matched frozen-model input-removal evaluation for the 2023 updater replay."""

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
from ..updater.updater_replay import UPDATER_REPLAY_SCHEMA

INPUT_ABLATION_SCHEMA = "aifs_tcint.input_ablation_evaluation_2023.v1"
IDENTITY_COLUMNS = ["snapshot_id", "sample_id", "outer_fold"]
METRICS = ("wind_mae", "pressure_mae", "brier", "ri_positive_wind_mae")


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_replay(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    """Load replay."""
    source = confine(path, must_exist=True)
    audit_path = source.parent / "audit.json"
    audit = json.loads(audit_path.read_text())
    if audit.get("schema") != UPDATER_REPLAY_SCHEMA or audit.get(
        "predictions_sha256"
    ) != _sha256(source):
        raise PreprocessingError(f"invalid replay artifact: {source}")
    frame = pd.read_csv(source)
    if len(frame) != audit.get("rows") or frame.duplicated(IDENTITY_COLUMNS).any():
        raise PreprocessingError(f"invalid replay identities: {source}")
    return frame, audit, audit_path


def _storm_metric_rows(frame: pd.DataFrame, value_prefix: str) -> pd.DataFrame:
    """Compute separate verification metrics for each storm."""
    rows = []
    for storm_id, storm in frame.groupby("storm_id", sort=True):
        ri = storm[storm["ri_label"].notna()]
        ri_positive = storm[storm["ri_label"] == 1]
        rows.append(
            {
                "storm_id": storm_id,
                "outer_fold": int(storm["outer_fold"].iloc[0]),
                "basin": "NA" if storm_id.startswith("AL") else "EP",
                "wind_mae": float(
                    np.mean(
                        np.abs(storm[f"{value_prefix}_wind_kt"] - storm["observed_wind_kt"])
                    )
                ),
                "pressure_mae": float(
                    np.mean(
                        np.abs(
                            storm[f"{value_prefix}_pressure_hpa"]
                            - storm["observed_pressure_hpa"]
                        )
                    )
                ),
                "brier": float(
                    np.mean((ri[f"{value_prefix}_ri_probability"] - ri["ri_label"]) ** 2)
                ),
                "ri_positive_wind_mae": (
                    float(
                        np.mean(
                            np.abs(
                                ri_positive[f"{value_prefix}_wind_kt"]
                                - ri_positive["observed_wind_kt"]
                            )
                        )
                    )
                    if len(ri_positive)
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def _paired_summary(
    reference: pd.DataFrame,
    candidate: pd.DataFrame,
    *,
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    """Summarize matched score differences over the same storms."""
    if replicates < 1:
        raise PreprocessingError("bootstrap replicate count must be positive")
    paired = reference.merge(
        candidate,
        on=["storm_id", "outer_fold", "basin"],
        suffixes=("_reference", "_candidate"),
        validate="one_to_one",
    )
    rng = np.random.default_rng(seed)
    strata = [
        group.index.to_numpy()
        for _, group in paired.groupby(["outer_fold", "basin"], sort=True)
    ]
    draws = {metric: np.empty(replicates, dtype=np.float64) for metric in METRICS}
    for replicate in range(replicates):
        indices = np.concatenate(
            [rng.choice(stratum, size=len(stratum), replace=True) for stratum in strata]
        )
        sampled = paired.loc[indices]
        for metric in METRICS:
            difference = (
                sampled[f"{metric}_candidate"] - sampled[f"{metric}_reference"]
            ).dropna()
            draws[metric][replicate] = difference.mean() if len(difference) else np.nan
    output = {}
    for metric, values in draws.items():
        reference_values = paired[f"{metric}_reference"]
        candidate_values = paired[f"{metric}_candidate"]
        finite_draws = values[np.isfinite(values)]
        output[metric] = {
            "reference": float(reference_values.mean(skipna=True)),
            "candidate": float(candidate_values.mean(skipna=True)),
            "candidate_minus_reference": float(
                np.nanmean(candidate_values - reference_values)
            ),
            "ci_95": [
                float(np.quantile(finite_draws, 0.025)),
                float(np.quantile(finite_draws, 0.975)),
            ],
            "replicates": replicates,
            "resampling_unit": "whole_storm_stratified_by_outer_fold_and_basin",
        }
    return output


def evaluate_input_ablation(
    *,
    reference_path: str | Path,
    conditions: dict[str, str | Path],
    bootstrap_replicates: int = 10_000,
    seed: int = 20260804,
) -> dict[str, Any]:
    """Compare declared input subsets with all-modality frozen-model predictions."""
    if not conditions:
        raise PreprocessingError("input-ablation conditions must be non-empty")
    reference, reference_audit, reference_audit_path = _load_replay(reference_path)
    reference = reference.sort_values(IDENTITY_COLUMNS).reset_index(drop=True)
    reference_identity = reference[IDENTITY_COLUMNS]
    reference_scores = _storm_metric_rows(reference, "full")
    condition_results = {}
    condition_sources = {}
    for offset, (name, path) in enumerate(sorted(conditions.items())):
        candidate, audit, audit_path = _load_replay(path)
        candidate = candidate.sort_values(IDENTITY_COLUMNS).reset_index(drop=True)
        paired_invariants = {
            "identical_prediction_identities": reference_identity.equals(
                candidate[IDENTITY_COLUMNS]
            ),
            "identical_storms": reference["storm_id"].equals(candidate["storm_id"]),
            "identical_valid_times": reference["valid_time"].equals(candidate["valid_time"]),
            "identical_observations": all(
                np.array_equal(
                    reference[column].to_numpy(),
                    candidate[column].to_numpy(),
                    equal_nan=True,
                )
                for column in (
                    "observed_wind_kt",
                    "observed_pressure_hpa",
                    "ri_label",
                )
            ),
            "identical_frozen_full_model_root": audit.get("sources", {}).get(
                "full_model_audit_sha256"
            )
            == reference_audit.get("sources", {}).get("full_model_audit_sha256"),
            "identical_frozen_fix_model_root": audit.get("sources", {}).get(
                "fix_model_audit_sha256"
            )
            == reference_audit.get("sources", {}).get("fix_model_audit_sha256"),
        }
        if not all(paired_invariants.values()):
            raise PreprocessingError(f"condition {name} is not exactly paired")
        modalities = audit.get("full_modalities")
        if not isinstance(modalities, list) or not modalities:
            raise PreprocessingError(f"condition {name} lacks a modality declaration")
        condition_results[name] = {
            "full_modalities": modalities,
            "execution_device": audit.get("execution_device"),
            "paired_invariants": paired_invariants,
            "storm_balanced": _paired_summary(
                reference_scores,
                _storm_metric_rows(candidate, "full"),
                replicates=bootstrap_replicates,
                seed=seed + offset,
            ),
        }
        source = confine(path, must_exist=True)
        condition_sources[name] = {
            "predictions_sha256": _sha256(source),
            "replay_audit_sha256": _sha256(audit_path),
        }
    reference_source = confine(reference_path, must_exist=True)
    return {
        "schema": INPUT_ABLATION_SCHEMA,
        "scope": "frozen_model_input_removal_sensitivity_not_causal_modality_attribution",
        "comparison_contract": {
            "model_weights": "identical_frozen_weights_across_conditions",
            "wind_and_pressure": "input_removal_only_with_fixed_model_weights",
            "ri_probability": (
                "input_removal_plus_condition_specific_validation_fold_recalibration"
            ),
            "retraining": False,
            "causal_modality_attribution": False,
        },
        "reference_system": "full_model_with_fix_geo_pmw_sar",
        "rows": len(reference),
        "storms": int(reference["storm_id"].nunique()),
        "folds": sorted(int(value) for value in reference["outer_fold"].unique()),
        "bootstrap_replicates": bootstrap_replicates,
        "conditions": condition_results,
        "sources": {
            "reference": {
                "predictions_sha256": _sha256(reference_source),
                "replay_audit_sha256": _sha256(reference_audit_path),
                "declared_modalities": reference_audit.get(
                    "full_modalities", ["fix", "geo", "pmw", "sar"]
                ),
            },
            "conditions": condition_sources,
        },
    }


def write_input_ablation_evaluation(
    diagnostics: dict[str, Any], output_dir: str | Path
) -> Path:
    """Publish immutable input-removal diagnostics."""
    if diagnostics.get("schema") != INPUT_ABLATION_SCHEMA:
        raise PreprocessingError("input-ablation evaluation schema is unsupported")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite input ablation {destination}")
    destination.mkdir(parents=True)
    path = destination / "diagnostics.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)
    return path


__all__ = [
    "INPUT_ABLATION_SCHEMA",
    "evaluate_input_ablation",
    "write_input_ablation_evaluation",
]
