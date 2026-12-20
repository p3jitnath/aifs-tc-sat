"""Matched fixed-checkpoint evaluation for pseudo-operational latency scenarios."""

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
from .input_ablation_evaluation import _paired_summary, _storm_metric_rows

LATENCY_EVALUATION_SCHEMA = "aifs_tcint.latency_evaluation_2023.v1"
CHECKPOINT_IDENTITY = [
    "task_id",
    "storm_id",
    "outer_fold",
    "anchor_issue_time",
    "as_of_time",
    "valid_time",
]


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_fixed_checkpoints(path: str | Path) -> tuple[pd.DataFrame, dict[str, Any], Path]:
    """Load fixed checkpoints."""
    source = confine(path, must_exist=True)
    audit_path = source.parent / "audit.json"
    audit = json.loads(audit_path.read_text())
    if audit.get("schema") != UPDATER_REPLAY_SCHEMA or audit.get(
        "predictions_sha256"
    ) != _sha256(source):
        raise PreprocessingError(f"invalid latency replay: {source}")
    frame = pd.read_csv(source)
    fixed = frame[frame["trigger"].str.contains("fixed_checkpoint")].copy()
    if not len(fixed) or fixed.duplicated(CHECKPOINT_IDENTITY).any():
        raise PreprocessingError(f"invalid fixed-checkpoint identities: {source}")
    fixed["checkpoint_hours"] = (
        pd.to_datetime(fixed["as_of_time"], utc=True, format="mixed")
        - pd.to_datetime(fixed["anchor_issue_time"], utc=True, format="mixed")
    ).dt.total_seconds() / 3600.0
    return fixed, audit, audit_path


def _common_rows(
    reference: pd.DataFrame, candidate: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, float]]:
    """Align forecasts on the keys shared by the latency scenarios."""
    reference_indexed = reference.set_index(CHECKPOINT_IDENTITY, verify_integrity=True)
    candidate_indexed = candidate.set_index(CHECKPOINT_IDENTITY, verify_integrity=True)
    common = reference_indexed.index.intersection(candidate_indexed.index, sort=False)
    reference_common = reference_indexed.loc[common].sort_index().reset_index()
    candidate_common = candidate_indexed.loc[common].sort_index().reset_index()
    invariants = {
        "all_reference_fixed_checkpoints_matched": len(common) == len(reference),
        "all_candidate_fixed_checkpoints_matched": len(common) == len(candidate),
        "identical_checkpoint_identities": reference_common[CHECKPOINT_IDENTITY].equals(
            candidate_common[CHECKPOINT_IDENTITY]
        ),
        "identical_observations": all(
            np.array_equal(
                reference_common[column].to_numpy(),
                candidate_common[column].to_numpy(),
                equal_nan=True,
            )
            for column in ("observed_wind_kt", "observed_pressure_hpa", "ri_label")
        ),
        "numerically_equivalent_fix_only_intensity_predictions": all(
            np.allclose(
                reference_common[column].to_numpy(),
                candidate_common[column].to_numpy(),
                rtol=0.0,
                atol=2e-5,
            )
            for column in ("fix_only_wind_kt", "fix_only_pressure_hpa")
        ),
    }
    if not all(invariants.values()):
        raise PreprocessingError("latency scenario fixed checkpoints are not exactly paired")
    numerical_diagnostics = {
        "absolute_tolerance": 2e-5,
        "max_abs_fix_only_wind_difference_kt": float(
            np.max(
                np.abs(
                    reference_common["fix_only_wind_kt"] - candidate_common["fix_only_wind_kt"]
                )
            )
        ),
        "max_abs_fix_only_pressure_difference_hpa": float(
            np.max(
                np.abs(
                    reference_common["fix_only_pressure_hpa"]
                    - candidate_common["fix_only_pressure_hpa"]
                )
            )
        ),
    }
    return reference_common, candidate_common, invariants, numerical_diagnostics


def evaluate_latency_scenarios(
    *,
    reference_path: str | Path,
    scenarios: dict[str, str | Path],
    bootstrap_replicates: int = 10_000,
    seed: int = 20260804,
) -> dict[str, Any]:
    """Compare latency scenarios with acquisition time on common fixed checkpoints."""
    if not scenarios:
        raise PreprocessingError("latency scenarios must be non-empty")
    reference, reference_audit, reference_audit_path = _load_fixed_checkpoints(reference_path)
    scenario_results = {}
    scenario_sources = {}
    for offset, (name, path) in enumerate(sorted(scenarios.items())):
        candidate, audit, audit_path = _load_fixed_checkpoints(path)
        reference_common, candidate_common, invariants, numerical_diagnostics = _common_rows(
            reference, candidate
        )
        same_models = {
            f"identical_{model}_model_root": audit.get("sources", {}).get(
                f"{model}_model_audit_sha256"
            )
            == reference_audit.get("sources", {}).get(f"{model}_model_audit_sha256")
            for model in ("fix", "full")
        }
        if not all(same_models.values()):
            raise PreprocessingError(f"latency scenario {name} uses different model roots")
        reference_scores = _storm_metric_rows(reference_common, "full")
        candidate_scores = _storm_metric_rows(candidate_common, "full")
        checkpoint_results = {}
        for checkpoint, reference_checkpoint in reference_common.groupby(
            "checkpoint_hours", sort=True
        ):
            candidate_checkpoint = candidate_common[
                candidate_common["checkpoint_hours"] == checkpoint
            ]
            checkpoint_results[str(float(checkpoint))] = {
                "rows": len(reference_checkpoint),
                "difference_from_acquisition_time": _paired_summary(
                    _storm_metric_rows(reference_checkpoint, "full"),
                    _storm_metric_rows(candidate_checkpoint, "full"),
                    replicates=bootstrap_replicates,
                    seed=seed + offset * 10 + int(checkpoint),
                ),
                "skill_relative_to_fix_only": _paired_summary(
                    _storm_metric_rows(candidate_checkpoint, "fix_only"),
                    _storm_metric_rows(candidate_checkpoint, "full"),
                    replicates=bootstrap_replicates,
                    seed=seed + offset * 10 + int(checkpoint) + 1000,
                ),
            }
        scenario_results[name] = {
            "fixed_checkpoint_rows": len(reference_common),
            "storms": int(reference_common["storm_id"].nunique()),
            "execution_device": audit.get("execution_device"),
            "paired_invariants": {**invariants, **same_models},
            "numerical_diagnostics": numerical_diagnostics,
            "difference_from_acquisition_time": _paired_summary(
                reference_scores,
                candidate_scores,
                replicates=bootstrap_replicates,
                seed=seed + offset,
            ),
            "skill_relative_to_fix_only": _paired_summary(
                _storm_metric_rows(candidate_common, "fix_only"),
                candidate_scores,
                replicates=bootstrap_replicates,
                seed=seed + offset + 1000,
            ),
            "by_checkpoint_hours": checkpoint_results,
        }
        source = confine(path, must_exist=True)
        scenario_sources[name] = {
            "predictions_sha256": _sha256(source),
            "replay_audit_sha256": _sha256(audit_path),
            "inference_episode_audit_sha256": audit.get("sources", {}).get(
                "episode_audit_sha256"
            ),
        }
    reference_source = confine(reference_path, must_exist=True)
    return {
        "schema": LATENCY_EVALUATION_SCHEMA,
        "scope": "pseudo_operational_latency_sensitivity_not_historical_dissemination",
        "comparison_contract": {
            "rows": "exact_common_fixed_checkpoint_forecasts",
            "model_weights": "identical_frozen_weights_across_scenarios",
            "wind_and_pressure": "latency_schedule_change_with_fixed_model_weights",
            "ri_probability": "latency_change_plus_scenario_specific_validation_calibration",
            "true_historical_dissemination_claim": False,
        },
        "bootstrap_replicates": bootstrap_replicates,
        "scenarios": scenario_results,
        "sources": {
            "reference": {
                "predictions_sha256": _sha256(reference_source),
                "replay_audit_sha256": _sha256(reference_audit_path),
            },
            "scenarios": scenario_sources,
        },
    }


def write_latency_evaluation(diagnostics: dict[str, Any], output_dir: str | Path) -> Path:
    """Publish immutable latency diagnostics."""
    if diagnostics.get("schema") != LATENCY_EVALUATION_SCHEMA:
        raise PreprocessingError("latency evaluation schema is unsupported")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite latency evaluation {destination}")
    destination.mkdir(parents=True)
    path = destination / "diagnostics.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)
    return path


__all__ = [
    "LATENCY_EVALUATION_SCHEMA",
    "evaluate_latency_scenarios",
    "write_latency_evaluation",
]
