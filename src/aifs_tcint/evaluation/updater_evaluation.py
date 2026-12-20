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
from ..updater.updater_replay import UPDATER_REPLAY_SCHEMA

UPDATER_EVALUATION_SCHEMA = "aifs_tcint.updater_evaluation_2023.v2"


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _storm_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Compute one set of errors per cyclone before resampling."""
    rows = []
    for storm_id, storm in frame.groupby("storm_id", sort=True):
        row: dict[str, Any] = {
            "storm_id": storm_id,
            "outer_fold": int(storm["outer_fold"].iloc[0]),
            "basin": "NA" if storm_id.startswith("AL") else "EP",
        }
        for system in ("baseline", "fix_only", "full"):
            row[f"wind_mae_{system}"] = float(
                np.mean(np.abs(storm[f"{system}_wind_kt"] - storm["observed_wind_kt"]))
            )
            row[f"pressure_mae_{system}"] = float(
                np.mean(
                    np.abs(storm[f"{system}_pressure_hpa"] - storm["observed_pressure_hpa"])
                )
            )
            ri = storm[storm["ri_label"].notna()]
            row[f"brier_{system}"] = float(
                np.mean((ri[f"{system}_ri_probability"] - ri["ri_label"]) ** 2)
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
    for metric in ("wind_mae", "pressure_mae", "brier", "ri_positive_wind_mae"):
        output[metric] = {
            system: float(scores[f"{metric}_{system}"].mean(skipna=True))
            for system in ("baseline", "fix_only", "full")
        }
        output[metric]["full_minus_fix_only"] = (
            output[metric]["full"] - output[metric]["fix_only"]
        )
    return output


def _paired_bootstrap(scores: pd.DataFrame, *, replicates: int, seed: int) -> dict[str, Any]:
    """Resample entire storms together across forecast systems."""
    if replicates < 1:
        raise PreprocessingError("bootstrap replicate count must be positive")
    rng = np.random.default_rng(seed)
    strata = [group.index.to_numpy() for _, group in scores.groupby(["outer_fold", "basin"])]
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
    return {
        metric: {
            "estimate_full_minus_fix_only": float(
                np.nanmean(scores[f"{metric}_full"] - scores[f"{metric}_fix_only"])
            ),
            "ci_95": [
                float(np.quantile(values[np.isfinite(values)], 0.025)),
                float(np.quantile(values[np.isfinite(values)], 0.975)),
            ],
            "replicates": replicates,
            "resampling_unit": "whole_storm_stratified_by_outer_fold_and_basin",
        }
        for metric, values in draws.items()
    }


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


def write_updater_evaluation(diagnostics: dict[str, Any], output_dir: str | Path) -> Path:
    """Publish immutable updater diagnostics."""
    if diagnostics.get("schema") != UPDATER_EVALUATION_SCHEMA:
        raise PreprocessingError("updater evaluation schema is unsupported")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite updater evaluation {destination}")
    destination.mkdir(parents=True)
    path = destination / "diagnostics.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(diagnostics, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)
    return path


__all__ = [
    "UPDATER_EVALUATION_SCHEMA",
    "evaluate_updater_replay",
    "write_updater_evaluation",
]
