"""Matched correction scores and whole-storm uncertainty for exploratory replay."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..data.preprocessing import PreprocessingError
from ..paths import confine
from .correction_features import _sha256
from .correction_models import GATE_METRICS, score_correction

SYSTEMS = ("blend", "fix_only", "full")
VARIABLES = ("wind_kt", "pressure_hpa", "ri_probability")


def paired_correction_intervals(
    storm_scores: pd.DataFrame, *, replicates: int = 10_000
) -> dict[str, Any]:
    """Resample whole storms within year/basin strata using seed 42.

    Parameters
    ----------
    storm_scores
        One row per storm with season, basin, and metric/system columns. RMSE
        inputs are named ``wind_mse_*`` and ``pressure_mse_*``. Biases are signed;
        absolute values are applied after averaging each bootstrap draw.
    replicates
        Number of paired, stratified resamples of the original storm cohort.

    Returns
    -------
    dict
        Absolute and relative error-reduction intervals for all eight metrics,
        and the fraction of resamples passing every 5% gate simultaneously.
        These are conditional on the selected recipe, not selection-adjusted.

    Raises
    ------
    PreprocessingError
        If the storm table is empty, duplicated, or the replicate count invalid.
    """
    if not len(storm_scores) or storm_scores["storm_id"].duplicated().any() or replicates < 1:
        raise PreprocessingError("paired correction uncertainty requires unique storms")
    scores = storm_scores.reset_index(drop=True)
    rng = np.random.default_rng(42)
    indices = np.concatenate(
        [
            rng.choice(group.index.to_numpy(), size=(replicates, len(group)), replace=True)
            for _, group in scores.groupby(["season", "basin"], sort=True)
        ],
        axis=1,
    )
    output = {}
    for system, reference in (("full", "blend"), ("fix_only", "blend"), ("full", "fix_only")):
        metrics, all_pass, all_defined = (
            {},
            np.ones(replicates, bool),
            np.ones(replicates, bool),
        )
        for metric in GATE_METRICS:
            column = metric.replace("rmse", "mse")
            draws = []
            for method in (reference, system):
                sampled = scores[f"{column}_{method}"].to_numpy(dtype=float)[indices]
                available = np.isfinite(sampled)
                counts = available.sum(axis=1)
                means = np.full(replicates, np.nan)
                np.divide(
                    np.where(available, sampled, 0.0).sum(axis=1),
                    counts,
                    out=means,
                    where=counts > 0,
                )
                draws.append(np.sqrt(means) if metric.endswith("rmse") else np.abs(means))
            baseline, candidate = draws
            defined = np.isfinite(baseline) & np.isfinite(candidate) & (baseline > 1e-8)
            reduction = baseline - candidate
            relative = np.full(replicates, np.nan)
            np.divide(100.0 * reduction, baseline, out=relative, where=defined)
            finite = np.isfinite(reduction)
            metrics[metric] = {
                "absolute_error_reduction_ci95": np.quantile(
                    reduction[finite], [0.025, 0.975]
                ).tolist()
                if finite.any()
                else None,
                "relative_improvement_pct_ci95": np.quantile(
                    relative[defined], [0.025, 0.975]
                ).tolist()
                if defined.any()
                else None,
                "finite_relative_replicates": int(defined.sum()),
                "fraction_at_least_5pct": float(np.mean(relative[defined] >= 5.0))
                if defined.any()
                else None,
            }
            all_pass &= defined & (relative >= 5.0)
            all_defined &= defined
        output[f"{system}_vs_{reference}"] = {
            "metrics": metrics,
            "joint_gate_fraction": float(all_pass.sum() / all_defined.sum())
            if all_defined.any()
            else None,
            "joint_finite_replicates": int(all_defined.sum()),
        }
    return {
        "replicates": replicates,
        "seed": 42,
        "resampling_unit": "whole storm, stratified by season and basin",
        "conditional_on_validation_selected_recipe": True,
        "comparisons_are_exploratory": True,
        "bias_rule": (
            "absolute signed-mean bias after resampling, not mean absolute storm bias"
        ),
        "comparisons": output,
    }


def _scores(frame: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Apply the common storm-balanced scorer to exactly the same query rows."""
    targets = frame[["target_wind_kt", "target_pressure_hpa", "ri_label"]].to_numpy(
        dtype=float
    )
    storms = frame["storm_id"].to_numpy()
    return {
        system: score_correction(
            storms,
            targets,
            frame[[f"{system}_{variable}" for variable in VARIABLES]].to_numpy(),
        )
        for system in SYSTEMS
    }


def evaluate_correction_replay(
    *, replay_dir: str | Path, output_dir: str | Path, bootstrap_replicates: int = 10_000
) -> dict[str, Any]:
    """Report every gate, storm-paired interval, subgroup, and matched revision.

    Parameters
    ----------
    replay_dir
        Completed exploratory 2024–2025 frozen-recipe replay.
    output_dir
        New directory for accuracy, storm scores, subgroup tables, and report.
    bootstrap_replicates
        Whole-storm bootstrap count; all resampling uses seed 42.

    Returns
    -------
    dict
        Point gates, uncertainty, refinement comparisons, and provenance.

    Raises
    ------
    PreprocessingError
        If replay hashes, roles, query identities, or matched targets disagree.
    """
    root = confine(replay_dir, must_exist=True)
    replay_audit = json.loads((root / "audit.json").read_text())
    prediction_path = root / "predictions.csv"
    if (
        replay_audit["schema"] != "aifs_tcint.correction_recipe_replay.v1"
        or replay_audit["role"] != "test"
        or not replay_audit["evaluation_is_exploratory"]
        or replay_audit["models_or_weights_fitted_during_replay"]
        or _sha256(prediction_path) != replay_audit["artifacts"]["predictions.csv"]
    ):
        raise PreprocessingError("correction evaluation requires intact exploratory replay")
    frame = pd.read_csv(prediction_path, keep_default_na=False)
    if (
        set(frame["storm_temporal_role"]) != {"test"}
        or frame.duplicated(["snapshot_id", "sample_id"]).any()
    ):
        raise PreprocessingError("correction evaluation has mixed roles or duplicated queries")
    frame["ri_label"] = pd.to_numeric(frame["ri_label"], errors="coerce")
    frame["season"] = frame["storm_id"].str[-4:].astype(int)
    frame["basin"] = np.where(frame["storm_id"].str.startswith("AL"), "NA", "EP")
    frame["issue_age_hours"] = frame["anchor_lead_hours"] - frame["lead_from_as_of_hours"]
    frame["revision"] = np.where(frame["issue_age_hours"] > 1e-6, "revised", "initial")
    frame["effective_lead_bin"] = pd.cut(
        frame["lead_from_as_of_hours"], bins=[0, 12, 18, 24], labels=["0-12", "12-18", "18-24"]
    )
    overall = _scores(frame)
    for system in SYSTEMS:
        for metric in GATE_METRICS:
            if not np.isclose(
                overall[system][metric],
                replay_audit["diagnostics"][system]["scores"][metric],
                rtol=0,
                atol=1e-10,
            ):
                raise PreprocessingError("correction report does not reproduce replay scores")
    rows = []
    for storm_id, group in frame.groupby("storm_id", sort=True):
        row = {
            "storm_id": storm_id,
            "season": int(storm_id[-4:]),
            "basin": group["basin"].iloc[0],
        }
        for system, scores in _scores(group).items():
            for metric in GATE_METRICS:
                value = scores[metric]
                row[f"{metric.replace('rmse', 'mse')}_{system}"] = (
                    value**2 if metric.endswith("rmse") else value
                )
        rows.append(row)
    storm_scores = pd.DataFrame(rows)
    intervals = paired_correction_intervals(storm_scores, replicates=bootstrap_replicates)
    breakdowns = []
    for field in ("season", "basin", "effective_lead_bin", "revision"):
        for name, group in frame.groupby(field, observed=True, sort=True):
            for system, scores in _scores(group).items():
                breakdowns.append(
                    {"grouping": field, "group": str(name), "system": system, **scores}
                )
    initial = frame[frame["revision"] == "initial"].set_index("sample_id")
    latest = (
        frame.sort_values("as_of_time")
        .drop_duplicates("sample_id", keep="last")
        .set_index("sample_id")
    )
    common = sorted(
        set(initial.index) & set(latest.loc[latest["revision"] == "revised"].index)
    )
    refinement = {"common_samples": len(common), "initial": None, "latest": None}
    if common:
        early, late = initial.loc[common], latest.loc[common]
        identity = [
            "storm_id",
            "valid_time",
            "target_wind_kt",
            "target_pressure_hpa",
            "ri_label",
        ]
        if not early[identity].equals(late[identity]):
            raise PreprocessingError("initial/revised forecasts do not share exact targets")
        refinement.update(
            {
                "initial": _scores(early),
                "latest": _scores(late),
                "interpretation": (
                    "same valid times and storms; later issuance has shorter effective lead"
                ),
            }
        )
    accuracy = []
    for metric in GATE_METRICS:
        reference = abs(overall["blend"][metric])
        for system in ("fix_only", "full"):
            value = overall[system][metric]
            improvement = 100.0 * (1.0 - abs(value) / reference)
            interval = intervals["comparisons"][f"{system}_vs_blend"]["metrics"][metric]
            accuracy.append(
                {
                    "metric": metric,
                    "system": system,
                    "blend": overall["blend"][metric],
                    "correction": value,
                    "improvement_pct": improvement,
                    "at_least_5pct": abs(value) <= 0.95 * reference,
                    "improvement_ci95_lower": interval["relative_improvement_pct_ci95"][0],
                    "improvement_ci95_upper": interval["relative_improvement_pct_ci95"][1],
                }
            )
    destination = confine(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(accuracy).to_csv(destination / "accuracy.csv", index=False)
    storm_scores.to_csv(destination / "storm-scores.csv", index=False)
    pd.DataFrame(breakdowns).to_csv(destination / "breakdowns.csv", index=False)
    (destination / "paired-intervals.json").write_text(json.dumps(intervals, indent=2) + "\n")
    (destination / "matched-refinement.json").write_text(
        json.dumps(refinement, indent=2) + "\n"
    )
    lines = [
        "# Exploratory frozen-correction evaluation",
        "",
        "Fitted on 2016–2022; selected on 2023. The 2024–2025 evaluation is exploratory "
        "because these years were inspected previously. No fitting occurs during replay. "
        "Bias gains use absolute signed-mean bias. RI Brier compares with fit-only "
        "climatology accompanying the deterministic blend.",
        "",
        "| Metric | Blend | Full correction | Improvement | Paired 95% interval |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in accuracy:
        if row["system"] == "full":
            lines.append(
                f"| {row['metric']} | {row['blend']:.6f} | {row['correction']:.6f} | "
                f"{row['improvement_pct']:.2f}% | [{row['improvement_ci95_lower']:.2f}, "
                f"{row['improvement_ci95_upper']:.2f}]% |"
            )
    lines.extend(
        [
            "",
            "Intervals resample whole storms within year and basin. They condition on the "
            "chosen recipe and do not account for validation selection. Small reference "
            "biases can make relative bias intervals unstable. All point gates and the "
            "no-satellite control are retained in accuracy.csv; breakdowns and matched "
            "initial/revised cases are supplied separately.",
            "",
        ]
    )
    (destination / "RESULTS.md").write_text("\n".join(lines))
    audit = {
        "schema": "aifs_tcint.correction_evaluation.v1",
        "evaluation_is_exploratory": True,
        "scores": overall,
        "all_eight_point_gates_pass": all(
            row["at_least_5pct"] for row in accuracy if row["system"] == "full"
        ),
        "paired_intervals": intervals,
        "matched_revision_samples": len(common),
        "sources": {
            str(path): _sha256(path)
            for path in (
                root / "audit.json",
                prediction_path,
                Path(__file__),
                Path(__file__).with_name("correction_models.py"),
            )
        },
        "artifacts": {
            name: _sha256(destination / name)
            for name in (
                "accuracy.csv",
                "storm-scores.csv",
                "breakdowns.csv",
                "paired-intervals.json",
                "matched-refinement.json",
                "RESULTS.md",
            )
        },
    }
    (destination / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(destination),
                "all_eight_point_gates_pass": audit["all_eight_point_gates_pass"],
                "scores": overall,
            }
        ),
        flush=True,
    )
    return audit
