"""Three-seed robustness summary for matched 2023 updater evaluations."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from ..data.preprocessing import PreprocessingError
from ..paths import confine
from .updater_evaluation import UPDATER_EVALUATION_SCHEMA

SEED_ROBUSTNESS_SCHEMA = "aifs_tcint.seed_robustness_2023.v1"
METRICS = ("wind_mae", "pressure_mae", "brier", "ri_positive_wind_mae")


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize_seed_robustness(evaluations: dict[str, str | Path]) -> dict[str, Any]:
    """Summarize exactly three prespecified seed evaluations without pooling test rows."""
    if len(evaluations) != 3:
        raise PreprocessingError("seed robustness requires exactly three evaluations")
    per_seed = {}
    sources = {}
    row_counts = set()
    storm_counts = set()
    for seed, path in sorted(evaluations.items()):
        source = confine(path, must_exist=True)
        diagnostics = json.loads(source.read_text())
        if diagnostics.get("schema") != UPDATER_EVALUATION_SCHEMA:
            raise PreprocessingError(f"seed {seed} evaluation schema is invalid")
        row_counts.add(int(diagnostics["rows"]))
        storm_counts.add(int(diagnostics["storms"]))
        metrics = {}
        for metric in METRICS:
            score = diagnostics["storm_balanced"][metric]
            bootstrap = diagnostics["paired_bootstrap"][metric]
            estimate = float(score["full_minus_fix_only"])
            ci = [float(value) for value in bootstrap["ci_95"]]
            metrics[metric] = {
                "fix_only": float(score["fix_only"]),
                "full": float(score["full"]),
                "full_minus_fix_only": estimate,
                "ci_95": ci,
                "resolved_improvement": ci[1] < 0.0,
                "resolved_degradation": ci[0] > 0.0,
                "bootstrap_replicates": int(bootstrap["replicates"]),
            }
        per_seed[seed] = metrics
        sources[seed] = {
            "evaluation_sha256": _sha256(source),
            "predictions_sha256": diagnostics["sources"]["predictions_sha256"],
            "replay_audit_sha256": diagnostics["sources"]["replay_audit_sha256"],
        }
    if len(row_counts) != 1 or len(storm_counts) != 1:
        raise PreprocessingError("seed evaluations use different sample populations")
    aggregate = {}
    for metric in METRICS:
        estimates = np.asarray(
            [per_seed[seed][metric]["full_minus_fix_only"] for seed in sorted(per_seed)],
            dtype=np.float64,
        )
        aggregate[metric] = {
            "mean_full_minus_fix_only": float(estimates.mean()),
            "sample_standard_deviation": float(estimates.std(ddof=1)),
            "minimum": float(estimates.min()),
            "maximum": float(estimates.max()),
            "all_seeds_improve": bool(np.all(estimates < 0.0)),
            "all_seeds_resolve_improvement": all(
                per_seed[seed][metric]["resolved_improvement"] for seed in per_seed
            ),
            "all_seeds_resolve_degradation": all(
                per_seed[seed][metric]["resolved_degradation"] for seed in per_seed
            ),
        }
    return {
        "schema": SEED_ROBUSTNESS_SCHEMA,
        "scope": "retrospective_2023_storm_disjoint_three_seed_robustness",
        "seeds": sorted(per_seed),
        "rows_per_seed": row_counts.pop(),
        "storms_per_seed": storm_counts.pop(),
        "per_seed": per_seed,
        "aggregate": aggregate,
        "inference_boundary": (
            "three_seed_mean_and_sample_standard_deviation_not_a_population_interval"
        ),
        "sources": sources,
    }


def write_seed_robustness(summary: dict[str, Any], output_dir: str | Path) -> Path:
    """Publish an immutable three-seed robustness artifact."""
    if summary.get("schema") != SEED_ROBUSTNESS_SCHEMA:
        raise PreprocessingError("seed robustness schema is unsupported")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite seed robustness {destination}")
    destination.mkdir(parents=True)
    path = destination / "diagnostics.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)
    return path


__all__ = [
    "SEED_ROBUSTNESS_SCHEMA",
    "summarize_seed_robustness",
    "write_seed_robustness",
]
