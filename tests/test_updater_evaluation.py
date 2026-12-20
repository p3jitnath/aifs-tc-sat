"""Tests for storm-balanced matched updater evaluation."""

from __future__ import annotations

import pandas as pd

from aifs_tcint.evaluation.updater_evaluation import _paired_bootstrap, _storm_scores, _summary


def _frame() -> pd.DataFrame:
    """Prepare the frame fixture."""
    rows = []
    for storm, fold, observed, fix_error, full_error in (
        ("AL012023", 0, 50.0, 4.0, 2.0),
        ("EP012023", 1, 70.0, 6.0, 3.0),
    ):
        for ri_label in (0.0, 1.0):
            rows.append(
                {
                    "storm_id": storm,
                    "outer_fold": fold,
                    "observed_wind_kt": observed,
                    "observed_pressure_hpa": 980.0,
                    "ri_label": ri_label,
                    "baseline_wind_kt": observed + fix_error,
                    "fix_only_wind_kt": observed + fix_error,
                    "full_wind_kt": observed + full_error,
                    "baseline_pressure_hpa": 984.0,
                    "fix_only_pressure_hpa": 984.0,
                    "full_pressure_hpa": 982.0,
                    "baseline_ri_probability": 0.5,
                    "fix_only_ri_probability": 0.5,
                    "full_ri_probability": ri_label,
                }
            )
    return pd.DataFrame(rows)


def test_storm_balanced_summary_uses_equal_storm_weight():
    """Check storm balanced summary uses equal storm weight."""
    scores = _storm_scores(_frame())
    summary = _summary(scores)

    assert summary["wind_mae"]["fix_only"] == 5.0
    assert summary["wind_mae"]["full"] == 2.5
    assert summary["wind_mae"]["full_minus_fix_only"] == -2.5
    assert summary["brier"]["fix_only"] == 0.25
    assert summary["brier"]["full"] == 0.0


def test_whole_storm_bootstrap_preserves_paired_difference():
    """Check whole storm bootstrap preserves paired difference."""
    scores = _storm_scores(_frame())

    intervals = _paired_bootstrap(scores, replicates=100, seed=7)

    assert intervals["wind_mae"]["estimate_full_minus_fix_only"] == -2.5
    assert intervals["wind_mae"]["ci_95"] == [-2.5, -2.5]
    assert intervals["brier"]["ci_95"] == [-0.25, -0.25]
