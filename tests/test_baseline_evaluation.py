"""Tests for frozen 2023 baseline diagnostics."""

from __future__ import annotations

from pathlib import Path

import pytest

from aifs_tcint.baseline.baseline_evaluation import build_baseline_diagnostics


@pytest.mark.skipif(
    not Path("outputs/baseline-models/2023-unified-oof-v1").is_dir(),
    reason="requires the unified 2023 baseline predictions",
)
def test_real_oof_diagnostics_reconcile_and_expose_lead_and_basin_behavior():
    """Check real OOF diagnostics reconcile and expose lead and basin behavior."""
    diagnostics = build_baseline_diagnostics(
        prediction_path="outputs/baseline-models/2023-unified-oof-v1/predictions.csv",
        fold_protocol_path="outputs/splits/2023-unified-v1/protocol.json",
    )

    assert diagnostics["all_leads"]["samples"] == 1_154
    assert diagnostics["all_leads"]["storms"] == 30
    assert set(diagnostics["by_lead_hours"]) == {"0.0", "6.0", "12.0", "18.0", "24.0"}
    assert set(diagnostics["by_basin"]) == {"EP", "NA"}
    selected = diagnostics["lead_6_to_24_hours"]
    assert selected["samples"] == 932
    assert (
        selected["wind"]["blend"]["storm_balanced_mae"]
        < selected["wind"]["raw_aifs"]["storm_balanced_mae"]
    )
    assert (
        selected["pressure"]["blend"]["storm_balanced_mae"]
        < selected["pressure"]["raw_aifs"]["storm_balanced_mae"]
    )
    for basin in diagnostics["by_basin"].values():
        assert (
            basin["wind"]["blend"]["storm_balanced_mae"]
            < basin["wind"]["raw_aifs"]["storm_balanced_mae"]
        )
