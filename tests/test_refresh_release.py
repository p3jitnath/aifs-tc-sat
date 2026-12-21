"""Verify the published field comparisons with and without local archives."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from aifs_tcint.fields.field_archive import digest
from aifs_tcint.fields.field_data import OUTPUTS
from aifs_tcint.fields.refresh.loss_study import recipes
from aifs_tcint.fields.refresh.reference import OUT
from aifs_tcint.fields.refresh.summary import summary

PUBLISHED = json.loads(Path("reports/refresh-scores.json").read_text())


def test_same_model_and_forecast_population():
    """Tie the report to the pre-evaluation freeze and earlier matched sample."""
    path = Path("configs/refresh_adapter.json")
    assert digest(path) == PUBLISHED["freeze_sha256"]
    assert json.loads(path.read_text())["ensemble"]["training"] == PUBLISHED["training"]
    prior = json.loads(Path("reports/observation-updates.json").read_text())
    sample = prior["test"]["full_grid"]["all"]
    for clock in PUBLISHED["test"].values():
        grid = clock["full_grid"]
        assert grid["forecasts"] == sample["forecasts"] == 1974
        assert grid["storms"] == sample["all_fields"]["storms"] == 50
        assert grid["raw"] == sample["all_fields"]["raw"]
        assert grid["forecasts"] == sum(r["forecasts"] for r in clock["lead_hours"].values())
        assert grid["forecasts"] == sum(r["forecasts"] for r in clock["by_year"].values())
        assert clock["equal_valid_times"]["valid_times"] == 733
    lag = PUBLISHED["sensitivity"]["latency"]
    assert lag["freeze_sha256"] == PUBLISHED["freeze_sha256"]
    for key in ["raw", "held", "storms", "forecasts"]:
        assert lag["full_grid"][key] == PUBLISHED["test"]["scheduled"]["full_grid"][key]


@pytest.mark.parametrize("name", ["archived", "scheduled"])
def test_published_reductions_and_event_counts(name):
    """Reconstruct the headline metrics from the field scores and event counts."""
    record = PUBLISHED["test"][name]
    variables = record["variables"]
    assert tuple(variables) == tuple(OUTPUTS)
    assert all(v["max_abs_change"] > 0 for v in variables.values())
    metric = record["full_grid"]
    for arm in ("raw", "held", "fresh"):
        assert np.mean([v[arm] for v in variables.values()]) == pytest.approx(metric[arm])
    for ref in ("raw", "held"):
        delta = metric["fresh_vs_" + ref]
        reduction = 100 * (1 - metric["fresh"] / metric[ref])
        assert reduction == pytest.approx(delta["reduction_pct"])
        lo, hi = delta["ci95_pct"]
        assert lo < reduction < hi
    risk = record["ri_probability"]
    subset = record["rapid_intensification"]["full_grid"]
    assert risk["positives"] == subset["forecasts"] == 215
    assert risk["positive_storms"] == subset["storms"] == 21
    for arm in ("held", "fresh"):
        assert risk[arm]["hits"] + risk[arm]["misses"] == risk["positives"]
    for metric in ("ap", "brier"):
        assert risk[metric + "_change"]["difference"] == pytest.approx(
            risk["fresh"][metric] - risk["held"][metric]
        )


def test_alternative_controls():
    """Keep the alternative baselines on the same forecasts with independent selection."""
    controls = PUBLISHED["controls"]
    target = PUBLISHED["test"]["scheduled"]["full_grid"]
    assert controls["freeze_sha256"] == PUBLISHED["freeze_sha256"]
    groups = controls["centre_separation"].values()
    assert sum(g["forecasts"] for g in groups) == target["forecasts"]
    for name, grid in controls["calibration"].items():
        chosen = min(grid, key=lambda row: row["mse"])
        assert chosen["fraction"] == controls["fractions"][name]
        assert controls[name]["fresh"] == target["fresh"]
        assert controls[name]["raw"] == target["raw"]
    assert controls["best_track"]["wind_mae_kt"]["forecasts"] == 2507
    final = controls["restoration"]["fresh"]
    assert final["mse"] == pytest.approx(target["fresh"])
    matched = PUBLISHED["test"]["scheduled"]
    assert final["strength_ratio"] == matched["gradients"]["fresh"]["strength_ratio"]
    assert final["ri_peak_wind_mae_ms"] == pytest.approx(
        matched["rapid_intensification"]["peak_wind_mae_ms"]["fresh"]
    )


def test_same_forecasts_and_seeds_across_losses():
    """Check that all published loss contrasts use the specified matched conditions."""
    trials = PUBLISHED["loss_comparison_2023"]
    plan = [asdict(r) for seed in (101, 156, 403) for r in recipes(seed)]
    assert [t["recipe"] for t in trials] == plan
    for entry in trials:
        values = entry["metrics"]
        assert (
            values["matched"] == PUBLISHED["calibration"]["scheduled"]["coverage"]["matched"]
        )
        assert values["fresh_vs_held_pct"] == pytest.approx(
            100 * (1 - values["mse"] / values["held_mse"])
        )


def test_local_replay_matches_release():
    """Recompute the public score record if the complete release is available."""
    if not all(
        (OUT / "replay/test" / name).exists()
        for name in ("latency.json", "motion-winds.json", "controls.json")
    ):
        pytest.skip("Requires the local frozen forecast replay")
    assert summary() == PUBLISHED
