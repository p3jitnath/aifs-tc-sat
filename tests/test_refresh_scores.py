"""Guard the storm weights, coverage and sharpness diagnostics of the replay."""

import numpy as np
import pandas as pd
import pytest
import torch

from aifs_tcint.fields.refresh.dataset import Forecasts
from aifs_tcint.fields.refresh.features import Predictors
from aifs_tcint.fields.refresh.scores import gradients, paired, verify


def test_one_vote_per_storm_and_common_missing_rows():
    """Two forecasts for one cyclone must have the same mass as a single forecast."""
    frame = pd.DataFrame(dict(storm_id=["a", "b", "a", "missing"]))
    errors = np.array([[4, 2, 1], [8, 4, 5], [4, 2, 1], [np.nan] * 3])
    summary = paired(frame, errors)
    assert summary["storms"] == 2 and summary["forecasts"] == 3
    assert summary["raw"] == 6 and summary["held"] == 3 and summary["fresh"] == 3
    assert summary["fresh_vs_held"]["improved_storms"] == 1
    assert summary["fresh_vs_held"]["reduction_pct"] == 0
    np.testing.assert_allclose(summary["fresh_vs_held"]["ci95_pct"], [-25, 50])
    errors[3, 2] = 0
    with pytest.raises(ValueError, match="coverage"):
        paired(frame, errors)


def test_sharpness_is_separate_from_alignment_at_mask_boundary():
    """A sign reversal retains power while reversing the gradient direction."""
    frame = pd.DataFrame(dict(storm_id=["a", "a", "b"]))
    truth = torch.arange(48).float().reshape(3, 1, 4, 4)
    mask = torch.ones_like(truth, dtype=torch.bool)
    mask[:, :, 0] = False
    forecast = (-0.5 * truth).masked_fill(~mask, 1e8)
    measurement = gradients(frame, forecast, truth, mask)
    assert measurement["strength_ratio"] == pytest.approx(0.5)
    assert measurement["alignment"] == pytest.approx(-1)
    with pytest.raises(ValueError, match="gradient support"):
        gradients(frame, forecast, truth, mask & False)


def test_full_evaluation_keeps_missing_observations_and_all_fields():
    """Restrictions on matched cells apply equally to every method and RI sample."""
    torch.manual_seed(92)
    frame = pd.DataFrame(
        dict(
            storm_id=["a", "a", "a", "b", "c"],
            sample_id=list("ABCDE"),
            age=6,
            remaining=6,
            anchor_lead_hours=[12, 18, 24, 12, 18],
            issued="2023-07-01",
            ri_label=[1, 0, 1, 1, 0],
        )
    )
    coverage = pd.DataFrame(
        dict(fix=[1, 1, 0, 0, 1], source=["marine"] * 5, wind=False, infrared=True)
    )
    inputs = Predictors(torch.empty(0), (), 0, torch.empty(0), np.zeros((5, 2)), coverage)
    truth = torch.rand(5, 28, 32, 32)
    mask = torch.ones_like(truth[:, :1], dtype=torch.bool)
    mask[-1] = False
    raw = truth + 4
    forecasts = Forecasts(frame, raw, raw, inputs)
    fields = dict(
        raw=raw, held=truth + 2, fresh=truth + 1, fixes=truth + 1.5, satellite=truth + 1.3
    )
    scores, audit = verify(forecasts, fields, truth, mask, torch.ones(28))
    assert scores["full_grid"]["fresh_vs_held"]["reduction_pct"] == pytest.approx(75)
    assert scores["full_grid"]["forecasts"] == 4
    assert scores["rapid_intensification"]["full_grid"]["forecasts"] == 3
    assert scores["coverage"]["fix_and_satellite"] == 2
    assert scores["diagnostics"]["fixes"]["mse"] == pytest.approx(2.25)
    assert len(scores["variables"]) == 28
    assert np.isnan(audit["held"][-1]).all()
    np.testing.assert_array_equal(audit["sample_id"], frame.sample_id)
