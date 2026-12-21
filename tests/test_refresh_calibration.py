"""Validate held-out response calibration and preservation of spatial structure."""

import numpy as np
import pandas as pd
import pytest
import torch

from aifs_tcint.fields.refresh.calibration import (
    calibrate,
    detail_gains,
    response,
    restore_detail,
)


def _calibration():
    """Construct balanced orthogonal observation effects with known coefficients."""
    torch.manual_seed(73)
    n = 9
    frame = pd.DataFrame(
        dict(
            storm_id=list("AAABBBCCC"),
            storm_temporal_role="calibration",
            anchor_lead_hours=[12, 18, 24] * 3,
        )
    )
    base = torch.randn(n, 28, 32, 32)
    terms = torch.randn(n, 28, 2, 32, 32)
    mask = torch.ones(n, 1, 32, 32, dtype=torch.bool)
    mask[:, :, :2] = False
    truth = base + 0.8 * terms[:, :, 0] + 1.3 * terms[:, :, 1]
    return frame, base, terms, truth, mask, torch.ones(1, 28, 1, 1)


def test_known_responses_and_excluded_analysis_cells():
    """Recover fixed gains without depending on the masked verification boundary."""
    frame, base, terms, truth, mask, scale = _calibration()
    fit = calibrate(frame, base, terms, truth, mask, scale)
    masked = truth.masked_fill(~mask, torch.nan)
    other = calibrate(frame, base, terms, masked, mask, scale)
    assert fit == other
    assert min(fit["leave_one_storm_out_pct"].values()) > 99.8
    delta = response(frame, terms, fit)
    assert (truth - base - delta).square().mean() < 0.002
    assert not response(frame, terms * 0, fit).count_nonzero()


def test_hold_out_an_entire_cyclone_at_once():
    """A response present only on one storm cannot be recovered in its own fold."""
    frame, base, terms, truth, mask, scale = _calibration()
    terms[3:] = 0
    truth = base + terms[:, :, 0]
    fit = calibrate(frame, base, terms, truth, mask, scale)
    np.testing.assert_allclose(list(fit["leave_one_storm_out_pct"].values()), 0, atol=1e-5)


def test_sharpness_keeps_means_and_vector_scaling():
    """Restore short waves with the same gain in both wind components."""
    frame, base, _, _, mask, scale = _calibration()
    fields = base + 4
    target = fields * 1.5
    gains = detail_gains(frame, fields, target, mask, scale)
    np.testing.assert_allclose(gains[0], gains[1])
    assert np.max(gains) <= 0.151
    assert not np.asarray(gains)[:, 0].any()
    sharper = restore_detail(fields, scale, gains)
    torch.testing.assert_close(fields.mean((-1, -2)), sharper.mean((-1, -2)))
    assert sharper.diff(dim=3).square().mean() > fields.diff(dim=3).square().mean()
    torch.testing.assert_close(restore_detail(fields, scale, np.zeros_like(gains)), fields)
    constant = torch.full_like(base, 7)
    torch.testing.assert_close(restore_detail(constant, scale, gains), constant)


def test_unknown_leads_and_wrong_years_are_rejected():
    """Fail closed when calibration mixes fitting and held-out forecasts."""
    frame, base, terms, truth, mask, scale = _calibration()
    frame.loc[0, "storm_temporal_role"] = "test"
    with pytest.raises(ValueError, match="calibration"):
        calibrate(frame, base, terms, truth, mask, scale)
    with pytest.raises(ValueError, match="calibration"):
        detail_gains(frame, base, truth, mask, scale)
    frame["storm_temporal_role"] = "calibration"
    with pytest.raises(ValueError, match="lead"):
        calibrate(frame.assign(anchor_lead_hours=6), base, terms, truth, mask, scale)
    with pytest.raises(ValueError, match="support"):
        calibrate(frame, base, terms, truth, mask & False, scale)


def test_response_at_two_spatial_scales():
    """Preserve a unit response while allowing the finer features to vary separately."""
    frame, _, terms, _, _, _ = _calibration()
    gains = dict(method="shared", width=7, gains=[[1, 0, 1, 0]])
    torch.testing.assert_close(response(frame, terms, gains), terms[:, :, 0])
    gains["gains"] = [[0, 0, 1, 0]]
    assert not response(frame, torch.ones_like(terms), gains).count_nonzero()
    assert not response(frame, terms * 0, gains).count_nonzero()
    with pytest.raises(ValueError, match="odd"):
        response(frame, terms, dict(gains, width=4))
