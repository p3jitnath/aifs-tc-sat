"""Check storm pairing and interpolation on one common physical grid."""

import numpy as np
import pandas as pd
import pytest
import torch

from aifs_tcint.fields.refresh.common_grid import _errors, _paired, _triplets


def test_common_times_require_distinct_leads():
    """Keep input indices and reject duplicates even when a lead is missing."""
    frame = pd.DataFrame(
        dict(storm_id=list("aabab"), valid_time=[1] * 5, lead=[24, 12, 12, 18, 24])
    )
    assert _triplets(frame).index.tolist() == [1, 3, 0]
    with pytest.raises(ValueError, match="unique"):
        _triplets(pd.concat([frame, frame.iloc[:1]]))
    with pytest.raises(ValueError, match="complete"):
        _triplets(frame.iloc[:3])


def test_forecasts_move_to_analysis_coordinates():
    """Verify signs, shared cells and the treatment of a linear field on a shifted grid."""
    target = torch.arange(5.0).view(1, 1, 1, 5).expand(1, 1, 5, 5)
    offsets = torch.tensor([[0.0, 0.0], [1.0, 0.0], [-1.0, 0.0]])
    forecasts = target - offsets[:, 0, None, None, None]
    forecasts[1] += 2
    losses, coverage = _errors(forecasts, target, offsets, torch.tensor([2.0]))
    assert coverage == pytest.approx(0.6)
    np.testing.assert_allclose(losses, [[0, 1, 0]])
    with pytest.raises(ValueError, match="No common"):
        _errors(forecasts, target, offsets * 5, torch.tensor([2.0]))


def test_paired_lead_contrasts_share_resamples():
    """Preserve the dependence of gains within cyclones across all lead times."""
    means = pd.DataFrame(dict(held=[1.0, 2.0], fresh=[0.8, 1.8]))
    for lead in (12, 18, 24):
        means[f"held{lead}"] = means.held
        means[f"fresh{lead}"] = means.fresh
        means[f"raw{lead}"] = means.held * 1.2
    summary = _paired(means)
    assert summary["difference_24_minus_12_pp"]["ci95"] == [0, 0]
    assert summary["all_leads_pct"]["estimate"] == pytest.approx(100 * (1 - 2.6 / 3))
