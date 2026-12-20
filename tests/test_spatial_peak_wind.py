"""Check the optional local adjustment of a smoothed maximum wind."""

import numpy as np
import pytest
import torch

from aifs_tcint.fields.spatial.peak_wind import _measure, restore_peak


def test_peak_projection_is_local_and_preserves_direction():
    """Add a smooth increment around one maximum without moving or rotating the wind."""
    field = torch.ones(3, 2, 9, 9)
    field[:, 0, 4, 4] = 3
    field[:, 1, 4, 4] = 4
    field[:, :, 3, 4] = 0
    revised = restore_peak(field, torch.tensor([8.0, 4.0, 5.0]))
    torch.testing.assert_close(revised[1:], field[1:])
    torch.testing.assert_close(revised[0, :, 4, 4], torch.tensor([4.8, 6.4]))
    assert not revised[0, :, 3, 4].any()
    assert revised[0, 0, 5, 4] > revised[0, 0, 6, 4] > revised[0, 0, 0, 0]
    assert revised[0, 0, 5, 4] == pytest.approx(1 + 3 * np.exp(-0.5) / np.sqrt(2))
    assert field[0, 0, 4, 4] == 3
    torch.testing.assert_close(field[:, 0] * revised[:, 1], field[:, 1] * revised[:, 0])


def test_peak_wind_score_masks_both_maxima_and_vector_errors():
    """Retain component errors and avoid scoring unsupported grid points."""
    field = torch.tensor([[[[3.0, 99.0]], [[4.0, 99.0]]]]).repeat(2, 1, 1, 1)
    analysis = torch.zeros_like(field)
    analysis[0, 0, 0, 0] = 1
    mask = torch.tensor([[[True, False]], [[False, False]]])
    score = _measure(field, analysis, mask)
    assert score[0].tolist() == [4.0, 4.0, 16.0]
    assert score[1].isnan().all()
