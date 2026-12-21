"""Test estimate-only rank constraints at forecast and verification time."""

import pytest
import torch

from aifs_tcint.fields.refresh.ranks import fit_ranks, rank_targets, restore


def test_unobserved_pixels_cannot_change_fitted_extrema():
    """Censor the unverified analysis boundary before selecting the top ranks."""
    torch.manual_seed(87)
    raw = torch.randn(6, 28, 32, 32)
    initial = torch.randn(6, 26)
    mask = torch.ones_like(raw[:, :1], dtype=torch.bool)
    mask[:, :, :3] = False
    mask[1] = False
    truth = raw.clone()
    truth[0, 20:22] *= 2
    truth[2, 22] -= 200
    a = fit_ranks(raw, initial, truth, mask)
    b = fit_ranks(raw, initial, truth.masked_fill(~mask, torch.nan), mask)
    torch.testing.assert_close(a, b)
    expected = rank_targets(raw, initial, a)
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(expected[:1], rank_targets(raw[:1], initial[:1], a))
    with pytest.raises(ValueError, match="support"):
        fit_ranks(raw, initial, truth, torch.zeros_like(mask))


def test_rank_adjustment_corrects_both_signs_and_preserves_direction():
    """Deepen a low and increase wind without changing calm or upper-level cells."""
    fields = torch.zeros(2, 28, 32, 32)
    fields[:, 22] = 100000
    fields[:, 22, 2, :8] = 98000
    fields[:, 20, 1, :8] = 3
    fields[:, 21, 1, :8] = -4
    original = fields.clone()
    updated = restore(fields, torch.tensor([[7, -978], [3, -982]]))
    torch.testing.assert_close(fields, original)
    torch.testing.assert_close(updated[:, :20], fields[:, :20])
    torch.testing.assert_close(updated[:, 23:], fields[:, 23:])
    torch.testing.assert_close(updated[:, 20:22, 0, 0], torch.zeros(2, 2))
    expected = torch.tensor([[4.2, -5.6], [1.8, -2.4]])
    torch.testing.assert_close(updated[:, 20:22, 1, 0], expected)
    torch.testing.assert_close(updated[:, 22, 2, 0], torch.tensor([97880.0, 98120.0]))
    assert (updated[:, 22, 10, 10] - 100000).abs().max() < 0.1
