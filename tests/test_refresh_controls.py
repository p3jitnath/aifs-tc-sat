"""Check the simple position baseline and paired training objectives."""

from dataclasses import asdict

import torch

from aifs_tcint.fields.refresh.controls import translate
from aifs_tcint.fields.refresh.loss_study import recipes


def test_common_fix_displacement():
    """Move every channel east and north in geographic coordinates."""
    data = torch.zeros(3, 28, 7, 7)
    data[:, :, 1, 3] = torch.arange(1, 29)
    data[0] = torch.randn_like(data[0])
    before = data.clone()
    shifted = translate(data, torch.tensor([[0.0, 0.0], [2, 1], [0, -0.5]]))
    torch.testing.assert_close(data, before, atol=0, rtol=0)
    torch.testing.assert_close(shifted[0], data[0], atol=0, rtol=0)
    torch.testing.assert_close(shifted[1, :, 2, 5], data[1, :, 1, 3])
    torch.testing.assert_close(shifted[2, :, 0, 3], data[2, :, 1, 3] * 0.5)
    torch.testing.assert_close(shifted[2, :, 1, 3], data[2, :, 1, 3] * 0.5)


def test_local_shift_tapers_towards_edges():
    """Keep the central displacement while preserving the far-field background."""
    ramp = torch.arange(33, dtype=torch.float32).expand(1, 2, 33, 33)
    delta = torch.tensor([[1.0, 0.0]])
    moved = translate(ramp, delta, local=True)
    torch.testing.assert_close(moved[0, 0, 16, 16], torch.tensor(15.0))
    assert 15.9 < moved[0, 0, 0, 16] < 16


def test_rank_and_reconstruction_controls():
    """Isolate the peak penalty from the loss on wavelet coefficients."""
    trials = recipes(343)
    assert len(trials) == 7
    for recipe in trials:
        common = asdict(recipe)
        for key in ("tail", "objective", "detail", "auxiliary"):
            common.pop(key)
        assert asdict(trials[0]).items() >= common.items()
    assert trials[5].objective == "mse" and trials[5].tail == trials[4].tail > 0
    assert trials[4].objective == trials[3].objective == "wavelet"
    assert trials[6].auxiliary > 0 and not any(t.auxiliary for t in trials[:6])
