"""Check structural losses on partial verification footprints and physical fields."""

import pytest
import torch

from aifs_tcint.fields.refresh.losses import (
    FieldLoss,
    _adjustment,
    _haar,
    extremes,
    gradient_penalty,
    wavelet_penalty,
)
from aifs_tcint.fields.spatial.replay import physical_grid


@pytest.mark.parametrize("objective", ["mse", "gradient", "wavelet", "cosine"])
def test_masked_loss_and_gradients(objective):
    """Block missing labels and gradients even when an entire stamp is absent."""
    scales = torch.linspace(0.5, 3, 28)
    loss = FieldLoss(scales, objective, 0.4, 0.03, side=16)
    truth = torch.ones(3, 28, 16, 16)
    fields = truth.clone()
    mask = torch.ones(3, 1, 16, 16, dtype=torch.bool)
    mask[0, :, :, 10:] = False
    mask[1] = False
    fields[2, :, :, ::2] += 0.4
    fields.masked_fill_(~mask, 123).requires_grad_()
    truth.masked_fill_(~mask, torch.nan)
    values = loss(fields, truth, mask)
    assert values[:2].abs().max().item() < 1e-7
    assert values[2] > 0
    values.sum().backward()
    assert torch.isfinite(fields.grad).all()
    assert fields.grad.masked_select(~mask).count_nonzero() == 0
    assert fields.grad[2].abs().max() > 0


def test_adjusted_mse_identity():
    """Recover amplitude error plus doubled maximum energy times incoherence."""
    a = torch.tensor([3.0, 2.0, 4.0], dtype=torch.float64)
    b = torch.tensor([2.0, 2.0, 3.0], dtype=torch.float64)
    rho = torch.tensor([-0.4, 0.0, 1.0], dtype=torch.float64)
    product = a * b * rho
    mse = a.square() + b.square() - 2 * product
    adjusted = mse + _adjustment(a.square(), b.square(), product)
    expected = (a - b).square() + 2 * torch.maximum(a, b).square() * (1 - rho)
    torch.testing.assert_close(adjusted, expected, rtol=1e-6, atol=1e-6)


def test_haar_energy_and_misalignment():
    """Preserve energy and penalise a prediction that lost alternating structure."""
    target = torch.ones(1, 1, 8, 8)
    target[..., ::2] *= -1
    mean, detail = _haar(target)
    energy = mean.square().sum() + detail.square().sum()
    torch.testing.assert_close(4 * energy, target.square().sum())
    mask = torch.ones_like(target, dtype=torch.bool)
    assert wavelet_penalty(target, target, mask).abs().max() == 0
    assert wavelet_penalty(torch.zeros_like(target), target, mask).min() > 1
    mask[:, :, :, ::2] = False
    assert wavelet_penalty(torch.zeros_like(target), target, mask).max() == 0
    assert gradient_penalty(torch.zeros_like(target), target, mask).max() == 0


def test_order_statistics_share_the_analysis_mask():
    """Verify wind units and pressure sign using three pixels, one unverified."""
    fields = torch.zeros(1, 28, 1, 3)
    fields[0, 20] = torch.tensor([3, 1, 60])
    fields[0, 21] = torch.tensor([4, 0, 12])
    fields[0, 22] = torch.tensor([95000, 101300, 80000])
    mask = torch.tensor([[[[True, True, False]]]])
    expected = torch.tensor([[[5.0, 1.0, 0.0], [-950.0, -1013.0, 0.0]]])
    torch.testing.assert_close(extremes(fields, mask, 3), expected)


def test_physical_projection_backpropagates():
    """Retain gradients where corrections are admissible under moisture constraints."""
    raw = torch.ones(1, 28, 2, 2)
    delta = torch.zeros_like(raw)
    delta[:, 4] = -2
    delta[:, 25] = 2
    delta.requires_grad_()
    output = physical_grid(raw, delta, torch.ones_like(raw))
    assert output[:, 4].max() == 0
    assert torch.equal(output[:, 24], output[:, 25])
    output.sum().backward()
    assert delta.grad[:, 4].count_nonzero() == 0
    assert delta.grad[:, 25].count_nonzero() == 0
    assert delta.grad[:, 24].min() == 2
    assert delta.grad[:, 0].min() == 1


@pytest.mark.parametrize(
    "options", [dict(detail=-0.2), dict(tail=-1), dict(objective="invalid")]
)
def test_invalid_loss(options):
    """Reject nonsensical loss specifications before training."""
    with pytest.raises(ValueError):
        FieldLoss(torch.ones(28), **options)
