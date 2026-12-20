"""Checks of physical increments, differentiable transport and RI diagnostics."""

import numpy as np
import torch

from aifs_tcint.field_model import FieldAdapter, translate
from aifs_tcint.field_training import diagnostics, normalize


def test_translation_uses_east_north_order():
    """Check a subpixel shift and its horizontal gradient against a linear ramp."""
    origin = torch.arange(25.0).reshape(1, 1, 5, 5)
    offset = torch.tensor([[0.25, -0.5]], requires_grad=True)
    shifted = translate(origin, offset)
    torch.testing.assert_close(shifted[0, 0, 2, 2], torch.tensor(14.25))
    shifted[0, 0, 2, 2].backward()
    torch.testing.assert_close(offset.grad, torch.tensor([[-1.0, -5.0]]))


def test_adaptor_changes_spatial_structure():
    """One gradient step changes a wind map nonuniformly without mutating the input."""
    torch.manual_seed(42)
    model = FieldAdapter(6).eval()
    field = torch.randn(2, 29, 32, 32)
    field[:, 22] = field[:, 22] * 300 + 100000
    model.center[:, 22] = 100000
    model.scale[:, 22] = 300
    initial = field.clone()
    context = torch.randn(2, 6)
    grid, _, _ = model(field, initial, context)
    torch.testing.assert_close(grid, field[:, :28], atol=1e-4, rtol=1e-5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    grid[:, 20, 10:22, 10:22].mean().backward()
    optimizer.step()
    adapted, _, _ = model(field, initial, context)
    assert (adapted[:, 20] - field[:, 20]).std() > 1e-6
    torch.testing.assert_close(field, initial)


def test_ri_inverse_and_missing_inputs():
    """Undo positive class weighting and keep missing measurements distinguishable."""
    head = torch.tensor([[0.5, -0.5, np.log(3.0), 1.0]], dtype=torch.float32)
    actual = diagnostics(head, torch.tensor([[45.0, 999.0]]), 3)
    torch.testing.assert_close(actual, torch.tensor([[52.5, 994.0, 0.5, 25.0]]))
    stats = dict(columns=[0, 1], mean=torch.ones(2), std=torch.ones(2))
    x = normalize(torch.tensor([[1.0, float("nan")]]), stats)
    torch.testing.assert_close(x, torch.tensor([[0.0, 0.0, 0.0, 1.0]]))
