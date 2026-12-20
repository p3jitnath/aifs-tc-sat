"""Checks of physical increments, differentiable transport and RI diagnostics."""

import numpy as np
import pytest
import torch

from aifs_tcint.fields.field_model import FieldAdapter, translate
from aifs_tcint.fields.field_path import structure
from aifs_tcint.fields.field_replay import adjust_grid, fit_grid, masked_errors
from aifs_tcint.fields.field_training import diagnostics, normalize, ordered_logits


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


def test_thresholds_are_ordered_and_centered():
    """Increasing the gain threshold must decrease the probability."""
    head = torch.randn(10, 10)
    values = ordered_logits(head)
    assert (values.diff(dim=1) < 0).all()
    torch.testing.assert_close(values[:, 4], head[:, 2])


def test_trajectory_and_analysis_are_separate():
    """A uniform motion field has no shear or pressure contrast."""
    raw = torch.ones(2, 29, 32, 32)
    summaries = structure(raw)
    assert summaries.shape == (2, 64)
    assert summaries[0, 2] == 0
    assert summaries[0, 32] == 0
    verify = torch.zeros(2, 1, 32, 32, dtype=torch.bool)
    verify[0, 0, 5, 5] = True
    errors = masked_errors(raw, raw * 3, verify)
    assert errors[0, 0].item() == pytest.approx(4.0)
    assert torch.isnan(errors[1]).all()


def test_grid_calibration_shrinks_towards_the_original_adaptor():
    """Equal-storm calibration is invariant to repeating one cyclone's rows."""
    products = np.ones((2, 5, 28))
    products[:, 2] = 0
    products[0, 3] = 0.4
    products[1, 3] = 0.8
    products[:, 4] = 0.3
    gains = fit_grid(products, np.array(["a", "b"]))
    expanded = fit_grid(products[[0, 0, 1]], np.array(["a", "a", "b"]))
    np.testing.assert_allclose(gains, expanded)
    assert 0.6 < gains[0, 0] < 1
    assert 0 < gains[0, 1] < 0.3
    field = torch.ones(2, 28, 32, 32)
    grid = adjust_grid(field, -field * 4, field, torch.as_tensor(gains, dtype=torch.float32))
    assert (grid[:, 4] >= 0).all() and (grid[:, 25] <= grid[:, 24]).all()
