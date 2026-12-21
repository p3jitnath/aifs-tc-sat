"""Check paired transport, vector rotation and field corrections on synthetic maps."""

import numpy as np
import pandas as pd
import pytest
import torch

from aifs_tcint.fields.refresh.features import Predictors
from aifs_tcint.fields.refresh.network import (
    Adaptor,
    Geometry,
    correction,
    orientations,
    rotate,
    transport,
)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_geographic_vectors_rotate_like_the_image(k):
    """A vector points towards the same landmark in every orientation."""
    planes = torch.zeros(1, 3, 5, 5)
    planes[0, 0, 3, 4] = 1
    planes[:, 1] = 2
    planes[:, 2] = 1
    params = orientations(3, (1,), "cpu")
    turned = rotate(planes, k, params)
    y, x = torch.nonzero(turned[0, 0])[0]
    torch.testing.assert_close(turned[0, 1:, 2, 2], torch.stack([x, y]).float() - 2)
    torch.testing.assert_close(planes, rotate(turned, -k, params))


def test_transport_moves_all_components_of_one_level_together():
    """Move only the 850 hPa vortex east and south, including its moisture."""
    fields = torch.zeros(1, 28, 9, 9)
    fields[:, :, 4, 4] = 1
    shifts = torch.zeros(1, 5, 2, 9, 9)
    shifts[:, 0, 0] = 2
    shifts[:, 0, 1] = -1
    moved = transport(fields, shifts)
    torch.testing.assert_close(moved[:, :5, 3, 6], torch.ones(1, 5))
    torch.testing.assert_close(moved[:, 5:], fields[:, 5:])
    torch.testing.assert_close(moved.sum(), fields.sum())


def test_horizontal_force_disappears_with_a_missing_fix():
    """A learned motion coefficient cannot use a suppressed observation."""
    observations = torch.zeros(1, 32, 9, 9)
    fields = torch.zeros(1, 28, 9, 9)
    fields[:, :, 4, 4] = 1
    params = torch.zeros(1, 64, 9, 9)
    params[:, 38] = 2.5
    zero = correction(params, observations, fields, torch.zeros_like(fields))
    torch.testing.assert_close(zero, torch.zeros_like(zero))
    observations[:, 0] = 1
    inc = correction(params, observations, fields, torch.zeros_like(fields))
    assert inc[0, 0, 4, 4] == -1
    assert inc[0, 0, 4, 5] == 1
    assert not inc[:, 5:].count_nonzero()


def _geometry():
    """Prepare a blank case, one with a fix and one with satellite data."""
    maps = torch.zeros(3, 48, 8, 8, dtype=torch.bfloat16)
    maps[1, 0] = 1
    maps[2, 33] = 1
    maps[:, 40:] = 0.5
    inputs = Predictors(maps, (0, 32), 40, torch.zeros(3, 1), np.zeros((3, 2)), pd.DataFrame())
    raw = torch.randn(3, 28, 8, 8)
    return Geometry(raw, raw, torch.ones(28), inputs)


def test_observation_masks_do_not_modify_inputs_or_leak_between_arms():
    """A missing observation has no effect on the paired prediction."""
    torch.manual_seed(23)
    geometry = _geometry()
    before = geometry.maps.clone()
    model = Adaptor(48, width=8, depth=1).eval()
    torch.nn.init.normal_(model.head[-1].weight, std=0.1)
    ids = torch.arange(3)
    held = geometry.predict(model, ids, 1, 0, 0)
    complete = geometry.predict(model, ids, 1)
    wind = geometry.predict(model, ids, 1, 0, 1)
    fixes = geometry.predict(model, ids, 1, 1, 0)
    assert torch.equal(geometry.maps, before)
    assert torch.equal(held[0], complete[0])
    assert torch.equal(held[1], wind[1])
    assert torch.equal(held[2], fixes[2])
    assert torch.equal(complete[1], fixes[1]) and torch.equal(complete[2], wind[2])
    assert (complete[1:] - held[1:]).abs().flatten(2).sum(2).gt(0).all()


def test_identity_at_initialisation_has_finite_training_gradient():
    """Start at the given grid and learn through displacements and residuals."""
    geometry = _geometry()
    model = Adaptor(48, width=8, depth=1)
    inc = geometry.predict(model, torch.arange(3), 2)
    torch.testing.assert_close(inc, torch.zeros_like(inc), atol=3e-6, rtol=0)
    (inc - 1).square().mean().backward()
    grad = model.head[-1].weight.grad
    assert torch.isfinite(grad).all()
    assert grad[:28].abs().sum() > 0
    assert grad[28:38].abs().sum() > 0
