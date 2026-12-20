"""Check wind, operator and quadrantal radius geometry in rotated experiments."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from aifs_tcint.fields.spatial_history import prior_pairs
from aifs_tcint.fields.spatial_model import LocalFilter, local_operators
from aifs_tcint.fields.spatial_rotation import Rotation


def _orientation():
    """Build synthetic normalization with different component means and scales."""
    scalars = (torch.arange(17, dtype=torch.float32), torch.arange(1.0, 18))
    state = (torch.arange(57, dtype=torch.float32), torch.arange(1.0, 58))
    tiles = SimpleNamespace(
        device="cpu",
        scales=torch.arange(1.0, 29),
        context=torch.zeros(1, 34),
        stats={"grid": state, "context": scalars},
        planes={"state": torch.zeros(1, 57, 7, 7), "anomaly": torch.zeros(1, 28, 7, 7)},
    )
    return Rotation(tiles, ("state", "anomaly"), 119, 116), tiles.scales.view(1, 28, 1, 1)


@pytest.mark.parametrize("turns", [1, 2, 3])
def test_rotated_finite_differences_and_vector_output(turns):
    """Finite differences after rotation must match rotated finite differences."""
    rotation, scale = _orientation()
    images = torch.randn(2, 119, 7, 7)
    meta = torch.randn(2, 116)
    normal = images[:, 57:85]
    ops = local_operators(normal * scale, scale)
    rotated, info, stencils = rotation.augment(images, meta, ops, turns)
    expected = local_operators(rotated[:, 57:85] * scale, scale)
    torch.testing.assert_close(stencils, expected)
    torch.testing.assert_close(rotation.restore(rotated[:, 57:85], turns), normal)
    restored, scalars, original = rotation.augment(rotated, info, stencils, 4 - turns)
    torch.testing.assert_close(restored, images)
    torch.testing.assert_close(scalars, meta)
    torch.testing.assert_close(original, ops)


def test_quarter_turn_maps_east_to_north_and_northeast_to_northwest():
    """Turn signed vectors, sensor locations and the four CARQ radii together."""
    rotation, _ = _orientation()
    images = torch.zeros(1, 119, 7, 7)
    images[0, 86, 3, 5] = 5
    meta = torch.zeros(1, 116)
    meta[0, 34] = 2
    meta[0, 45:49] = torch.tensor([1, 2, 3, 4])
    turned, fix, _ = rotation.augment(images, meta, None, 1)
    assert turned[0, 87, 5, 3] == 5
    assert fix[0, 35] == 2
    assert fix[0, 45:49].tolist() == [2, 3, 4, 1]


def test_prior_forecast_cannot_come_from_another_partition():
    """Require prior errors to be available at exactly the current initialization."""
    tasks = pd.DataFrame(
        {
            "storm_id": ["a", "a", "b", "a"],
            "temporal_role": ["fit", "fit", "fit", "fit"],
            "initialization_time": pd.to_datetime(
                [
                    "2020-01-01 00:00",
                    "2020-01-01 06:00",
                    "2020-01-01 06:00",
                    "2020-01-01 18:00",
                ]
            ),
        }
    )
    np.testing.assert_array_equal(prior_pairs(tasks, 1), [-1, 0, -1, -1])
    np.testing.assert_array_equal(prior_pairs(tasks, 2), [-1, -1, -1, 1])
    tasks.loc[1, "temporal_role"] = "calibration"
    with pytest.raises(ValueError, match="partitions"):
        prior_pairs(tasks, 1)


def test_local_filter_identity_and_trainable_layers():
    """Preserve all raw fields until a learned residual is available."""
    model = LocalFilter(3, 4, width=8, depth=1)
    predicted = model(torch.randn(2, 3, 8, 8), torch.randn(2, 4), torch.randn(2, 4, 28, 8, 8))
    assert predicted.shape == (2, 28, 8, 8) and predicted.eq(0).all()
    (predicted - 1).square().mean().backward()
    assert model.head[-1].weight.grad.abs().sum() > 0


def test_ring_moments_are_equivariant_to_rotation_about_the_center():
    """Rotate the angular field and validate the mean and first harmonic readout."""
    from aifs_tcint.fields.spatial_model import RingFilter

    model = RingFilter(325, 3, width=8, depth=1, dropout=0.0).eval()
    axis = torch.arange(32) - 15.5
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    radius = torch.hypot(x, y)
    planes = torch.zeros(1, 325, 32, 32)
    planes[:, 143:146] = torch.stack((radius / 16, x / radius, y / radius))
    state = torch.randn(1, 8, 32, 32)
    expected = model._moments(planes, state, planes[:, 144:145], planes[:, 145:146])
    actual = model._moments(
        planes, torch.rot90(state, 1, (-1, -2)), planes[:, 144:145], planes[:, 145:146]
    )
    torch.testing.assert_close(
        actual, torch.rot90(expected, 1, (-1, -2)), atol=1.0e-6, rtol=1.0e-5
    )
    fields = model(planes, torch.randn(1, 3), torch.randn(1, 4, 28, 32, 32))
    assert fields.eq(0).all()
    (fields - 1).square().mean().backward()
    assert model.polar.weight.grad.abs().sum() > 0
