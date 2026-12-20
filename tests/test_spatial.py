"""Regression tests for causal AIFS histories, model outputs and storm weighting."""

import numpy as np
import pandas as pd
import pytest
import torch

from aifs_tcint.fields.field_archive import stencil
from aifs_tcint.fields.spatial_archive import neighborhood
from aifs_tcint.fields.spatial_data import interpolate, previous_cycle
from aifs_tcint.fields.spatial_inputs import ForecastTiles, solar_context, storm_weights
from aifs_tcint.fields.spatial_model import SpatialUNet
from aifs_tcint.fields.spatial_training import predict


def test_tile_matches_native_bilinear_interpolation_at_longitude_seam():
    """Compare adjacent reduced rings of different sizes with direct interpolation."""
    lat = np.repeat([3, 2, 1, 0, -1, -2], [60, 84, 90, 96, 90, 84])
    lon = np.concatenate([np.arange(n) * 360 / n for n in (60, 84, 90, 96, 90, 84)])
    centers = np.array([[359.9, 0.5], [0.1, 0.5]])
    indices, rings = neighborhood(lat, lon, centers, 4)
    native = np.sin(np.deg2rad(lon * 3)) + lat * 0.7
    cells = torch.tensor(native[indices], dtype=torch.float32)
    values, support = interpolate(
        cells[None, None, :, :, None],
        torch.tensor(rings[None]),
        torch.zeros(2, dtype=torch.long),
        torch.zeros(2, dtype=torch.long),
        torch.tensor(centers),
        size=4,
    )
    offsets = (np.arange(4) - 1.5) * 0.25
    idx, weight = stencil(lat, lon, centers[:, 1:] + offsets, centers[:, :1] + offsets)
    np.testing.assert_allclose(values[:, 0], (native[idx] * weight).sum(-1), atol=2e-7)
    assert support.all()


def test_missing_cycles_and_out_of_range_steps_do_not_reuse_other_forecasts():
    """Prevent negative indexing and unavailable forecast hours from filling histories."""
    cells = torch.ones((1, 5, 2, 2, 1))
    rings = torch.tensor([[[0, 0, 1], [1, 0, 1]]], dtype=torch.float64)
    values, mask = interpolate(
        cells,
        rings,
        torch.tensor([-1, 0, 0, 0, 0]),
        torch.tensor([0, -1, 5, 4, 2]),
        torch.tensor([[0.5, 0.5]] * 4 + [[0.0, 0.0]], dtype=torch.float64),
        size=2,
    )
    assert not values[:3].any() and not mask[:3].any()
    assert mask[3].all() and values[3].eq(1).all()
    assert mask[4].sum() == 1 and mask[4, 0, 1, 1]


def test_cycle_lookup_requires_exact_positive_same_storm_lag():
    """Handle gaps and coincident storms independently of archive row order."""
    tasks = pd.DataFrame(
        {
            "storm_id": ["a", "b", "a", "a"],
            "initialization_time": pd.to_datetime(
                [
                    "2019-06-01 18:00",
                    "2019-06-01 12:00",
                    "2019-06-01 00:00",
                    "2019-06-01 06:00",
                ]
            ),
        }
    )
    np.testing.assert_array_equal(previous_cycle(tasks), [-1, -1, -1, 2])
    with pytest.raises(ValueError, match="positive"):
        previous_cycle(tasks, -6)


def test_weights_reproduce_expanded_verified_queries():
    """Count multiple issues once each, then give each verified storm equal weight."""
    names = pd.Series(["a", "a", "b", "c"], index=[15, 24, 41, 82])
    counts = np.array([1, 3, 2, 0])
    weight = storm_weights(names, counts)
    np.testing.assert_allclose(weight, [0.125, 0.375, 0.5, 0.0])
    error = np.array([5.0, 4.0, 1.0, 66.0])
    values = pd.Series(np.repeat(error, counts))
    observed = values.groupby(np.repeat(names.to_numpy(), counts)).mean().mean()
    assert weight @ error == observed


def test_time_and_place_jointly_determine_solar_phase():
    """Six UTC hours cancel a ninety-degree westward move."""
    time = pd.Series(["2023-06-01T00:00Z", "2023-06-01T06:00Z"])
    features = solar_context(time, np.array([[20, 10], [290, 10]]))
    np.testing.assert_allclose(features[0, 3:5], features[1, 3:5], atol=1e-12)
    assert not np.allclose(features[0, 1:3], features[1, 1:3])


def test_zero_initialized_model_preserves_fields_and_learns_spatial_residuals():
    """Verify the identity start, trainable readout and nonconstant corrections."""
    model = SpatialUNet(4, 5, width=8, depth=1, dropout=0)
    inputs = torch.randn(3, 4, 16, 16)
    context = torch.randn(3, 5)
    rows = torch.tensor([2, 0])
    before = predict(model, inputs, context, rows)
    assert before.shape == (2, 28, 16, 16) and not before.any()
    loss = (model(inputs, context) - torch.randn(3, 28, 16, 16)).square().mean()
    loss.backward()
    torch.optim.SGD(model.parameters(), lr=0.1).step()
    after = predict(model, inputs, context, rows, batch=1)
    assert torch.isfinite(after).all()
    assert (after.std((2, 3)) > 0).all()
    torch.testing.assert_close(after, predict(model, inputs, context, rows))


def test_test_inference_requires_fit_statistics():
    """Refuse to standardize on the held-out forecast archive."""
    with pytest.raises(ValueError, match="fitted statistics"):
        ForecastTiles("test", "cpu")
