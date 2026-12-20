"""Analytical tests for native-grid interpolation and forecast verification."""

import numpy as np
import pandas as pd
import pytest
import torch

from aifs_tcint.fields.field_archive import stencil
from aifs_tcint.fields.field_data import _verify_queries, align


def test_different_ring_sizes_wrap_independently():
    """Interpolate halfway between two unequal rings across the longitude seam."""
    lat = np.repeat([2.0, 0.0], [4, 8])
    lon = np.r_[np.arange(0, 360, 90), np.arange(0, 360, 45)]
    indices, weights = stencil(lat, lon, np.array([[1.0]]), np.array([[-22.5, 337.5]]))
    np.testing.assert_array_equal(indices[0, 0, 0], [3, 0, 11, 4])
    np.testing.assert_allclose(weights[0, 0, 0], [0.125, 0.375, 0.25, 0.25])
    np.testing.assert_array_equal(indices[0, 0, 0], indices[0, 0, 1])
    np.testing.assert_allclose(weights.sum(-1), 1)


def test_overlap_and_direction():
    """An eastward center change leaves the western forecast edge unverified."""
    analysis = torch.arange(12, dtype=torch.float32).view(1, 1, 3, 4).repeat(2, 1, 1, 1)
    truth, valid = align(analysis, torch.tensor([[0.5, 0], [float("nan"), 0]]))
    assert not valid[0, :, :, 0].any() and valid[0, :, :, 1:].all()
    assert not valid[1].any() and not truth[1].any()
    torch.testing.assert_close(truth[0, :, :, 1:], analysis[0, :, :, 1:] - 0.5)


def test_query_contract():
    """Prevent joins to another storm, a future initialization or a different split."""
    samples = pd.DataFrame(
        [
            dict(
                task_id="a",
                sample_id="x",
                storm_id="A",
                valid_time="2020-01-01T12:00:00Z",
                initialization_time="2020-01-01T00:00:00Z",
                temporal_role="fit",
            )
        ]
    )
    queries = samples.assign(
        snapshot_id="1",
        sample_index=0,
        storm_temporal_role="fit",
        as_of_time="2020-01-01T06:00:00Z",
    )
    _verify_queries(samples, queries)
    for changed in [
        dict(storm_id="B"),
        dict(storm_temporal_role="test"),
        dict(as_of_time="2019-12-31T18:00:00Z"),
        dict(as_of_time="2020-01-01T07:00:00Z"),
    ]:
        with pytest.raises(ValueError):
            _verify_queries(samples, queries.assign(**changed))
