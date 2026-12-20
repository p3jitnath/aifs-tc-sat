"""Test independent weather-model inputs without requiring downloaded checkpoints."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from aifs_tcint.fields import weather_inputs, weather_pangu
from aifs_tcint.fields.weather_aurora import _planes
from aifs_tcint.fields.weather_inputs import (
    ATMOSPHERE,
    LEVELS,
    SURFACE,
    VARIABLES,
    Cycle,
    RegularGrid,
    states,
)


def test_regular_grid_returns_original_storm_orientation_across_dateline():
    """Regular forecasts run north to south and the AIFS crops run south to north."""
    grid = RegularGrid.__new__(RegularGrid)
    grid.lat = torch.arange(90, -90, -0.25)
    grid.lon = torch.arange(0, 360, 0.25)
    latitude, longitude = torch.meshgrid(grid.lat, grid.lon, indexing="ij")
    globe = torch.stack([latitude, torch.sin(torch.deg2rad(longitude))])
    centers = np.array([[0, 15], [359.75, 23.5]])
    crops = grid.crop(globe, centers).numpy()
    offsets = np.arange(32) * 0.25 - 3.875
    for block, (lon, lat) in zip(crops, centers, strict=True):
        np.testing.assert_allclose(block[0].mean(1), lat + offsets, atol=2e-5)
        np.testing.assert_allclose(
            block[1].mean(0), np.sin(np.deg2rad(lon + offsets)), atol=1e-6
        )
    with pytest.raises(ValueError, match="outside"):
        grid.crop(globe, np.array([[10, 89]]))


def test_pangu_columns_and_surface_order_are_reversible():
    """Pangu pressure levels descend while the internal channel convention ascends."""
    external = [VARIABLES[k] for k in weather_pangu.ORDER]
    assert external[:2] == ["z_1000", "z_925"]
    assert external[12:14] == ["z_50", "q_1000"]
    assert external[-4:] == ["msl", "10u", "10v", "2t"]
    assert tuple(external[k] for k in weather_pangu.INVERSE) == VARIABLES


def test_pangu_uses_direct_daily_forecast(monkeypatch):
    """The last lead must restart from initialization instead of extending hour 18."""
    monkeypatch.setattr(weather_pangu, "_session", lambda hours: hours)
    monkeypatch.setattr(weather_pangu, "_step", lambda hours, x: x + hours)
    grid = SimpleNamespace(regrid=lambda state: state)
    initial = torch.arange(69).float().view(69, 1, 1)
    states = torch.stack([initial - 6, initial])
    outputs = list(weather_pangu._build(grid, "cpu")(states, None))
    for i, fields in enumerate(outputs, 1):
        torch.testing.assert_close(fields, initial + 6 * i)
    assert len(outputs) == 4


def test_aurora_selects_the_latest_predicted_state():
    """Avoid shifting the timeline by returning an earlier history frame."""
    values = torch.arange(2 * len(VARIABLES)).reshape(1, 2, len(VARIABLES), 1, 1)
    surface = {key: values[:, :, i] for i, key in enumerate(SURFACE)}
    upper = values[:, :, len(SURFACE) :].unflatten(2, (len(ATMOSPHERE), len(LEVELS)))
    atmosphere = {key: upper[:, :, k] for k, key in enumerate(ATMOSPHERE)}
    prediction = SimpleNamespace(surf_vars=surface, atmos_vars=atmosphere)
    torch.testing.assert_close(_planes(prediction), values[0, 1])


def test_prefetch_preserves_initialization_and_uses_only_the_requested_jobs(monkeypatch):
    """Confirm overlapping loading cannot switch a sample to the next initial state."""
    jobs = [
        Cycle(dt.datetime(2022, 1, 1, hour, tzinfo=dt.UTC), Path("unused"), {})
        for hour in (0, 6, 12)
    ]
    monkeypatch.setattr(weather_inputs, "history", lambda job: np.array(job.time.hour))
    assert not list(states([]))
    assert [(job.time.hour, fields.item()) for job, fields in states(jobs)] == [
        (0, 0),
        (6, 6),
        (12, 12),
    ]
