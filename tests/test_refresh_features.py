"""Check that revised measurements respect storm timing and grid geometry."""

import numpy as np
import pandas as pd
import pytest
import torch

from aifs_tcint.fields.refresh import features
from aifs_tcint.fields.refresh.reports import Fixes


def _forecasts():
    """Create a track crossing the date line and a single later observation."""
    trajectory = np.zeros((2, 5, 4))
    trajectory[:, :, 0] = [179, -180, -179, -178, -177]
    trajectory[:, :, 2:] = [50, 990]
    first = np.zeros((2, 18))
    first[:, :4] = trajectory[:, 0]
    latest = first.copy()
    latest[0, :4] = [-179.25, 0.5, 65, 980]
    return Fixes(
        trajectory, first, latest, np.array([6.0, 0.0]), np.array(["aircraft", "initial"])
    )


def test_fix_inputs_respect_time_and_dateline():
    """Compare an eastward deviation to the correct six-hour forecast."""
    fixes = _forecasts()
    inputs, original, centre = features.departures(fixes, np.full(2, 12), np.full(2, 6))
    assert inputs.shape == (2, 32)
    np.testing.assert_array_equal(inputs[1], 0)
    np.testing.assert_array_equal(inputs[0, :4], [3, 2, -4, 0])
    np.testing.assert_array_equal(inputs[0, 16:18], [1, -1])
    np.testing.assert_array_equal(centre[:, 0], -179)
    np.testing.assert_array_equal(original[0], original[1])


def test_sparse_winds_do_not_cross_levels():
    """Interpolate signed increments only where the chosen radius has support."""
    planes = torch.zeros(1, 32, 32, 32)
    planes[0, :4, 15, 15] = torch.tensor([1, -2, 0, 1])
    values = features._wind_neighbours(planes)
    assert torch.isfinite(values).all()
    assert values[0, 0, 14, 14] > 0
    assert values[0, 1, 14, 14] < 0
    assert values[0, 0, 11, 11] == 0
    assert values[0, 32, 11, 11] > 0
    assert not values[:, 2:16].count_nonzero()


def test_shifted_issue_is_rejected(monkeypatch):
    """Never reuse rasters prepared for a different observation time."""
    frame = pd.DataFrame(dict(sample_id=[17, 18], issued=[100, 110]))
    keys = np.array([1, 0])
    monkeypatch.setattr(features, "scenes", lambda *args: (frame, keys, None))
    index, _ = features._scene_indices(frame.iloc[[1]], "development", True)
    assert index.tolist() == [0]
    with pytest.raises(ValueError, match="schedules differ"):
        features._scene_indices(frame.assign(issued=120), "development", True)


@pytest.mark.parametrize("history,boundary", [(False, 192), (True, 224)])
def test_missing_intermediate_tile_and_infrared_mask(tmp_path, monkeypatch, history, boundary):
    """Zero absent observation blocks and preserve the original forecast."""
    fixes = _forecasts()
    frame = pd.DataFrame(
        dict(
            sample_id=[7, 11],
            age=[6, 6],
            anchor_lead_hours=[12, 12],
            issued=[5, 6],
            initial=[-1, 0],
        )
    )
    issues = pd.DataFrame(dict(middle=[-1, 0], step=[1, 1]))
    monkeypatch.setattr(features, "scenes", lambda *args: (frame, np.arange(2), issues))
    monkeypatch.setattr(features, "operational", lambda *args: fixes)
    monkeypatch.setattr(features, "SPATIAL", tmp_path)
    monkeypatch.setattr(features, "OUT", tmp_path)
    folder = tmp_path / "development"
    folder.mkdir()
    np.save(folder / "current.npy", np.ones((1, 57, 32, 32)))
    np.save(folder / "dmw-update.npy", np.zeros((2, 32, 32, 32)))
    infrared = np.ones((2, 16, 32, 32))
    infrared[1, 9] = 0.01
    np.save(folder / "dmw-initial.npy", np.ones((2, 32, 32, 32)))
    np.save(folder / "abi-initial.npy", np.ones_like(infrared))
    np.save(folder / "abi-update.npy", infrared)
    if history:
        np.save(folder / "abi-prior.npy", np.zeros_like(infrared))
    raw = torch.ones(2, 28, 32, 32)
    packed = features.build(
        frame, "development", "archived", raw, torch.zeros(1), torch.ones(1), history=history
    )
    assert packed.boundary == boundary
    assert packed.maps.shape == (2, boundary + 136, 32, 32)
    assert packed.maps[:, -48:].eq(1).all()
    assert packed.coverage.infrared.tolist() == [True, False]
    assert not packed.maps[1, : packed.boundary].count_nonzero()
    assert not packed.maps[0, boundary : boundary + 36].count_nonzero()
    weather = packed.maps[:, boundary + 36 : boundary + 64]
    torch.testing.assert_close(weather[0], weather[1])
    torch.testing.assert_close(raw, torch.ones_like(raw))


def test_upstream_uses_relative_not_absolute_motion():
    """Recover a stationary innovation when air and crop move at the same speed."""
    raw = torch.zeros(2, 28, 32, 32)
    raw[:, 15] = 27.83 / 3.6
    winds = torch.zeros(2, 48, 32, 32)
    winds[:, 0, 14, 10] = 1
    translation = torch.tensor([[0.0, 0.0], [10.0, 0.0]])
    upstream = features._upstream(
        winds, raw, translation, torch.zeros(2), torch.full((2,), 10.0)
    )
    assert torch.argmax(upstream[0, 0, 14]).item() == 13
    assert torch.argmax(upstream[0, 30, 14]).item() == 17
    torch.testing.assert_close(upstream[1, 0], winds[1, 0], atol=1e-5, rtol=0)
    assert torch.count_nonzero(upstream[:, 1:30]) == 0


def test_profiles_distinguish_radial_from_tangential_flow():
    """Rotate radial winds and verify that only the circulation term survives."""
    from aifs_tcint.fields.refresh.features import profiles

    axis = torch.arange(32) - 15.5
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    weather = torch.ones(2, 28, 32, 32)
    scenes = torch.zeros(2, 48, 32, 32)
    scenes[0, 0], scenes[0, 1] = x, y
    scenes[1, 0], scenes[1, 1] = -y, x
    scenes[:, 3] = 1.0
    summary = profiles(weather, scenes)
    assert torch.isfinite(summary).all()
    radial, tangential = summary[:, 62], summary[:, 70]
    torch.testing.assert_close(radial, tangential.flip(0))
    assert radial[0] > 0 and radial[1] == 0
    torch.testing.assert_close(summary[0], profiles(weather[:1], scenes[:1])[0])
