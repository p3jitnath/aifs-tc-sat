"""Test delivery cutoffs without consulting any forecast outcome."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
import torch

from aifs_tcint.fields.refresh import latency
from aifs_tcint.fields.refresh.dataset import Forecasts
from aifs_tcint.fields.refresh.features import Predictors
from aifs_tcint.fields.refresh.reports import Fixes


def test_delayed_observations(monkeypatch, confined_tmp):
    """Remove late imagery or winds while preserving the original reissue geometry."""
    initial = pd.Timestamp("2024-07-08T00:00:00Z")
    issued = initial + timedelta(hours=6)
    frame = pd.DataFrame(
        dict(initial=initial, issued=issued, anchor_lead_hours=[12, 12], age=6.0)
    )
    issues = frame.assign(cycle=issued, update_x=[-78.0, -125.0])
    cutoff = issued - latency.MARGIN
    monkeypatch.setattr(latency, "OUT", confined_tmp)
    monkeypatch.setattr(latency, "_scene_indices", lambda *args: (np.array([0, 1]), issues))

    def reports(rows, period, clock):
        """Observe the previous fix if a more recent advisory arrived too late."""
        assert rows.issued.eq(cutoff).all() and (period, clock) == ("test", "scheduled")
        values = np.zeros((2, 18))
        return Fixes(
            np.zeros((2, 5, 4)), values, values, np.zeros(2), np.array(["initial"] * 2)
        )

    monkeypatch.setattr(latency, "operational", reports)
    for sensor in ("infrared", "winds"):
        directory = confined_tmp / sensor
        directory.mkdir()
        for sat in (16, 18):
            timely = (sensor == "winds") == (sat == 16)
            stamp = cutoff if timely else cutoff + timedelta(seconds=1)
            created = (
                stamp.isoformat()
                if sensor == "infrared"
                else [initial.isoformat(), stamp.isoformat()]
            )
            np.savez(directory / f"g{sat}-2024070806.npz", created=created)
    maps = torch.ones(2, 196, 2, 2)
    coverage = pd.DataFrame(dict(fix=True, wind=True, infrared=True, source=["marine"] * 2))
    inputs = Predictors(maps, (), 192, torch.empty(0), np.zeros((2, 2)), coverage)
    forecasts = Forecasts(frame, torch.empty(0), torch.empty(0), inputs)
    revised = latency.delayed_inputs(forecasts, "test")
    block = revised.inputs.maps
    assert revised.frame.issued.eq(issued).all() and not revised.inputs.coverage.fix.any()
    assert not block[:, :32].any() and block[:, 192:].all()
    assert block[0, 32:172].all() and not block[0, 172:188].any()
    assert not block[1, 32:172].any() and block[1, 172:188].all()
    assert revised.inputs.coverage.wind.tolist() == [True, False]
    assert revised.inputs.coverage.infrared.tolist() == [False, True]
    assert maps.all() and coverage.infrared.all() and coverage.wind.all()
    for minutes in [-1, 360]:
        with pytest.raises(ValueError, match="cutoff"):
            latency.delayed_inputs(forecasts, "test", timedelta(minutes=minutes))
