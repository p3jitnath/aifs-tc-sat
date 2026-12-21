"""Verify that physical exports carry the forecast grid and the correct clock."""

import netCDF4 as nc
import numpy as np
import pandas as pd
import pytest
import torch

from aifs_tcint.fields.field_archive import digest
from aifs_tcint.fields.field_data import OUTPUTS
from aifs_tcint.fields.refresh.dataset import Forecasts
from aifs_tcint.fields.refresh.features import Predictors
from aifs_tcint.fields.refresh.replay import export_maps


@pytest.mark.parametrize(
    "clock,arm,issue,snapshot",
    [
        ("initial", "raw", 0, "initial"),
        ("archived", "held", 6, "recorded"),
        ("scheduled", "fresh", 12, "scheduled-forecast"),
    ],
)
def test_physical_fields_and_clock(confined_tmp, clock, arm, issue, snapshot):
    """Round-trip all variables and coordinates with no verification fields."""
    t = pd.Timestamp("2023-07-01T00:00:00+00:00")
    hour = pd.Timedelta(hours=1)
    frame = pd.DataFrame(
        dict(
            sample_id=["forecast"],
            storm_id="storm",
            initial=t,
            issued=t + hour * issue,
            initial_snapshot="initial",
            snapshot_id="recorded",
            anchor_lead_hours=18,
            valid_time=(t + 18 * hour).isoformat(),
        )
    )
    maps = torch.randn(1, 28, 32, 32)
    centers = np.array([[-74.25, 15.0]])
    features = Predictors(torch.empty(0), (), 0, torch.empty(0), centers, pd.DataFrame())
    forecasts = Forecasts(frame, maps, maps, features)
    path = confined_tmp / "export.nc"
    check = export_maps(path, forecasts, maps, clock, arm, "frozen")
    assert digest(path) == check
    with nc.Dataset(path) as exported:
        assert exported.observation_clock == clock and exported.forecast_arm == arm
        assert exported["as_of_time"][0] == (t + issue * hour).isoformat()
        assert exported["initial_time"][0] == t.isoformat()
        assert exported["snapshot_id"][0] == snapshot
        assert exported["anchor_lead_hours"][0] == 18
        assert exported["msl"].units == "Pa"
        assert "ri_label" not in exported.variables
        np.testing.assert_allclose(exported["latitude"][0].mean(), 15)
        np.testing.assert_allclose(exported["longitude"][0].mean(), -74.25)
        for j, k in enumerate(OUTPUTS):
            np.testing.assert_array_equal(exported[k][0], maps[0, j].numpy())
    assert frame.snapshot_id.iloc[0] == "recorded"
