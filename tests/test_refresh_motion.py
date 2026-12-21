"""Verify the spatial interpolation and timing of the supplemental GOES check."""

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from aifs_tcint.fields.refresh import motion_check


def test_motion_interpolation():
    """Interpolate at fractional cells in log pressure without surface extrapolation."""
    # Construct winds linear in grid coordinates and the logarithm of pressure.
    y, x = np.indices((32, 32))
    fields = np.full((22, 32, 32), np.nan)
    for index, level in enumerate((850, 700, 500, 200)):
        fields[5 * index] = x + np.log(level)
        fields[5 * index + 1] = y - np.log(level)
    u = 16.5 + np.log(600)
    v = 13.5 - np.log(600)
    vectors = np.array(
        [
            [-179.875, 11.5, 600, u - 3, v + 4, 8],
            [-179.875, 11.5, 855, 0, 0, 8],
            [-179.875, 11.5, 199, 0, 0, 8],
            [-150, 11.5, 600, 0, 0, 8],
        ]
    )
    n, s = motion_check.wind_errors((fields, fields + 2), vectors, 179.875, 12.0)
    assert n == 1
    np.testing.assert_allclose(s, [25.0, 29.0])
    n, s = motion_check.wind_errors((fields,), vectors[1:], 179.875, 12.0)
    assert n == 0 and np.isnan(s).all()


def test_time_and_crop(monkeypatch, confined_tmp):
    """Require a fully cached region and a product strictly later than issue."""
    monkeypatch.setattr(motion_check, "OUT", confined_tmp)
    stamp = datetime(2024, 1, 1, 12, tzinfo=UTC)
    issue = stamp - timedelta(hours=6)
    directory = confined_tmp / "winds"
    directory.mkdir()
    name = directory / "g16-2024010112.npz"
    vectors = np.array([[-70, 22, 500, 20, 10, 8]])

    def write(start):
        """Create an otherwise complete one-product archive."""
        np.savez(
            name,
            source=[f"sample_s{start}_e000_c000.nc"],
            acquired=["2024-01-01T11:15:00+00:00"],
            created=["2024-01-01T11:25:00+00:00"],
            loc=[[-70, 22]],
            endpoints=[1],
            vectors=vectors,
        )

    write("20240011100200")
    np.testing.assert_array_equal(motion_check._observations(-70, 22, stamp, issue), vectors)
    assert motion_check._observations(-70, 27, stamp, issue) is None
    write("20240011059599")
    with pytest.raises(ValueError, match="window"):
        motion_check._observations(-70, 22, stamp, issue)
