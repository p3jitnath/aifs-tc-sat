"""Check advisory clocks and satellite geometry on small synthetic examples."""

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from aifs_tcint.fields.refresh import bulletins
from aifs_tcint.fields.refresh.alignment import discrepancies
from aifs_tcint.fields.refresh.scenes import eligible, platform
from aifs_tcint.fields.refresh.winds import _profile, wind_grid


def _advisory():
    """Supply a minimal synthetic current advisory with one wind radius."""
    return dict(
        storm_id="AL012022",
        stamp="20220905 0300",
        current=(
            "AL012022\n0300 UTC MON SEP 05 2022\n"
            "CENTER LOCATED NEAR 13.4N  62.5W AT 05/0300Z\n"
            "PRESENT MOVEMENT TOWARD THE WEST OR 270 DEGREES AT  12 KT\n"
            "ESTIMATED MINIMUM CENTRAL PRESSURE 982 MB\n"
            "MAX SUSTAINED WINDS   65 KT\n"
            "34 KT....... 60NE  80SE  25SW   0NW.\n"
        ),
    )


def test_verifiable_advisory():
    """Extract observed quadrants, zonal motion, wind and pressure in order."""
    stamp, fix = bulletins.parse(_advisory(), "AL012022")
    assert stamp == datetime(2022, 9, 5, 3, tzinfo=UTC)
    np.testing.assert_allclose(
        fix[:10], [-62.5, 13.4, 65, 982, -12, 0, 60, 80, 25, 0], atol=1e-6
    )
    assert not fix[10:].any()


@pytest.mark.parametrize(
    "replace",
    [
        ("05/0300Z", "04/0300Z"),
        ("CENTER", "CORRECTED CENTER"),
        ("AL012022", "AL022022"),
        ("0300 UTC", "0400 UTC"),
    ],
)
def test_reject_ambiguous_times_and_storms(replace):
    """Exclude corrected advisories and mismatches between index and report."""
    item = _advisory()
    item["current"] = item["current"].replace(*replace)
    assert bulletins.parse(item, "AL012022") is None


def test_apply_dissemination_lag(monkeypatch, tmp_path):
    """Withhold the advisory until the assumed thirty minutes have elapsed."""
    folder = tmp_path / "nhc"
    folder.mkdir()
    (folder / "AL012022.json").write_text(json.dumps([_advisory()]))
    monkeypatch.setattr(bulletins, "OUT", tmp_path)
    start = datetime(2022, 9, 5, tzinfo=UTC)
    frame = pd.DataFrame(
        {
            "storm_id": ["AL012022"] * 3,
            "initial": [start, start, start + timedelta(hours=3)],
            "issued": [start + timedelta(minutes=i) for i in [209, 210, 240]],
        }
    )
    values, hours = bulletins.updates(frame)
    np.testing.assert_array_equal(hours, [0, 3, 0])
    np.testing.assert_array_equal(values[:, 2], [0, 65, 0])


def test_interpolate_centre_across_dateline():
    """Express errors at the advisory time using the same initial track."""
    track = np.array([[[179, 10, 40, 1000], [-179, 11, 60, 990]]], float)
    observed = np.zeros((1, 18))
    observed[0, :4] = [-179.75, 10.25, 65, 985]
    values = discrepancies(track, observed, np.array([3]))
    np.testing.assert_allclose(values[0, :2], [1, -1])
    np.testing.assert_allclose(values[0, 4:6], [1, -1])


def test_platform_and_issue_cutoff():
    """Restrict the latest scan to the correct satellite and creation time."""
    hour = datetime(2025, 7, 3, 6, tzinfo=UTC)
    assert platform(hour, -70) == 19
    assert platform(hour, -120) == 18
    earlier = (hour - timedelta(minutes=10)).isoformat()
    ready = (hour - timedelta(minutes=6)).isoformat()
    assert eligible(None, hour, earlier, ready)
    assert not eligible(hour, hour, earlier, ready)
    assert not eligible(None, hour - timedelta(minutes=7), earlier, ready)
    assert not eligible(None, hour, ready, earlier)


def test_interpolate_wind_at_uneven_pressure_levels():
    """Reconstruct an affine wind profile including log-pressure variation."""
    grid = np.zeros((57, 32, 32))
    y, x = np.indices((32, 32))
    grid[10] = x
    grid[11] = 2 * y
    grid[37] = x + 4
    grid[38] = 2 * y + 2
    value = _profile(np.array([3.25]), np.array([4.5]), np.array([np.sqrt(500 * 600)]), grid)
    np.testing.assert_allclose(value[:, 0], [5.25, 10])


def test_deposit_ignores_out_of_crop_vectors_and_empty_cells():
    """Avoid wraparound at grid edges and retain signed innovations."""
    forecast = np.zeros((57, 32, 32))
    forecast[10] = 2
    vectors = np.array([[0, 0, 500, 6, -4, 10], [0, 0, 500, -30, 25, 10]], float)
    xy = np.array([[0, 0], [30, 1]], float)
    grid = wind_grid(vectors, xy, forecast)
    assert np.count_nonzero(grid[11]) == 4
    np.testing.assert_allclose(grid[8], grid[11])
    np.testing.assert_allclose(grid[9], -grid[11])
    assert not wind_grid(vectors[:0], xy[:0], forecast).any()


def test_infrared_scale_and_support():
    """Preserve zero padding and subpixel variability in temperature features."""
    import torch

    from aifs_tcint.fields.refresh.clouds import brightness

    image = torch.zeros(1, 10, 3, 4)
    image[:, 0, 2, 3] = 30
    image[:, 6, 2, 3] = 4
    image[:, 9, 2, 3] = 1
    z = brightness(image)
    assert z.shape == (1, 16, 3, 4)
    assert z[0, 0, 2, 3] == 1
    assert z[0, 6, 2, 3] == 0.5
    assert z[0, 9, 2, 3] == 1
    assert z[0, :, 0, 0].count_nonzero() == 0
