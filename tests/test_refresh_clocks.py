"""Prove that the clock, storm and forecast stay fixed when updating observations."""

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from aifs_tcint.fields.refresh import aircraft, reports
from aifs_tcint.fields.spatial.updates import Observations


def _message():
    """Create a centre crossing transmitted after the following synoptic boundary."""
    return dict(
        stamp="2020-10-01T00:04:00+00:00",
        text=(
            "URNT12 KNHC 010004\nVORTEX DATA MESSAGE   AL012020\n"
            "A. 30/23:35:40Z\nB. 16.94 DEG N 051.70 DEG W\nD. 936 MB\n"
        ),
    )


def test_midnight_transmission_and_coordinates():
    """Resolve a previous-month crossing independently of the report time."""
    item = aircraft.parse(_message())
    assert item["measured"] == datetime(2020, 9, 30, 23, 35, 40, tzinfo=UTC)
    assert item["ready"] == datetime(2020, 10, 1, 0, 4, tzinfo=UTC)
    assert item["lon"] == -51.7
    assert item["lat"] == 16.94
    assert item["mslp"] == 936


def test_old_aircraft_format():
    """Use degrees, minutes and the historical pressure line."""
    record = _message()
    record["text"] = (
        record["text"]
        .replace("16.94 DEG N 051.70 DEG W", "16 DEG 30 MIN N\n  051 DEG 15 MIN W")
        .replace("D. 936 MB", "D. 89 KT\nH. EXTRAP 941 MB")
    )
    value = aircraft.parse(record)
    assert value["lat"] == 16.5
    assert value["lon"] == -51.25
    assert value["mslp"] == 941


@pytest.mark.parametrize(
    "old,new",
    [
        ("010004", "010009"),
        ("KNHC", "BAD"),
        ("010004", "010004 CCA"),
        ("30/23", "01/23"),
        ("30/23", "28/23"),
    ],
)
def test_reject_malformed_or_unverifiable_reports(old, new):
    """Require a consistent, timely bulletin with no subsequent correction."""
    item = _message()
    item["text"] = item["text"].replace(old, new)
    assert aircraft.parse(item) is None


def test_hold_until_transmission_and_delay(tmp_path, monkeypatch):
    """Prevent a pre-cutoff crossing reported after cutoff from influencing the map."""
    (tmp_path / "test.json").write_text(json.dumps([_message()]))
    monkeypatch.setattr(aircraft, "ROOT", tmp_path)
    t = datetime(2020, 10, 1, tzinfo=UTC)
    frame = pd.DataFrame(
        {
            "initial": [t - timedelta(hours=6)] * 3,
            "issued": [t, t + timedelta(minutes=9), t + timedelta(minutes=10)],
            "storm_id": ["AL012020", "AL012020", "AL022020"],
        }
    )
    current = np.zeros((3, 18))
    current[:, 2] = 60
    original = current.copy()
    updated, hours, used = aircraft.incorporate(frame, current, np.zeros(3))
    np.testing.assert_array_equal(used, [False, True, False])
    np.testing.assert_array_equal(original, current)
    np.testing.assert_array_equal(updated[:, 2], current[:, 2])
    assert 5.5 < hours[1] < 6 and updated[1, 3] == 936


def test_nominal_clock_is_an_explicit_sensitivity(monkeypatch):
    """Restrict a nominal CARQ vector to its own storm and exact analysis cycle."""
    end = datetime(2023, 9, 1, 12, tzinfo=UTC)
    frame = pd.DataFrame(
        dict(
            storm_id=["AL012023", "AL022023"],
            issued=[end, end],
            age=[12.0, 12.0],
            remaining=[6.0, 6.0],
        )
    )

    def fixtures(*args, **kwargs):
        """Supply initial positions and no usable later marine fix."""
        return (
            np.zeros((2, 5, 4)),
            np.zeros((2, 18)),
            np.zeros((2, 18)),
            np.zeros(2),
            np.zeros(2, dtype=bool),
        )

    monkeypatch.setattr(reports, "fixes", fixtures)
    deck = {
        ("AL012023", end): [-80, 15, 80, 975] + [0] * 17,
        ("AL022023", end + timedelta(hours=6)): [-60, 14, 70, 980] + [0] * 17,
    }
    monkeypatch.setattr(reports, "_nominal_decks", lambda _: deck)
    public = reports.operational(frame, "test", "scheduled", False)
    nominal = reports.operational(frame, "test", "nominal", False)
    np.testing.assert_array_equal(public.current[:, 2], [0.0, 0.0])
    np.testing.assert_array_equal(nominal.current[:, 2], [80.0, 0.0])
    np.testing.assert_array_equal(nominal.hours, [12.0, 0.0])
    with pytest.raises(ValueError, match="six hours"):
        reports.operational(frame.assign(remaining=12), "test", "scheduled", False)


def test_artificial_age_only_for_held_snapshots():
    """Keep the original fresh timestamp when recording a later update."""
    with pytest.raises(ValueError, match="fixed observation age"):
        Observations("development", None, fixed_age=12)
    with pytest.raises(ValueError, match="fixed observation age"):
        Observations("development", None, hold_initial=True, fixed_age=1)
