"""Synchronise satellite scenes to known locations on the original AIFS track."""

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from ...paths import confine
from ..field_archive import ROOT
from ..spatial.archive import SPATIAL
from ..spatial.updates import difference
from .alignment import matching_tiles
from .cases import update_cases


def platform(hour, lon):
    """Select the operational GOES satellite at the forecast longitude.

    Parameters
    ----------
    hour : datetime.datetime
        Synoptic time of the forecast step.
    lon : float
        Longitude in degrees east between -180 and 180.

    Returns
    -------
    int or None
        GOES spacecraft number or None outside the supported area and dates.
    """
    east = 19 if hour >= datetime(2025, 4, 7, 15, tzinfo=UTC) else 16
    west = 18 if hour >= datetime(2023, 1, 4, 18, tzinfo=UTC) else 17
    if hour < datetime(2017, 12, 19, tzinfo=UTC):
        return None
    if (lon < -106 or lon > 150) and hour >= datetime(2019, 2, 13, tzinfo=UTC):
        return west
    return east if abs(lon + 75) < 64 else None


def scenes(period, scheduled=False):
    """Map initial and subsequent satellite observations to forecast issuance.

    Parameters
    ----------
    period : str
        Development or test archive.
    scheduled : bool, optional
        Use six hours remaining on the same forecast and verification set.

    Returns
    -------
    tuple
        Forecast rows, their scene indices, and one schedule per unique
        issue. All crop centres refer to the originally issued trajectory.
    """
    frame = update_cases(period, not scheduled, scheduled)
    keys = pd.MultiIndex.from_frame(frame[["task_id", "issued"]])
    issues = frame[~keys.duplicated()].reset_index(drop=True)
    indices = keys[~keys.duplicated()].get_indexer(keys)
    step = np.rint(issues.age.to_numpy() / 6).astype(int).clip(1, 3)
    with np.load(confine(SPATIAL / period / "observed/fixes.npz")) as bank:
        lookup = pd.Index(bank["snapshot"]).get_indexer(issues.initial_snapshot)
        if (lookup < 0).any():
            raise ValueError("Unknown forecast trajectory")
        track = bank["track"][lookup, :, :2]
    with np.load(confine(ROOT / period / "predictors.npz")) as predictors:
        issues["origin"] = predictors["initial_index"][issues.sample_index]
    issues["step"] = step
    issues["middle"] = matching_tiles(issues, period, step)
    issues["cycle"] = issues.initial + pd.to_timedelta(6 * step, unit="h")
    rows = np.arange(len(step))
    current = track[rows, step]
    drift = difference(current, track[rows, step - 1])
    for key, points in (("origin", track[:, 0]), ("update", current), ("drift", drift)):
        issues[key + "_x"], issues[key + "_y"] = points.T
    return frame, indices, issues


def eligible(initial, cutoff, acquired, created):
    """Check a satellite product against the actual observation cutoff.

    Parameters
    ----------
    initial : datetime.datetime or None
        Exclusive lower bound when processing new measurements.
    cutoff : datetime.datetime
        Latest allowed creation time, inclusive.
    acquired, created : str
        UTC acquisition end and processing timestamps.

    Returns
    -------
    bool
        Whether the product is eligible for this forecast.
    """
    end = datetime.fromisoformat(str(acquired))
    ready = datetime.fromisoformat(str(created))
    return (initial is None or initial < end) and end <= ready <= cutoff
