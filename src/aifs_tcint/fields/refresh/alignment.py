"""Map an unchanged forecast run and its operational updates onto one time line."""

import numpy as np
import pandas as pd

from ...paths import confine
from ..field_archive import ROOT
from ..spatial.archive import SPATIAL
from ..spatial.updates import difference
from .bulletins import updates


def matching_tiles(frame, period, steps):
    """Locate original AIFS forecasts at the observation time.

    Parameters
    ----------
    frame : pandas.DataFrame
        Reissue schedules including the original forecast task identifier.
    period : str
        Development or test.
    steps : numpy.ndarray
        Forecast leads in six-hour steps.

    Returns
    -------
    numpy.ndarray
        Indices of the forecast tiles for the same run and storm. Missing
        intermediate crops have index -1 and must be masked before use.
    """
    columns = ["task_id", "anchor_lead_hours", "sample_index"]
    runs = pd.read_csv(
        confine(ROOT / period / "queries.csv"), usecols=columns
    ).drop_duplicates()
    ids = np.load(confine(SPATIAL / period / "samples.npy"))
    lookup = runs.set_index(["task_id", "anchor_lead_hours"]).sample_index
    keys = pd.MultiIndex.from_arrays([frame.task_id, 6 * steps])
    return pd.Index(ids).get_indexer(lookup.reindex(keys).to_numpy())


def fixes(frame, period, scheduled=False):
    """Pair the original AIFS track with the latest available operational fix.

    Parameters
    ----------
    frame : pandas.DataFrame
        One reissue or fitting example per row, in clock order within a run.
    period : str
        Development or test archive.
    scheduled : bool, optional
        Start from the initial fix and read only public advisories for updates.

    Returns
    -------
    tuple
        Forecast track, initial and last available vectors, nominal hours
        since initialization, and an indicator for marine advisories.
    """
    with np.load(confine(SPATIAL / period / "observed/fixes.npz")) as bank:
        index = pd.Index(bank["snapshot"])
        first = index.get_indexer(frame.initial_snapshot)
        now = first if scheduled else index.get_indexer(frame.snapshot_id)
        if min(first.min(), now.min()) < 0:
            raise ValueError("Unknown operational snapshot")
        track = bank["track"]
        np.testing.assert_array_equal(track[first], track[now])
        carq = bank["latest"][:, np.r_[0:4, 7:21]]
        initial = carq[first]
        current = carq[now]
        steps = bank["step"]
        hours = (6 * steps[now]).astype(float)
        if steps[first].any() or (hours > frame.age.to_numpy() + 1e-6).any():
            raise ValueError("Invalid operational times")
    advised, offset = updates(frame)
    newer = offset > hours
    current[newer] = advised[newer]
    hours[newer] = offset[newer]
    return track[first], initial, current, hours, newer


def discrepancies(track, observed, hours):
    """Compute fix errors relative to time-interpolated AIFS predictions.

    Parameters
    ----------
    track : numpy.ndarray
        Initial AIFS trajectory with longitude, latitude, knots and hPa.
    observed : numpy.ndarray
        Operational vectors including motion and wind radii.
    hours : numpy.ndarray
        Time of each operational measurement relative to initialization.

    Returns
    -------
    numpy.ndarray
        Zonal and meridional offsets and motion differences in grid cells,
        wind and pressure discrepancies, and storm characteristics.
    """
    rows = np.arange(len(hours))
    step = np.floor(hours / 6).astype(int)
    start, end = track[rows, step], track[rows, step + 1]
    fraction = (hours / 6 - step)[:, None]
    drift = difference(end[:, :2], start[:, :2])
    offset = difference(observed[:, :2], start[:, :2]) - fraction * drift
    tendency = end[:, 2:4] - start[:, 2:4]
    intensity = observed[:, 2:4] - start[:, 2:4] - fraction * tendency
    motion = observed[:, 4:6] * (6 * 1.852 / 27.83)
    motion[:, 0] /= np.cos(np.deg2rad(observed[:, 1]))
    radii = observed[:, 6:] / np.repeat([120, 75, 40], 4)
    return np.column_stack(
        [
            offset,
            motion - drift,
            intensity / [15, 10],
            (observed[:, 2:4] - [60, 990]) / [35, 25],
            motion / 5,
            radii,
        ]
    )
