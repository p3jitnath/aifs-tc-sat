"""Construct operational updates under recorded, scheduled and nominal clocks."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np

from ..field_archive import inventory
from ..spatial.fixes import _deck, _track
from .aircraft import incorporate
from .alignment import fixes

CLOCKS = ("archived", "scheduled", "nominal")


class Fixes(NamedTuple):
    """Record the original trajectory and both operational observations.

    Attributes
    ----------
    track : numpy.ndarray
        Original AIFS trajectory for each forecast.
    initial, current : numpy.ndarray
        Operational vectors at the start and at the update.
    hours : numpy.ndarray
        Observation times relative to the initial forecast.
    source : numpy.ndarray
        Origin of the last position. Aircraft may retain advisory wind values.
    """

    track: np.ndarray
    initial: np.ndarray
    current: np.ndarray
    hours: np.ndarray
    source: np.ndarray


def _nominal_decks(period):
    """Read one verified CARQ archive per storm independently of later AIFS runs."""
    frame, hashes = inventory(period)

    def job(row):
        """Locate the hashed deck associated with a storm's first forecast."""
        path = str(Path(row.patch_uri).with_name("manifest.json"))
        _, source = _track((row.storm_id, path, hashes[path]))
        return _deck(source)

    archive = {}
    unique = frame.drop_duplicates("storm_id")
    with ThreadPoolExecutor(max_workers=6) as pool:
        for records in pool.map(job, unique.itertuples()):
            archive.update(records)
    return archive


def operational(frame, period, clock, aircraft=True):
    """Join current fixes without changing initial forecast trajectories.

    Parameters
    ----------
    frame : pandas.DataFrame
        Matching forecast schedules from update_cases.
    period : str
        Development or test archive.
    clock : str
        Archived uses the original issue times. Scheduled uses the same
        valid times and a six-hour lead, with public reports only. Nominal
        additionally assumes that CARQ arrives at its exact valid time,
        which the historical A-deck cannot establish.
    aircraft : bool, optional
        Allow transmitted aircraft fixes in addition to marine advisories.

    Returns
    -------
    Fixes
        A single initial forecast and a pair of observed states per case.
    """
    if clock not in CLOCKS:
        raise ValueError("Unknown update clock")
    if clock != "archived" and not frame.remaining.eq(6).all():
        raise ValueError("The scheduled comparison requires six hours remaining")
    track, initial, current, hours, advisory = fixes(
        frame, period, scheduled=clock != "archived"
    )
    source = np.select([advisory, hours > 0], ["marine", "archived"], default="initial")
    if aircraft:
        current, hours, air = incorporate(frame, current, hours)
        source[air] = "aircraft"
    if clock == "nominal":
        archive = _nominal_decks(period)
        for i, row in enumerate(frame.itertuples()):
            record = archive.get((row.storm_id, row.issued))
            if record is None:
                continue
            fix = np.asarray(record)[np.r_[0:4, 7:21]]
            if not np.isfinite(fix[:4]).all() or min(fix[2:4]) <= 0:
                continue
            current[i] = np.nan_to_num(fix)
            hours[i] = row.age
            source[i] = "nominal"
    if not (np.isfinite(hours) & (hours >= 0) & (hours <= frame.age.to_numpy() + 1e-6)).all():
        raise ValueError("Unusable fix time")
    if not np.isfinite(current).all():
        raise ValueError("Invalid operational vectors")
    return Fixes(track, initial, current, hours, source)
