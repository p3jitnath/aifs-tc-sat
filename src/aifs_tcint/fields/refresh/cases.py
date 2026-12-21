"""Select fixed-clock observation updates without consulting the analysis masks."""

import numpy as np
import pandas as pd

from ...paths import confine
from ..field_archive import ROOT
from ..spatial.archive import SPATIAL
from ..spatial.scores import _revision_pairs


def update_cases(
    period: str, include_short: bool = False, scheduled: bool = False
) -> pd.DataFrame:
    """Join each forecast to its initial and final issue on the original clock.

    Parameters
    ----------
    period : str
        Development joins the training years and 2023 calibration. Test
        selects the 2024–25 archive. The role column retains this distinction.
    include_short : bool, optional
        Include the six-hour forecasts for training a reconstruction at
        observation time. These are never scored as forecast updates.
    scheduled : bool, optional
        Reissue the same original run exactly six hours before validity.
        This separate sensitivity experiment does not import later runs.

    Returns
    -------
    pandas.DataFrame
        One row per forecast. Fit issues emulate a satellite update 30
        seconds before the next synoptic boundary. Calibration and evaluation
        keep exactly the last eligible updates of the original diagnostic.
    """
    if period not in ("development", "test"):
        raise ValueError("Expected development or test")
    q = pd.read_csv(confine(ROOT / period / "queries.csv"))
    records = pd.read_csv(
        confine(SPATIAL / period / "observed/snapshots.csv"), index_col="snapshot_id"
    )
    fit = q.storm_temporal_role.eq("fit")
    run = q[~fit].reset_index()
    _, before, after = _revision_pairs(run, records)
    held = run["index"].to_numpy()[before]
    current = run["index"].to_numpy()[after]
    initial = q.anchor_lead_hours.eq(q.lead_from_as_of_hours)
    training = np.flatnonzero(fit & initial & (include_short | q.anchor_lead_hours.ge(12)))
    first = np.concatenate([training, held])
    last = np.concatenate([training, current])
    if not initial.iloc[first].all() or q.sample_id.iloc[first].duplicated().any():
        raise ValueError("Issue pairs must be unique and begin at initialisation")
    np.testing.assert_array_equal(q.sample_id.iloc[first], q.sample_id.iloc[last])
    frame = (
        q.iloc[last]
        .reset_index(drop=True)
        .drop(columns=["target_wind_kt", "target_pressure_hpa"])
    )
    frame["initial_row"] = first
    frame["issue_row"] = last
    frame["initial_snapshot"] = q.snapshot_id.to_numpy()[first]
    stamp = pd.to_datetime(q.as_of_time, format="mixed", utc=True)
    start = stamp.iloc[first].reset_index(drop=True)
    issue = stamp.iloc[last].reset_index(drop=True).copy()
    issue.iloc[: len(training)] = (
        start.iloc[: len(training)] + pd.Timedelta(hours=6) - pd.Timedelta(seconds=30)
    )
    age = (issue - start).dt.total_seconds() / 3600
    frame["initial"] = start
    frame["issued"] = issue
    frame["age"] = age
    frame["remaining"] = frame.anchor_lead_hours - age
    frame = frame.drop(columns=["as_of_time", "lead_from_as_of_hours"])
    if (age <= 0).any() or (
        frame.remaining[~frame.storm_temporal_role.eq("fit")] < 6 - 1e-6
    ).any():
        raise ValueError("Invalid issue timing")
    if scheduled:
        if include_short:
            raise ValueError("Scheduled reissues require original leads of at least 12 hours")
        frame["age"] = frame.anchor_lead_hours - 6
        frame["remaining"] = 6.0
        frame["issued"] = start + pd.to_timedelta(frame.age, unit="h")
        if (frame.issued < issue).any():
            raise ValueError("The scheduled update predates its archived counterpart")
    ids = np.load(confine(SPATIAL / period / "samples.npy"))
    frame["tile"] = pd.Index(ids).get_indexer(frame.sample_index)
    if (frame.tile < 0).any():
        raise ValueError("Missing AIFS forecast tile")
    return frame
