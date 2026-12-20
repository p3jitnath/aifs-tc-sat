"""Augment fit storms by revising an older run at a later observed issue time."""

from __future__ import annotations

import numpy as np
import pandas as pd


def delayed_pairs(issues: pd.DataFrame, forecasts: pd.DataFrame) -> tuple:
    """Link observations to older runs without changing the forecast validity.

    Parameters
    ----------
    issues : pandas.DataFrame
        Unique original snapshots in observation-bank order.
    forecasts : pandas.DataFrame
        Unique AIFS forecast samples with their original initialization times.

    Returns
    -------
    tuple
        Parent forecast snapshots, source observation snapshots, elapsed
        hours and a padded table of eligible new indices for each sample.
        No calibration or test storm receives a new observation.
    """
    times = pd.to_datetime(issues.as_of_time, utc=True, format="mixed")
    age = issues.anchor_lead_hours - issues.lead_from_as_of_hours
    fit = issues.storm_temporal_role.eq("fit")

    def keys(hours):
        """Index fixed-time training snapshots by storm and issue."""
        rows = np.flatnonzero((fit & age.eq(hours)).to_numpy())
        index = pd.MultiIndex.from_arrays([issues.storm_id.iloc[rows], times.iloc[rows]])
        if not index.is_unique:
            raise ValueError("Ambiguous training issue")
        return pd.Series(rows, index=index)

    fixed = {k: keys(k) for k in (0, 3)}
    init = pd.to_datetime(forecasts.initialization_time, utc=True)
    first = pd.MultiIndex.from_arrays([forecasts.storm_id, init])
    current = fixed[0].reindex(first, fill_value=-1).to_numpy()
    selected = np.full((len(forecasts), 5), -1, dtype=np.int64)
    anchors, donors, delays = [], [], []
    offset = len(issues)
    for slot, hours in enumerate((6, 9, 12, 15, 18)):
        when = init + pd.Timedelta(hours=hours)
        desired = pd.MultiIndex.from_arrays([forecasts.storm_id, when])
        donor = fixed[hours % 6].reindex(desired, fill_value=-1).to_numpy()
        remaining = pd.to_datetime(forecasts.valid_time, utc=True) - when
        ok = (
            forecasts.temporal_role.eq("fit")
            & (remaining >= pd.Timedelta(hours=6))
            & (current >= 0)
            & (donor >= 0)
        ).to_numpy()
        pairs, which = np.unique(
            np.stack([current[ok], donor[ok]], 1), axis=0, return_inverse=True
        )
        anchors.extend(pairs[:, 0])
        donors.extend(pairs[:, 1])
        delays.extend([hours] * len(pairs))
        selected[ok, slot] = which + offset
        offset += len(pairs)
    # Move unavailable slots to the right so each valid choice has the same probability.
    order = np.argsort(selected < 0, axis=1, kind="stable")
    return (
        np.asarray(anchors, dtype=int),
        np.asarray(donors, dtype=int),
        np.asarray(delays, dtype=int),
        np.take_along_axis(selected, order, axis=1),
    )
