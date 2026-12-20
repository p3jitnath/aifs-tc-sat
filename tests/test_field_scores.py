"""Pairing, storm weighting and bootstrap checks for field verification."""

import numpy as np
import pandas as pd
import pytest

from aifs_tcint.fields.field_scores import compare, match, scalar_scores


def test_replay_requires_one_to_one_labels():
    """Order may change between replays, but identities and labels cannot."""
    frame = pd.DataFrame(
        dict(
            storm_id=["a", "b"],
            sample_id=["1", "2"],
            snapshot_id=["3", "4"],
            valid_time=["x", "y"],
            ri_label=[1, np.nan],
            target_wind_kt=[40, 50],
            target_pressure_hpa=[998, 987],
        )
    )
    aligned = match(frame, frame.iloc[::-1])
    np.testing.assert_array_equal(aligned.storm_id, frame.storm_id)
    with pytest.raises(ValueError):
        match(frame, frame.iloc[[0, 0]])
    with pytest.raises(AssertionError):
        match(frame, frame.assign(ri_label=[0, np.nan]))


def test_storm_balanced_metrics():
    """Duplicating revisions within one cyclone does not change its total weight."""
    frame = pd.DataFrame(
        dict(
            storm_id=["a", "a", "b"],
            target_wind_kt=[40.0, 40.0, 40.0],
            wind=[44.0, 44.0, 42.0],
            pressure=[999.0, 999.0, 999.0],
            target_pressure_hpa=[998.0, 998.0, 998.0],
            ri_label=[1.0, 1.0, 0.0],
            ri=[0.8, 0.8, 0.1],
        )
    )
    scores, alerts = scalar_scores(frame, "", 0.20)
    assert scores.wind.mean() == 3
    assert scores.brier.mean() == pytest.approx(0.025)
    assert alerts["prevalence"] == pytest.approx(0.5)
    assert alerts["precision"] == alerts["recall"] == 1
    pair = compare(scores, scores)
    assert pair["ri_wind"]["storms"] == 1
    assert pair["wind"]["lower"] == pair["wind"]["upper"] == 0
