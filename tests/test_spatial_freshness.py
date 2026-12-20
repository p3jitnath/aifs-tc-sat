"""Check same-time replays with the initial operational fix and imagery."""

import numpy as np
import pandas as pd
import pytest

from aifs_tcint.fields.spatial.freshness import _replay_batches, _summarize
from aifs_tcint.fields.spatial.updates import initial_snapshots


def _issues():
    """List two cycles of the same storm out of order, both covering 06 UTC."""
    return pd.DataFrame(
        {
            "task_id": ["a", "b", "a", "b"],
            "storm_id": ["AL01"] * 4,
            "as_of_time": pd.to_datetime(
                [
                    "2024-08-01 06:00",
                    "2024-08-01 12:00",
                    "2024-08-01 00:00",
                    "2024-08-01 06:00",
                ],
                utc=True,
            ),
            "anchor_lead_hours": [12, 18, 24, 12],
            "lead_from_as_of_hours": [6, 12, 24, 12],
        },
        index=[7, 9, 10, 12],
    )


def test_initial_snapshots_use_only_the_original_cycle():
    """The same storm and observation time may belong to different model runs."""
    issues = _issues()
    np.testing.assert_array_equal(initial_snapshots(issues), [2, 3, 2, 3])
    with pytest.raises(ValueError, match="Missing initial"):
        initial_snapshots(issues.drop(12))
    with pytest.raises(ValueError, match="Ambiguous initial"):
        initial_snapshots(pd.concat([issues, issues.loc[[10]]]))
    issues.loc[9, "storm_id"] = "AL02"
    with pytest.raises(ValueError, match="multiple storms"):
        initial_snapshots(issues)


def test_initial_snapshots_reject_future_or_mistimed_evidence():
    """Reject a clock inconsistent with the time remaining to validity."""
    issues = _issues()
    issues.loc[7, "as_of_time"] -= pd.Timedelta(hours=7)
    with pytest.raises(ValueError, match="AIFS clock"):
        initial_snapshots(issues)


def test_refresh_score_matches_coverage_and_weights_cyclones_equally():
    """One frequently updated storm must not outweigh a less frequent storm."""
    frame = pd.DataFrame(
        dict(storm_id=["a", "a", "b", "c"], ri_label=[1, 0, 1, 0]), index=[4, 7, 8, 9]
    )
    held = np.full((4, 28), 4.0)
    held[-1] = np.nan
    fresh = held.copy()
    fresh[:2] = 2
    summary = _summarize(
        frame, held, held, fresh, np.ones(28), np.array([True, True, False, True])
    )
    assert summary["all"]["forecasts"] == 3
    assert summary["all"]["all_fields"]["storms"] == 2
    assert summary["all"]["all_fields"]["fresh_vs_held"]["reduction_pct"] == 25
    assert summary["unchanged_fix"]["surface"]["fresh_vs_held"]["reduction_pct"] == 50
    assert summary["ri"]["forecasts"] == 2
    fresh[1, 3] = np.nan
    with pytest.raises(ValueError, match="coverage"):
        _summarize(frame, held, held, fresh, np.ones(28), np.ones(4, bool))


def test_replay_preserves_batch_shapes_and_excludes_padding_from_scores():
    """Keep the short final block distinct from the standard 192-forecast block."""
    positions = np.array([1, 190, 192, 194])
    batches = list(_replay_batches(positions, 195))
    assert [(len(idx), n) for idx, n in batches] == [(192, 2), (3, 2)]
    np.testing.assert_array_equal(np.concatenate([idx[:n] for idx, n in batches]), positions)
    assert len(list(_replay_batches(np.arange(192), 192))) == 1
    with pytest.raises(ValueError, match="unique sorted"):
        list(_replay_batches(np.array([3, 3]), 4))
