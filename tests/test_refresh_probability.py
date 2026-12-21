"""Check isolation of the initial forecast and the two new information sources."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from aifs_tcint.fields.field_archive import digest
from aifs_tcint.fields.refresh import probability
from aifs_tcint.fields.spatial import risk


def test_held_probability_identical_when_updates_missing(monkeypatch):
    """An absent sensor with a nonzero training mean must have no contribution."""
    torch.manual_seed(18)
    groups = [torch.rand(4, 6) for _ in range(6)]
    active = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=torch.bool)
    stats = [(torch.ones(6), torch.ones(6))] * 6
    scaled = probability._normalise(groups, active, stats)
    assert not scaled[-1][[0, 2]].count_nonzero()
    assert not scaled[-2][[0, 1]].count_nonzero()
    frame = pd.DataFrame(
        dict(sample_id=list("abcd"), storm_id="E", issued="t", valid_time="v")
    )
    monkeypatch.setattr(probability, "_groups", lambda *args: (groups, active))
    monkeypatch.setattr(probability, "_initial", lambda *args: np.full(4, 0.25))
    state = dict(
        statistics=stats,
        members={1: risk._RiskModel([6] * 6).state_dict()},
        prior_sha256="prior",
        weight=0.33,
    )
    result = probability.predict(SimpleNamespace(frame=frame), "test", state)
    assert result.updated[0] == 0.25
    assert result.updated[3] != 0.25
    np.testing.assert_allclose(
        result.updated, 0.25 + 0.33 * (result.observed - result.control)
    )
    assert "ri_label" not in result


def test_prior_selects_original_query_only(confined_tmp, monkeypatch):
    """Select an initial probability without accidentally using a later revision."""
    folder = confined_tmp / "development"
    folder.mkdir()
    monkeypatch.setattr(risk, "RISK", confined_tmp)
    prior = pd.DataFrame(
        dict(
            sample_id=["a", "a", "b"],
            snapshot_id=["1i", "1t", "2i"],
            anchor_lead_hours=[12] * 3,
            lead_from_as_of_hours=[12, 6, 12],
            updated=[0.3, 0.9, 0.1],
        )
    )
    path = folder / "probabilities.csv"
    prior.to_csv(path, index=False)
    score = dict(forecasts_sha256=digest(path), freeze_sha256="p")
    (folder / "scores.json").write_text(json.dumps(score))
    frame = pd.DataFrame(dict(sample_id=["b", "a"], initial_snapshot=["2i", "1i"]))
    np.testing.assert_allclose(probability._initial(frame, "development", "p"), [0.1, 0.3])
    with pytest.raises(ValueError, match="Changed initial"):
        probability._initial(frame, "development", "wrong")


def test_probability_score_drops_unverified_and_unknown_events():
    """Keep the probability population and event counts distinct from the map scores."""
    frame = pd.DataFrame(
        dict(
            sample_id=list("abcde"),
            storm_id=list("AABBC"),
            ri_label=[1, 0, 1, np.nan, 0],
            valid_time=list("vwxyz"),
        )
    )
    forecast = frame.drop(columns="ri_label").assign(
        previous=[0.3, 0.4, 0.2, 0.8, 0.99],
        updated=[0.8, 0.1, 0.7, 0.3, 0.2],
        control=0.5,
        observed=0.25,
    )
    scores = probability.compare(forecast, frame, np.array([True] * 4 + [False]))
    assert scores["labelled"] == 3 and scores["positive_storms"] == 2
    assert scores["times"] == 2 and scores["fresh"]["ap"] == 1
    assert scores["brier_change"]["difference"] < 0
    assert scores["ap_change"]["difference"] > 0
    assert scores["held"]["false_alarms"] == 1 and scores["fresh"]["false_alarms"] == 0


def test_probability_training_excludes_calibration_cyclones():
    """Forbid fitting the probability response on a calibration or test case."""
    frame = pd.DataFrame(dict(storm_temporal_role=["fit", "test"], remaining=[6, 6]))
    with pytest.raises(ValueError, match="fitting storms"):
        probability.fit(SimpleNamespace(frame=frame))
