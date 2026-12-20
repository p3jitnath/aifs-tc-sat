"""Integrity tests for the immutable matched 2023 updater replay."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from aifs_tcint.data.preprocessing import PreprocessingError
from aifs_tcint.updater.multimodal_updater import UpdaterEvent
from aifs_tcint.updater.updater_replay import (
    UPDATER_REPLAY_SCHEMA,
    _filter_events,
    build_matched_replay,
)

ROOT = Path("outputs/updater-replay/2023-unified-seed42-v1")


@pytest.mark.skipif(
    not ROOT.is_dir(),
    reason="requires the unified 2023 prediction archive",
)
def test_matched_replay_is_complete_unique_and_finite():
    """Check matched replay is complete unique and finite."""
    prediction_path = ROOT / "predictions.csv"
    audit = json.loads((ROOT / "audit.json").read_text())
    frame = pd.read_csv(prediction_path)

    assert audit["schema"] == UPDATER_REPLAY_SCHEMA
    assert audit["rows"] == len(frame) == 30_909
    assert audit["storms"] == frame["storm_id"].nunique() == 30
    assert audit["folds"] == [0, 1, 2, 3, 4]
    assert (
        hashlib.sha256(prediction_path.read_bytes()).hexdigest() == audit["predictions_sha256"]
    )
    assert not frame.duplicated(["snapshot_id", "sample_id", "outer_fold"]).any()
    numeric = frame.select_dtypes(include=[np.number])
    assert np.isfinite(numeric.drop(columns=["ri_label"]).to_numpy()).all()
    assert all(audit["invariants"].values())


@pytest.mark.skipif(
    not ROOT.is_dir(),
    reason="requires the unified 2023 prediction archive",
)
def test_empty_event_snapshots_reproduce_baseline_exactly():
    """Check empty event snapshots reproduce baseline exactly."""
    frame = pd.read_csv(ROOT / "predictions.csv")
    event_count = frame[
        ["fix_event_count", "geo_event_count", "pmw_event_count", "sar_event_count"]
    ].sum(axis=1)
    empty = frame[event_count == 0]

    assert len(empty) > 0
    np.testing.assert_array_equal(empty["fix_only_wind_kt"], empty["baseline_wind_kt"])
    np.testing.assert_array_equal(empty["full_wind_kt"], empty["baseline_wind_kt"])
    np.testing.assert_array_equal(
        empty["fix_only_pressure_hpa"], empty["baseline_pressure_hpa"]
    )
    np.testing.assert_array_equal(empty["full_pressure_hpa"], empty["baseline_pressure_hpa"])


def test_declared_full_modality_subset_filters_without_reordering():
    """Check declared full modality subset filters without reordering."""
    timestamp = datetime(2023, 1, 1, tzinfo=UTC)

    def event(event_id: str, modality: str, channels: int) -> UpdaterEvent:
        """Construct an observation for the requested replay checkpoint."""
        shape = (channels, 1, 1) if modality == "fix" else (channels, 2, 2)
        return UpdaterEvent(
            event_id=event_id,
            modality=modality,
            acquisition_end=timestamp,
            available_at=timestamp,
            values=np.zeros(shape, dtype=np.float32),
            mask=np.ones(shape, dtype=bool),
        )

    events = [
        event("fix-1", "fix", 4),
        event("geo-1", "geo", 16),
        event("pmw-1", "pmw", 4),
    ]

    selected = _filter_events(events, "full", frozenset({"fix", "pmw"}))

    assert [event.modality for event in selected] == ["fix", "pmw"]
    assert [event.modality for event in _filter_events(events, "fix_only")] == ["fix"]


@pytest.mark.parametrize("modalities", [(), ("invalid",)])
def test_replay_rejects_invalid_full_modality_sets_before_loading(modalities):
    """Check replay rejects invalid full modality sets before loading."""
    with pytest.raises(PreprocessingError, match="non-empty subset"):
        build_matched_replay(
            episode_dir="unused",
            fix_model_dir="unused",
            full_model_dir="unused",
            full_modalities=modalities,
        )
