"""Integrity tests for the immutable 2023 updater episode index."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from aifs_tcint.updater.updater_episodes import UPDATER_EPISODE_SCHEMA

ROOT = Path("outputs/updater-episodes/2023-unified-v1")

pytestmark = pytest.mark.skipif(
    not ROOT.is_dir(),
    reason="requires the unified 2023 episode archive",
)


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_artifacts():
    """Load artifacts for the test case."""
    audit = json.loads((ROOT / "audit.json").read_text())
    events = json.loads((ROOT / "events.json").read_text())
    snapshots = [
        json.loads(line) for line in (ROOT / "snapshots.jsonl").read_text().splitlines()
    ]
    with (ROOT / "queries.csv").open(newline="") as stream:
        queries = list(csv.DictReader(stream))
    return audit, events, snapshots, queries


def test_episode_artifact_hashes_and_counts_reconcile():
    """Check episode artifact hashes and counts reconcile."""
    audit, events, snapshots, queries = _load_artifacts()

    assert audit["schema"] == UPDATER_EPISODE_SCHEMA
    assert audit["snapshots"] == len(snapshots) == 14_511
    assert audit["queries"] == len(queries) == 30_909
    assert audit["events"] == len(events) == 14_159
    assert len({row["snapshot_id"] for row in snapshots}) == len(snapshots)
    for name, digest in audit["artifacts"].items():
        assert _sha256(ROOT / name) == digest
    assert all(audit["invariants"].values())


def test_every_retained_event_is_causal_for_its_snapshot():
    """Check every retained event is causal for its snapshot."""
    _, events, snapshots, _ = _load_artifacts()

    for snapshot in snapshots:
        as_of = datetime.fromisoformat(snapshot["as_of_time"])
        for event_id in snapshot["event_ids"]:
            event = events[event_id]
            assert event["storm_id"] == snapshot["storm_id"]
            assert datetime.fromisoformat(event["acquisition_end"]) <= as_of
            assert datetime.fromisoformat(event["available_at"]) <= as_of


def test_fold_baselines_cover_all_samples_with_disjoint_roles():
    """Check fold baselines cover all samples with disjoint roles."""
    _, _, _, queries = _load_artifacts()
    sample_count = 1_154
    query_sample_indices = {int(row["sample_index"]) for row in queries}
    assert query_sample_indices <= set(range(sample_count))

    for outer_fold in range(5):
        with np.load(ROOT / f"baseline-fold-{outer_fold}.npz") as payload:
            assert payload["blend_wind"].shape == (sample_count,)
            assert payload["blend_pressure"].shape == (sample_count,)
            fit_folds = set(int(value) for value in payload["fit_folds"])
            validation_fold = int(payload["validation_fold"])
            assert outer_fold not in fit_folds
            assert validation_fold not in fit_folds
            assert outer_fold != validation_fold
            assert fit_folds | {validation_fold, outer_fold} == set(range(5))
            assert 0.0 < float(payload["ri_climatology"]) < 1.0
