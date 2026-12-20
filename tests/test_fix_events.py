"""Tests for pseudo-operational CARQ events used by the updater comparator."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from aifs_tcint.data.preprocessing import PreprocessingError
from aifs_tcint.fixes.fix_events import (
    FIX_EVENT_SCHEMA,
    MULTIYEAR_FIX_EVENT_SCHEMA,
    build_fix_events,
    write_fix_events,
)


def _atcf_line(dtg: str, *, tau: int = 0, radius: str = "34") -> str:
    """Prepare the ATCF line fixture."""
    fields = [
        "EP",
        "08",
        dtg,
        "01",
        "CARQ",
        str(tau),
        "120N",
        "1500W",
        "40",
        "1000",
        "TS",
        radius,
        "AAA",
        "0",
        "0",
        "0",
        "0",
    ]
    return ", ".join(fields) + "\n"


def _deck_root(confined_tmp: Path) -> Path:
    """Prepare the deck root fixture."""
    root = confined_tmp / "decks"
    root.mkdir(parents=True)
    with gzip.open(root / "aep082023.dat.gz", "wt", encoding="ascii") as stream:
        stream.write(
            _atcf_line("2023081712", radius="34")
            + _atcf_line("2023081712", radius="50")
            + _atcf_line("2023081712", tau=6)
            + _atcf_line("2023081718")
        )
    return root


def test_build_fix_events_keeps_unique_tau_zero_cycles(confined_tmp):
    """Check build fix events keeps unique tau zero cycles."""
    events, audit = build_fix_events(
        storm_ids=["EP082023", "EP082023"], deck_root=_deck_root(confined_tmp)
    )

    assert [event["acquisition_end"] for event in events] == [
        "2023-08-17T12:00:00+00:00",
        "2023-08-17T18:00:00+00:00",
    ]
    assert all(event["modality"] == "fix" for event in events)
    assert all(event["available_at"] == event["acquisition_end"] for event in events)
    assert all(not event["realtime_dissemination_proven"] for event in events)
    assert audit["causal_boundary"]["tau_zero_only"] is True
    assert audit["causal_boundary"]["best_track_fields_used"] is False


def test_write_fix_events_publishes_hash_last(confined_tmp):
    """Check write fix events publishes hash last."""
    events, audit = build_fix_events(
        storm_ids=["EP082023"], deck_root=_deck_root(confined_tmp)
    )

    paths = write_fix_events(events, audit, confined_tmp / "output")

    assert paths["events"].is_file()
    published_audit = json.loads(paths["audit"].read_text())
    assert published_audit["schema"] == FIX_EVENT_SCHEMA
    assert len(published_audit["events_sha256"]) == 64


def test_multiyear_fix_events_bind_roles_and_reject_test_access(confined_tmp):
    """Check multiyear fix events bind roles and reject test access."""
    events, audit = build_fix_events(
        storm_ids=["EP082023"],
        deck_root=_deck_root(confined_tmp),
        temporal_roles={"EP082023": "calibration"},
    )

    assert audit["schema"] == MULTIYEAR_FIX_EVENT_SCHEMA
    assert audit["temporal_role_counts"] == {"fit": 0, "calibration": 1}
    assert {event["temporal_role"] for event in events} == {"calibration"}
    with pytest.raises(PreprocessingError, match="test-role preparation requires"):
        build_fix_events(
            storm_ids=["EP082023"],
            deck_root=_deck_root(confined_tmp / "blocked"),
            temporal_roles={"EP082023": "test"},
        )
