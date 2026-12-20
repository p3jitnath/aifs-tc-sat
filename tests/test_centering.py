"""High-value tests for causal storm-centre selection."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

import pytest

from aifs_tcint.observations.centering import (
    CenterCandidate,
    candidate_from_observation_record,
    select_center,
)
from aifs_tcint.schema import NON_CAUSAL_CENTER_SOURCES, Modality, ObservationRecord

BASE = datetime(2024, 9, 1, 12, 0, 0, tzinfo=UTC)


def _at(minutes: float) -> datetime:
    """Prepare the at fixture."""
    return BASE + timedelta(minutes=minutes)


def _candidate(**overrides) -> CenterCandidate:
    """Prepare the candidate fixture."""
    values = {
        "candidate_id": "c1",
        "storm_id": "AL092024",
        "source": "operational_fix",
        "valid_time": _at(10),
        "available_time": _at(11),
        "lat": 25.0,
        "lon": -70.0,
    }
    values.update(overrides)
    return CenterCandidate(**values)


def _fix_record(**overrides) -> ObservationRecord:
    """Prepare the fix record fixture."""
    values = {
        "observation_id": "fix-1",
        "storm_id": "AL092024",
        "modality": Modality.FIX,
        "source": "NHC_FIX",
        "sensor": "FIX",
        "product": "storm_fix",
        "processing_level": "L2",
        "acquisition_start": _at(9),
        "acquisition_end": _at(10),
        "available_at": _at(11),
        "uri": "fixes/AL092024/20240901T120000.csv",
        "center_lat": 25.0,
        "center_lon": -70.0,
        "center_source": "operational_fix",
    }
    values.update(overrides)
    return ObservationRecord(**values)


def test_availability_and_validity_boundaries_are_causal():
    """Check availability and validity boundaries are causal."""
    exact = _candidate(candidate_id="exact", valid_time=_at(20), available_time=_at(20))
    unavailable = _candidate(candidate_id="unavailable", available_time=_at(20.1))
    future_valid = _candidate(
        candidate_id="future-valid", valid_time=_at(21), available_time=_at(10)
    )

    selected = select_center([exact], storm_id="AL092024", as_of=_at(20))
    assert selected is not None
    assert selected.candidate_id == "exact"
    assert select_center([unavailable], storm_id="AL092024", as_of=_at(20)) is None
    assert select_center([future_valid], storm_id="AL092024", as_of=_at(20)) is None


def test_source_precedence_and_latest_position_are_applied():
    """Check source precedence and latest position are applied."""
    candidates = [
        _candidate(candidate_id="old-fix", valid_time=_at(5)),
        _candidate(candidate_id="new-fix", valid_time=_at(10)),
        _candidate(candidate_id="track", source="aifs_track", valid_time=_at(15)),
        _candidate(
            candidate_id="extrapolation",
            source="causal_extrapolation",
            valid_time=_at(19),
        ),
    ]
    selected = select_center(candidates, storm_id="AL092024", as_of=_at(20))
    assert selected is not None
    assert selected.candidate_id == "new-fix"


def test_future_fix_cannot_displace_an_available_track():
    """Check future fix cannot displace an available track."""
    future_fix = _candidate(
        candidate_id="future-fix", valid_time=_at(30), available_time=_at(10)
    )
    track = _candidate(
        candidate_id="track",
        source="aifs_track",
        valid_time=_at(15),
        available_time=_at(10),
    )
    selected = select_center(
        [future_fix, track], storm_id="AL092024", as_of=_at(20)
    )
    assert selected is not None
    assert selected.candidate_id == "track"


def test_selection_is_order_invariant_and_future_injection_safe():
    """Check selection is order invariant and future injection safe."""
    candidates = [
        _candidate(candidate_id=f"c{index}", valid_time=_at(10 + index))
        for index in range(4)
    ]
    reference = select_center(candidates, storm_id="AL092024", as_of=_at(20))
    rng = random.Random(42)
    for _ in range(20):
        shuffled = candidates[:]
        rng.shuffle(shuffled)
        shuffled.append(
            _candidate(
                candidate_id=f"future-{rng.randrange(1_000_000)}",
                valid_time=_at(30),
                available_time=_at(30),
            )
        )
        assert select_center(shuffled, storm_id="AL092024", as_of=_at(20)) == reference


def test_ties_have_one_deterministic_identity():
    """Check ties have one deterministic identity."""
    candidates = [
        _candidate(candidate_id="z", valid_time=_at(10), available_time=_at(11)),
        _candidate(candidate_id="a", valid_time=_at(10), available_time=_at(11)),
    ]
    selected = select_center(candidates, storm_id="AL092024", as_of=_at(20))
    assert selected is not None
    assert selected.candidate_id == "a"


def test_cross_storm_and_empty_pools_do_not_fabricate_a_centre():
    """Check cross storm and empty pools do not fabricate a centre."""
    other = _candidate(storm_id="EP052024")
    assert select_center([], storm_id="AL092024", as_of=_at(20)) is None
    assert select_center([other], storm_id="AL092024", as_of=_at(20)) is None


def test_only_fix_observations_become_operational_candidates():
    """Check only fix observations become operational candidates."""
    fix = candidate_from_observation_record(_fix_record())
    assert fix is not None
    assert fix.source == "operational_fix"
    for modality in (Modality.GEO, Modality.PMW, Modality.SAR):
        assert candidate_from_observation_record(_fix_record(modality=modality)) is None


def test_noncausal_sources_and_missing_availability_fail_closed():
    """Check noncausal sources and missing availability fail closed."""
    for source in sorted(NON_CAUSAL_CENTER_SOURCES):
        assert candidate_from_observation_record(_fix_record(center_source=source)) is None
    assert candidate_from_observation_record(_fix_record(available_at=None)) is None


def test_invalid_candidate_inputs_are_rejected():
    """Check invalid candidate inputs are rejected."""
    invalid = (
        {"candidate_id": ""},
        {"storm_id": ""},
        {"lat": 91.0},
        {"lon": 181.0},
        {"valid_time": datetime(2024, 9, 1, 12, 0)},
        {"source": "best_track"},
    )
    for values in invalid:
        with pytest.raises(ValueError):
            _candidate(**values)
