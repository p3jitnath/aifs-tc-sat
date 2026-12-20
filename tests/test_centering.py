"""Tests for causal storm-center selection (aifs_tcint.observations.centering).

Covers the PLAN storm-centering contract: at an ``as_of`` instant pick the latest
available operational-fix position for the same storm, falling back to an AIFS-track
position then a causal extrapolation. Verifies timestamp boundaries, source precedence,
latest-per-source selection, deterministic ties, future-injection and order invariance,
invalid-input rejection, cross-storm exclusion, non-FIX rejection, and that every
non-causal source is excluded.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from aifs_tcint.observations.centering import (
    SOURCE_PRECEDENCE,
    CenterCandidate,
    CenterPosition,
    candidate_from_observation_record,
    select_center,
)
from aifs_tcint.schema import (
    NON_CAUSAL_CENTER_SOURCES,
    Modality,
    ObservationRecord,
)

BASE = datetime(2024, 9, 1, 12, 0, 0, tzinfo=UTC)


def _at(minutes: float) -> datetime:
    """Timezone-aware UTC datetime ``minutes`` after the fixed BASE instant."""
    return BASE + timedelta(minutes=minutes)


def _candidate(**overrides) -> CenterCandidate:
    """Build a CenterCandidate with causal defaults; any field can be overridden."""
    base = dict(
        candidate_id="c1",
        storm_id="AL092024",
        source="operational_fix",
        valid_time=_at(10),
        available_time=_at(11),
        lat=25.0,
        lon=-70.0,
    )
    base.update(overrides)
    return CenterCandidate(**base)


def _fix_record(**overrides) -> ObservationRecord:
    """Build a FIX-modality ObservationRecord with operational-fix causal defaults."""
    base = dict(
        observation_id="fix-1",
        storm_id="AL092024",
        modality=Modality.FIX,
        source="NHC_FIX",
        sensor="FIX",
        product="storm_fix",
        processing_level="L2",
        acquisition_start=_at(9),
        acquisition_end=_at(10),
        available_at=_at(11),
        uri="fixes/AL092024/20240901T120000.csv",
        center_lat=25.0,
        center_lon=-70.0,
        center_source="operational_fix",
    )
    base.update(overrides)
    return ObservationRecord(**base)


class TestTimestampBoundaries:
    """The ``available_time <= as_of`` gate is inclusive at the boundary."""

    def test_available_exactly_at_as_of_is_eligible(self):
        """Check available exactly at as of is eligible."""
        c = _candidate(candidate_id="c", available_time=_at(20))
        pos = select_center([c], storm_id="AL092024", as_of=_at(20))
        assert pos is not None
        assert pos.candidate_id == "c"

    def test_available_one_second_after_as_of_is_excluded(self):
        """Check available one second after as of is excluded."""
        c = _candidate(candidate_id="c", available_time=_at(20) + timedelta(seconds=1))
        assert select_center([c], storm_id="AL092024", as_of=_at(20)) is None

    def test_available_one_second_before_as_of_is_eligible(self):
        """Check available one second before as of is eligible."""
        c = _candidate(candidate_id="c", available_time=_at(20) - timedelta(seconds=1))
        pos = select_center([c], storm_id="AL092024", as_of=_at(20))
        assert pos is not None
        assert pos.candidate_id == "c"


class TestPrecedence:
    """operational_fix -> aifs_track -> causal_extrapolation, regardless of valid_time."""

    def test_operational_fix_beats_aifs_track_even_when_track_is_later(self):
        """Check operational fix beats AIFS track even when track is later."""
        fix = _candidate(candidate_id="fix", source="operational_fix", valid_time=_at(10))
        track = _candidate(candidate_id="track", source="aifs_track", valid_time=_at(50))
        pos = select_center([fix, track], storm_id="AL092024", as_of=_at(60))
        assert pos is not None
        assert pos.source == "operational_fix"
        assert pos.candidate_id == "fix"

    def test_aifs_track_beats_causal_extrapolation_when_no_fix(self):
        """Check AIFS track beats causal extrapolation when no fix."""
        track = _candidate(candidate_id="track", source="aifs_track")
        extrap = _candidate(
            candidate_id="ex", source="causal_extrapolation", valid_time=_at(50)
        )
        pos = select_center([track, extrap], storm_id="AL092024", as_of=_at(60))
        assert pos is not None
        assert pos.source == "aifs_track"

    def test_causal_extrapolation_used_only_when_no_fix_or_track(self):
        """Check causal extrapolation used only when no fix or track."""
        extrap = _candidate(candidate_id="ex", source="causal_extrapolation")
        pos = select_center([extrap], storm_id="AL092024", as_of=_at(60))
        assert pos is not None
        assert pos.source == "causal_extrapolation"

    def test_precedence_order_matches_constant(self):
        """Check precedence order matches constant."""
        assert SOURCE_PRECEDENCE == (
            "operational_fix",
            "aifs_track",
            "causal_extrapolation",
        )


class TestLatestPerSource:
    """Within a source, the latest position by valid_time is selected."""

    def test_latest_operational_fix_by_valid_time(self):
        """Check latest operational fix by valid time."""
        older = _candidate(candidate_id="old", valid_time=_at(10), available_time=_at(11))
        newer = _candidate(candidate_id="new", valid_time=_at(20), available_time=_at(21))
        pos = select_center([older, newer], storm_id="AL092024", as_of=_at(60))
        assert pos.candidate_id == "new"

    def test_latest_aifs_track_by_valid_time(self):
        """Check latest AIFS track by valid time."""
        older = _candidate(candidate_id="old", source="aifs_track", valid_time=_at(10))
        newer = _candidate(candidate_id="new", source="aifs_track", valid_time=_at(30))
        pos = select_center([older, newer], storm_id="AL092024", as_of=_at(60))
        assert pos.candidate_id == "new"

    def test_future_available_fix_not_picked_even_if_valid_time_is_later(self):
        # A fix with a later valid_time that is not yet available is excluded by the
        # causal gate, so an earlier available fix wins.
        """Check future available fix not picked even if valid time is later."""
        avail = _candidate(candidate_id="avail", valid_time=_at(10), available_time=_at(11))
        future = _candidate(candidate_id="fut", valid_time=_at(40), available_time=_at(70))
        pos = select_center([avail, future], storm_id="AL092024", as_of=_at(60))
        assert pos.candidate_id == "avail"


class TestTies:
    """Deterministic tie-breaking independent of input order."""

    def test_same_valid_time_picks_later_available_time(self):
        """Check same valid time picks later available time."""
        a = _candidate(candidate_id="a", valid_time=_at(10), available_time=_at(11))
        b = _candidate(candidate_id="b", valid_time=_at(10), available_time=_at(15))
        pos = select_center([a, b], storm_id="AL092024", as_of=_at(60))
        assert pos.candidate_id == "b"

    def test_same_valid_and_available_picks_min_candidate_id(self):
        """Check same valid and available picks min candidate ID."""
        a = _candidate(candidate_id="zzz", valid_time=_at(10), available_time=_at(11))
        b = _candidate(candidate_id="aaa", valid_time=_at(10), available_time=_at(11))
        pos = select_center([a, b], storm_id="AL092024", as_of=_at(60))
        assert pos.candidate_id == "aaa"


class TestFutureInjectionInvariance:
    """Injecting not-yet-available candidates cannot change an earlier selection."""

    def test_injecting_future_candidates_leaves_selection_unchanged(self):
        """Check injecting future candidates leaves selection unchanged."""
        base = [
            _candidate(
                candidate_id=f"b{i}",
                valid_time=_at(10 + i),
                available_time=_at(11 + i),
            )
            for i in range(5)
        ]
        as_of = _at(20)
        baseline = select_center(base, storm_id="AL092024", as_of=as_of)
        assert baseline is not None
        assert baseline.candidate_id == "b4"
        rng = random.Random(20260808)
        for _ in range(100):
            fut = _candidate(
                candidate_id=f"fut{rng.randrange(10**9)}",
                valid_time=as_of + timedelta(hours=rng.randint(1, 24)),
                available_time=as_of + timedelta(seconds=rng.randint(1, 86400)),
            )
            assert fut.available_time > as_of
            got = select_center([*base, fut], storm_id="AL092024", as_of=as_of)
            assert got == baseline


class TestShuffledOrderInvariance:
    """Selection is a pure function of the candidate set, not its ordering."""

    def test_selection_invariant_under_shuffle(self):
        """Check selection invariant under shuffle."""
        rng = random.Random(20260808)
        cands = [
            _candidate(
                candidate_id=f"c{i}",
                source=src,
                valid_time=_at(10 + i),
                available_time=_at(11 + i),
            )
            for i, src in enumerate(
                ["operational_fix", "aifs_track", "causal_extrapolation", "operational_fix"]
            )
        ]
        as_of = _at(60)
        reference = select_center(cands, storm_id="AL092024", as_of=as_of)
        assert reference is not None
        assert reference.candidate_id == "c3"
        for _ in range(200):
            shuffled = cands[:]
            rng.shuffle(shuffled)
            assert select_center(shuffled, storm_id="AL092024", as_of=as_of) == reference

    def test_tie_break_invariant_under_shuffle(self):
        """Check tie break invariant under shuffle."""
        rng = random.Random(12345)
        cands = [
            _candidate(candidate_id=cid, valid_time=_at(10), available_time=_at(11))
            for cid in ["m", "a", "z", "b", "y"]
        ]
        as_of = _at(60)
        reference = select_center(cands, storm_id="AL092024", as_of=as_of)
        assert reference is not None
        assert reference.candidate_id == "a"
        for _ in range(200):
            shuffled = cands[:]
            rng.shuffle(shuffled)
            assert select_center(shuffled, storm_id="AL092024", as_of=as_of) == reference

    def test_inputs_not_mutated(self):
        """Check inputs not mutated."""
        cands = [
            _candidate(
                candidate_id=f"c{i}",
                valid_time=_at(10 + i),
                available_time=_at(11 + i),
            )
            for i in range(5)
        ]
        snapshot = [replace(c) for c in cands]
        select_center(cands, storm_id="AL092024", as_of=_at(60))
        assert cands == snapshot


class TestInvalidInputs:
    """Naive datetimes, non-causal sources, bad coordinates, and empty ids are rejected."""

    @pytest.mark.parametrize("field", ["valid_time", "available_time"])
    def test_naive_datetime_rejected(self, field):
        """Check naive datetime rejected."""
        with pytest.raises(ValueError, match="naive datetime"):
            _candidate(**{field: datetime(2024, 9, 1, 12, 0, 0)})

    def test_naive_as_of_rejected(self):
        """Check naive as of rejected."""
        with pytest.raises(ValueError, match="naive datetime"):
            select_center([], storm_id="AL092024", as_of=datetime(2024, 9, 1, 12, 0, 0))

    @pytest.mark.parametrize("source", sorted(NON_CAUSAL_CENTER_SOURCES))
    def test_non_causal_source_rejected_at_construction(self, source):
        """Check non causal source rejected at construction."""
        with pytest.raises(ValueError, match="non-causal"):
            _candidate(source=source)

    @pytest.mark.parametrize(
        "lat,lon",
        [
            (math.nan, 0.0),
            (0.0, math.nan),
            (math.inf, 0.0),
            (0.0, -math.inf),
            (91.0, 0.0),
            (-91.0, 0.0),
            (0.0, 181.0),
            (0.0, -181.0),
        ],
    )
    def test_invalid_coordinates_rejected(self, lat, lon):
        """Check invalid coordinates rejected."""
        with pytest.raises(ValueError, match="invalid center coordinates"):
            _candidate(lat=lat, lon=lon)

    def test_empty_candidate_id_rejected(self):
        """Check empty candidate ID rejected."""
        with pytest.raises(ValueError, match="candidate_id"):
            _candidate(candidate_id="")

    def test_empty_storm_id_rejected_in_candidate(self):
        """Check empty storm ID rejected in candidate."""
        with pytest.raises(ValueError, match="storm_id"):
            _candidate(storm_id="")

    def test_empty_storm_id_rejected_in_select(self):
        """Check empty storm ID rejected in select."""
        with pytest.raises(ValueError, match="storm_id"):
            select_center([_candidate()], storm_id="", as_of=_at(60))


class TestCrossStormExclusion:
    """Only candidates for the requested storm are eligible."""

    def test_other_storm_candidates_ignored(self):
        """Check other storm candidates ignored."""
        mine = _candidate(candidate_id="mine", storm_id="AL092024", valid_time=_at(10))
        theirs = _candidate(
            candidate_id="theirs",
            storm_id="EP052024",
            valid_time=_at(50),
        )
        pos = select_center([theirs, mine], storm_id="AL092024", as_of=_at(60))
        assert pos is not None
        assert pos.candidate_id == "mine"
        assert pos.storm_id == "AL092024"

    def test_only_other_storm_returns_none(self):
        """Check only other storm returns none."""
        theirs = _candidate(candidate_id="theirs", storm_id="EP052024")
        assert select_center([theirs], storm_id="AL092024", as_of=_at(60)) is None


class TestEmptyEligible:
    """No eligible candidates returns None, never a fabricated center."""

    def test_empty_pool_returns_none(self):
        """Check empty pool returns none."""
        assert select_center([], storm_id="AL092024", as_of=_at(60)) is None

    def test_all_future_returns_none(self):
        """Check all future returns none."""
        c = _candidate(candidate_id="c", available_time=_at(70))
        assert select_center([c], storm_id="AL092024", as_of=_at(60)) is None

    def test_none_result_is_not_a_position(self):
        """Check none result is not a position."""
        result = select_center([], storm_id="AL092024", as_of=_at(60))
        assert result is None
        assert not isinstance(result, CenterPosition)


class TestNonFixRejection:
    """Only FIX-modality observations can become operational-fix candidates."""

    @pytest.mark.parametrize("modality", [Modality.GEO, Modality.PMW, Modality.SAR])
    def test_non_fix_modality_yields_no_candidate(self, modality):
        """Check non fix modality yields no candidate."""
        rec = _fix_record(modality=modality)
        assert candidate_from_observation_record(rec) is None

    def test_non_fix_observation_cannot_be_selected_as_operational_fix(self):
        # A GEO record whose center is tagged operational_fix still cannot become an
        # operational-fix candidate, so it cannot be selected as a fix center.
        """Check non fix observation cannot be selected as operational fix."""
        geo = _fix_record(
            modality=Modality.GEO,
            observation_id="geo",
            source="GOES-16_ABI",
            sensor="ABI",
            product="CMI",
            center_source="operational_fix",
        )
        assert candidate_from_observation_record(geo) is None

    def test_fix_record_round_trips_into_candidate(self):
        """Check fix record round trips into candidate."""
        rec = _fix_record()
        cand = candidate_from_observation_record(rec)
        assert cand is not None
        assert cand.source == "operational_fix"
        assert cand.candidate_id == rec.observation_id
        assert cand.storm_id == rec.storm_id
        assert cand.lat == rec.center_lat
        assert cand.lon == rec.center_lon
        assert cand.valid_time == rec.acquisition_end
        assert cand.available_time == rec.available_at


class TestNonCausalSources:
    """best_track, ibtracs, and filename_unknown are rejected at every boundary."""

    @pytest.mark.parametrize("source", sorted(NON_CAUSAL_CENTER_SOURCES))
    def test_adapter_rejects_non_causal_center_source(self, source):
        """Check adapter rejects non causal center source."""
        rec = _fix_record(center_source=source)
        assert candidate_from_observation_record(rec) is None

    @pytest.mark.parametrize("source", sorted(NON_CAUSAL_CENTER_SOURCES))
    def test_constructor_rejects_non_causal_source(self, source):
        """Check constructor rejects non causal source."""
        with pytest.raises(ValueError, match="non-causal"):
            CenterCandidate(
                candidate_id="x",
                storm_id="AL092024",
                source=source,
                valid_time=_at(10),
                available_time=_at(11),
                lat=25.0,
                lon=-70.0,
            )

    def test_non_causal_records_never_selected(self):
        """Check non causal records never selected."""
        fix = _fix_record(observation_id="fix", center_source="operational_fix")
        best = _fix_record(observation_id="bt", center_source="best_track")
        ibtracs = _fix_record(observation_id="ib", center_source="ibtracs")
        unknown = _fix_record(observation_id="unk", center_source="filename_unknown")
        cands = [candidate_from_observation_record(r) for r in [fix, best, ibtracs, unknown]]
        # Only the operational fix survives the adapter; non-causal records yield None.
        surviving = [c for c in cands if c is not None]
        assert surviving == [cands[0]]
        pos = select_center(surviving, storm_id="AL092024", as_of=_at(60))
        assert pos is not None
        assert pos.source == "operational_fix"


class TestAdapterEdges:
    """The adapter gates on availability and coordinate validity."""

    def test_missing_availability_yields_no_candidate(self):
        """Check missing availability yields no candidate."""
        rec = _fix_record(available_at=None)
        assert candidate_from_observation_record(rec) is None

    def test_invalid_coords_yield_no_candidate(self):
        """Check invalid coords yield no candidate."""
        rec = _fix_record(center_lat=math.nan)
        assert candidate_from_observation_record(rec) is None


class TestCausalValidityGate:
    """A candidate must also satisfy ``valid_time <= as_of``.

    A position whose validity is in the future cannot center an earlier crop even when it
    is already available at issuance -- e.g. an AIFS-track or extrapolation point with a
    lead time ahead of ``as_of``. These tests pin the causal validity gate that, together
    with the availability gate, keeps future-valid already-available candidates from
    displacing eligible ones.
    """

    def test_future_valid_aifs_track_already_available_is_excluded(self):
        # An AIFS-track point valid in the future but already available at issuance must
        # not center the as_of crop; with no eligible alternative, selection is None.
        """Check future valid AIFS track already available is excluded."""
        track = _candidate(
            candidate_id="track",
            source="aifs_track",
            valid_time=_at(50),
            available_time=_at(10),
        )
        assert select_center([track], storm_id="AL092024", as_of=_at(20)) is None

    def test_future_valid_higher_precedence_fix_cannot_displace_lower_precedence(self):
        # A higher-precedence fix whose position is only valid in the future cannot
        # displace an eligible lower-precedence (aifs_track) source valid now.
        """Check future valid higher precedence fix cannot displace lower precedence."""
        fix_future = _candidate(
            candidate_id="fix-fut",
            source="operational_fix",
            valid_time=_at(50),
            available_time=_at(10),
        )
        track_now = _candidate(
            candidate_id="track-now",
            source="aifs_track",
            valid_time=_at(15),
            available_time=_at(11),
        )
        pos = select_center([fix_future, track_now], storm_id="AL092024", as_of=_at(20))
        assert pos is not None
        assert pos.source == "aifs_track"
        assert pos.candidate_id == "track-now"

    def test_all_future_valid_returns_none(self):
        # When every candidate's validity is in the future, selection is None even
        # though all are already available.
        """Check all future valid returns none."""
        fix_future = _candidate(
            candidate_id="fix-fut",
            source="operational_fix",
            valid_time=_at(50),
            available_time=_at(10),
        )
        track_future = _candidate(
            candidate_id="track-fut",
            source="aifs_track",
            valid_time=_at(40),
            available_time=_at(10),
        )
        pos = select_center([fix_future, track_future], storm_id="AL092024", as_of=_at(20))
        assert pos is None

    def test_valid_time_exactly_at_as_of_is_eligible(self):
        # The validity gate is inclusive: a position valid exactly at as_of is eligible.
        """Check valid time exactly at as of is eligible."""
        c = _candidate(candidate_id="c", valid_time=_at(20), available_time=_at(10))
        pos = select_center([c], storm_id="AL092024", as_of=_at(20))
        assert pos is not None
        assert pos.candidate_id == "c"

    def test_injecting_future_valid_already_available_candidates_is_invariant(self):
        # Injecting candidates that are already available but only valid in the future
        # cannot change an earlier selection.
        """Check injecting future valid already available candidates is invariant."""
        base = [
            _candidate(
                candidate_id=f"b{i}",
                valid_time=_at(10 + i),
                available_time=_at(11 + i),
            )
            for i in range(5)
        ]
        as_of = _at(20)
        baseline = select_center(base, storm_id="AL092024", as_of=as_of)
        assert baseline is not None
        assert baseline.candidate_id == "b4"
        rng = random.Random(20260809)
        for _ in range(100):
            fut = _candidate(
                candidate_id=f"fv{rng.randrange(10**9)}",
                valid_time=as_of + timedelta(hours=rng.randint(1, 24)),
                available_time=_at(10),  # already available at issuance
            )
            assert fut.valid_time > as_of
            assert fut.available_time <= as_of
            got = select_center([*base, fut], storm_id="AL092024", as_of=as_of)
            assert got == baseline
