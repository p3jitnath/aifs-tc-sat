"""Tests for scenario-specific causal availability and episode snapshots."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from aifs_tcint.data.episodes import (
    build_causal_snapshots,
    resolve_availability,
    write_snapshot_artifact,
)
from aifs_tcint.observations.centering import CenterCandidate
from aifs_tcint.paths import PathConfinementError
from aifs_tcint.schema import (
    AvailabilityScenario,
    CausalityError,
    Modality,
    ObservationRecord,
)

BASE = datetime(2024, 9, 1, 12, 0, tzinfo=UTC)


def _record(
    observation_id: str,
    *,
    modality: Modality = Modality.GEO,
    end_hours: int = 1,
    verified: bool = True,
    product_created: datetime | None = None,
    center_source: str = "filename_unknown",
    uri: str | None = None,
) -> ObservationRecord:
    """Prepare the record fixture."""
    end = BASE + timedelta(hours=end_hours)
    return ObservationRecord(
        observation_id=observation_id,
        storm_id="AL092024",
        modality=modality,
        source="NHC_FIX" if modality is Modality.FIX else "GOES-16_ABI",
        sensor="FIX" if modality is Modality.FIX else "ABI",
        product="storm_fix" if modality is Modality.FIX else "CMI",
        processing_level="L2",
        acquisition_start=end - timedelta(minutes=1),
        acquisition_end=end,
        product_created=product_created,
        uri=uri or f"products/{observation_id}.nc",
        center_lat=25.0,
        center_lon=-70.0,
        center_source=center_source,
        provenance={"acquisition_time_verified": verified} if verified else {},
    )


def _scenario(rule: str = "acquisition_time") -> AvailabilityScenario:
    """Construct the availability assumptions for the test case."""
    return AvailabilityScenario(name=rule, rule=rule)


class TestAvailabilityResolution:
    """Exercise availability resolution behavior."""

    def test_unverified_filename_time_is_not_causal_availability(self):
        """Check unverified filename time is not causal availability."""
        result = resolve_availability([_record("provisional", verified=False)], _scenario())
        assert result.records == ()
        assert result.excluded_by_reason == {"unverified_acquisition_time": 1}

    def test_missing_geo_creation_time_is_counted(self):
        """Check missing GEO creation time is counted."""
        result = resolve_availability(
            [_record("geo", product_created=None)],
            AvailabilityScenario(name="geo", rule="pseudo_operational_geo"),
        )
        assert result.records == ()
        assert result.excluded_by_reason == {"missing_required_timestamp": 1}

    def test_rule_modality_mismatch_is_error_even_when_unverified(self):
        """Check rule modality mismatch is error even when unverified."""
        with pytest.raises(CausalityError, match="applies to PMW/SAR only"):
            resolve_availability(
                [_record("geo", verified=False)],
                AvailabilityScenario(name="pmw-sar", rule="pseudo_operational_pmw_sar"),
            )

    def test_forged_promotion_flags_do_not_establish_validated_provenance(self):
        """Check forged promotion flags do not establish validated provenance."""
        fix = _record(
            "forged-fix",
            modality=Modality.FIX,
            end_hours=0,
            center_source="operational_fix",
        )
        forged = replace(
            fix,
            available_at=BASE,
            provenance={
                "promotion_artifact_verified": True,
                "identity_verified": True,
                "availability_time_verified": True,
                "evidence_ids": ["forged-evidence"],
            },
        )
        result = resolve_availability(
            [forged],
            AvailabilityScenario(name="validated_promotion", rule="validated_promotion"),
        )
        assert result.records == ()
        assert result.excluded_by_reason == {"unverified_promotion_artifact": 1}

    def test_records_are_sorted_by_causal_availability_then_id(self):
        """Check records are sorted by causal availability then ID."""
        records = [_record("z", end_hours=2), _record("a", end_hours=2)]
        result = resolve_availability(records, _scenario())
        assert [rec.observation_id for rec in result.records] == ["a", "z"]
        assert all(
            rec.provenance["availability_scenario"] == "acquisition_time"
            for rec in result.records
        )


class TestCausalSnapshots:
    """Exercise causal snapshots behavior."""

    def test_no_fix_or_track_produces_no_snapshot_and_no_operational_fix_claim(self):
        """Check no fix or track produces no snapshot and no operational fix claim."""
        result = build_causal_snapshots(
            [_record("geo", center_source="filename_unknown")],
            _scenario(),
            storm_id="AL092024",
            anchor_id="aifs-2024090112",
            issue_time=BASE,
            checkpoint_hours=(0, 3),
        )
        assert result.snapshots == ()
        assert result.audit["claims"]["operational_fix_feed_available"] is False
        assert result.audit["claims"]["causal_centers_available"] is False
        assert result.audit["excluded_snapshots_by_reason"] == {"no_causal_center": 2}

    def test_fix_center_and_events_are_causal_and_simultaneous_events_are_atomic(self):
        """Check fix center and events are causal and simultaneous events are atomic."""
        fix = _record(
            "fix",
            modality=Modality.FIX,
            end_hours=0,
            center_source="operational_fix",
        )
        first = _record("first", end_hours=3)
        simultaneous = _record("simultaneous", end_hours=3)
        future = _record("future", end_hours=6)
        result = build_causal_snapshots(
            [future, simultaneous, fix, first],
            _scenario(),
            storm_id="AL092024",
            anchor_id="aifs-2024090112",
            issue_time=BASE,
            checkpoint_hours=(0, 3, 6),
        )
        assert len(result.snapshots) == 3
        assert [
            snapshot.episode.available_observation_ids for snapshot in result.snapshots
        ] == [
            ("fix",),
            ("fix", "first", "simultaneous"),
            ("fix", "first", "simultaneous", "future"),
        ]
        assert all(
            snapshot.center.source == "operational_fix" for snapshot in result.snapshots
        )
        assert result.audit["invariants"]["all_events_available_by_as_of"] is True

    def test_future_event_injection_cannot_change_an_earlier_snapshot(self):
        """Check future event injection cannot change an earlier snapshot."""
        fix = _record(
            "fix", modality=Modality.FIX, end_hours=0, center_source="operational_fix"
        )
        base = build_causal_snapshots(
            [fix, _record("early", end_hours=3)],
            _scenario(),
            storm_id="AL092024",
            anchor_id="anchor",
            issue_time=BASE,
            checkpoint_hours=(3,),
        )
        injected = build_causal_snapshots(
            [fix, _record("early", end_hours=3), _record("future", end_hours=9)],
            _scenario(),
            storm_id="AL092024",
            anchor_id="anchor",
            issue_time=BASE,
            checkpoint_hours=(3,),
        )
        assert base.snapshots[0].to_dict() == injected.snapshots[0].to_dict()

    def test_sar_record_cannot_be_relabelled_as_an_operational_fix(self):
        """Check SAR record cannot be relabelled as an operational fix."""
        sar = _record("sar", modality=Modality.SAR, center_source="operational_fix")
        result = build_causal_snapshots(
            [sar],
            _scenario(),
            storm_id="AL092024",
            anchor_id="anchor",
            issue_time=BASE,
            checkpoint_hours=(0,),
        )
        assert result.snapshots == ()
        assert result.audit["candidate_counts"]["operational_fix"] == 0
        assert result.audit["claims"]["derived_sar_fix_used"] is False

    def test_explicit_operational_fix_candidate_is_rejected(self):
        """Check explicit operational fix candidate is rejected."""
        candidate = CenterCandidate(
            candidate_id="unbacked-fix",
            storm_id="AL092024",
            source="operational_fix",
            valid_time=BASE,
            available_time=BASE,
            lat=25.0,
            lon=-70.0,
        )
        with pytest.raises(CausalityError, match="must come from FIX observation records"):
            build_causal_snapshots(
                [],
                _scenario(),
                storm_id="AL092024",
                anchor_id="anchor",
                issue_time=BASE,
                center_candidates=[candidate],
                checkpoint_hours=(0,),
            )

    def test_snapshot_artifact_is_confined_and_atomic(self, confined_tmp, tmp_path):
        """Check snapshot artifact is confined and atomic."""
        fix = _record(
            "fix", modality=Modality.FIX, end_hours=0, center_source="operational_fix"
        )
        result = build_causal_snapshots(
            [fix],
            _scenario(),
            storm_id="AL092024",
            anchor_id="anchor",
            issue_time=BASE,
            checkpoint_hours=(0,),
        )
        paths = write_snapshot_artifact(result, confined_tmp / "snapshots")
        assert paths["snapshots"].is_file()
        assert paths["audit"].is_file()
        assert not list(paths["audit"].parent.glob("*.tmp"))
        with pytest.raises(PathConfinementError):
            write_snapshot_artifact(result, tmp_path / "outside")
