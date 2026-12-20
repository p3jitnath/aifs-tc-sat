"""Tests for the causal interchange schemas (aifs_tcint.schema).

These cover the Phase 1 schema sub-component that was started during Phase 0. They are
behavior-focused: construction, the causal data contract, availability rules, center-
source rejection, and the empty/round-trip invariants. Phase 1 as a whole is not complete.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest

from aifs_tcint.schema import (
    NON_CAUSAL_CENTER_SOURCES,
    AvailabilityScenario,
    CausalityError,
    ForecastEpisode,
    ForecastResult,
    Modality,
    ObservationRecord,
    select_available,
)


def _dt(minute: int, *, offset: int = 0) -> datetime:
    """A timezone-aware UTC datetime on a fixed day for deterministic tests."""
    return datetime(2024, 9, 1, 12, minute, 0, tzinfo=UTC) + timedelta(hours=offset)


def _record(**overrides) -> ObservationRecord:
    """Prepare the record fixture."""
    base = dict(
        observation_id="obs-1",
        storm_id="AL092024",
        modality=Modality.GEO,
        source="GOES-16_ABI",
        sensor="ABI",
        product="CMI",
        processing_level="L1b",
        acquisition_start=_dt(0),
        acquisition_end=_dt(1),
        uri="goes-east/AL092024/20240901T120000.nc",
        center_lat=25.0,
        center_lon=-70.0,
        center_source="operational_fix",
    )
    base.update(overrides)
    return ObservationRecord(**base)


class TestObservationRecord:
    """Exercise observation record behavior."""

    def test_causal_center_flagged_causal(self):
        """Check causal center flagged causal."""
        rec = _record(center_source="operational_fix")
        assert rec.is_center_causal is True

    @pytest.mark.parametrize("source", sorted(NON_CAUSAL_CENTER_SOURCES))
    def test_non_causal_center_flagged_not_causal(self, source):
        """Check non causal center flagged not causal."""
        rec = _record(center_source=source)
        assert rec.is_center_causal is False

    def test_unknown_center_source_rejected(self):
        """Check unknown center source rejected."""
        with pytest.raises(ValueError, match="unknown center_source"):
            _record(center_source="future_best_track")

    def test_available_before_acquisition_rejected(self):
        """Check available before acquisition rejected."""
        with pytest.raises(CausalityError, match="cannot be available before it is acquired"):
            _record(available_at=_dt(0))  # == acquisition_start, < acquisition_end

    def test_acquisition_end_before_start_rejected(self):
        """Check acquisition end before start rejected."""
        with pytest.raises(ValueError, match="acquisition_end < acquisition_start"):
            _record(acquisition_start=_dt(2), acquisition_end=_dt(1))

    def test_to_dict_has_no_leakage_columns(self):
        """Check to dict has no leakage columns."""
        row = _record().to_dict()
        # No IBTrACS target or best-track columns may be serialized (project_context §4).
        forbidden = {"usa_wind", "usa_pres", "wmo_wind", "wmo_pres", "best_track_lat"}
        assert not (forbidden & set(row))
        assert "center_source" in row and "is_center_causal" in row

    def test_round_trip_preserves_causal_fields(self):
        """Check round trip preserves causal fields."""
        rec = _record(
            available_at=_dt(3),
            channels=["C01", "C02"],
            channel_mask={"C01": True, "C02": False},
            center_source="aifs_track",
        )
        restored = ObservationRecord.from_dict(rec.to_dict())
        assert restored.observation_id == rec.observation_id
        assert restored.modality is Modality.GEO
        assert restored.acquisition_end == rec.acquisition_end
        assert restored.available_at == rec.available_at
        assert restored.center_source == "aifs_track"
        assert restored.is_center_causal is True
        assert restored.channels == ["C01", "C02"]
        assert restored.channel_mask == {"C01": True, "C02": False}

    def test_naive_datetime_rejected(self):
        # Normalization requires aware datetimes; naive ones are a contract violation.
        """Check naive datetime rejected."""
        with pytest.raises(ValueError, match="naive datetime not allowed"):
            _record(acquisition_start=datetime(2024, 9, 1, 12, 0))

    def test_non_utc_timezone_normalized_to_utc(self):
        # A non-UTC aware datetime must be stored as UTC and serialize as UTC.
        """Check non UTC timezone normalized to UTC."""
        eastern = timezone(timedelta(hours=-4))
        local_start = datetime(2024, 9, 1, 8, 0, tzinfo=eastern)  # 12:00 UTC
        local_end = datetime(2024, 9, 1, 8, 1, tzinfo=eastern)  # 12:01 UTC
        rec = _record(acquisition_start=local_start, acquisition_end=local_end)
        assert rec.acquisition_start == datetime(2024, 9, 1, 12, 0, tzinfo=UTC)
        assert rec.acquisition_end == datetime(2024, 9, 1, 12, 1, tzinfo=UTC)
        row = rec.to_dict()
        assert row["acquisition_start"].endswith("+00:00")
        # Round-trip yields the same UTC instant.
        restored = ObservationRecord.from_dict(row)
        assert restored.acquisition_start == rec.acquisition_start

    def test_from_dict_rejects_empty_required_timestamp(self):
        """Check from dict rejects empty required timestamp."""
        row = _record().to_dict()
        row["acquisition_start"] = ""
        with pytest.raises(ValueError, match="required timestamp 'acquisition_start'"):
            ObservationRecord.from_dict(row)


class TestAvailabilityScenario:
    """Exercise availability scenario behavior."""

    def test_acquisition_time(self):
        """Check acquisition time."""
        scn = AvailabilityScenario(name="t", rule="acquisition_time")
        rec = _record()
        assert scn.available_at(rec) == rec.acquisition_end

    def test_pseudo_operational_geo_uses_max(self):
        """Check pseudo operational GEO uses max."""
        scn = AvailabilityScenario(name="g", rule="pseudo_operational_geo")
        created = _dt(1, offset=2)  # 2 h after acquisition_end
        rec = _record(product_created=created)
        assert scn.available_at(rec) == created
        # If product was created before acquisition ended, acquisition_end wins.
        rec_early = _record(product_created=_dt(1, offset=-1))
        assert scn.available_at(rec_early) == rec_early.acquisition_end

    def test_pseudo_operational_geo_excludes_when_no_product_created(self):
        """Check pseudo operational GEO excludes when no product created."""
        scn = AvailabilityScenario(name="g", rule="pseudo_operational_geo")
        assert scn.available_at(_record()) is None  # product_created defaults to None

    def test_pseudo_operational_pmw_sar_adds_delay(self):
        """Check pseudo operational PMW SAR adds delay."""
        scn = AvailabilityScenario(name="p", rule="pseudo_operational_pmw_sar", delay_hours=3)
        rec = _record(modality=Modality.PMW)
        assert scn.available_at(rec) == rec.acquisition_end + timedelta(hours=3)

    def test_negative_delay_rejected(self):
        """Check negative delay rejected."""
        with pytest.raises(ValueError, match="negative delay_hours"):
            AvailabilityScenario(name="bad", rule="pseudo_operational_pmw_sar", delay_hours=-3)

    def test_sensitivity_scopes_cannot_claim_operational_availability(self):
        """Check sensitivity scopes cannot claim operational availability."""
        acquisition = AvailabilityScenario(name="a", rule="acquisition_time")
        pseudo = AvailabilityScenario(name="p", rule="pseudo_operational_geo")
        promoted = AvailabilityScenario(name="v", rule="validated_promotion")
        assert acquisition.evidence_scope == "acquisition_time_upper_bound_sensitivity"
        assert pseudo.evidence_scope == "pseudo_operational_latency_sensitivity"
        assert acquisition.operational_availability_verified is False
        assert pseudo.operational_availability_verified is False
        assert promoted.evidence_scope == "verified_operational_availability"
        assert promoted.operational_availability_verified is True

    def test_geo_rule_rejects_non_geo_modality(self):
        """Check GEO rule rejects non GEO modality."""
        scn = AvailabilityScenario(name="g", rule="pseudo_operational_geo")
        with pytest.raises(CausalityError, match="GEO only"):
            scn.available_at(_record(modality=Modality.PMW))

    def test_pmw_sar_rule_rejects_geo_modality(self):
        """Check PMW SAR rule rejects GEO modality."""
        scn = AvailabilityScenario(name="p", rule="pseudo_operational_pmw_sar", delay_hours=1)
        with pytest.raises(CausalityError, match="PMW/SAR only"):
            scn.available_at(_record(modality=Modality.GEO))

    def test_pseudo_operational_pmw_sar_accepts_sar(self):
        """Check pseudo operational PMW SAR accepts SAR."""
        scn = AvailabilityScenario(name="p", rule="pseudo_operational_pmw_sar", delay_hours=6)
        rec = _record(modality=Modality.SAR)
        assert scn.available_at(rec) == rec.acquisition_end + timedelta(hours=6)

    def test_unknown_rule_rejected(self):
        """Check unknown rule rejected."""
        scn = AvailabilityScenario(name="x", rule="not_a_rule")
        with pytest.raises(ValueError, match="unknown availability rule"):
            scn.available_at(_record())


class TestSelectAvailable:
    """Exercise select available behavior."""

    def test_only_past_and_present_returned(self):
        """Check only past and present returned."""
        as_of = _dt(5)
        r_past = _record(observation_id="past", available_at=_dt(2))
        r_now = _record(observation_id="now", available_at=_dt(5))
        r_future = _record(observation_id="future", available_at=_dt(9))
        r_unset = _record(observation_id="unset")  # available_at None
        got = select_available([r_past, r_now, r_future, r_unset], as_of)
        assert [r.observation_id for r in got] == ["past", "now"]


class TestForecastEpisode:
    """Exercise forecast episode behavior."""

    def _episode(self, **overrides) -> ForecastEpisode:
        """Prepare the episode fixture."""
        base = dict(
            episode_id="ep-1",
            storm_id="AL092024",
            anchor_id="aifs-2024090112",
            issue_time=_dt(0),
            as_of_time=_dt(3),
            causal_position_source="operational_fix",
        )
        base.update(overrides)
        return ForecastEpisode(**base)

    def test_as_of_before_issue_rejected(self):
        """Check as of before issue rejected."""
        with pytest.raises(CausalityError, match="as_of_time < issue_time"):
            self._episode(issue_time=_dt(5), as_of_time=_dt(0))

    def test_non_causal_position_source_rejected(self):
        """Check non causal position source rejected."""
        with pytest.raises(CausalityError, match="non-causal position source"):
            self._episode(causal_position_source="best_track")


class TestForecastResult:
    """Exercise forecast result behavior."""

    def _result(self, **overrides) -> ForecastResult:
        """Prepare the result fixture."""
        base = dict(
            model_version="clean-room-0.0.1",
            run_id="20240901T120000000000Z",
            storm_id="AL092024",
            issue_time=_dt(0),
            valid_time=_dt(0, offset=6),
            wind_kt=65.0,
            pressure_hpa=985.0,
            ri_probability=0.2,
            anchor_wind_kt=60.0,
            anchor_pressure_hpa=990.0,
        )
        base.update(overrides)
        return ForecastResult(**base)

    def test_valid_result_accepted(self):
        """Check valid result accepted."""
        r = self._result()
        assert 0.0 <= r.ri_probability <= 1.0

    def test_ri_probability_out_of_range_rejected(self):
        """Check RI probability out of range rejected."""
        with pytest.raises(ValueError, match="ri_probability"):
            self._result(ri_probability=1.5)

    def test_valid_before_issue_rejected(self):
        """Check valid before issue rejected."""
        with pytest.raises(ValueError, match="valid_time < issue_time"):
            self._result(issue_time=_dt(0, offset=6), valid_time=_dt(0))
