"""Explicit causality stress tests for the Phase 1 data contract.

These tests exercise the causal boundary of the *current* public APIs only:
``ObservationRecord``, ``AvailabilityScenario``, ``select_available``, the
``aifs_tcint.data.splits`` outputs, and the serialization/schema column contracts. They
do not invent placeholder production APIs. Where a requested behavior has no
implementation API, the strongest available boundary test is encoded and the gap
is noted in the class docstring and the session report.

Covered properties:

1. Injecting a future record cannot change an earlier selected snapshot.
2. Delaying a PMW/SAR product removes it from every earlier snapshot.
3. Increasing nonnegative latency never makes availability earlier.
4. A GEO product-created time gates availability.
5. Records with unset availability are excluded.
6. ``best_track`` / ``filename_unknown`` centers are never causal, and a causal-
   center pool built from the only available predicate excludes them.
7. Serialization and output/inference schemas contain no IBTrACS target/position
   fields.
8. Test-fold SIDs cannot enter fit/calibration sets within the same fold.
"""

from __future__ import annotations

import csv
import random
from dataclasses import fields, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from aifs_tcint.data import splits
from aifs_tcint.observations.manifest import (
    EXCLUSION_COLUMNS,
    LEAKAGE_COLUMNS,
    OBSERVATION_COLUMNS,
)
from aifs_tcint.schema import (
    CAUSAL_CENTER_SOURCES,
    NON_CAUSAL_CENTER_SOURCES,
    AvailabilityScenario,
    CausalityError,
    ForecastEpisode,
    ForecastResult,
    Modality,
    ObservationRecord,
    select_available,
)

# IBTrACS target (intensity) and position fields that must never appear in any
# serialized record, output column list, or inference schema (project_context.md
# section 4). Observation crop centers (``center_lat``/``center_lon``) are allowed
# because they are tagged by ``center_source``; IBTrACS/best-track positions are not.
IBTRACS_TARGET_FIELDS: set[str] = {
    "usa_wind",
    "usa_pres",
    "wmo_wind",
    "wmo_pres",
    "central_min_pressure",
    "intensity",
}
IBTRACS_POSITION_FIELDS: set[str] = {
    "usa_lat",
    "usa_lon",
    "lat",
    "lon",
    "ibtracs_center_lat",
    "ibtracs_center_lon",
    "best_track_lat",
    "best_track_lon",
    "storm_latitude",
    "storm_longitude",
}
IBTRACS_FORBIDDEN_NAMES: set[str] = (
    IBTRACS_TARGET_FIELDS | IBTRACS_POSITION_FIELDS | {"metadata_ibtracs"}
)
IBTRACS_FORBIDDEN_PREFIXES: tuple[str, ...] = ("usa_", "wmo_", "ibtracs", "best_track")

BASE = datetime(2024, 9, 1, 12, 0, 0, tzinfo=UTC)


def _at(minutes: float) -> datetime:
    """A timezone-aware UTC datetime ``minutes`` after the fixed BASE instant."""
    return BASE + timedelta(minutes=minutes)


def _record(**overrides) -> ObservationRecord:
    """Build an ObservationRecord with causal defaults; any field can be overridden."""
    base = dict(
        observation_id="obs-1",
        storm_id="AL092024",
        modality=Modality.GEO,
        source="GOES-16_ABI",
        sensor="ABI",
        product="CMI",
        processing_level="L2",
        acquisition_start=_at(0),
        acquisition_end=_at(1),
        uri="goes-east/AL092024/20240901T120000.nc",
        center_lat=25.0,
        center_lon=-70.0,
        center_source="operational_fix",
    )
    base.update(overrides)
    return ObservationRecord(**base)


def _ids(records: list[ObservationRecord]) -> list[str]:
    """Prepare the IDs fixture."""
    return [r.observation_id for r in records]


def _with_availability(rec: ObservationRecord, scn: AvailabilityScenario) -> ObservationRecord:
    """Return a copy of ``rec`` with ``available_at`` set from ``scn``.

    When the scenario excludes the record (returns ``None``), ``available_at`` is
    left unset so ``select_available`` excludes it.
    """
    return replace(rec, available_at=scn.available_at(rec))


def _as_of_points(start: datetime, end: datetime, *pivots: datetime) -> list[datetime]:
    """A sorted grid of ``as_of`` instants plus +/-1 s around each pivot.

    The +/-1 s neighbors stress the ``available_at <= as_of`` boundary precisely.
    """
    pts: set[datetime] = set()
    t = start
    while t <= end:
        pts.add(t)
        t += timedelta(minutes=10)
    for p in pivots:
        pts |= {p, p - timedelta(seconds=1), p + timedelta(seconds=1)}
    return sorted(pts)


# --- IBTrACS-shaped CSV helpers (synthetic, no dependency on real data) --------

IBTRACS_COLS = ["SID", "SEASON", "BASIN", "NAME", "USA_ATCF_ID", "ISO_TIME"]


def _row(
    sid: str, season: int, basin: str, name: str, atcf: str, iso_time: str
) -> dict[str, str]:
    """Prepare the row fixture."""
    return {
        "SID": sid,
        "SEASON": str(season),
        "BASIN": basin,
        "NAME": name,
        "USA_ATCF_ID": atcf,
        "ISO_TIME": iso_time,
    }


def _write_ibtracs(path: Path, rows: list[dict[str, str]]) -> Path:
    """Write an IBTrACS-shaped CSV: header, units row (dropped by skiprows=[1]), data."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(IBTRACS_COLS)
        writer.writerow([""] * len(IBTRACS_COLS))
        for r in rows:
            writer.writerow([r.get(c, "") for c in IBTRACS_COLS])
    return path


def _build_splits(tmp_path: Path, rows: list[dict[str, str]]):
    """Build splits for the test case."""
    return splits.build_splits(_write_ibtracs(tmp_path / "ibtracs.csv", rows))


def _assert_no_ibtracs_fields(cols, where: str) -> None:
    """Assert no column/field name is an IBTrACS target/position name or prefix."""
    cols = set(cols)
    leaked = IBTRACS_FORBIDDEN_NAMES & cols
    assert not leaked, f"{where}: forbidden IBTrACS target/position fields: {sorted(leaked)}"
    prefixed = sorted(c for c in cols if c.startswith(IBTRACS_FORBIDDEN_PREFIXES))
    assert not prefixed, f"{where}: forbidden IBTrACS-prefixed fields: {prefixed}"


class TestSnapshotCausality:
    """select_available snapshots must be immune to future records (causal isolation)."""

    def test_future_record_cannot_change_earlier_snapshot(self):
        # Baseline snapshot at as_of spans records available before and after as_of.
        """Check future record cannot change earlier snapshot."""
        as_of = _at(20)
        base = [_record(observation_id=f"b{i}", available_at=_at(15 + i)) for i in range(10)]
        # b0..b5 (avail 15..20) are in; b6..b9 (avail 21..24) are future, excluded.
        baseline = _ids(select_available(base, as_of))
        assert baseline == ["b0", "b1", "b2", "b3", "b4", "b5"]

        # Injecting records available strictly after as_of never changes the snapshot.
        rng = random.Random(20260801)
        for _ in range(100):
            future_av = as_of + timedelta(seconds=rng.randint(1, 86400))
            fut = _record(observation_id=f"fut{rng.randrange(10**9)}", available_at=future_av)
            assert fut.available_at > as_of
            got = _ids(select_available([*base, fut], as_of))
            assert got == baseline
            assert fut.observation_id not in got

    def test_injecting_many_future_records_leaves_snapshot_unchanged(self):
        """Check injecting many future records leaves snapshot unchanged."""
        as_of = _at(20)
        base = [_record(observation_id="b0", available_at=_at(15))]
        baseline = _ids(select_available(base, as_of))
        futures = [
            _record(observation_id=f"f{i}", available_at=as_of + timedelta(hours=i + 1))
            for i in range(20)
        ]
        assert _ids(select_available([*base, *futures], as_of)) == baseline

    @pytest.mark.parametrize("modality", [Modality.PMW, Modality.SAR])
    def test_delaying_pmw_sar_removes_it_from_every_earlier_snapshot(self, modality):
        """Check delaying PMW SAR removes it from every earlier snapshot."""
        rec = _record(modality=modality, observation_id="delayed")
        scn_old = AvailabilityScenario(
            name="p", rule="pseudo_operational_pmw_sar", delay_hours=1
        )
        scn_new = AvailabilityScenario(
            name="p", rule="pseudo_operational_pmw_sar", delay_hours=6
        )
        old_av = scn_old.available_at(rec)
        new_av = scn_new.available_at(rec)
        assert new_av > old_av  # delaying pushes availability later
        rec_old = _with_availability(rec, scn_old)
        rec_new = _with_availability(rec, scn_new)

        for as_of in _as_of_points(
            rec.acquisition_end, new_av + timedelta(hours=1), old_av, new_av
        ):
            before = _ids(select_available([rec_old], as_of))
            after = _ids(select_available([rec_new], as_of))
            # Delaying never makes the record appear in a snapshot that lacked it.
            assert not (after and not before)
            if as_of < old_av:
                assert before == [] and after == []
            elif as_of < new_av:
                # Removed from every snapshot in [old_av, new_av).
                assert before == ["delayed"]
                assert after == []
            else:
                assert before == ["delayed"] and after == ["delayed"]

    def test_records_with_unset_availability_are_excluded(self):
        """Check records with unset availability are excluded."""
        set_recs = [
            _record(observation_id=f"s{i}", available_at=_at(10 + i)) for i in range(5)
        ]
        unset_recs = [_record(observation_id=f"u{i}") for i in range(5)]
        assert all(r.available_at is None for r in unset_recs)
        far_future = datetime(2099, 1, 1, tzinfo=UTC)
        for as_of in [_at(0), _at(15), _at(100), far_future]:
            got = set(_ids(select_available([*set_recs, *unset_recs], as_of)))
            assert got <= {r.observation_id for r in set_recs}
            assert got.isdisjoint({r.observation_id for r in unset_recs})
        # At a very late as_of all set records are selected and no unset ones are.
        assert _ids(select_available([*set_recs, *unset_recs], _at(1000))) == [
            "s0",
            "s1",
            "s2",
            "s3",
            "s4",
        ]

    def test_geo_without_product_created_is_excluded(self):
        # A GEO record missing product_created has no scenario availability and is
        # therefore excluded by select_available at any as_of.
        """Check GEO without product created is excluded."""
        rec = _with_availability(
            _record(modality=Modality.GEO, observation_id="geo-none"),
            AvailabilityScenario(name="g", rule="pseudo_operational_geo"),
        )
        assert rec.available_at is None
        assert select_available([rec], datetime(2099, 1, 1, tzinfo=UTC)) == []


class TestAvailabilityScenarios:
    """Latency monotonicity and the GEO product-created gate."""

    @pytest.mark.parametrize("modality", [Modality.PMW, Modality.SAR])
    def test_increasing_delay_never_makes_availability_earlier(self, modality):
        """Check increasing delay never makes availability earlier."""
        rec = _record(modality=modality)
        delays = [0.0, 0.5, 1.0, 3.0, 6.0, 12.0, 24.0, 48.0]
        prev: datetime | None = None
        for d in delays:
            scn = AvailabilityScenario(
                name="p", rule="pseudo_operational_pmw_sar", delay_hours=d
            )
            av = scn.available_at(rec)
            assert av == rec.acquisition_end + timedelta(hours=d)
            assert av >= rec.acquisition_end  # latency never precedes acquisition
            if prev is not None:
                assert av >= prev  # monotonic non-decreasing in delay
            prev = av

    def test_negative_delay_rejected(self):
        """Check negative delay rejected."""
        with pytest.raises(ValueError, match="negative delay_hours"):
            AvailabilityScenario(
                name="bad", rule="pseudo_operational_pmw_sar", delay_hours=-0.5
            )

    def test_increasing_product_created_never_makes_geo_availability_earlier(self):
        """Check increasing product created never makes GEO availability earlier."""
        base = _record(modality=Modality.GEO)  # acquisition_end == _at(1)
        scn = AvailabilityScenario(name="g", rule="pseudo_operational_geo")
        # product_created values sweep from missing, to before/after acquisition_end,
        # to increasingly later. Availability is non-decreasing across the set ones.
        created_values = [None, _at(0), _at(1), _at(30), _at(60), _at(120)]
        seen: list[datetime] = []
        for created in created_values:
            rec = replace(base, product_created=created)
            av = scn.available_at(rec)
            if av is None:
                assert created is None  # excluded only when product_created is missing
                continue
            assert av == max(rec.acquisition_end, created)
            assert av >= rec.acquisition_end
            seen.append(av)
        assert seen == sorted(seen)

    def test_geo_product_created_gates_availability(self):
        """Check GEO product created gates availability."""
        created = _at(60)  # well after acquisition_end (_at(1))
        rec = _record(modality=Modality.GEO, product_created=created, observation_id="geo")
        scn = AvailabilityScenario(name="g", rule="pseudo_operational_geo")
        av = scn.available_at(rec)
        assert av == created  # gated by product creation, not acquisition_end
        rec_av = replace(rec, available_at=av)

        # Gated out until product_created; available exactly at product_created.
        assert select_available([rec_av], created - timedelta(seconds=1)) == []
        assert _ids(select_available([rec_av], created)) == ["geo"]
        assert _ids(select_available([rec_av], created + timedelta(hours=1))) == ["geo"]

        # The acquisition_time rule would have made it available at acquisition_end;
        # the pseudo-operational GEO gate delays availability to product_created.
        acq_scn = AvailabilityScenario(name="a", rule="acquisition_time")
        assert acq_scn.available_at(rec) == rec.acquisition_end
        assert rec.acquisition_end < created

    def test_record_rejects_availability_before_acquisition(self):
        # The record-level latency floor: available_at may not precede acquisition_end.
        """Check record rejects availability before acquisition."""
        with pytest.raises(CausalityError, match="cannot be available before it is acquired"):
            _record(available_at=_at(0))  # _at(0) < acquisition_end _at(1)
        # available_at == acquisition_end is the boundary and is permitted.
        boundary = _record(available_at=_at(1))
        assert boundary.available_at == boundary.acquisition_end


class TestCausalCenterBoundary:
    """``best_track`` / ``filename_unknown`` centers are never causal.

    The only causal-center gate in the current implementation is the
    ``ObservationRecord.is_center_causal`` predicate and the
    ``ForecastEpisode.causal_position_source`` validation. There is NO production
    record-level helper that selects a causal center from a pool of candidate
    ``ObservationRecord``s; that capability is not yet implemented (reported as a
    gap). The pool test below encodes the strongest boundary available on the
    current predicate.
    """

    @pytest.mark.parametrize("source", sorted(NON_CAUSAL_CENTER_SOURCES))
    def test_non_causal_center_source_flagged_not_causal(self, source):
        """Check non causal center source flagged not causal."""
        assert source not in CAUSAL_CENTER_SOURCES
        assert _record(center_source=source).is_center_causal is False

    @pytest.mark.parametrize("source", sorted(NON_CAUSAL_CENTER_SOURCES))
    def test_non_causal_center_rejected_as_episode_position_source(self, source):
        """Check non causal center rejected as episode position source."""
        with pytest.raises(CausalityError, match="non-causal position source"):
            ForecastEpisode(
                episode_id="ep",
                storm_id="AL092024",
                anchor_id="aifs-2024090112",
                issue_time=_at(0),
                as_of_time=_at(5),
                causal_position_source=source,
            )

    def test_causal_center_pool_excludes_non_causal_sources(self):
        # Strongest boundary test for a hypothetical causal-center helper: filtering a
        # candidate pool by is_center_causal drops best_track/filename_unknown. When
        # only non-causal candidates exist, no causal center can be accepted.
        """Check causal center pool excludes non causal sources."""
        causal = _record(observation_id="fix", center_source="operational_fix")
        best = _record(observation_id="bt", center_source="best_track")
        unknown = _record(observation_id="unk", center_source="filename_unknown")
        accepted = [r.observation_id for r in [causal, best, unknown] if r.is_center_causal]
        assert accepted == ["fix"]
        assert [r for r in [best, unknown] if r.is_center_causal] == []


class TestSchemaNoLeakage:
    """Serialization and output/inference schemas contain no IBTrACS target/position fields."""

    def test_observation_serialization_has_no_ibtracs_fields(self):
        """Check observation serialization has no IBTrACS fields."""
        row = _record().to_dict()
        _assert_no_ibtracs_fields(row, "ObservationRecord.to_dict")
        # Observation crop centers are allowed (tagged by center_source); IBTrACS
        # best-track positions are not.
        assert "center_lat" in row and "center_lon" in row
        assert "ibtracs_center_lat" not in row
        assert "best_track_lat" not in row

    def test_manifest_output_columns_have_no_ibtracs_fields(self):
        """Check manifest output columns have no IBTrACS fields."""
        _assert_no_ibtracs_fields(OBSERVATION_COLUMNS, "OBSERVATION_COLUMNS")
        _assert_no_ibtracs_fields(EXCLUSION_COLUMNS, "EXCLUSION_COLUMNS")
        # The manifest's own leakage guard is a subset of this forbidden set.
        assert LEAKAGE_COLUMNS <= IBTRACS_FORBIDDEN_NAMES

    def test_splits_output_columns_have_no_ibtracs_fields(self):
        """Check splits output columns have no IBTrACS fields."""
        _assert_no_ibtracs_fields(splits.SPLITS_COLUMNS, "SPLITS_COLUMNS")
        _assert_no_ibtracs_fields(splits.COUNTS_COLUMNS, "COUNTS_COLUMNS")

    def test_inference_schemas_have_no_ibtracs_fields(self):
        """Check inference schemas have no IBTrACS fields."""
        _assert_no_ibtracs_fields([f.name for f in fields(ForecastEpisode)], "ForecastEpisode")
        _assert_no_ibtracs_fields([f.name for f in fields(ForecastResult)], "ForecastResult")

    def test_built_splits_output_has_no_ibtracs_columns(self, tmp_path):
        """Check built splits output has no IBTrACS columns."""
        rows = [_row("s1", 2023, "NA", "A", "AL012023", "2023-06-01 00:00:00")]
        result = _build_splits(tmp_path, rows)
        assert set(result.splits.columns) == set(splits.SPLITS_COLUMNS)
        assert set(result.counts.columns) == set(splits.COUNTS_COLUMNS)
        _assert_no_ibtracs_fields(result.splits.columns, "built splits columns")
        _assert_no_ibtracs_fields(result.counts.columns, "built counts columns")


class TestFoldDisjointness:
    """Within a fold, a test-fold SID never appears in fit/calibration (no target leakage).

    A storm may legitimately be ``test`` in one fold and ``fit``/``calibration`` in a
    later fold; the causality requirement is per-fold: within a single fold the same
    SID cannot be both test and fit/calibration, so final-test targets never enter
    that fold's fit/calibration set.
    """

    @pytest.fixture
    def splits_result(self, tmp_path):
        """Prepare the splits result fixture."""
        storms = [
            ("2016N01", 2016, "NA", "ALPHA", "AL012016"),
            ("2019N01", 2019, "EP", "BETA", "EP012019"),
            ("2021N01", 2021, "WP", "GAMMA", "WP012021"),
            ("2022N01", 2022, "WP", "DELTA", "WP012022"),
            ("2023N01", 2023, "NA", "EPSILON", "AL012023"),
            ("2024N01", 2024, "NA", "ZETA", "AL012024"),
            ("2025N01", 2025, "NA", "ETA", "AL012025"),
        ]
        rows = [
            _row(sid, season, basin, name, atcf, f"{season}-06-01 00:00:00")
            for sid, season, basin, name, atcf in storms
        ]
        return _build_splits(tmp_path, rows)

    def test_test_sids_disjoint_from_fit_and_calibration_within_fold(self, splits_result):
        """Check test sids disjoint from fit and calibration within fold."""
        sp = splits_result.splits
        assert len(sp) > 0
        for fold, grp in sp.groupby("fold"):
            test = set(grp.loc[grp["role"] == "test", "sid"])
            fit = set(grp.loc[grp["role"] == "fit", "sid"])
            cal = set(grp.loc[grp["role"] == "calibration", "sid"])
            assert test.isdisjoint(fit), f"fold {fold}: test SID leaked into fit"
            assert test.isdisjoint(cal), f"fold {fold}: test SID leaked into calibration"

    def test_sid_appears_at_most_once_per_fold(self, splits_result):
        """Check SID appears at most once per fold."""
        sp = splits_result.splits
        for fold, grp in sp.groupby("fold"):
            assert grp["sid"].is_unique, f"fold {fold}: duplicate SID within fold"

    def test_role_matches_fold_definition(self, splits_result):
        """Check role matches fold definition."""
        sp = splits_result.splits
        fold_by_name = {f.name: f for f in splits.FOLDS}
        for row in sp.itertuples(index=False):
            assert fold_by_name[row.fold].role_for(row.season) == row.role
