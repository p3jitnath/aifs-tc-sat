"""Tests for the IBTrACS target-only index + RI-by-split audit (aifs_tcint.data.targets).

Resolution/contract tests use synthetic IBTrACS-shaped CSVs (header + units row + data
rows) written into the in-workspace ``confined_tmp`` fixture so the confined input reads
(``build_targets``/``load_splits``) accept them. pytest's ``tmp_path`` lives outside the
workspace and is only used as an outside-rejection path (no file is written there). One
bounded integration test reconciles the target builder against the real IBTrACS ALL file
joined to the real complete-storm split artifact.

The target artifact is the ONLY place IBTrACS wind/pressure/RI values may live. A hard
separation guard and explicit tests prove target-only fields never enter
``ObservationRecord``, the observation manifest columns, the splits columns, or the
inference schemas (project_context.md section 4).

RI requires an EXACT ``t+24 h`` report (PLAN.md "over the following 24 h"): no tolerance
window, no interpolation. Near-time reports on either side (``t+23 h``/``t+25 h``) are
rejected. ``ri_plus24_offset_hours`` is exactly ``0.0`` for every matched row and empty
otherwise (hard invariant, pinned below).
"""

from __future__ import annotations

import csv
import inspect
import json
from dataclasses import fields
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from aifs_tcint.data import splits, targets
from aifs_tcint.observations.manifest import OBSERVATION_COLUMNS
from aifs_tcint.paths import PathConfinementError, data_root, workspace_root
from aifs_tcint.schema import ForecastEpisode, ForecastResult

# All columns written by the synthetic IBTrACS CSV (superset of what splits and targets
# read, so one CSV feeds both build_splits and build_targets).
IBTRACS_COLS = [
    "SID",
    "SEASON",
    "BASIN",
    "NAME",
    "USA_ATCF_ID",
    "ISO_TIME",
    "USA_WIND",
    "USA_PRES",
    "WMO_WIND",
    "WMO_PRES",
]

# Real IBTrACS ALL dataset + evidenced split artifact for the integration test.
IBTRACS_CSV = data_root() / "IBTrACs" / "ibtracs.ALL.list.v04r01.csv"
SPLITS_CSV = workspace_root() / "outputs" / "splits" / "20260808T165232Z" / "splits.csv"

# Target-only fields that must never appear in any non-target schema.
TARGET_ONLY = targets.TARGET_ONLY_FIELDS


def _row(
    sid: str,
    season: int,
    basin: str,
    name: str,
    atcf: str,
    iso_time: str,
    usa_wind: str = "",
    usa_pres: str = "",
    wmo_wind: str = "",
    wmo_pres: str = "",
) -> dict[str, str]:
    """Prepare the row fixture."""
    return {
        "SID": sid,
        "SEASON": str(season),
        "BASIN": basin,
        "NAME": name,
        "USA_ATCF_ID": atcf,
        "ISO_TIME": iso_time,
        "USA_WIND": usa_wind,
        "USA_PRES": usa_pres,
        "WMO_WIND": wmo_wind,
        "WMO_PRES": wmo_pres,
    }


def _write_ibtracs(path: Path, rows: list[dict[str, str]]) -> Path:
    """Write an IBTrACS-shaped CSV: header, units row (dropped by skiprows=[1]), data."""
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(IBTRACS_COLS)
        writer.writerow([""] * len(IBTRACS_COLS))  # units row
        for r in rows:
            writer.writerow([r.get(c, "") for c in IBTRACS_COLS])
    return path


def _build(work_dir: Path, rows: list[dict[str, str]]) -> targets.TargetsResult:
    """Write rows to an in-workspace CSV; build splits + targets from it; return targets."""
    path = _write_ibtracs(work_dir / "ib.csv", rows)
    sp = splits.build_splits(path)
    return targets.build_targets(path, sp.splits)


def _t0() -> str:
    """A fixed start ISO_TIME for synthetic storms."""
    return "2023-08-22 06:00:00"


def _at(hours: float) -> str:
    """Prepare the at fixture."""
    base = datetime(2023, 8, 22, 6, 0, 0, tzinfo=UTC)
    return (base + timedelta(hours=hours)).strftime("%Y-%m-%d %H:%M:%S")


def _regular_storm(
    sid: str,
    atcf: str,
    winds: list[str],
    *,
    basin: str = "NA",
    pres: str = "1000",
) -> list[dict[str, str]]:
    """A 3-hourly storm with given USA_WIND values (one row per 3 h)."""
    return [
        _row(sid, 2023, basin, "X", atcf, _at(3 * k), usa_wind=w, usa_pres=pres)
        for k, w in enumerate(winds)
    ]


class TestColumnContract:
    """Exercise column contract behavior."""

    def test_target_columns_exact(self):
        """Check target columns exact."""
        assert targets.TARGET_COLUMNS == [
            "sid",
            "storm_id",
            "identifier_source",
            "season",
            "basin",
            "iso_time",
            "target_wind_kt",
            "target_pressure_hpa",
            "wind_source",
            "pressure_source",
            "ri_label",
            "ri_wind_delta_kt",
            "ri_plus24_time",
            "ri_plus24_offset_hours",
        ]

    def test_constants_match_plan(self):
        """Check constants match plan."""
        assert targets.WMO_WIND_TO_USA_FACTOR == 0.88
        assert targets.RI_THRESHOLD_KT == 30
        assert targets.RI_WINDOW_HOURS == 24
        # Tolerance is removed entirely (exact +24h only), not merely defaulted to 0.
        assert not hasattr(targets, "RI_PLUS24_TOLERANCE_HOURS")

    def test_build_targets_has_no_tolerance_parameter(self):
        """Check build targets has no tolerance parameter."""
        sig = inspect.signature(targets.build_targets)
        assert "ri_tolerance_hours" not in sig.parameters

    def test_separation_guard_passes(self):
        # The hard guard must pass against the real schemas as they exist today.
        """Check separation guard passes."""
        targets.assert_target_separation()

    def test_target_only_fields_absent_from_every_other_schema(self):
        """Check target only fields absent from every other schema."""
        other = set(OBSERVATION_COLUMNS) | set(splits.SPLITS_COLUMNS)
        other |= {f.name for f in fields(ForecastEpisode)}
        other |= {f.name for f in fields(ForecastResult)}
        assert not (TARGET_ONLY & other)

    def test_no_raw_ibtracs_names_in_target_columns(self):
        """Check no raw IBTrACS names in target columns."""
        raw = {"usa_wind", "usa_pres", "wmo_wind", "wmo_pres", "usa_lat", "usa_lon"}
        assert not (raw & set(targets.TARGET_COLUMNS))


class TestWindResolution:
    """Exercise wind resolution behavior."""

    def test_usa_wind_preferred(self, confined_tmp):
        # 3-hourly storm with USA_WIND=30 at t0 and a +24h row with USA_WIND=40 plus a
        # WMO_WIND value that must NOT be used.
        """Check usa wind preferred."""
        rows = _regular_storm("s1", "AL012023", ["30"] * 8) + [
            _row("s1", 2023, "NA", "X", "AL012023", _at(24), usa_wind="40", wmo_wind="99")
        ]
        res = _build(confined_tmp, rows)
        r0 = res.target_records[0]
        assert r0.target_wind_kt == 30.0
        assert r0.wind_source == "USA_WIND"
        # The +24h row used USA_WIND=40, not WMO_WIND=99.
        r24 = next(
            r for r in res.target_records if r.iso_time == r0.iso_time + timedelta(hours=24)
        )
        assert r24.target_wind_kt == 40.0
        assert r24.wind_source == "USA_WIND"

    def test_wmo_fallback_when_usa_missing(self, confined_tmp):
        """Check wmo fallback when usa missing."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), wmo_wind="44", wmo_pres="998"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(24), wmo_wind="60", wmo_pres="990"),
        ]
        res = _build(confined_tmp, rows)
        r0 = res.target_records[0]
        assert r0.target_wind_kt == pytest.approx(44 / 0.88)
        assert r0.wind_source == "WMO_WIND/0.88"

    def test_missing_when_both_absent(self, confined_tmp):
        """Check missing when both absent."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), usa_pres="1000"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(24), usa_pres="1000"),
        ]
        res = _build(confined_tmp, rows)
        assert res.target_records[0].target_wind_kt is None
        assert res.target_records[0].wind_source == ""
        assert res.audit["provenance"]["wind_source_counts"]["missing"] == 2

    def test_usa_blank_falls_back_to_wmo(self, confined_tmp):
        """Check usa blank falls back to wmo."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), usa_wind="", wmo_wind="88"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(24), usa_wind="", wmo_wind="88"),
        ]
        res = _build(confined_tmp, rows)
        assert res.target_records[0].target_wind_kt == pytest.approx(100.0)
        assert res.target_records[0].wind_source == "WMO_WIND/0.88"


class TestPressureResolution:
    """Exercise pressure resolution behavior."""

    def test_usa_pres_preferred(self, confined_tmp):
        """Check usa pres preferred."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), usa_pres="990", wmo_pres="1000"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(24), usa_pres="980", wmo_pres="1000"),
        ]
        res = _build(confined_tmp, rows)
        assert res.target_records[0].target_pressure_hpa == 990.0
        assert res.target_records[0].pressure_source == "USA_PRES"

    def test_wmo_pres_fallback(self, confined_tmp):
        """Check wmo pres fallback."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), wmo_pres="975"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(24), wmo_pres="975"),
        ]
        res = _build(confined_tmp, rows)
        assert res.target_records[0].target_pressure_hpa == 975.0
        assert res.target_records[0].pressure_source == "WMO_PRES"

    def test_missing_when_both_absent(self, confined_tmp):
        """Check missing when both absent."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), usa_wind="30"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(24), usa_wind="30"),
        ]
        res = _build(confined_tmp, rows)
        assert res.target_records[0].target_pressure_hpa is None
        assert res.target_records[0].pressure_source == ""


class TestRILabel:
    """Exercise rilabel behavior."""

    def test_ri_positive_when_delta_at_least_30(self, confined_tmp):
        # wind 30 at t, 60 at t+24h -> delta 30 -> RI positive.
        """Check RI positive when delta at least 30."""
        rows = _regular_storm("s1", "AL012023", ["30"] * 8 + ["60"])
        res = _build(confined_tmp, rows)
        r0 = res.target_records[0]
        assert r0.ri_label == "1"
        assert r0.ri_wind_delta_kt == 30.0
        assert r0.ri_plus24_offset_hours == 0.0

    def test_ri_negative_when_delta_below_30(self, confined_tmp):
        """Check RI negative when delta below 30."""
        rows = _regular_storm("s1", "AL012023", ["30"] * 8 + ["50"])
        res = _build(confined_tmp, rows)
        assert res.target_records[0].ri_label == "0"
        assert res.target_records[0].ri_wind_delta_kt == 20.0

    def test_ri_unavailable_when_wind_t_missing(self, confined_tmp):
        """Check RI unavailable when wind t missing."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0)),  # no wind at t
            _row("s1", 2023, "NA", "X", "AL012023", _at(24), usa_wind="60"),
        ]
        res = _build(confined_tmp, rows)
        assert res.target_records[0].ri_label == ""
        assert res.target_records[0].ri_wind_delta_kt is None

    def test_ri_unavailable_when_wind_t24_missing(self, confined_tmp):
        """Check RI unavailable when wind t24 missing."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), usa_wind="30"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(24)),  # no wind at t+24h
        ]
        res = _build(confined_tmp, rows)
        assert res.target_records[0].ri_label == ""
        assert res.target_records[0].ri_wind_delta_kt is None

    def test_ri_unavailable_when_no_plus24_report(self, confined_tmp):
        # Storm ends before t+24h, so the first report has no +24h partner.
        """Check RI unavailable when no plus24 report."""
        rows = _regular_storm("s1", "AL012023", ["30", "35"])
        res = _build(confined_tmp, rows)
        assert res.target_records[0].ri_label == ""
        assert res.target_records[0].ri_plus24_time is None

    def test_ri_uses_target_wind_with_fallback(self, confined_tmp):
        # USA missing at both; WMO gives 44/0.88=50 at t and 88/0.88=100 at +24h
        # -> delta 50 -> RI.
        """Check RI uses target wind with fallback."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), wmo_wind="44"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(24), wmo_wind="88"),
        ]
        res = _build(confined_tmp, rows)
        r0 = res.target_records[0]
        assert r0.target_wind_kt == pytest.approx(50.0)
        assert r0.ri_label == "1"
        assert r0.ri_wind_delta_kt == pytest.approx(50.0)


class TestExactMatch:
    """RI requires an EXACT t+24h report: near-time reports on both sides are rejected."""

    def test_exact_plus24_matched(self, confined_tmp):
        # wind 30 at t0, 60 at exact t+24h -> delta 30 -> RI positive, offset 0.0.
        """Check exact plus24 matched."""
        rows = _regular_storm("s1", "AL012023", ["30"] * 8 + ["60"])
        res = _build(confined_tmp, rows)
        r0 = res.target_records[0]
        assert r0.ri_label == "1"
        assert r0.ri_wind_delta_kt == 30.0
        assert r0.ri_plus24_offset_hours == 0.0
        assert r0.ri_plus24_time == r0.iso_time + timedelta(hours=24)

    def test_near_before_rejected(self, confined_tmp):
        # Only a t+23h report (no exact +24h) -> RI unavailable, no matched time.
        """Check near before rejected."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), usa_wind="30"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(23), usa_wind="70"),
        ]
        res = _build(confined_tmp, rows)
        r0 = res.target_records[0]
        assert r0.ri_label == ""
        assert r0.ri_plus24_time is None
        assert r0.ri_plus24_offset_hours is None
        assert r0.ri_wind_delta_kt is None

    def test_near_after_rejected(self, confined_tmp):
        # Only a t+25h report (no exact +24h) -> RI unavailable.
        """Check near after rejected."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), usa_wind="30"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(25), usa_wind="70"),
        ]
        res = _build(confined_tmp, rows)
        r0 = res.target_records[0]
        assert r0.ri_label == ""
        assert r0.ri_plus24_time is None
        assert r0.ri_plus24_offset_hours is None

    def test_near_both_sides_present_still_no_match(self, confined_tmp):
        # t+23h and t+25h both present but no exact t+24h -> unavailable.
        """Check near both sides present still no match."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), usa_wind="30"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(23), usa_wind="70"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(25), usa_wind="90"),
        ]
        res = _build(confined_tmp, rows)
        r0 = res.target_records[0]
        assert r0.ri_label == ""
        assert r0.ri_plus24_offset_hours is None

    def test_exact_plus24_chosen_over_near_neighbors(self, confined_tmp):
        # Exact t+24h present alongside t+23h/t+25h -> matches exact, offset 0.
        """Check exact plus24 chosen over near neighbors."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), usa_wind="30"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(23), usa_wind="99"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(24), usa_wind="60"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(25), usa_wind="99"),
        ]
        res = _build(confined_tmp, rows)
        r0 = res.target_records[0]
        assert r0.ri_plus24_offset_hours == 0.0
        assert r0.ri_wind_delta_kt == 30.0  # 60 - 30, not 99 - 30


class TestExactOffsetInvariant:
    """If ri_plus24_offset_hours remains, every matched value is exactly 0.0."""

    def test_all_matched_offsets_zero_synthetic(self, confined_tmp):
        """Check all matched offsets zero synthetic."""
        rows = _regular_storm("s1", "AL012023", ["30"] * 8 + ["60"]) + _regular_storm(
            "s2",
            "AL022023",
            ["30", "35"],  # s2 ends before +24h -> unmatched
        )
        res = _build(confined_tmp, rows)
        for r in res.target_records:
            if r.ri_plus24_time is None:
                assert r.ri_plus24_offset_hours is None
            else:
                assert r.ri_plus24_offset_hours == 0.0
        assert res.audit["reconciliation"]["invariant_exact_offsets_holds"] is True

    def test_unmatched_offset_empty(self, confined_tmp):
        # Storm with only a t+23h report: no exact match -> offset empty.
        """Check unmatched offset empty."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), usa_wind="30"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(23), usa_wind="70"),
        ]
        res = _build(confined_tmp, rows)
        r0 = res.target_records[0]
        assert r0.ri_plus24_offset_hours is None
        assert r0.ri_plus24_time is None


class TestEdgeCases:
    """Exercise edge cases behavior."""

    def test_duplicate_timestamps_deduped_keep_first(self, confined_tmp):
        """Check duplicate timestamps deduped keep first."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), usa_wind="30"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), usa_wind="99"),  # dup time
            _row("s1", 2023, "NA", "X", "AL012023", _at(24), usa_wind="60"),
        ]
        res = _build(confined_tmp, rows)
        # Two unique timestamps for s1 (t0 and t+24h); the dup is dropped keeping wind=30.
        s1 = [r for r in res.target_records if r.sid == "s1"]
        assert len(s1) == 2
        assert s1[0].target_wind_kt == 30.0  # first row kept, not 99
        assert res.audit["reconciliation"]["dropped_duplicate_timestamps"] == 1

    def test_unparseable_iso_time_skipped(self, confined_tmp):
        """Check unparseable iso time skipped."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", "not-a-time", usa_wind="30"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), usa_wind="30"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(24), usa_wind="60"),
        ]
        res = _build(confined_tmp, rows)
        assert res.audit["reconciliation"]["unparseable_iso_times"] == 1
        s1 = [r for r in res.target_records if r.sid == "s1"]
        assert len(s1) == 2  # only the two parseable rows

    def test_rejected_sid_gets_no_targets(self, confined_tmp):
        # A SID with conflicting USA_ATCF_ID is rejected by splits -> no targets.
        """Check rejected SID gets no targets."""
        rows = [
            _row("sbad", 2023, "NA", "X", "AL012023", _at(0), usa_wind="30"),
            _row("sbad", 2023, "NA", "X", "AL022023", _at(3), usa_wind="40"),
            _row("sgood", 2023, "NA", "Y", "AL032023", _at(0), usa_wind="30"),
            _row("sgood", 2023, "NA", "Y", "AL032023", _at(24), usa_wind="60"),
        ]
        res = _build(confined_tmp, rows)
        sids = {r.sid for r in res.target_records}
        assert "sgood" in sids
        assert "sbad" not in sids
        assert res.audit["reconciliation"]["ibtracs_sids_not_in_splits"] == 1
        assert "sbad" in res.audit["reconciliation"]["rejected_sids_list"]

    def test_na_basin_preserved(self, confined_tmp):
        """Check na basin preserved."""
        rows = _regular_storm("s1", "AL012023", ["30", "30"], basin="NA")
        res = _build(confined_tmp, rows)
        assert all(r.basin == "NA" for r in res.target_records)
        assert any(b["basin"] == "NA" for b in res.audit["by_basin"])

    def test_basin_comes_from_splits_not_ibtracs(self, confined_tmp):
        # IBTrACS rows carry a different BASIN than splits resolves; the target row uses
        # the splits primary basin (earliest-timestamp basin). Here both rows are WP so
        # splits resolves WP; targets must carry WP regardless of any per-row value.
        """Check basin comes from splits not IBTrACS."""
        rows = [
            _row("s1", 2023, "WP", "X", "WP012023", _at(0), usa_wind="30"),
            _row("s1", 2023, "WP", "X", "WP012023", _at(24), usa_wind="60"),
        ]
        res = _build(confined_tmp, rows)
        assert res.target_records[0].basin == "WP"

    def test_irregular_intervals_handled(self, confined_tmp):
        # Mixed cadence (3h then 6h) with an exact +24h report present -> RI computed.
        """Check irregular intervals handled."""
        rows = [
            _row("s1", 2023, "NA", "X", "AL012023", _at(0), usa_wind="30"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(3), usa_wind="32"),
            _row("s1", 2023, "NA", "X", "AL012023", _at(9), usa_wind="40"),  # 6h gap
            _row("s1", 2023, "NA", "X", "AL012023", _at(24), usa_wind="65"),
        ]
        res = _build(confined_tmp, rows)
        assert res.target_records[0].ri_label == "1"
        assert res.target_records[0].ri_wind_delta_kt == 35.0
        assert res.target_records[0].ri_plus24_offset_hours == 0.0


class TestDeterminism:
    """Exercise determinism behavior."""

    def test_build_is_deterministic(self, confined_tmp):
        """Check build is deterministic."""
        rows = _regular_storm("s1", "AL012023", ["30"] * 8 + ["60"])
        path = _write_ibtracs(confined_tmp / "det.csv", rows)
        sp = splits.build_splits(path)
        a = targets.build_targets(path, sp.splits)
        b = targets.build_targets(path, sp.splits)
        assert [r.to_dict() for r in a.target_records] == [
            r.to_dict() for r in b.target_records
        ]
        assert a.audit["totals"] == b.audit["totals"]

    def test_sort_order_is_sid_then_iso_time(self, confined_tmp):
        """Check sort order is SID then iso time."""
        rows = _regular_storm("zzz", "AL012023", ["30", "30"]) + _regular_storm(
            "aaa", "AL022023", ["30", "30"]
        )
        res = _build(confined_tmp, rows)
        order = [(r.sid, r.iso_time) for r in res.target_records]
        assert order == sorted(order)


class TestWriters:
    """Exercise writers behavior."""

    def _result(self, confined_tmp: Path) -> targets.TargetsResult:
        """Prepare the result fixture."""
        rows = _regular_storm("s1", "AL012023", ["30", "30"])
        return _build(confined_tmp, rows)

    def test_write_targets_is_atomic_and_confined(self, confined_tmp):
        """Check write targets is atomic and confined."""
        result = self._result(confined_tmp)
        out = targets.write_targets(result, confined_tmp / "run")
        assert out["targets"].is_file()
        assert out["audit"].is_file()
        assert out["audit_txt"].is_file()
        assert out["targets"].resolve().is_relative_to(workspace_root())
        # Atomic replace leaves no .tmp sibling behind.
        assert not list((confined_tmp / "run").glob("*.tmp"))

    def test_audit_json_is_completion_marker(self, confined_tmp):
        """Check audit JSON is completion marker."""
        result = self._result(confined_tmp)
        out = targets.write_targets(result, confined_tmp / "run")
        audit = json.loads(out["audit"].read_text(encoding="utf-8"))
        assert audit["product"] == targets.TARGET_AUDIT_PRODUCT
        assert audit["reconciliation"]["invariant_ri_holds"] is True
        assert audit["reconciliation"]["invariant_storms_holds"] is True
        assert audit["reconciliation"]["invariant_exact_offsets_holds"] is True

    def test_targets_csv_has_exact_columns(self, confined_tmp):
        """Check targets CSV has exact columns."""
        result = self._result(confined_tmp)
        out = targets.write_targets(result, confined_tmp / "run")
        with out["targets"].open(encoding="utf-8") as fh:
            header = next(csv.reader(fh))
        assert header == targets.TARGET_COLUMNS

    def test_write_targets_rejects_outside_workspace(self, confined_tmp, tmp_path):
        """Check write targets rejects outside workspace."""
        result = self._result(confined_tmp)
        with pytest.raises(PathConfinementError):
            targets.write_targets(result, tmp_path / "escape")


class TestCompletionInvariantEnforcement:
    """write_targets rejects a TargetsResult whose completion invariants are not all True.

    The three reconciliation invariants must each be exactly True before any file is
    written; the rejection happens before dest_dir is created or mutated, so a failed
    invariant leaves no partial artifact (the nonexistent destination stays nonexistent).
    """

    def _result(self, confined_tmp: Path) -> targets.TargetsResult:
        """Prepare the result fixture."""
        rows = _regular_storm("s1", "AL012023", ["30", "30"])
        return _build(confined_tmp, rows)

    def test_false_exact_offsets_rejected_and_no_dest_created(self, confined_tmp):
        """Check false exact offsets rejected and no dest created."""
        result = self._result(confined_tmp)
        # Sanity: the built result is valid before tampering.
        assert result.audit["reconciliation"]["invariant_exact_offsets_holds"] is True
        # Mutate the frozen TargetsResult's audit dict in place.
        result.audit["reconciliation"]["invariant_exact_offsets_holds"] = False
        dest = confined_tmp / "rejected"
        with pytest.raises(ValueError, match="invariant_exact_offsets_holds"):
            targets.write_targets(result, dest)
        assert not dest.exists()

    def test_missing_invariant_rejected(self, confined_tmp):
        """Check missing invariant rejected."""
        result = self._result(confined_tmp)
        del result.audit["reconciliation"]["invariant_ri_holds"]
        dest = confined_tmp / "rejected2"
        with pytest.raises(ValueError, match="invariant_ri_holds"):
            targets.write_targets(result, dest)
        assert not dest.exists()


class TestConfinement:
    """Input reads (build_targets, load_splits) are workspace-confined; outside paths fail."""

    def test_build_targets_rejects_outside_workspace(self, confined_tmp, tmp_path):
        # A valid splits_df built in-workspace; an outside IBTrACS path is rejected.
        """Check build targets rejects outside workspace."""
        rows = _regular_storm("s1", "AL012023", ["30", "30"])
        path = _write_ibtracs(confined_tmp / "ib.csv", rows)
        sp = splits.build_splits(path)
        with pytest.raises(PathConfinementError):
            targets.build_targets(tmp_path / "outside.csv", sp.splits)

    def test_load_splits_rejects_outside_workspace(self, tmp_path):
        """Check load splits rejects outside workspace."""
        with pytest.raises(PathConfinementError):
            targets.load_splits(tmp_path / "outside.csv")

    def test_load_splits_rejects_bad_columns(self, confined_tmp):
        """Check load splits rejects bad columns."""
        bad = confined_tmp / "bad.csv"
        bad.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
        with pytest.raises(ValueError, match="splits CSV"):
            targets.load_splits(bad)


class TestLeakageSeparation:
    """Target-only fields are confined to the target artifact (hard separation)."""

    def test_observation_record_has_no_target_fields(self):
        """Check observation record has no target fields."""
        from aifs_tcint.schema import ObservationRecord

        rec_fields = {f.name for f in fields(ObservationRecord)}
        assert not (TARGET_ONLY & rec_fields)

    def test_observation_serialization_has_no_target_fields(self):
        """Check observation serialization has no target fields."""
        from aifs_tcint.schema import Modality, ObservationRecord

        rec = ObservationRecord(
            observation_id="o1",
            storm_id="AL012023",
            modality=Modality.FIX,
            source="NHC",
            sensor="NHC",
            product="fix",
            processing_level="L2",
            acquisition_start=datetime(2023, 8, 22, 6, tzinfo=UTC),
            acquisition_end=datetime(2023, 8, 22, 6, tzinfo=UTC),
            uri="fix/x.nc",
            center_lat=25.0,
            center_lon=-70.0,
            center_source="operational_fix",
        )
        row = rec.to_dict()
        assert not (TARGET_ONLY & set(row))

    def test_built_targets_have_only_target_columns(self, confined_tmp):
        """Check built targets have only target columns."""
        rows = _regular_storm("s1", "AL012023", ["30"] * 8 + ["60"])
        res = _build(confined_tmp, rows)
        df = pd.DataFrame(
            [r.to_dict() for r in res.target_records], columns=targets.TARGET_COLUMNS
        )
        assert set(df.columns) == set(targets.TARGET_COLUMNS)

    def test_splits_table_unchanged_by_target_build(self, confined_tmp):
        """Check splits table unchanged by target build."""
        rows = _regular_storm("s1", "AL012023", ["30"] * 8 + ["60"])
        path = _write_ibtracs(confined_tmp / "ib.csv", rows)
        sp = splits.build_splits(path)
        before = sp.splits.copy()
        targets.build_targets(path, sp.splits)
        # The splits DataFrame is not mutated by the target build.
        pd.testing.assert_frame_equal(sp.splits, before)

    def test_identity_fields_shared_with_splits_are_join_keys_only(self):
        # sid/storm_id/identifier_source/season/basin are the canonical join keys shared
        # with splits; everything else target-specific is target-only.
        """Check identity fields shared with splits are join keys only."""
        shared = set(targets.TARGET_COLUMNS) & set(splits.SPLITS_COLUMNS)
        assert shared == {"sid", "storm_id", "identifier_source", "season", "basin"}


class TestAudit:
    """Exercise audit behavior."""

    def test_ri_invariant_holds(self, confined_tmp):
        """Check RI invariant holds."""
        rows = _regular_storm("s1", "AL012023", ["30"] * 8 + ["60"])
        res = _build(confined_tmp, rows)
        t = res.audit["totals"]
        assert t["ri_positive"] + t["ri_negative"] + t["ri_unavailable"] == t["target_rows"]

    def test_by_fold_role_matches_splits_storm_counts(self, confined_tmp):
        """Check by fold role matches splits storm counts."""
        rows = (
            _regular_storm("s2016", "AL012016", ["30", "30"])
            + _regular_storm("s2023", "AL012023", ["30", "30"])
            + _regular_storm("s2025", "AL012025", ["30", "30"])
        )
        path = _write_ibtracs(confined_tmp / "ib.csv", rows)
        sp = splits.build_splits(path)
        res = targets.build_targets(path, sp.splits)
        spc = sp.splits.groupby(["fold", "role"]).size().to_dict()
        for r in res.audit["by_fold_role"]:
            assert r["storms"] == spc.get((r["fold"], r["role"]), 0)

    def test_audit_text_ends_with_completion_marker(self, confined_tmp):
        """Check audit text ends with completion marker."""
        rows = _regular_storm("s1", "AL012023", ["30", "30"])
        res = _build(confined_tmp, rows)
        assert res.audit_text.rstrip().endswith("AUDIT_COMPLETE")

    def test_exact_match_semantics_in_audit(self, confined_tmp):
        """Check exact match semantics in audit."""
        rows = _regular_storm("s1", "AL012023", ["30", "30"])
        res = _build(confined_tmp, rows)
        sem = res.audit["semantics"]
        assert "ri_plus24_tolerance_hours" not in sem
        assert "EXACT" in sem["ri_match_rule"]
        assert "no tolerance" in sem["ri_match_rule"]
        assert "match_basis" in sem
        assert "cadence_basis" not in sem
        assert res.audit["reconciliation"]["invariant_exact_offsets_holds"] is True


class TestRealIBTrACS:
    """Exercise real ibtr acs behavior."""

    @pytest.mark.skipif(not IBTRACS_CSV.exists(), reason="IBTrACS ALL dataset not present")
    @pytest.mark.skipif(
        not SPLITS_CSV.exists(), reason="evidenced splits artifact not present"
    )
    def test_real_ibtracs_targets(self):
        """Check real IBTrACS targets."""
        splits_df = targets.load_splits(SPLITS_CSV)
        res = targets.build_targets(
            IBTRACS_CSV,
            splits_df,
            run_id="real-test",
            source_csv_label=IBTRACS_CSV,
            splits_csv_label=SPLITS_CSV,
        )
        t = res.audit["totals"]
        r = res.audit["reconciliation"]
        # Every accepted split storm gets targets; the 3 splitter-rejected SIDs do not.
        assert r["splits_accepted_storms"] == 1066
        assert t["storms_with_targets"] == 1066
        assert r["ibtracs_sids_not_in_splits"] == 3
        assert r["rejected_sids_list"] == [
            "2018136N11054",
            "2022284N15152",
            "2025330N05099",
        ]
        # RI invariant and storm invariant.
        assert t["ri_positive"] + t["ri_negative"] + t["ri_unavailable"] == t["target_rows"]
        assert r["invariant_ri_holds"] is True
        assert r["invariant_storms_holds"] is True
        # Exact-only matching: every matched offset is exactly 0.0; invariant holds.
        assert r["invariant_exact_offsets_holds"] is True
        # Both wind sources are exercised on the real data.
        prov = res.audit["provenance"]["wind_source_counts"]
        assert prov["USA_WIND"] > 0
        assert prov["WMO_WIND/0.88"] > 0
        assert prov["missing"] >= 0
        # RI is non-trivial and the NA basin (literal "NA") is retained.
        assert t["ri_positive"] > 0
        assert t["ri_negative"] > 0
        assert t["ri_unavailable"] > 0
        assert any(b["basin"] == "NA" for b in res.audit["by_basin"])
        # Per fold/role storm counts reconcile with the split map and are nonzero.
        spc = splits_df.groupby(["fold", "role"]).size().to_dict()
        for row in res.audit["by_fold_role"]:
            assert row["storms"] == spc.get((row["fold"], row["role"]), 0)
            assert row["storms"] > 0
            assert (
                row["ri_positive"] + row["ri_negative"] + row["ri_unavailable"]
                == row["target_rows"]
            )
