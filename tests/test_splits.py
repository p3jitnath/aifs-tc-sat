"""Tests for the rolling-origin storm splitter (aifs_tcint.data.splits).

Resolution unit tests use synthetic IBTrACS-shaped CSVs (header + units row +
data rows) so they do not depend on the real data. One integration test
reconciles the splitter against the real IBTrACS ALL file: the exit-gate
criterion that every discovered 2016-2025 SID is either accepted into the splits
or recorded as a rejected per-SID conflict, with auditable counts.

These tests assert the required public contract: ``build_splits`` must not abort
the whole run on a single per-SID conflict, and the returned result must expose
auditable ``discovered``/``accepted``/``rejected``/``fallback`` counts. They are
written to that contract even where the current implementation does not yet
satisfy it.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from aifs_tcint.data import splits
from aifs_tcint.paths import PathConfinementError, data_root, workspace_root

# IBTrACS columns consumed by the splitter, in file order.
IBTRACS_COLS = ["SID", "SEASON", "BASIN", "NAME", "USA_ATCF_ID", "ISO_TIME"]

# Real IBTrACS ALL dataset used for the reconciliation integration test.
IBTRACS_CSV = data_root() / "IBTrACs" / "ibtracs.ALL.list.v04r01.csv"

# Intensity/position target columns that must never leak into the splits table.
TARGET_LIKE = {"usa_wind", "usa_pres", "wmo_wind", "wmo_pres", "usa_lat", "usa_lon"}


def _row(sid, season, basin, name, atcf, iso_time) -> dict[str, str]:
    """Build one IBTrACS data row keyed by IBTrACS column name."""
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
        writer.writerow([""] * len(IBTRACS_COLS))  # units row
        for r in rows:
            writer.writerow([r.get(c, "") for c in IBTRACS_COLS])
    return path


def _build(tmp_path: Path, rows: list[dict[str, str]]):
    """Write ``rows`` to a temp CSV and build the splits from it."""
    return splits.build_splits(_write_ibtracs(tmp_path / "ib.csv", rows))


class TestColumnContract:
    """Exercise column contract behavior."""

    def test_splits_columns_exact(self):
        """Check splits columns exact."""
        assert splits.SPLITS_COLUMNS == [
            "sid",
            "storm_id",
            "identifier_source",
            "season",
            "basin",
            "name",
            "fold",
            "role",
        ]

    def test_counts_columns_exact(self):
        """Check counts columns exact."""
        assert splits.COUNTS_COLUMNS == ["fold", "role", "count"]

    def test_build_emits_exact_columns(self, tmp_path):
        """Check build emits exact columns."""
        rows = [_row("s1", 2016, "NA", "A", "AL012016", "2016-01-01 00:00:00")]
        result = _build(tmp_path, rows)
        assert list(result.splits.columns) == splits.SPLITS_COLUMNS
        assert list(result.counts.columns) == splits.COUNTS_COLUMNS

    def test_no_target_like_columns_in_output(self, tmp_path):
        """Check no target like columns in output."""
        rows = [_row("s1", 2016, "NA", "A", "AL012016", "2016-01-01 00:00:00")]
        result = _build(tmp_path, rows)
        assert not (TARGET_LIKE & set(result.splits.columns))
        assert not (TARGET_LIKE & set(splits.SPLITS_COLUMNS))


class TestFoldBoundaries:
    """Exercise fold boundaries behavior."""

    def test_role_for_boundaries(self):
        """Check role for boundaries."""
        f2023, f2024, f2025 = splits.FOLDS
        # fold 2023: fit 2016-2021, calibration 2022, test 2023.
        assert f2023.role_for(2015) is None
        assert f2023.role_for(2016) == "fit"
        assert f2023.role_for(2021) == "fit"
        assert f2023.role_for(2022) == "calibration"
        assert f2023.role_for(2023) == "test"
        assert f2023.role_for(2024) is None
        # fold 2024: fit 2016-2022, calibration 2023, test 2024.
        assert f2024.role_for(2022) == "fit"
        assert f2024.role_for(2023) == "calibration"
        assert f2024.role_for(2024) == "test"
        assert f2024.role_for(2025) is None
        # fold 2025: fit 2016-2023, calibration 2024, test 2025.
        assert f2025.role_for(2023) == "fit"
        assert f2025.role_for(2024) == "calibration"
        assert f2025.role_for(2025) == "test"
        assert f2025.role_for(2026) is None

    def test_years_outside_range_excluded(self, tmp_path):
        """Check years outside range excluded."""
        rows = [
            _row("s2015", 2015, "NA", "P15", "AL992015", "2015-01-01 00:00:00"),
            _row("s2026", 2026, "NA", "P26", "AL992026", "2026-01-01 00:00:00"),
            _row("s2016", 2016, "NA", "P16", "AL012016", "2016-01-01 00:00:00"),
        ]
        sids = set(_build(tmp_path, rows).splits["sid"])
        assert "s2015" not in sids
        assert "s2026" not in sids
        assert "s2016" in sids

    def test_fold_assignments_at_boundaries(self, tmp_path):
        """Check fold assignments at boundaries."""
        rows = [
            _row("s2016", 2016, "NA", "P16", "AL012016", "2016-01-01 00:00:00"),
            _row("s2022", 2022, "NA", "P22", "AL012022", "2022-01-01 00:00:00"),
            _row("s2023", 2023, "NA", "P23", "AL012023", "2023-01-01 00:00:00"),
            _row("s2024", 2024, "NA", "P24", "AL012024", "2024-01-01 00:00:00"),
            _row("s2025", 2025, "NA", "P25", "AL012025", "2025-01-01 00:00:00"),
        ]
        sp = _build(tmp_path, rows).splits

        def roles(sid):
            """Prepare the roles fixture."""
            return set(sp.loc[sp["sid"] == sid, ["fold", "role"]].apply(tuple, axis=1))

        # 2016 storm: fit in all three folds.
        assert roles("s2016") == {("2023", "fit"), ("2024", "fit"), ("2025", "fit")}
        # 2022 storm: calibration in 2023, fit in 2024 and 2025.
        assert roles("s2022") == {
            ("2023", "calibration"),
            ("2024", "fit"),
            ("2025", "fit"),
        }
        # 2023 storm: test -> calibration -> fit across the three folds.
        assert roles("s2023") == {
            ("2023", "test"),
            ("2024", "calibration"),
            ("2025", "fit"),
        }
        # 2024 storm: not in fold 2023; test in 2024, calibration in 2025.
        assert roles("s2024") == {("2024", "test"), ("2025", "calibration")}
        # 2025 storm: only test in fold 2025.
        assert roles("s2025") == {("2025", "test")}

    def test_cross_fold_role_changes(self, tmp_path):
        """Check cross fold role changes."""
        rows = [_row("s2023", 2023, "NA", "P23", "AL012023", "2023-01-01 00:00:00")]
        sp = _build(tmp_path, rows).splits
        # The same SID appears in three folds with three different roles.
        by_fold = dict(zip(sp["fold"], sp["role"], strict=True))
        assert by_fold == {"2023": "test", "2024": "calibration", "2025": "fit"}

    def test_within_fold_sid_disjointness(self, tmp_path):
        """Check within fold SID disjointness."""
        rows = [
            _row("s2016", 2016, "NA", "A", "AL012016", "2016-01-01 00:00:00"),
            _row("s2023", 2023, "NA", "B", "AL012023", "2023-01-01 00:00:00"),
            _row("s2025", 2025, "NA", "C", "AL012025", "2025-01-01 00:00:00"),
        ]
        sp = _build(tmp_path, rows).splits
        # A storm has exactly one role per fold, so each SID appears at most once.
        for fold, grp in sp.groupby("fold"):
            assert grp["sid"].is_unique, f"duplicate SID in fold {fold}"


class TestStormResolution:
    """Exercise storm resolution behavior."""

    def test_whitespace_stripped(self, tmp_path):
        """Check whitespace stripped."""
        rows = [
            _row(" s1 ", " 2016 ", " NA ", " ALPHA ", " AL012016 ", " 2016-06-01 00:00:00 ")
        ]
        row = _build(tmp_path, rows).splits.iloc[0]
        assert row["sid"] == "s1"
        assert row["season"] == 2016
        assert row["basin"] == "NA"
        assert row["name"] == "ALPHA"
        assert row["storm_id"] == "AL012016"

    def test_fallback_id_when_atcf_blank(self, tmp_path):
        """Check fallback ID when ATCF blank."""
        rows = [
            _row("s_atcf", 2016, "NA", "A", "AL012016", "2016-01-01 00:00:00"),
            _row("s_fb", 2016, "NA", "B", "", "2016-01-01 00:00:00"),
        ]
        sp = _build(tmp_path, rows).splits
        atcf_row = sp.loc[sp["sid"] == "s_atcf"].iloc[0]
        fb_row = sp.loc[sp["sid"] == "s_fb"].iloc[0]
        assert atcf_row["storm_id"] == "AL012016"
        assert atcf_row["identifier_source"] == "USA_ATCF_ID"
        assert fb_row["storm_id"] == "IBTRACS:s_fb"
        assert fb_row["identifier_source"] == "IBTRACS_SID"

    def test_literal_basin_na_retained(self, tmp_path):
        # "NA" is the North Atlantic basin, not a missing value; it must be retained.
        """Check literal basin na retained."""
        rows = [_row("s1", 2016, "NA", "A", "AL012016", "2016-01-01 00:00:00")]
        assert set(_build(tmp_path, rows).splits["basin"]) == {"NA"}

    def test_blank_basin_supported(self, tmp_path):
        """Check blank basin supported."""
        rows = [_row("s1", 2016, "", "A", "AL012016", "2016-01-01 00:00:00")]
        assert set(_build(tmp_path, rows).splits["basin"]) == {""}

    def test_basin_crossing_chooses_earliest_timestamp(self, tmp_path):
        """Check basin crossing chooses earliest timestamp."""
        rows = [
            _row("s1", 2016, "WP", "A", "AL012016", "2016-06-01 06:00:00"),
            _row("s1", 2016, "NA", "A", "AL012016", "2016-06-01 12:00:00"),
        ]
        # Earliest timestamp (06:00, WP) wins over the later NA row.
        assert set(_build(tmp_path, rows).splits["basin"]) == {"WP"}
        # ... and wins regardless of input row order.
        rows_rev = [
            _row("s1", 2016, "NA", "A", "AL012016", "2016-06-01 12:00:00"),
            _row("s1", 2016, "WP", "A", "AL012016", "2016-06-01 06:00:00"),
        ]
        assert set(_build(tmp_path, rows_rev).splits["basin"]) == {"WP"}

    def test_basin_tie_broken_by_input_order(self, tmp_path):
        # Identical timestamps: the first basin in input order wins (stable tie-break).
        """Check basin tie broken by input order."""
        rows_wp_first = [
            _row("s1", 2016, "WP", "A", "AL012016", "2016-06-01 06:00:00"),
            _row("s1", 2016, "NA", "A", "AL012016", "2016-06-01 06:00:00"),
        ]
        assert set(_build(tmp_path, rows_wp_first).splits["basin"]) == {"WP"}
        rows_na_first = [
            _row("s2", 2016, "NA", "A", "AL022016", "2016-06-01 06:00:00"),
            _row("s2", 2016, "WP", "A", "AL022016", "2016-06-01 06:00:00"),
        ]
        assert set(_build(tmp_path, rows_na_first).splits["basin"]) == {"NA"}

    def test_unparseable_earlier_timestamp_skipped(self, tmp_path):
        """Check unparseable earlier timestamp skipped."""
        rows = [
            # Earlier row with unparseable ISO_TIME is skipped.
            _row("s1", 2016, "WP", "A", "AL012016", "not-a-timestamp"),
            # Later parseable row supplies the primary basin.
            _row("s1", 2016, "NA", "A", "AL012016", "2016-06-01 12:00:00"),
        ]
        assert set(_build(tmp_path, rows).splits["basin"]) == {"NA"}


class TestConflictRejection:
    """Exercise conflict rejection behavior."""

    @pytest.mark.parametrize(
        ("field", "vals"),
        [
            ("SEASON", ["2016", "2023"]),
            ("NAME", ["ALPHA", "BETA"]),
            ("USA_ATCF_ID", ["AL012016", "AL022016"]),
        ],
    )
    def test_conflicting_field_rejected_individually(self, field, vals, tmp_path):
        """Check conflicting field rejected individually."""
        valid = _row("s_valid", 2016, "NA", "ALPHA", "AL012016", "2016-06-01 00:00:00")
        bad1 = _row("s_bad", 2016, "NA", "ALPHA", "AL012016", "2016-06-01 00:00:00")
        bad2 = _row("s_bad", 2016, "NA", "ALPHA", "AL012016", "2016-06-02 00:00:00")
        bad1[field] = vals[0]
        bad2[field] = vals[1]
        result = _build(tmp_path, [valid, bad1, bad2])
        # The valid storm is accepted; the conflicting storm is rejected, not aborted.
        assert "s_valid" in set(result.splits["sid"])
        assert "s_bad" not in set(result.splits["sid"])
        assert result.discovered == 2
        assert result.accepted == 1
        assert result.rejected == 1
        assert result.accepted + result.rejected == result.discovered

    def test_all_three_conflict_types_rejected_without_aborting(self, tmp_path):
        """Check all three conflict types rejected without aborting."""
        valid = _row("s_valid", 2016, "NA", "ALPHA", "AL012016", "2016-06-01 00:00:00")
        season_bad = [
            _row("s_season", 2016, "NA", "X", "AL032016", "2016-06-01 00:00:00"),
            _row("s_season", 2023, "NA", "X", "AL032016", "2016-06-02 00:00:00"),
        ]
        name_bad = [
            _row("s_name", 2016, "NA", "ALPHA", "AL042016", "2016-06-01 00:00:00"),
            _row("s_name", 2016, "NA", "BETA", "AL042016", "2016-06-02 00:00:00"),
        ]
        atcf_bad = [
            _row("s_atcf", 2016, "NA", "Y", "AL052016", "2016-06-01 00:00:00"),
            _row("s_atcf", 2016, "NA", "Y", "AL062016", "2016-06-02 00:00:00"),
        ]
        result = _build(tmp_path, [valid, *season_bad, *name_bad, *atcf_bad])
        assert "s_valid" in set(result.splits["sid"])
        assert {"s_season", "s_name", "s_atcf"}.isdisjoint(set(result.splits["sid"]))
        assert result.discovered == 4
        assert result.rejected == 3
        assert result.accepted == 1


class TestDeterminism:
    """Exercise determinism behavior."""

    def test_build_is_deterministic(self, tmp_path):
        """Check build is deterministic."""
        rows = [
            _row("s2023", 2023, "NA", "A", "AL012023", "2023-06-01 00:00:00"),
            _row("s2022", 2022, "WP", "B", "AL022022", "2022-06-01 00:00:00"),
            _row("s2025", 2025, "EP", "C", "AL032025", "2025-06-01 00:00:00"),
        ]
        path = _write_ibtracs(tmp_path / "det.csv", rows)
        a = splits.build_splits(path)
        b = splits.build_splits(path)
        assert a.splits.equals(b.splits)
        assert a.counts.equals(b.counts)

    def test_sort_order_is_fold_season_sid(self, tmp_path):
        """Check sort order is fold season SID."""
        rows = [
            _row("zzz", 2023, "NA", "A", "AL012023", "2023-06-01 00:00:00"),
            _row("aaa", 2023, "NA", "B", "AL022023", "2023-06-01 00:00:00"),
            _row("mmm", 2022, "NA", "C", "AL032022", "2022-06-01 00:00:00"),
        ]
        sp = _build(tmp_path, rows).splits
        # Within fold 2023: sorted by (season, sid) -> 2022/mmm, 2023/aaa, 2023/zzz.
        f2023 = sp.loc[sp["fold"] == "2023"].reset_index(drop=True)
        assert list(f2023["season"]) == [2022, 2023, 2023]
        assert list(f2023["sid"]) == ["mmm", "aaa", "zzz"]


class TestCountsContract:
    """Exercise counts contract behavior."""

    def test_result_exposes_auditable_counts(self, tmp_path):
        """Check result exposes auditable counts."""
        rows = [
            _row("s_atcf", 2016, "NA", "A", "AL012016", "2016-01-01 00:00:00"),
            _row("s_fb", 2016, "NA", "B", "", "2016-01-01 00:00:00"),
        ]
        result = _build(tmp_path, rows)
        # The public result must expose auditable discovered/accepted/rejected/fallback.
        assert result.discovered == 2
        assert result.accepted == 2
        assert result.rejected == 0
        assert result.fallback == 1
        assert result.accepted + result.rejected == result.discovered

    def test_accepted_equals_distinct_sids_in_splits(self, tmp_path):
        """Check accepted equals distinct sids in splits."""
        rows = [
            _row("s1", 2016, "NA", "A", "AL012016", "2016-01-01 00:00:00"),
            _row("s2", 2023, "NA", "B", "AL022023", "2023-01-01 00:00:00"),
        ]
        result = _build(tmp_path, rows)
        # Rejected storms are absent from splits; accepted storms all appear.
        assert result.splits["sid"].nunique() == result.accepted

    def test_counts_table_covers_full_grid_and_reconciles(self, tmp_path):
        """Check counts table covers full grid and reconciles."""
        rows = [_row("s1", 2016, "NA", "A", "AL012016", "2016-01-01 00:00:00")]
        result = _build(tmp_path, rows)
        # Every (fold, role) combination appears once.
        assert len(result.counts) == len(splits.FOLDS) * len(splits.ROLES)
        # Sum of counts equals the number of split rows.
        assert result.counts["count"].sum() == len(result.splits)


class TestWriters:
    """Exercise writers behavior."""

    def _result(self, tmp_path: Path):
        """Prepare the result fixture."""
        rows = [_row("s1", 2016, "NA", "A", "AL012016", "2016-01-01 00:00:00")]
        return _build(tmp_path, rows)

    def test_write_splits_is_atomic_and_confined(self, confined_tmp):
        """Check write splits is atomic and confined."""
        result = self._result(confined_tmp)
        dest = confined_tmp / "splits.csv"
        out = splits.write_splits(result.splits, dest)
        assert out.is_file()
        assert out.resolve().is_relative_to(workspace_root())
        # Atomic replace leaves no .tmp sibling behind.
        assert not list(confined_tmp.glob("*.tmp"))
        with out.open(encoding="utf-8") as fh:
            header = next(csv.reader(fh))
        assert header == splits.SPLITS_COLUMNS

    def test_write_counts_is_atomic_and_confined(self, confined_tmp):
        """Check write counts is atomic and confined."""
        result = self._result(confined_tmp)
        dest = confined_tmp / "counts.csv"
        out = splits.write_counts(result.counts, dest)
        assert out.is_file()
        assert out.resolve().is_relative_to(workspace_root())
        assert not list(confined_tmp.glob("*.tmp"))
        with out.open(encoding="utf-8") as fh:
            header = next(csv.reader(fh))
        assert header == splits.COUNTS_COLUMNS

    def test_write_splits_rejects_outside_workspace(self, tmp_path):
        """Check write splits rejects outside workspace."""
        result = self._result(tmp_path)
        with pytest.raises(PathConfinementError):
            splits.write_splits(result.splits, tmp_path / "escape.csv")

    def test_write_counts_rejects_outside_workspace(self, tmp_path):
        """Check write counts rejects outside workspace."""
        result = self._result(tmp_path)
        with pytest.raises(PathConfinementError):
            splits.write_counts(result.counts, tmp_path / "escape.csv")


class TestRealDataReconciliation:
    """Exercise real data reconciliation behavior."""

    @pytest.mark.skipif(not IBTRACS_CSV.exists(), reason="IBTrACS ALL dataset not present")
    def test_real_ibtracs_counts(self):
        """Check real IBTrACS counts."""
        result = splits.build_splits(IBTRACS_CSV)
        # 1069 distinct SIDs discovered in the 2016-2025 seasons.
        assert result.discovered == 1069
        # Exactly 3 storms rejected for conflicting nonblank fields. The 3 are real
        # per-SID USA_ATCF_ID conflicts (basin-crossing storms in the ALL dataset).
        assert result.rejected == 3
        # 1066 storms accepted into the splits (discovered minus rejected).
        assert result.accepted == 1066
        # 80 accepted storms fall back to IBTRACS:<SID> (no USA_ATCF_ID).
        assert result.fallback == 80
        # Reconciliation invariants.
        assert result.accepted + result.rejected == result.discovered
        assert result.splits["sid"].nunique() == result.accepted
        assert result.counts["count"].sum() == len(result.splits)
