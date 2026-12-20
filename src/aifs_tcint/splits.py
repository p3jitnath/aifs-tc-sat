"""Rolling-origin storm splits (PLAN.md §Phase 1, complete-storm splits).

Reads an IBTrACS CSV and assigns each storm to one or more rolling-origin folds,
emitting one row per (storm, fold). A storm participates in every fold whose
``[fit_min, test_year]`` season range includes the storm's season, with role
``test`` for the fold's test year, ``calibration`` for the year before it, and
``fit`` for earlier seasons. The three folds are:

    test 2023 : fit 2016-2021, calibration 2022
    test 2024 : fit 2016-2022, calibration 2023
    test 2025 : fit 2016-2023, calibration 2024

The same storm can therefore appear in several folds with different roles (e.g. a
2023 storm is ``test`` in fold 2023, ``calibration`` in fold 2024, ``fit`` in
fold 2025); the ``fold`` column disambiguates the rows. This is the only reading
of the fold specs that uses every fit/calibration/test range they define.

Storm-level fields are resolved per SID and checked for consistency: conflicting
nonblank SEASON, NAME, or USA_ATCF_ID values are rejected. The primary basin is
the BASIN of the row with the earliest parseable ISO_TIME (ties broken by
original row order), so basin crossings within a storm are preserved and a single
primary basin is chosen. The storm identifier is the sole USA_ATCF_ID when
present, otherwise ``IBTRACS:<SID>``.

File writes are atomic (``.tmp`` + ``os.replace``) and workspace-confined via
:func:`aifs_tcint.paths.confine`, mirroring :mod:`aifs_tcint.manifest`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .paths import confine

SEASON_MIN = 2016
SEASON_MAX = 2025

# IBTrACS columns consumed by the splitter (read as stripped strings).
IBTRACS_COLUMNS: list[str] = [
    "SID",
    "SEASON",
    "BASIN",
    "NAME",
    "USA_ATCF_ID",
    "ISO_TIME",
]

# Exact output column order for the splits table.
SPLITS_COLUMNS: list[str] = [
    "sid",
    "storm_id",
    "identifier_source",
    "season",
    "basin",
    "name",
    "fold",
    "role",
]

# Exact output column order for the reconciliation-counts table.
COUNTS_COLUMNS: list[str] = ["fold", "role", "count"]

ROLES: tuple[str, ...] = ("fit", "calibration", "test")

# IBTrACS ISO_TIME format ("2016-09-13 06:00:00"); unparseable values -> NaT.
_ISO_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


@dataclass(frozen=True)
class Fold:
    """One rolling-origin fold, identified by its test year.

    A storm with season ``s`` participates when ``fit_min <= s <= test_year``;
    its role is ``test`` at the test year, ``calibration`` at
    ``calibration_year`` (``test_year - 1``), and ``fit`` for
    ``fit_min <= s <= fit_max``.
    """

    test_year: int
    fit_min: int
    fit_max: int
    calibration_year: int

    @property
    def name(self) -> str:
        """Return the test year as the fold name."""
        return str(self.test_year)

    def role_for(self, season: int) -> str | None:
        """Return the storm's role in this fold, or None if it is not in it."""
        if not (self.fit_min <= season <= self.test_year):
            return None
        if season == self.test_year:
            return "test"
        if season == self.calibration_year:
            return "calibration"
        return "fit"


FOLDS: tuple[Fold, ...] = (
    Fold(test_year=2023, fit_min=2016, fit_max=2021, calibration_year=2022),
    Fold(test_year=2024, fit_min=2016, fit_max=2022, calibration_year=2023),
    Fold(test_year=2025, fit_min=2016, fit_max=2023, calibration_year=2024),
)


@dataclass(frozen=True)
class StormRecord:
    """Storm-level fields resolved from one SID group, before fold expansion."""

    sid: str
    storm_id: str
    identifier_source: str
    season: int
    basin: str
    name: str


@dataclass(frozen=True)
class SplitsResult:
    """Built splits table plus reconciliation counts and audit counters.

    ``discovered`` is the number of distinct SIDs in the season-filtered input;
    ``accepted`` those emitted into ``splits``; ``rejected`` the rest (a SID is
    rejected individually for conflicting nonblank SEASON/NAME/USA_ATCF_ID or an
    unparseable primary-basin ISO_TIME, without aborting the build); ``fallback``
    the accepted storms with no USA_ATCF_ID (identifier ``IBTRACS:<SID>``).
    ``accepted + rejected == discovered`` always holds.
    """

    splits: pd.DataFrame
    counts: pd.DataFrame
    storms: int
    discovered: int
    accepted: int
    rejected: int
    fallback: int


def read_ibtracs(csv_path: str | Path) -> pd.DataFrame:
    """Read the IBTrACS columns used for splitting, as stripped strings.

    ``skiprows=[1]`` drops the IBTrACS units row; ``keep_default_na=False`` and
    ``dtype=str`` keep empty fields as ``""`` rather than NaN so missing values
    are distinguishable from the literal string ``"NA"`` (North Atlantic basin).
    """
    df = pd.read_csv(
        csv_path,
        skiprows=[1],
        keep_default_na=False,
        dtype=str,
        usecols=IBTRACS_COLUMNS,
    )
    for col in IBTRACS_COLUMNS:
        df[col] = df[col].str.strip()
    return df


def _filter_seasons(df: pd.DataFrame) -> pd.DataFrame:
    """Keep rows whose SEASON parses to an integer in [SEASON_MIN, SEASON_MAX]."""
    season_num = pd.to_numeric(df["SEASON"], errors="coerce")
    mask = season_num.between(SEASON_MIN, SEASON_MAX)
    return df.loc[mask].copy()


def _sole_value(values: pd.Series, field: str, sid: str) -> str:
    """Return the single nonblank value in ``values``, rejecting conflicts.

    Blank values are ignored; two or more distinct nonblank values raise
    ``ValueError`` so a SID cannot silently mix seasons, names, or ATCF IDs.
    """
    nonblank = sorted({v for v in values if v != ""})
    if len(nonblank) > 1:
        raise ValueError(f"SID {sid!r}: conflicting nonblank {field}: {nonblank}")
    return nonblank[0] if nonblank else ""


def _primary_basin(group: pd.DataFrame, sid: str) -> str:
    """Return the BASIN at the earliest parseable ISO_TIME.

    Rows are scanned in original order; the first row achieving the minimum
    timestamp wins, so ties are broken by original row order. Rows whose
    ISO_TIME cannot be parsed are skipped. Raises if no timestamp parses.
    """
    times = pd.to_datetime(group["ISO_TIME"], errors="coerce", format=_ISO_TIME_FORMAT)
    best_time: pd.Timestamp | None = None
    best_basin = ""
    for ts, basin in zip(times, group["BASIN"], strict=True):
        if pd.isna(ts):
            continue
        if best_time is None or ts < best_time:
            best_time = ts
            best_basin = basin
    if best_time is None:
        raise ValueError(f"SID {sid!r}: no parseable ISO_TIME to determine primary basin")
    return best_basin


def _storm_record(group: pd.DataFrame, sid: str) -> StormRecord:
    """Resolve a single StormRecord from a SID group."""
    season = int(_sole_value(group["SEASON"], "SEASON", sid))
    name = _sole_value(group["NAME"], "NAME", sid)
    atcf = _sole_value(group["USA_ATCF_ID"], "USA_ATCF_ID", sid)
    basin = _primary_basin(group, sid)
    if atcf:
        storm_id = atcf
        identifier_source = "USA_ATCF_ID"
    else:
        storm_id = f"IBTRACS:{sid}"
        identifier_source = "IBTRACS_SID"
    return StormRecord(
        sid=sid,
        storm_id=storm_id,
        identifier_source=identifier_source,
        season=season,
        basin=basin,
        name=name,
    )


def _sort_splits(splits: pd.DataFrame) -> pd.DataFrame:
    """Sort by (fold, season, sid) using a stable, fold-definition-based order."""
    fold_rank = {fold.name: i for i, fold in enumerate(FOLDS)}
    ranked = splits.assign(_fold_rank=splits["fold"].map(fold_rank))
    ranked = ranked.sort_values(["_fold_rank", "season", "sid"], kind="stable")
    return ranked.drop(columns=["_fold_rank"]).reset_index(drop=True)


def reconciliation_counts(splits: pd.DataFrame) -> pd.DataFrame:
    """Return per-(fold, role) row counts over the full fold x role grid.

    Every (fold, role) combination appears once; combinations with no rows are
    reported with count 0 so the table can be reconciled against the splits.
    """
    grid = pd.DataFrame(
        [(fold.name, role) for fold in FOLDS for role in ROLES],
        columns=["fold", "role"],
    )
    actual = splits.groupby(["fold", "role"], sort=False).size().reset_index(name="count")
    counts = grid.merge(actual, on=["fold", "role"], how="left")
    counts["count"] = counts["count"].fillna(0).astype(int)
    return counts[COUNTS_COLUMNS]


def build_splits(csv_path: str | Path) -> SplitsResult:
    """Read ``csv_path`` and build the deterministic (storm, fold) splits table.

    Returns a :class:`SplitsResult` whose ``splits`` DataFrame has one row per
    (storm, fold) with columns :data:`SPLITS_COLUMNS`, sorted by
    (fold, season, sid); ``counts`` is the :func:`reconciliation_counts` table;
    ``storms`` is the number of distinct SIDs. A SID whose nonblank SEASON, NAME,
    or USA_ATCF_ID values conflict, or whose ISO_TIME yields no primary basin, is
    rejected individually rather than aborting the build, so ``discovered`` counts
    distinct SIDs, ``accepted`` those emitted into ``splits``, ``rejected`` the
    rest, and ``fallback`` the accepted storms with no USA_ATCF_ID.
    """
    df = _filter_seasons(read_ibtracs(csv_path))
    discovered = df["SID"].nunique()
    storms: list[StormRecord] = []
    for sid, group in df.groupby("SID", sort=True):
        try:
            storms.append(_storm_record(group, sid))
        except ValueError:
            continue
    accepted = len(storms)
    rejected = discovered - accepted
    fallback = sum(1 for s in storms if s.identifier_source == "IBTRACS_SID")
    rows: list[dict[str, object]] = []
    for storm in storms:
        for fold in FOLDS:
            role = fold.role_for(storm.season)
            if role is None:
                continue
            rows.append(
                {
                    "sid": storm.sid,
                    "storm_id": storm.storm_id,
                    "identifier_source": storm.identifier_source,
                    "season": storm.season,
                    "basin": storm.basin,
                    "name": storm.name,
                    "fold": fold.name,
                    "role": role,
                }
            )
    splits = _sort_splits(pd.DataFrame(rows, columns=SPLITS_COLUMNS))
    return SplitsResult(
        splits=splits,
        counts=reconciliation_counts(splits),
        storms=discovered,
        discovered=discovered,
        accepted=accepted,
        rejected=rejected,
        fallback=fallback,
    )


def _write_csv_atomic(path: Path, df: pd.DataFrame, columns: list[str]) -> None:
    """Write ``df`` to ``path`` via a sibling ``.tmp`` then ``os.replace``."""
    tmp = path.with_name(path.name + ".tmp")
    df.to_csv(tmp, index=False, columns=columns)
    os.replace(tmp, path)


def write_splits(splits: pd.DataFrame, dest: str | Path) -> Path:
    """Write the splits table atomically to ``dest``, workspace-confined.

    Mirrors :func:`aifs_tcint.manifest.write_manifest`: the CSV is written to a
    sibling ``.tmp`` file and ``os.replace``-d into place, so an interrupted
    write never leaves a corrupt half-file. ``dest`` is confined to the workspace
    root via :func:`aifs_tcint.paths.confine`.
    """
    path = confine(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_csv_atomic(path, splits, SPLITS_COLUMNS)
    return path


def write_counts(counts: pd.DataFrame, dest: str | Path) -> Path:
    """Write the reconciliation-counts table atomically to ``dest``."""
    path = confine(dest)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_csv_atomic(path, counts, COUNTS_COLUMNS)
    return path


__all__ = [
    "COUNTS_COLUMNS",
    "FOLDS",
    "Fold",
    "IBTRACS_COLUMNS",
    "ROLES",
    "SEASON_MAX",
    "SEASON_MIN",
    "SPLITS_COLUMNS",
    "SplitsResult",
    "StormRecord",
    "build_splits",
    "read_ibtracs",
    "reconciliation_counts",
    "write_counts",
    "write_splits",
]
