"""Phase 1g IBTrACS v04r01 target-only index + RI-by-split audit (PLAN.md Data prep).

This module builds the DEDICATED target/verification artifact. IBTrACS wind/pressure
targets and the 24 h rapid-intensification (RI) label live ONLY here. They NEVER enter
``ObservationRecord``, model inputs, crop-center decisions, normalization statistics,
availability, or the split CSV (project_context.md section 4). A hard separation guard
(:func:`assert_target_separation`) is enforced in :func:`write_targets` and pinned by
tests.

Semantics implemented (PLAN.md "IBTrACS v04r01 is used only for targets and
verification"):

- Wind target: ``USA_WIND`` (kt), falling back to ``WMO_WIND / 0.88`` (converts the
  10-min-averaged WMO wind to the 1-min USA equivalent). Missing when both are absent.
- Pressure target: ``USA_PRES`` (hPa), falling back to ``WMO_PRES``. Missing when both
  are absent.
- 24 h RI label: at least 30 kt maximum-wind increase over the following 24 h, computed
  from the target wind (with fallback). The label is "1" (RI), "0" (no RI), or ""/
  unavailable when wind(t) is missing, no matched +24 h report exists, or wind(t+24 h)
  is missing.

Plus-24-hour match rule (PLAN.md: "at least 30 kt maximum-wind increase over the
following 24 h"): an EXACT report at ``t + 24 h`` is required. No tolerance window and
no interpolation: near-time reports (e.g. ``t+23 h``/``t+25 h``) are deliberately NOT
substituted for an exact ``t+24 h`` report. 24 h is a multiple of the nominal 3 h
IBTrACS cadence, so an exact ``t+24 h`` report exists for the large majority of reports;
reports with no exact ``t+24 h`` partner (irregular cadence or the storm's final 24 h)
are RI-unavailable, which is correct. ``ri_plus24_offset_hours`` is retained for schema
compatibility and is exactly ``0.0`` for every matched row and empty when no exact
``t+24 h`` report exists (hard invariant in the audit, pinned by tests).

Determinism and explicit edge handling: IBTrACS ``ISO_TIME`` is treated as UTC; missing
values are empty strings (no -9999 sentinels exist in the target columns); duplicate
(SID, ISO_TIME) rows are de-duplicated keeping the first by original row order (count
recorded); unparseable timestamps/values are skipped (counted); storm identity and
primary basin come from the existing complete-storm split map via the canonical
identifier rules (``USA_ATCF_ID`` else ``IBTRACS:<SID>``), so complete-storm split
disjointness is preserved (the splits artifact is only read, never modified).
Dateline crossing is irrelevant to the position-independent target/RI computation.

File writes are atomic (``.tmp`` + ``os.replace``) and workspace-confined via
:func:`aifs_tcint.paths.confine`; ``audit.json`` is written LAST as the completion
marker (a directory lacking it is incomplete), mirroring :mod:`aifs_tcint.manifest`.
"""

from __future__ import annotations

import json
import os
from bisect import bisect_left
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd

from . import __version__
from .paths import confine
from .splits import FOLDS, ROLES, SEASON_MAX, SEASON_MIN, SPLITS_COLUMNS

TARGET_AUDIT_PRODUCT = "ibtracs_target_index"
INDEXER_VERSION = __version__

# WMO_WIND is 10-min sustained; dividing by 0.88 converts to the 1-min USA equivalent.
WMO_WIND_TO_USA_FACTOR = 0.88
RI_THRESHOLD_KT = 30
RI_WINDOW_HOURS = 24

# IBTrACS columns read by the target builder (units row dropped by skiprows=[1]).
IBTRACS_TARGET_COLUMNS: list[str] = [
    "SID",
    "SEASON",
    "ISO_TIME",
    "USA_WIND",
    "USA_PRES",
    "WMO_WIND",
    "WMO_PRES",
]

# Exact output column order for the targets table. Wind/pressure are prefixed
# ``target_`` so they are never confused with ForecastResult prediction fields
# (``wind_kt``/``pressure_hpa``); the hard guard in assert_target_separation then proves
# no target field appears in any other schema.
TARGET_COLUMNS: list[str] = [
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

# Target-only fields: never permitted in observation/splits/inference schemas. The
# identity fields (sid/storm_id/identifier_source/season/basin) are intentionally shared
# with the splits table because they are the canonical join keys, not targets.
TARGET_ONLY_FIELDS: frozenset[str] = frozenset(
    {
        "iso_time",
        "target_wind_kt",
        "target_pressure_hpa",
        "wind_source",
        "pressure_source",
        "ri_label",
        "ri_wind_delta_kt",
        "ri_plus24_time",
        "ri_plus24_offset_hours",
    }
)

# Raw IBTrACS target/position column names that must never appear verbatim in the output
# (they are renamed to wind_kt/pressure_hpa/...). Guards against accidental passthrough.
_IBTRACS_RAW_FORBIDDEN: frozenset[str] = frozenset(
    {"usa_wind", "usa_pres", "wmo_wind", "wmo_pres", "usa_lat", "usa_lon", "lat", "lon"}
)

_ISO_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"


def _parse_time(s: str) -> datetime | None:
    """Parse an IBTrACS ``ISO_TIME`` ("YYYY-MM-DD HH:MM:SS") as an aware UTC datetime."""
    if not s:
        return None
    try:
        return datetime.strptime(s, _ISO_TIME_FORMAT).replace(tzinfo=UTC)
    except ValueError:
        return None


def _to_float(s: str) -> float | None:
    """Parse a stripped IBTrACS numeric field; empty/unparseable -> None."""
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _iso(dt: datetime | None) -> str:
    """Format the timestamp for the serialized record."""
    return "" if dt is None else dt.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _num(x: float | None) -> str:
    """Parse the target value while respecting missing observations."""
    return "" if x is None else repr(float(x))


def _resolve_wind(usa_wind: str, wmo_wind: str) -> tuple[float | None, str]:
    """Return (wind_kt, source). USA_WIND preferred; WMO_WIND/0.88 fallback."""
    v = _to_float(usa_wind)
    if v is not None:
        return v, "USA_WIND"
    v = _to_float(wmo_wind)
    if v is not None:
        return v / WMO_WIND_TO_USA_FACTOR, "WMO_WIND/0.88"
    return None, ""


def _resolve_pressure(usa_pres: str, wmo_pres: str) -> tuple[float | None, str]:
    """Return (pressure_hpa, source). USA_PRES preferred; WMO_PRES fallback."""
    v = _to_float(usa_pres)
    if v is not None:
        return v, "USA_PRES"
    v = _to_float(wmo_pres)
    if v is not None:
        return v, "WMO_PRES"
    return None, ""


@dataclass(frozen=True)
class TargetRecord:
    """One IBTrACS target/verification row (storm, valid time, targets, RI label).

    Lives ONLY in the target artifact. No field here is an observation/input; the
    target-only fields are absent from every other schema (enforced by
    :func:`assert_target_separation`).
    """

    sid: str
    storm_id: str
    identifier_source: str
    season: int
    basin: str
    iso_time: datetime
    target_wind_kt: float | None
    target_pressure_hpa: float | None
    wind_source: str  # "" | "USA_WIND" | "WMO_WIND/0.88"
    pressure_source: str  # "" | "USA_PRES" | "WMO_PRES"
    ri_label: str  # "1" | "0" | "" (unavailable)
    ri_wind_delta_kt: float | None
    ri_plus24_time: datetime | None
    ri_plus24_offset_hours: float | None  # signed hours from exact +24 h

    def to_dict(self) -> dict[str, str]:
        """Serialize the target record as a flat string mapping."""
        return {
            "sid": self.sid,
            "storm_id": self.storm_id,
            "identifier_source": self.identifier_source,
            "season": str(self.season),
            "basin": self.basin,
            "iso_time": _iso(self.iso_time),
            "target_wind_kt": _num(self.target_wind_kt),
            "target_pressure_hpa": _num(self.target_pressure_hpa),
            "wind_source": self.wind_source,
            "pressure_source": self.pressure_source,
            "ri_label": self.ri_label,
            "ri_wind_delta_kt": _num(self.ri_wind_delta_kt),
            "ri_plus24_time": _iso(self.ri_plus24_time),
            "ri_plus24_offset_hours": _num(self.ri_plus24_offset_hours),
        }


@dataclass(frozen=True)
class TargetsResult:
    """Built target rows plus a machine-readable audit and a human-readable audit text."""

    target_records: list[TargetRecord]
    audit: dict
    audit_text: str


def assert_target_separation() -> None:
    """Hard guard: target-only fields are absent from every other schema.

    Raises ``AssertionError`` (not silenced, survives ``python -O`` only because callers
    invoke it explicitly) if any target-only field or raw IBTrACS target/position name
    appears in the observation manifest columns, the splits columns, or the inference
    schema dataclass fields. The shared identity fields are permitted because they are
    the canonical join keys.
    """
    from dataclasses import fields

    from .manifest import OBSERVATION_COLUMNS
    from .schema import ForecastEpisode, ForecastResult

    other: set[str] = set(OBSERVATION_COLUMNS) | set(SPLITS_COLUMNS)
    other |= {f.name for f in fields(ForecastEpisode)}
    other |= {f.name for f in fields(ForecastResult)}
    leaked = TARGET_ONLY_FIELDS & other
    if leaked:
        raise AssertionError(
            f"target-only fields leaked into another schema: {sorted(leaked)}"
        )
    raw_in_output = _IBTRACS_RAW_FORBIDDEN & set(TARGET_COLUMNS)
    if raw_in_output:
        raise AssertionError(
            f"raw IBTrACS target/position names in TARGET_COLUMNS: {sorted(raw_in_output)}"
        )


def load_splits(csv_path: str | Path) -> pd.DataFrame:
    """Read a complete-storm splits CSV (the existing split map) and validate columns.

    Read as stripped strings with ``keep_default_na=False`` so the literal North
    Atlantic basin token ``"NA"`` is retained (not turned into NaN) and ``fold`` stays
    a string matching :attr:`aifs_tcint.splits.Fold.name`; ``season`` is cast to int.
    Mirrors :func:`aifs_tcint.splits.read_ibtracs`'s NA-safe reading convention. The
    read path is workspace-confined via :func:`aifs_tcint.paths.confine`
    (``must_exist=True``), so an outside-workspace input path is rejected rather than
    silently read.
    """
    path = confine(csv_path, must_exist=True)
    df = pd.read_csv(path, keep_default_na=False, dtype=str)
    for col in SPLITS_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"splits CSV missing column {col!r}")
        df[col] = df[col].str.strip()
    if list(df.columns) != SPLITS_COLUMNS:
        raise ValueError(
            f"splits CSV columns {list(df.columns)} do not match {SPLITS_COLUMNS}"
        )
    df["season"] = df["season"].astype(int)
    return df


def _splits_meta(splits_df: pd.DataFrame) -> dict[str, tuple[str, str, int, str]]:
    """Map each accepted SID to (storm_id, identifier_source, season, basin).

    Uses the canonical identifier/basin already resolved by :mod:`aifs_tcint.splits`, so
    the target artifact joins to the split map by the existing canonical rules. Storms
    rejected by the splitter (conflicting fields) are absent here and get no targets.
    """
    meta: dict[str, tuple[str, str, int, str]] = {}
    for row in splits_df.drop_duplicates("sid").itertuples(index=False):
        meta[row.sid] = (
            row.storm_id,
            row.identifier_source,
            int(row.season),
            row.basin,
        )
    return meta


def _match_plus24(
    times: list[datetime], i: int, window: timedelta
) -> tuple[int | None, datetime | None, float | None]:
    """Find an EXACT report at ``times[i] + window`` (PLAN.md: exact +24 h, no tolerance).

    Returns (matched_index, matched_time, offset_hours). The offset is always ``0.0``
    when a report exists at exactly ``t + window`` (which is strictly after ``t`` since
    ``window > 0``); otherwise ``(None, None, None)``. No interpolation and no tolerance
    window: a near-time report (e.g. ``t+23 h``/``t+25 h``) is NOT substituted.
    """
    target = times[i] + window
    left = bisect_left(times, target)
    if left < len(times) and times[left] == target:
        return left, target, 0.0
    return None, None, None


def build_targets(
    csv_path: str | Path,
    splits_df: pd.DataFrame,
    *,
    ri_threshold_kt: float = RI_THRESHOLD_KT,
    ri_window_hours: float = RI_WINDOW_HOURS,
    run_id: str = "",
    source_csv_label: str | Path | None = None,
    splits_csv_label: str | Path | None = None,
) -> TargetsResult:
    """Build the deterministic target index from IBTrACS joined to the split map.

    Reads the IBTrACS ALL CSV (workspace-confined via :func:`aifs_tcint.paths.confine`),
    keeps 2016-2025 reports whose SID is an accepted storm in ``splits_df``, and emits one
    :class:`TargetRecord` per report with wind/pressure targets (with fallback) and the
    +24 h RI label. RI requires an EXACT ``t+24 h`` report (no tolerance, no
    interpolation). Rejected SIDs and edge cases are counted in the audit. Pure
    computation: writes nothing.
    """
    if list(splits_df.columns) != SPLITS_COLUMNS:
        raise ValueError(
            f"splits_df columns {list(splits_df.columns)} do not match {SPLITS_COLUMNS}"
        )
    source = confine(csv_path, must_exist=True)
    meta = _splits_meta(splits_df)
    splits_accepted = len(meta)

    df = pd.read_csv(
        source,
        skiprows=[1],
        usecols=IBTRACS_TARGET_COLUMNS,
        keep_default_na=False,
        dtype=str,
    )
    for col in IBTRACS_TARGET_COLUMNS:
        df[col] = df[col].str.strip()
    season_num = pd.to_numeric(df["SEASON"], errors="coerce")
    df = df.loc[season_num.between(SEASON_MIN, SEASON_MAX)].copy()

    window = timedelta(hours=ri_window_hours)

    records: list[TargetRecord] = []
    rejected_sids: list[str] = []
    uncovered_sids: list[str] = []
    dropped_duplicates = 0
    unparseable_times = 0
    unparseable_wind = 0
    unparseable_pressure = 0
    wind_counts = {"USA_WIND": 0, "WMO_WIND/0.88": 0, "missing": 0}
    pres_counts = {"USA_PRES": 0, "WMO_PRES": 0, "missing": 0}

    for sid, group in df.groupby("SID", sort=True):
        if sid not in meta:
            rejected_sids.append(sid)
            continue
        storm_id, identifier_source, season, basin = meta[sid]
        parsed: list[tuple[datetime, str, str, str, str, int]] = []
        for order, (_, r) in enumerate(group.iterrows()):
            t = _parse_time(r["ISO_TIME"])
            if t is None:
                unparseable_times += 1
                continue
            parsed.append(
                (
                    t,
                    r["USA_WIND"],
                    r["USA_PRES"],
                    r["WMO_WIND"],
                    r["WMO_PRES"],
                    order,
                )
            )
        if not parsed:
            uncovered_sids.append(sid)
            continue
        # Sort by (time, original order) then de-duplicate by time keeping the first.
        parsed.sort(key=lambda x: (x[0], x[5]))
        seen: set[datetime] = set()
        rows: list[tuple[datetime, str, str, str, str]] = []
        for t, usa_w, usa_p, wmo_w, wmo_p, _order in parsed:
            if t in seen:
                dropped_duplicates += 1
                continue
            seen.add(t)
            rows.append((t, usa_w, usa_p, wmo_w, wmo_p))

        times = [r[0] for r in rows]
        winds: list[float | None] = []
        wsrcs: list[str] = []
        pres: list[float | None] = []
        psrcs: list[str] = []
        for _t, usa_w, usa_p, wmo_w, wmo_p in rows:
            if usa_w and _to_float(usa_w) is None:
                unparseable_wind += 1
            if usa_p and _to_float(usa_p) is None:
                unparseable_pressure += 1
            w, ws = _resolve_wind(usa_w, wmo_w)
            p, ps = _resolve_pressure(usa_p, wmo_p)
            winds.append(w)
            wsrcs.append(ws)
            pres.append(p)
            psrcs.append(ps)
            wind_counts[ws if ws else "missing"] += 1
            pres_counts[ps if ps else "missing"] += 1

        for i, t in enumerate(times):
            w0 = winds[i]
            j, matched, offset = _match_plus24(times, i, window)
            delta: float | None = None
            label = ""
            if j is not None and matched is not None and w0 is not None:
                w1 = winds[j]
                if w1 is not None:
                    delta = w1 - w0
                    label = "1" if delta >= ri_threshold_kt else "0"
            records.append(
                TargetRecord(
                    sid=sid,
                    storm_id=storm_id,
                    identifier_source=identifier_source,
                    season=season,
                    basin=basin,
                    iso_time=t,
                    target_wind_kt=w0,
                    target_pressure_hpa=pres[i],
                    wind_source=wsrcs[i],
                    pressure_source=psrcs[i],
                    ri_label=label,
                    ri_wind_delta_kt=delta,
                    ri_plus24_time=matched,
                    ri_plus24_offset_hours=offset,
                )
            )

    targets_df = pd.DataFrame([r.to_dict() for r in records], columns=TARGET_COLUMNS)
    audit = _build_audit(
        run_id=run_id,
        source=source_csv_label if source_csv_label is not None else source,
        splits_csv=splits_csv_label,
        targets_df=targets_df,
        splits_df=splits_df,
        splits_accepted=splits_accepted,
        rejected_sids=sorted(rejected_sids),
        uncovered_sids=sorted(uncovered_sids),
        dropped_duplicates=dropped_duplicates,
        unparseable_times=unparseable_times,
        unparseable_wind=unparseable_wind,
        unparseable_pressure=unparseable_pressure,
        wind_counts=wind_counts,
        pres_counts=pres_counts,
        ri_threshold_kt=ri_threshold_kt,
        ri_window_hours=ri_window_hours,
    )
    return TargetsResult(
        target_records=records, audit=audit, audit_text=_render_audit_text(audit)
    )


def _build_audit(
    *,
    run_id: str,
    source,
    splits_csv,
    targets_df: pd.DataFrame,
    splits_df: pd.DataFrame,
    splits_accepted: int,
    rejected_sids: list[str],
    uncovered_sids: list[str],
    dropped_duplicates: int,
    unparseable_times: int,
    unparseable_wind: int,
    unparseable_pressure: int,
    wind_counts: dict[str, int],
    pres_counts: dict[str, int],
    ri_threshold_kt: float,
    ri_window_hours: float,
) -> dict:
    """Build audit."""
    target_rows = len(targets_df)
    storms_with_targets = targets_df["sid"].nunique() if target_rows else 0
    valid_wind = int((targets_df["target_wind_kt"] != "").sum()) if target_rows else 0
    valid_pressure = int((targets_df["target_pressure_hpa"] != "").sum()) if target_rows else 0
    ri_pos = int((targets_df["ri_label"] == "1").sum()) if target_rows else 0
    ri_neg = int((targets_df["ri_label"] == "0").sum()) if target_rows else 0
    ri_unavail = int((targets_df["ri_label"] == "").sum()) if target_rows else 0

    # Exact-only invariant on the retained offset column: every matched (non-empty)
    # offset is exactly 0.0, and it is non-empty iff ri_plus24_time is non-empty.
    if target_rows:
        off = targets_df["ri_plus24_offset_hours"]
        tim = targets_df["ri_plus24_time"]
        nonempty_off = off != ""
        nonempty_tim = tim != ""
        offsets_num = pd.to_numeric(off, errors="coerce")
        all_nonempty_zero = (
            bool((offsets_num[nonempty_off] == 0.0).all()) if nonempty_off.any() else True
        )
        off_time_agree = bool((nonempty_off == nonempty_tim).all())
        invariant_exact_offsets_holds = all_nonempty_zero and off_time_agree
    else:
        invariant_exact_offsets_holds = True

    by_fold_role = _by_fold_role(targets_df, splits_df)
    by_basin = _by_basin(targets_df)

    return {
        "product": TARGET_AUDIT_PRODUCT,
        "indexer_version": INDEXER_VERSION,
        "run_id": run_id,
        "source_csv": str(source),
        "splits_csv": str(splits_csv) if splits_csv is not None else "",
        "semantics": {
            "wind_source": "USA_WIND",
            "wind_fallback": "WMO_WIND / 0.88",
            "wind_fallback_factor": WMO_WIND_TO_USA_FACTOR,
            "pressure_source": "USA_PRES",
            "pressure_fallback": "WMO_PRES",
            "ri_threshold_kt": ri_threshold_kt,
            "ri_window_hours": ri_window_hours,
            "ri_match_rule": (
                "EXACT t+window report only; no tolerance window and no interpolation. "
                "A report at exactly t+window h is required; otherwise RI is unavailable."
            ),
            "match_basis": (
                "24 h is a multiple of the nominal 3 h IBTrACS cadence, so an exact "
                "t+24 h report exists for the large majority of reports; near-time "
                "reports (e.g. t+23 h/t+25 h) are deliberately NOT substituted."
            ),
            "ri_unavailable_when": (
                "wind(t) missing OR no EXACT t+24h report OR wind(t+24h) missing"
            ),
            "wind_clip": "not applied; targets are raw ground truth (clipping is model-side)",
            "pressure_clip": "not applied; targets are raw ground truth",
            "timestamp_tz": "IBTrACS ISO_TIME treated as UTC",
            "dateline_note": (
                "target/RI computation is position-independent; storm longitudes are "
                "not read (dateline crossing is irrelevant to targets)"
            ),
            "basin_source": "storm primary basin from the split map (earliest basin)",
        },
        "totals": {
            "storms_with_targets": int(storms_with_targets),
            "target_rows": int(target_rows),
            "valid_wind_rows": valid_wind,
            "valid_pressure_rows": valid_pressure,
            "ri_positive": ri_pos,
            "ri_negative": ri_neg,
            "ri_unavailable": ri_unavail,
        },
        "reconciliation": {
            "splits_accepted_storms": int(splits_accepted),
            "splits_rows": int(len(splits_df)),
            "storms_with_targets": int(storms_with_targets),
            "uncovered_sids": uncovered_sids,
            "ibtracs_sids_not_in_splits": len(rejected_sids),
            "rejected_sids_list": rejected_sids,
            "dropped_duplicate_timestamps": int(dropped_duplicates),
            "unparseable_iso_times": int(unparseable_times),
            "unparseable_wind_values": int(unparseable_wind),
            "unparseable_pressure_values": int(unparseable_pressure),
            "invariant_ri": "ri_positive + ri_negative + ri_unavailable == target_rows",
            "invariant_ri_holds": ri_pos + ri_neg + ri_unavail == target_rows,
            "invariant_exact_offsets": (
                "every matched row has ri_plus24_offset_hours == 0.0; it is empty iff "
                "ri_plus24_time is empty (exact +24h match only, no tolerance)"
            ),
            "invariant_exact_offsets_holds": invariant_exact_offsets_holds,
            "invariant_storms": "storms_with_targets <= splits_accepted_storms",
            "invariant_storms_holds": storms_with_targets <= splits_accepted,
        },
        "provenance": {
            "wind_source_counts": wind_counts,
            "pressure_source_counts": pres_counts,
        },
        "by_fold_role": by_fold_role,
        "by_basin": by_basin,
        "leakage_note": (
            "Target wind/pressure/RI fields are confined to this artifact (targets.py). "
            "assert_target_separation() verifies they are absent from ObservationRecord, "
            "OBSERVATION_COLUMNS, SPLITS_COLUMNS, ForecastEpisode, and ForecastResult; "
            "invoked in write_targets and pinned by tests."
        ),
        "not_implemented": [
            "interpolated 3 h-checkpoint verification values (PLAN marks derived; later)",
            "train-only target normalization wired to splits",
            "operational-fix / AIFS / ERA5 indexing (separate phases)",
        ],
    }


def _by_fold_role(targets_df: pd.DataFrame, splits_df: pd.DataFrame) -> list[dict]:
    """Per (fold, role) storm/target/RI coverage over the full fold x role grid.

    A storm contributes its target rows to every fold it belongs to (a storm may be test
    in one fold and fit/calibration in later folds), matching the splits counts convention.
    """
    if targets_df.empty:
        tdf = targets_df[["sid", "target_wind_kt", "ri_label"]].copy()
    else:
        tdf = targets_df[["sid", "target_wind_kt", "ri_label"]].copy()
    joined = tdf.merge(splits_df[["sid", "fold", "role"]], on="sid", how="inner")
    rows: list[dict] = []
    for fold in [f.name for f in FOLDS]:
        for role in ROLES:
            grp = joined.loc[(joined["fold"] == fold) & (joined["role"] == role)]
            rows.append(
                {
                    "fold": fold,
                    "role": role,
                    "storms": int(grp["sid"].nunique()),
                    "target_rows": int(len(grp)),
                    "valid_wind": int((grp["target_wind_kt"] != "").sum()) if len(grp) else 0,
                    "ri_positive": int((grp["ri_label"] == "1").sum()) if len(grp) else 0,
                    "ri_negative": int((grp["ri_label"] == "0").sum()) if len(grp) else 0,
                    "ri_unavailable": int((grp["ri_label"] == "").sum()) if len(grp) else 0,
                }
            )
    return rows


def _by_basin(targets_df: pd.DataFrame) -> list[dict]:
    """Per-basin storm/target/RI coverage (each storm counted once by primary basin)."""
    if targets_df.empty:
        return []
    rows: list[dict] = []
    for basin, grp in targets_df.groupby("basin", sort=True):
        rows.append(
            {
                "basin": basin,
                "storms": int(grp["sid"].nunique()),
                "target_rows": int(len(grp)),
                "valid_wind": int((grp["target_wind_kt"] != "").sum()),
                "ri_positive": int((grp["ri_label"] == "1").sum()),
                "ri_negative": int((grp["ri_label"] == "0").sum()),
                "ri_unavailable": int((grp["ri_label"] == "").sum()),
            }
        )
    return rows


def _render_audit_text(audit: dict) -> str:
    """Human-readable audit mirroring the splits audit.txt style (AUDIT_COMPLETE last)."""
    t = audit["totals"]
    r = audit["reconciliation"]
    prov = audit["provenance"]
    sem = audit["semantics"]
    lines: list[str] = []
    lines.append("AIFS-TCINT Phase 1g IBTrACS target index + RI-by-split audit")
    lines.append("=" * 60)
    lines.append(f"generated_run_id: {audit['run_id']}")
    lines.append(f"source_csv: {audit['source_csv']}")
    lines.append(f"splits_csv: {audit['splits_csv']}")
    lines.append("method: aifs_tcint.targets.build_targets (target-only; PLAN data prep)")
    lines.append("")
    lines.append("Semantics")
    lines.append("---------")
    lines.append(
        f"wind: {sem['wind_source']} fallback {sem['wind_fallback']} "
        f"(factor {sem['wind_fallback_factor']})"
    )
    lines.append(f"pressure: {sem['pressure_source']} fallback {sem['pressure_fallback']}")
    lines.append(
        f"RI: >= {sem['ri_threshold_kt']} kt over following {sem['ri_window_hours']} h; "
        f"EXACT t+24h match only (no tolerance, no interpolation)"
    )
    lines.append(f"RI match rule: {sem['ri_match_rule']}")
    lines.append(f"match basis: {sem['match_basis']}")
    lines.append(f"RI unavailable when: {sem['ri_unavailable_when']}")
    lines.append(f"wind_clip: {sem['wind_clip']}")
    lines.append(f"pressure_clip: {sem['pressure_clip']}")
    lines.append(f"timestamps: {sem['timestamp_tz']}; {sem['dateline_note']}")
    lines.append("")
    lines.append("Reconciliation")
    lines.append("--------------")
    lines.append(f"splits accepted storms: {r['splits_accepted_storms']}")
    lines.append(f"storms with targets:    {r['storms_with_targets']}")
    lines.append(f"target rows:            {t['target_rows']}")
    lines.append(f"valid wind rows:        {t['valid_wind_rows']}")
    lines.append(f"valid pressure rows:    {t['valid_pressure_rows']}")
    lines.append(f"ibtracs sids not in splits (no targets): {r['ibtracs_sids_not_in_splits']}")
    if r["rejected_sids_list"]:
        lines.append("  rejected sids: " + ", ".join(r["rejected_sids_list"]))
    if r["uncovered_sids"]:
        lines.append("  uncovered (accepted, no reports): " + ", ".join(r["uncovered_sids"]))
    lines.append(f"dropped duplicate timestamps: {r['dropped_duplicate_timestamps']}")
    lines.append(f"unparseable iso times: {r['unparseable_iso_times']}")
    lines.append(f"unparseable wind values: {r['unparseable_wind_values']}")
    lines.append(f"unparseable pressure values: {r['unparseable_pressure_values']}")
    lines.append("")
    lines.append("RI totals (target rows)")
    lines.append("-----------------------")
    lines.append(f"ri_positive:    {t['ri_positive']}")
    lines.append(f"ri_negative:    {t['ri_negative']}")
    lines.append(f"ri_unavailable: {t['ri_unavailable']}")
    inv = r["invariant_ri_holds"]
    lines.append(
        f"invariant: ri_positive + ri_negative + ri_unavailable == target_rows  "
        f"({t['ri_positive']} + {t['ri_negative']} + {t['ri_unavailable']} "
        f"== {t['target_rows']})  {'OK' if inv else 'FAIL'}"
    )
    inv_off = r["invariant_exact_offsets_holds"]
    lines.append(
        "invariant: every matched ri_plus24_offset_hours == 0.0 "
        "(empty iff no exact +24h report)  "
        f"{'OK' if inv_off else 'FAIL'}"
    )
    lines.append("")
    lines.append("Source/fallback provenance")
    lines.append("--------------------------")
    lines.append(
        "wind: " + ", ".join(f"{k}={v}" for k, v in prov["wind_source_counts"].items())
    )
    lines.append(
        "pressure: " + ", ".join(f"{k}={v}" for k, v in prov["pressure_source_counts"].items())
    )
    lines.append("")
    lines.append("Coverage by fold x role")
    lines.append("-----------------------")
    for row in audit["by_fold_role"]:
        lines.append(
            f"[fold={row['fold']}, role={row['role']}] storms={row['storms']} "
            f"target_rows={row['target_rows']} valid_wind={row['valid_wind']} "
            f"RI+={row['ri_positive']} RI-={row['ri_negative']} RI?={row['ri_unavailable']}"
        )
    lines.append("")
    lines.append("Coverage by basin")
    lines.append("-----------------")
    for row in audit["by_basin"]:
        lines.append(
            f"[basin={row['basin']}] storms={row['storms']} target_rows={row['target_rows']} "
            f"valid_wind={row['valid_wind']} RI+={row['ri_positive']} "
            f"RI-={row['ri_negative']} RI?={row['ri_unavailable']}"
        )
    lines.append("")
    lines.append("Leakage note")
    lines.append("------------")
    lines.append(audit["leakage_note"])
    lines.append("")
    lines.append(
        "Phase 1 overall remains OPEN: modality-by-split coverage, operational-fix feed, "
        "AIFS candidates, crop extraction, A4, train-only preprocessing, and full-tree "
        "manifest coverage remain."
    )
    lines.append("AUDIT_COMPLETE")
    return "\n".join(lines) + "\n"


def _write_csv_atomic(path: Path, rows: list[dict], columns: list[str]) -> None:
    """Write CSV atomic."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=columns).to_csv(tmp, index=False)
    os.replace(tmp, path)


def _write_json_atomic(path: Path, payload: dict) -> None:
    """Write JSON atomic."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _write_txt_atomic(path: Path, text: str) -> None:
    """Write txt atomic."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_targets(result: TargetsResult, dest_dir: str | Path) -> dict[str, Path]:
    """Persist ``targets.csv``, ``audit.txt``, and ``audit.json`` atomically under dest.

    ``audit.json`` is removed FIRST and written LAST: its presence is the completion
    marker, so a directory lacking it is incomplete. All writes are workspace-confined
    via :func:`aifs_tcint.paths.confine`. The hard separation guard
    (:func:`assert_target_separation`) is enforced before any file is written.

    The three completion invariants in ``result.audit["reconciliation"]``
    (``invariant_ri_holds``, ``invariant_exact_offsets_holds``,
    ``invariant_storms_holds``) must each be exactly ``True``; otherwise ``ValueError``
    is raised before ``dest_dir`` is created or mutated (no partial artifact is written).
    """
    assert_target_separation()
    reconciliation = result.audit.get("reconciliation", {})
    failed = [
        name
        for name in (
            "invariant_ri_holds",
            "invariant_exact_offsets_holds",
            "invariant_storms_holds",
        )
        if reconciliation.get(name) is not True
    ]
    if failed:
        raise ValueError(
            "write_targets refuses to persist a TargetsResult whose completion "
            f"invariants are not all exactly True: {failed}"
        )
    out = confine(dest_dir)
    out.mkdir(parents=True, exist_ok=True)
    audit_path = out / "audit.json"
    audit_path.unlink(missing_ok=True)  # remove stale completion marker first
    _write_csv_atomic(
        out / "targets.csv", [r.to_dict() for r in result.target_records], TARGET_COLUMNS
    )
    _write_txt_atomic(out / "audit.txt", result.audit_text)
    _write_json_atomic(audit_path, result.audit)  # completion marker written last
    return {
        "targets": out / "targets.csv",
        "audit_txt": out / "audit.txt",
        "audit": audit_path,
    }


__all__ = [
    "IBTRACS_TARGET_COLUMNS",
    "INDEXER_VERSION",
    "RI_THRESHOLD_KT",
    "RI_WINDOW_HOURS",
    "TARGET_AUDIT_PRODUCT",
    "TARGET_COLUMNS",
    "TARGET_ONLY_FIELDS",
    "TargetRecord",
    "TargetsResult",
    "WMO_WIND_TO_USA_FACTOR",
    "assert_target_separation",
    "build_targets",
    "load_splits",
    "write_targets",
]
