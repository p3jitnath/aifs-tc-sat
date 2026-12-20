"""Bridge completed causal observations and rolling-origin fit membership.

This module joins the completed split artifact to the completed temporal-audit handoff
without discovering products or extracting field arrays.  The joined rows are metadata
only.  Numeric preprocessing is computed only when an explicit real numeric feature-row
contract is supplied, and the calculation delegates to
``fit_train_only_standardizer``.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ..evaluation.temporal_audit import TemporalAuditError, load_verified_observations
from ..paths import confine, workspace_root
from ..schema import (
    CAUSAL_CENTER_SOURCES,
    AvailabilityScenario,
    CausalityError,
    ObservationRecord,
)
from .episodes import resolve_availability
from .preprocessing import (
    PreprocessingError,
    TrainOnlyStandardizer,
    fit_train_only_standardizer,
)
from .splits import COUNTS_COLUMNS, FOLDS, ROLES, SPLITS_COLUMNS

BRIDGE_PRODUCT = "split_temporal_preprocessing_bridge"
BRIDGE_SCHEMA = "split_temporal_preprocessing_bridge.v1"
FEATURE_INPUT_SCHEMA = "aifs_tcint.real_numeric_feature_rows.v1"
BRIDGE_FILES = ("observations.json", "preprocessor.json", "audit.txt")

_FORBIDDEN_FEATURE_TOKENS = (
    "ibtrac",
    "best_track",
    "besttrack",
    "usa_wind",
    "usa_pres",
    "usa_lat",
    "usa_lon",
    "wmo_wind",
    "wmo_pres",
    "wmo_lat",
    "wmo_lon",
    "target_",
    "ri_label",
)
_FEATURE_ROW_REQUIRED = (
    "observation_id",
    "storm_id",
    "fold",
    "role",
    "scenario_name",
    "scenario_rule",
    "scenario_delay_hours",
    "features",
)
_FEATURE_ROW_OPTIONAL_IDENTITY = frozenset(
    {"sid", "identifier_source", "season", "basin", "name"}
)
_FEATURE_INPUT_KEYS = frozenset({"schema", "source", "synthetic", "feature_names", "rows"})

_OBSERVATION_OUTPUT_KEYS = frozenset(
    {
        "observation_id",
        "storm_id",
        "sid",
        "identifier_source",
        "season",
        "basin",
        "name",
        "fold",
        "role",
        "scenario_name",
        "scenario_rule",
        "scenario_delay_hours",
        "modality",
        "source",
        "sensor",
        "product",
        "processing_level",
        "uri",
        "acquisition_start",
        "acquisition_end",
        "product_created",
        "available_at",
        "center_source",
        "center_is_causal",
        "feature_input_boundary",
    }
)


class BridgeError(PreprocessingError):
    """Raised when the split/temporal/feature-input bridge is not trustworthy."""


@dataclass(frozen=True)
class SplitMembership:
    """One validated canonical storm membership for one rolling-origin fold."""

    sid: str
    storm_id: str
    identifier_source: str
    season: int
    basin: str
    name: str
    fold: str
    role: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the split statistics."""
        return {
            "sid": self.sid,
            "storm_id": self.storm_id,
            "identifier_source": self.identifier_source,
            "season": self.season,
            "basin": self.basin,
            "name": self.name,
            "fold": self.fold,
            "role": self.role,
        }


@dataclass(frozen=True)
class CompletedSplits:
    """Validated split rows and source fingerprints from a completed artifact."""

    directory: Path
    memberships: tuple[SplitMembership, ...]
    counts: tuple[dict[str, Any], ...]
    file_hashes: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class NumericFeatureInput:
    """Explicit real numeric rows accepted at the feature-input boundary."""

    source: str
    feature_names: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class PreprocessingBridgeResult:
    """Joined metadata, optional frozen statistics, and deterministic audit text."""

    observations: tuple[dict[str, Any], ...]
    standardizer: TrainOnlyStandardizer | None
    feature_names: tuple[str, ...]
    feature_row_keys: tuple[tuple[str, str, str, str], ...]
    audit: dict[str, Any]
    audit_text: str


def _json_bytes(payload: object) -> bytes:
    """Encode a reproducible JSON payload for persistence and hashing."""
    return json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")


def _file_fingerprint(path: Path) -> dict[str, Any]:
    """Record the file identity used to detect input changes."""
    content = path.read_bytes()
    return {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def _workspace_label(path: Path) -> str:
    """Format a workspace-relative label for the audit."""
    root = workspace_root()
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _read_csv(path: Path, columns: list[str], label: str) -> pd.DataFrame:
    """Read CSV."""
    if not path.is_file():
        raise BridgeError(f"missing {label}: {path}")
    try:
        frame = pd.read_csv(path, keep_default_na=False, dtype=str)
    except (
        OSError,
        UnicodeDecodeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
    ) as exc:
        raise BridgeError(f"could not read {label} {path}: {exc}") from exc
    if list(frame.columns) != columns:
        raise BridgeError(f"{label} columns {list(frame.columns)} do not match {columns}")
    for column in columns:
        frame[column] = frame[column].str.strip()
    return frame


def _regular_artifact_file(path: Path, label: str) -> Path:
    """Require a real file, not a symlink that can redirect artifact reads."""
    if path.is_symlink() or not path.is_file():
        raise BridgeError(f"{label} must be a regular file: {path}")
    try:
        confined = confine(path, must_exist=True)
    except (OSError, FileNotFoundError) as exc:
        raise BridgeError(f"{label} is not a confined file: {path}") from exc
    if confined != path:
        raise BridgeError(f"{label} must not be a symlink: {path}")
    return path


def _require_nonblank(frame: pd.DataFrame, columns: Iterable[str], label: str) -> None:
    """Require nonblank."""
    for column in columns:
        if bool(frame[column].eq("").any()):
            raise BridgeError(f"{label} contains blank {column!r}")


def _validate_split_rows(frame: pd.DataFrame) -> tuple[SplitMembership, ...]:
    """Validate split rows."""
    if frame.empty:
        raise BridgeError("completed splits.csv contains no rows")
    _require_nonblank(
        frame,
        (
            "sid",
            "storm_id",
            "identifier_source",
            "season",
            "basin",
            "fold",
            "role",
        ),
        "splits.csv",
    )
    if not frame["identifier_source"].isin({"USA_ATCF_ID", "IBTRACS_SID"}).all():
        raise BridgeError("splits.csv contains an unsupported identifier_source")
    try:
        frame["season"] = frame["season"].astype(int)
    except (TypeError, ValueError) as exc:
        raise BridgeError("splits.csv season values must be integers") from exc

    fold_by_name = {fold.name: fold for fold in FOLDS}
    unknown_folds = sorted(set(frame["fold"]) - set(fold_by_name))
    if unknown_folds:
        raise BridgeError(f"splits.csv contains unsupported folds: {unknown_folds}")
    unknown_roles = sorted(set(frame["role"]) - set(ROLES))
    if unknown_roles:
        raise BridgeError(f"splits.csv contains unsupported roles: {unknown_roles}")

    duplicate_keys = frame.loc[frame.duplicated(["storm_id", "fold"], keep=False)]
    if not duplicate_keys.empty:
        for key, group in duplicate_keys.groupby(["storm_id", "fold"], sort=True):
            kind = "duplicate" if len(group.drop_duplicates()) == 1 else "conflicting"
            raise BridgeError(
                f"splits.csv contains {kind} membership for storm_id={key[0]!r}, "
                f"fold={key[1]!r}"
            )

    identity_columns = ["sid", "identifier_source", "season", "basin", "name"]
    for storm_id, group in frame.groupby("storm_id", sort=True):
        if len(group[identity_columns].drop_duplicates()) > 1:
            raise BridgeError(
                f"splits.csv contains conflicting canonical fields for storm_id={storm_id!r}"
            )
    for sid, group in frame.groupby("sid", sort=True):
        if len(group[["storm_id", *identity_columns[1:]]].drop_duplicates()) > 1:
            raise BridgeError(f"splits.csv contains conflicting membership for sid={sid!r}")

    memberships: list[SplitMembership] = []
    for row in frame.itertuples(index=False):
        expected_role = fold_by_name[row.fold].role_for(row.season)
        if expected_role != row.role:
            raise BridgeError(
                f"splits.csv has role {row.role!r} for storm_id={row.storm_id!r}, "
                f"fold={row.fold!r}, season={row.season}; expected {expected_role!r}"
            )
        memberships.append(
            SplitMembership(
                sid=row.sid,
                storm_id=row.storm_id,
                identifier_source=row.identifier_source,
                season=int(row.season),
                basin=row.basin,
                name=row.name,
                fold=row.fold,
                role=row.role,
            )
        )
    return tuple(sorted(memberships, key=lambda item: (item.fold, item.season, item.sid)))


def _validate_split_audit(
    audit_text: str,
    memberships: tuple[SplitMembership, ...],
    counts: tuple[dict[str, Any], ...],
) -> None:
    """Validate the human split marker against both split tables.

    The split artifact predates a machine-readable marker, so the final sentinel by
    itself is not a sufficient completion contract.  These checks bind the marker's
    reported row, role, basin, and accepted/rejected counts to the files actually read.
    """
    if not audit_text.startswith("AIFS-TCINT Phase 1c splits evidence audit\n"):
        raise BridgeError("splits audit.txt has an unsupported header")
    if (
        "method: aifs_tcint.splits.build_splits (rolling-origin complete-storm splits)"
        not in audit_text
    ):
        raise BridgeError("splits audit.txt has no canonical build method")
    if (
        "SPLITS_COLUMNS = sid, storm_id, identifier_source, season, basin, name, fold, role"
        not in audit_text
    ):
        raise BridgeError("splits audit.txt does not declare the canonical split columns")

    def marker_int(label: str) -> int:
        """Read an integer field from the completion marker."""
        match = re.search(
            rf"^{re.escape(label)}:\s*(\d+)(?:\s+.*)?$", audit_text, re.MULTILINE
        )
        if match is None:
            raise BridgeError(f"splits audit.txt is missing {label}")
        return int(match.group(1))

    accepted_sids = {item.sid for item in memberships}
    accepted = marker_int("accepted")
    rejected = marker_int("rejected")
    discovered = marker_int("discovered")
    fallback = marker_int("fallback")
    expected_fallback = len(
        {item.sid for item in memberships if item.identifier_source == "IBTRACS_SID"}
    )
    if accepted != len(accepted_sids) or discovered != accepted + rejected:
        raise BridgeError(
            "splits audit.txt accepted/discovered counts disagree with splits.csv"
        )
    if fallback != expected_fallback:
        raise BridgeError("splits audit.txt fallback count disagrees with splits.csv")

    marker_counts: dict[tuple[str, str], int] = {}
    for match in re.finditer(
        r"^fold=(\d+), role=(fit|calibration|test)\s+count=(\d+)\s*$",
        audit_text,
        re.MULTILINE,
    ):
        key = (match.group(1), match.group(2))
        if key in marker_counts:
            raise BridgeError("splits audit.txt repeats a fold/role count")
        marker_counts[key] = int(match.group(3))
    expected_counts = {(row["fold"], row["role"]): row["count"] for row in counts}
    if marker_counts != expected_counts:
        raise BridgeError("splits audit.txt fold/role counts disagree with counts.csv")

    basin_counts: dict[tuple[str, str], Counter[str]] = {}
    in_basin_section = False
    current: tuple[str, str] | None = None
    for line in audit_text.splitlines():
        if line == "Basin counts per fold/role":
            in_basin_section = True
            continue
        if in_basin_section and line == "Rejected SIDs and conflict reasons":
            break
        if not in_basin_section:
            continue
        header = re.fullmatch(r"\[fold=(\d+), role=(fit|calibration|test)\]", line)
        if header:
            current = (header.group(1), header.group(2))
            basin_counts[current] = Counter()
            continue
        basin = re.fullmatch(r"\s+([^:]+):\s+(\d+)", line)
        if basin and current is not None:
            basin_counts[current][basin.group(1).strip()] = int(basin.group(2))
    expected_basins: dict[tuple[str, str], Counter[str]] = {}
    for item in memberships:
        expected_basins.setdefault((item.fold, item.role), Counter())[item.basin] += 1
    if basin_counts != expected_basins:
        raise BridgeError("splits audit.txt basin counts disagree with splits.csv")


def _validate_counts(
    frame: pd.DataFrame, memberships: tuple[SplitMembership, ...]
) -> tuple[dict[str, Any], ...]:
    """Validate counts."""
    _require_nonblank(frame, ("fold", "role", "count"), "counts.csv")
    expected_keys = {(fold.name, role) for fold in FOLDS for role in ROLES}
    actual_keys = set(map(tuple, frame[["fold", "role"]].itertuples(index=False, name=None)))
    if actual_keys != expected_keys or frame.duplicated(["fold", "role"]).any():
        raise BridgeError("counts.csv must contain exactly one complete fold x role grid")
    try:
        frame["count"] = frame["count"].astype(int)
    except (TypeError, ValueError) as exc:
        raise BridgeError("counts.csv count values must be integers") from exc
    if bool((frame["count"] < 0).any()):
        raise BridgeError("counts.csv count values must be non-negative")

    actual = Counter((item.fold, item.role) for item in memberships)
    for row in frame.itertuples(index=False):
        if actual[(row.fold, row.role)] != int(row.count):
            raise BridgeError(
                f"counts.csv disagrees with splits.csv for fold={row.fold!r}, "
                f"role={row.role!r}"
            )
    if int(frame["count"].sum()) != len(memberships):
        raise BridgeError("counts.csv counts do not sum to splits.csv rows")
    return tuple(
        {"fold": row.fold, "role": row.role, "count": int(row.count)}
        for row in frame.itertuples(index=False)
    )


def load_completed_splits(splits_dir: str | Path) -> CompletedSplits:
    """Load and validate a completed rolling-origin split artifact read-only."""
    if Path(splits_dir).is_symlink():
        raise BridgeError("splits artifact directory must not be a symlink")
    directory = confine(splits_dir, must_exist=True)
    if not directory.is_dir():
        raise BridgeError(f"splits artifact is not a directory: {directory}")
    audit_path = directory / "audit.txt"
    if not audit_path.exists():
        raise BridgeError(f"missing splits completion marker audit.txt: {audit_path}")
    _regular_artifact_file(audit_path, "splits audit.txt")
    try:
        audit_text = audit_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise BridgeError(f"could not read splits audit: {exc}") from exc
    if not audit_text.splitlines() or audit_text.splitlines()[-1].strip() != "AUDIT_COMPLETE":
        raise BridgeError("splits audit.txt is incomplete")

    splits_path = directory / "splits.csv"
    counts_path = directory / "counts.csv"
    _regular_artifact_file(splits_path, "splits.csv")
    _regular_artifact_file(counts_path, "counts.csv")
    splits = _read_csv(splits_path, SPLITS_COLUMNS, "splits.csv")
    counts = _read_csv(counts_path, COUNTS_COLUMNS, "counts.csv")
    memberships = _validate_split_rows(splits)
    count_rows = _validate_counts(counts, memberships)
    _validate_split_audit(audit_text, memberships, count_rows)
    return CompletedSplits(
        directory=directory,
        memberships=memberships,
        counts=count_rows,
        file_hashes={
            "splits.csv": _file_fingerprint(splits_path),
            "counts.csv": _file_fingerprint(counts_path),
            "audit.txt": _file_fingerprint(audit_path),
        },
    )


def _contains_forbidden_key(value: object) -> bool:
    """Check for contains forbidden key."""
    if isinstance(value, Mapping):
        for key, nested in value.items():
            if _is_forbidden_feature_key(str(key)):
                return True
            if _contains_forbidden_key(nested):
                return True
    elif isinstance(value, (list, tuple)):
        return any(_contains_forbidden_key(item) for item in value)
    return False


def _is_forbidden_feature_key(name: str) -> bool:
    """Check for forbidden feature key."""
    normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    compact = normalized.replace("_", "")
    parts = set(normalized.split("_"))
    if any(token.replace("_", "") in compact for token in _FORBIDDEN_FEATURE_TOKENS):
        return True
    if parts & {"lat", "lon", "latitude", "longitude", "intensity"}:
        return True
    if "label" in parts and "ri" in parts:
        return True
    if ("usa" in parts or "wmo" in parts) and parts & {
        "wind",
        "pres",
        "pressure",
        "lat",
        "lon",
        "latitude",
        "longitude",
    }:
        return True
    return False


def _validate_feature_names(names: Iterable[str]) -> tuple[str, ...]:
    """Validate feature names."""
    try:
        result = tuple(names)
    except TypeError as exc:
        raise BridgeError("feature_names must be non-empty and unique") from exc
    if not result:
        raise BridgeError("feature_names must be non-empty and unique")
    if any(not isinstance(name, str) or not name.strip() for name in result):
        raise BridgeError("feature_names must contain non-empty strings")
    if len(set(result)) != len(result):
        raise BridgeError("feature_names must be non-empty and unique")
    if any(_is_forbidden_feature_key(name) for name in result):
        raise BridgeError("target/best-track field in feature_names")
    return result


def _validate_feature_row(row: Mapping[str, Any], names: tuple[str, ...]) -> None:
    """Validate feature row."""
    keys = set(row)
    allowed = set(_FEATURE_ROW_REQUIRED) | _FEATURE_ROW_OPTIONAL_IDENTITY
    if keys - allowed or not set(_FEATURE_ROW_REQUIRED).issubset(keys):
        raise BridgeError("feature row has an invalid metadata schema")
    if _contains_forbidden_key(row):
        raise BridgeError("feature input contains target/best-track fields")
    for field in (
        "observation_id",
        "storm_id",
        "fold",
        "role",
        "scenario_name",
        "scenario_rule",
    ):
        value = row[field]
        if not isinstance(value, str) or not value.strip():
            raise BridgeError(f"feature row {field!r} must be a non-empty string")
    if row["role"] != "fit":
        raise BridgeError(f"feature input row has non-fit role {row['role']!r}")
    delay = row["scenario_delay_hours"]
    if isinstance(delay, bool) or not isinstance(delay, (int, float)):
        raise BridgeError("feature row scenario_delay_hours must be a finite number")
    if not math.isfinite(float(delay)):
        raise BridgeError("feature row scenario_delay_hours must be a finite number")
    if "season" in row and (
        isinstance(row["season"], bool) or not isinstance(row["season"], int)
    ):
        raise BridgeError("feature row season must be an integer")
    for field in ("sid", "identifier_source", "basin"):
        if field in row and (not isinstance(row[field], str) or not row[field].strip()):
            raise BridgeError(f"feature row {field!r} must be a non-empty string")
    if "name" in row and not isinstance(row["name"], str):
        raise BridgeError("feature row name must be a string")
    values = row["features"]
    if not isinstance(values, Mapping) or set(values) != set(names):
        raise BridgeError("feature input row features do not match feature_names")
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise BridgeError(f"feature {name!r} must be a finite scalar number")
        if not math.isfinite(float(value)):
            raise BridgeError(f"feature {name!r} must be a finite scalar number")


def load_feature_input(path: str | Path) -> NumericFeatureInput:
    """Load the explicit real-numeric feature-row contract without reading arrays."""
    if Path(path).is_symlink():
        raise BridgeError("feature input must not be a symlink")
    feature_path = confine(path, must_exist=True)
    if not feature_path.is_file():
        raise BridgeError(f"feature input is not a file: {feature_path}")
    try:
        payload = json.loads(feature_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BridgeError(f"could not read feature input {feature_path}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema") != FEATURE_INPUT_SCHEMA:
        raise BridgeError(f"feature input must use schema {FEATURE_INPUT_SCHEMA!r}")
    if set(payload) != _FEATURE_INPUT_KEYS:
        raise BridgeError("feature input has unexpected top-level fields")
    if _contains_forbidden_key(payload):
        raise BridgeError("feature input contains target/best-track fields")
    source = payload.get("source")
    if not isinstance(source, str) or not source.strip():
        raise BridgeError("feature input requires a non-empty real-data source")
    if payload.get("synthetic") is not False:
        raise BridgeError("feature input must explicitly declare synthetic=false")
    names_value = payload.get("feature_names")
    if not isinstance(names_value, list):
        raise BridgeError("feature input feature_names must be a list")
    names = _validate_feature_names(names_value)
    rows_value = payload.get("rows")
    if not isinstance(rows_value, list):
        raise BridgeError("feature input rows must be a list")
    rows: list[dict[str, Any]] = []
    seen_identities: set[tuple[str, str, str, str, str]] = set()
    for row in rows_value:
        if not isinstance(row, dict):
            raise BridgeError("each feature input row must be an object")
        _validate_feature_row(row, names)
        identity = tuple(
            str(row[key])
            for key in (
                "observation_id",
                "storm_id",
                "fold",
                "role",
                "scenario_name",
            )
        )
        if identity in seen_identities:
            raise BridgeError(f"duplicate feature input identity: {identity}")
        seen_identities.add(identity)
        rows.append(dict(row))
    return NumericFeatureInput(source=source.strip(), feature_names=names, rows=tuple(rows))


def _temporal_artifact_input(
    temporal_artifact: str | Path,
) -> tuple[Path, tuple[ObservationRecord, ...], dict[str, Any], dict[str, dict[str, Any]]]:
    """Resolve the audited observation artifact used for preprocessing."""
    if Path(temporal_artifact).is_symlink():
        raise BridgeError("temporal artifact path must not be a symlink")
    candidate = confine(temporal_artifact, must_exist=True)
    if candidate.is_dir():
        directory = candidate
        verified_path = directory / "verified_observations.json"
    else:
        if candidate.name != "verified_observations.json":
            raise BridgeError(
                "temporal artifact must be its directory or verified_observations.json"
            )
        directory = candidate.parent
        verified_path = candidate
    try:
        for name in (
            "records.json",
            "verified_observations.json",
            "audit.txt",
            "audit.json",
        ):
            _regular_artifact_file(directory / name, f"temporal {name}")
        observations = load_verified_observations(verified_path)
    except (BridgeError, TemporalAuditError, KeyError, TypeError) as exc:
        raise BridgeError(f"temporal artifact is incomplete or invalid: {exc}") from exc
    marker_path = directory / "audit.json"
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BridgeError(f"could not read temporal audit marker: {exc}") from exc
    if (
        not isinstance(marker, dict)
        or not isinstance(marker.get("run_id"), str)
        or not marker["run_id"]
    ):
        raise BridgeError("temporal audit marker has no run_id")
    file_paths = {
        name: directory / name
        for name in ("records.json", "verified_observations.json", "audit.txt", "audit.json")
    }
    return (
        directory,
        observations,
        marker,
        {name: _file_fingerprint(path) for name, path in file_paths.items()},
    )


def _validate_scenario(scenario: AvailabilityScenario) -> None:
    """Validate scenario."""
    if not isinstance(scenario.name, str) or not scenario.name.strip():
        raise BridgeError("availability scenario requires a non-empty name")
    if scenario.rule not in {
        "acquisition_time",
        "pseudo_operational_geo",
        "pseudo_operational_pmw_sar",
    }:
        raise BridgeError(f"unsupported availability scenario rule: {scenario.rule!r}")
    if isinstance(scenario.delay_hours, bool) or not math.isfinite(
        float(scenario.delay_hours)
    ):
        raise BridgeError("availability scenario delay_hours must be finite")
    if (
        scenario.rule in {"acquisition_time", "pseudo_operational_geo"}
        and float(scenario.delay_hours) != 0.0
    ):
        raise BridgeError(
            f"availability scenario rule {scenario.rule!r} does not use delay_hours"
        )


def _metadata_row(
    record: ObservationRecord,
    membership: SplitMembership,
    scenario: AvailabilityScenario,
) -> dict[str, Any]:
    """Extract provenance separately from predictors."""
    if record.available_at is None:
        raise BridgeError(
            f"resolved observation {record.observation_id!r} has no availability"
        )
    return {
        "observation_id": record.observation_id,
        "storm_id": membership.storm_id,
        "sid": membership.sid,
        "identifier_source": membership.identifier_source,
        "season": membership.season,
        "basin": membership.basin,
        "name": membership.name,
        "fold": membership.fold,
        "role": membership.role,
        "scenario_name": scenario.name,
        "scenario_rule": scenario.rule,
        "scenario_delay_hours": float(scenario.delay_hours),
        "modality": record.modality.value,
        "source": record.source,
        "sensor": record.sensor,
        "product": record.product,
        "processing_level": record.processing_level,
        "uri": record.uri,
        "acquisition_start": record.acquisition_start.isoformat(),
        "acquisition_end": record.acquisition_end.isoformat(),
        "product_created": (
            record.product_created.isoformat() if record.product_created is not None else ""
        ),
        "available_at": record.available_at.isoformat(),
        "center_source": record.center_source,
        "center_is_causal": record.is_center_causal,
        "feature_input_boundary": "metadata_only_no_field_array_extraction",
    }


def _joined_records(
    records: Iterable[ObservationRecord],
    memberships: tuple[SplitMembership, ...],
    scenario: AvailabilityScenario,
    *,
    fold: str,
    role: str,
) -> tuple[list[dict[str, Any]], tuple[ObservationRecord, ...], dict[str, Any]]:
    """Match observation records to their verification evidence."""
    by_storm: dict[str, list[SplitMembership]] = {}
    by_storm_fold: dict[tuple[str, str], SplitMembership] = {}
    for membership in memberships:
        by_storm.setdefault(membership.storm_id, []).append(membership)
        by_storm_fold[(membership.storm_id, membership.fold)] = membership

    ordered_records = tuple(sorted(records, key=lambda record: record.observation_id))
    observation_ids = [record.observation_id for record in ordered_records]
    if len(set(observation_ids)) != len(observation_ids):
        raise BridgeError("temporal observations contain duplicate observation IDs")

    matched: list[tuple[ObservationRecord, SplitMembership]] = []
    excluded: Counter[str] = Counter()
    unmatched_storm_ids: set[str] = set()
    for record in ordered_records:
        if not record.observation_id or not record.storm_id:
            raise BridgeError(
                "verified observations require non-empty observation_id and storm_id"
            )
        storm_memberships = by_storm.get(record.storm_id)
        if not storm_memberships:
            excluded["unmatched_storm_membership"] += 1
            unmatched_storm_ids.add(record.storm_id)
            continue
        membership = by_storm_fold.get((record.storm_id, fold))
        if membership is None:
            excluded["storm_not_in_selected_fold"] += 1
            continue
        if membership.role != role:
            excluded["non_selected_role"] += 1
            continue
        matched.append((record, membership))

    try:
        resolution = resolve_availability(
            (record for record, _membership in matched),
            scenario,
        )
    except CausalityError as exc:
        raise BridgeError(f"scenario cannot resolve selected observations: {exc}") from exc
    resolved_by_id = {record.observation_id: record for record in resolution.records}
    excluded.update(
        {
            f"availability_{reason}": count
            for reason, count in resolution.excluded_by_reason.items()
        }
    )
    joined: list[dict[str, Any]] = []
    selected_membership = {record.observation_id: membership for record, membership in matched}
    for observation_id in sorted(resolved_by_id):
        resolved = resolved_by_id[observation_id]
        joined.append(_metadata_row(resolved, selected_membership[observation_id], scenario))

    audit = {
        "verified_observations": len(ordered_records),
        "selected_fold_role_matches": len(matched),
        "resolved_observations": len(joined),
        "unmatched_storm_ids": sorted(unmatched_storm_ids),
        "excluded_observations_by_reason": dict(sorted(excluded.items())),
    }
    return joined, tuple(resolved_by_id.values()), audit


def _zero_output_reason(audit: Mapping[str, Any]) -> str | None:
    """Explain why no eligible feature rows remained."""
    if audit["resolved_observations"]:
        return None
    if audit["verified_observations"] == 0:
        return "no_verified_observations"
    if audit["selected_fold_role_matches"] == 0:
        return "no_selected_fit_observations"
    return "all_selected_observations_excluded_by_availability"


def _prepare_feature_rows(
    feature_input: NumericFeatureInput | None,
    joined: list[dict[str, Any]],
    *,
    fold: str,
    role: str,
    scenario: AvailabilityScenario,
) -> tuple[
    TrainOnlyStandardizer | None,
    tuple[str, ...],
    tuple[tuple[str, str, str, str], ...],
    int,
]:
    """Prepare feature rows."""
    if feature_input is None:
        return None, (), (), 0
    if not isinstance(feature_input.source, str) or not feature_input.source.strip():
        raise BridgeError("feature input requires a non-empty real-data source")
    names = _validate_feature_names(feature_input.feature_names)
    try:
        input_rows = tuple(feature_input.rows)
    except TypeError as exc:
        raise BridgeError("feature input rows must be an iterable of objects") from exc
    joined_by_id = {row["observation_id"]: row for row in joined}
    normalized: list[dict[str, Any]] = []
    row_keys: list[tuple[str, str, str, str]] = []
    seen_keys: set[tuple[str, str, str, str]] = set()
    for input_row in input_rows:
        _validate_feature_row(input_row, names)
        key = (
            input_row["observation_id"],
            input_row["storm_id"],
            input_row["fold"],
            input_row["role"],
        )
        if key in seen_keys:
            raise BridgeError(f"duplicate feature row identity: {key}")
        seen_keys.add(key)
        if (
            input_row["fold"] != fold
            or input_row["scenario_name"] != scenario.name
            or input_row["scenario_rule"] != scenario.rule
            or float(input_row["scenario_delay_hours"]) != float(scenario.delay_hours)
        ):
            raise BridgeError(
                "feature row fold/scenario provenance disagrees with bridge selection"
            )
        metadata = joined_by_id.get(input_row["observation_id"])
        if metadata is None:
            raise BridgeError(
                f"feature row observation is not a selected verified observation: "
                f"{input_row['observation_id']!r}"
            )
        for field in ("storm_id", "fold", "role", "scenario_name"):
            if input_row[field] != metadata[field]:
                raise BridgeError(
                    f"feature row {field!r} disagrees with split/temporal identity"
                )
        for field in ("sid", "identifier_source", "season", "basin", "name"):
            if field in input_row and input_row[field] != metadata[field]:
                raise BridgeError(f"feature row {field!r} disagrees with split membership")
        values = input_row["features"]
        flattened = {
            "observation_id": input_row["observation_id"],
            "storm_id": input_row["storm_id"],
            "fold": input_row["fold"],
            "role": input_row["role"],
            "scenario_name": input_row["scenario_name"],
            "scenario_rule": input_row["scenario_rule"],
            "scenario_delay_hours": float(input_row["scenario_delay_hours"]),
            **dict(values),
        }
        normalized.append(flattened)
        row_keys.append(key)

    normalized.sort(key=lambda row: (row["observation_id"], row["storm_id"]))
    row_keys = sorted(row_keys)
    if not normalized:
        return None, names, (), 0
    try:
        standardizer = fit_train_only_standardizer(
            normalized,
            feature_names=names,
        )
    except PreprocessingError as exc:
        raise BridgeError(f"explicit feature rows cannot be fit: {exc}") from exc
    return standardizer, names, tuple(row_keys), len(normalized)


def _render_audit(audit: Mapping[str, Any]) -> str:
    """Summarize the recorded evidence for human review."""
    totals = audit["totals"]
    selection = audit["selection"]
    boundary = audit["feature_boundary"]
    lines = [
        "AIFS-TCINT split/temporal preprocessing bridge",
        "=" * 51,
        f"generated_run_id: {audit['run_id']}",
        f"splits_artifact: {audit['provenance']['splits_artifact']}",
        f"temporal_artifact: {audit['provenance']['temporal_artifact']}",
        "",
        "Selection",
        "---------",
        f"fold:             {selection['fold']}",
        f"role:             {selection['role']}",
        f"scenario:         {selection['scenario_name']}",
        f"scenario_rule:    {selection['scenario_rule']}",
        f"scenario_delay_h: {selection['scenario_delay_hours']}",
        "",
        "Reconciliation",
        "--------------",
        f"verified observations:     {totals['verified_observations']}",
        f"selected fold/role matches: {totals['selected_fold_role_matches']}",
        f"resolved output rows:       {totals['resolved_observations']}",
        f"unmatched observations:     {totals['unmatched_observations']}",
        f"selection exclusions:       {totals['selection_excluded_observations']}",
        f"unmatched storm IDs:        {totals['unmatched_storm_ids']}",
        f"feature rows supplied:      {totals['feature_rows_supplied']}",
        f"fit rows:                   {totals['fit_rows']}",
        f"zero-output reason:         {totals['zero_output_reason'] or 'none'}",
        "",
        "Feature boundary",
        "----------------",
        f"field-array extraction:     {boundary['field_array_extraction']}",
        f"pixels emitted:             {boundary['pixels_emitted']}",
        f"synthetic rows emitted:     {boundary['synthetic_rows_emitted']}",
        f"normalization computed:     {boundary['normalization_computed']}",
        f"normalization note:         {boundary['normalization_note']}",
        "",
        "Exclusions",
        "----------",
        f"by reason: {json.dumps(audit['exclusions']['by_reason'], sort_keys=True)}",
        "",
        "Causality and leakage boundary",
        "-----------------------------",
        "target/best-track fields used for fitting: False",
        "future/test rows used for fitting: False",
        "field arrays loaded by this bridge: False",
        "",
        f"all_invariants_hold: {audit['all_invariants_hold']}",
        "AUDIT_COMPLETE",
    ]
    return "\n".join(lines) + "\n"


def build_preprocessing_bridge(
    temporal_artifact: str | Path,
    splits_artifact: str | Path,
    *,
    scenario: AvailabilityScenario,
    fold: str,
    role: str = "fit",
    feature_input: NumericFeatureInput | None = None,
    run_id: str = "",
) -> PreprocessingBridgeResult:
    """Build a deterministic metadata bridge for one explicit fit fold.

    Unmatched temporal observations are excluded and counted. Ambiguous or conflicting
    split membership is a hard error. ``role`` is restricted to ``fit`` because this
    bridge is the train-only preprocessing boundary; no calibration/test row can be
    silently converted into a fitting row.
    """
    _validate_scenario(scenario)
    if fold not in {item.name for item in FOLDS}:
        raise BridgeError(f"unsupported rolling-origin fold: {fold!r}")
    if role != "fit":
        raise BridgeError("preprocessing bridge role must be exactly 'fit'")
    split_input = load_completed_splits(splits_artifact)
    temporal_dir, records, temporal_marker, temporal_hashes = _temporal_artifact_input(
        temporal_artifact
    )
    joined, _resolved_records, join_audit = _joined_records(
        records,
        split_input.memberships,
        scenario,
        fold=fold,
        role=role,
    )
    standardizer, feature_names, feature_row_keys, feature_row_count = _prepare_feature_rows(
        feature_input,
        joined,
        fold=fold,
        role=role,
        scenario=scenario,
    )
    exclusions = join_audit["excluded_observations_by_reason"]
    unmatched_observations = exclusions.get("unmatched_storm_membership", 0)
    selection_excluded_observations = sum(
        count
        for reason, count in exclusions.items()
        if reason
        in {
            "unmatched_storm_membership",
            "storm_not_in_selected_fold",
            "non_selected_role",
        }
    )
    zero_output_reason = _zero_output_reason(join_audit)
    normalization_computed = standardizer is not None
    normalization_note = (
        "computed only from explicit real numeric fit rows"
        if normalization_computed
        else "no explicit real numeric training feature rows supplied"
    )
    audit = {
        "product": BRIDGE_PRODUCT,
        "schema": BRIDGE_SCHEMA,
        "run_id": run_id,
        "provenance": {
            "splits_artifact": _workspace_label(split_input.directory),
            "splits_file_hashes": split_input.file_hashes,
            "temporal_artifact": _workspace_label(temporal_dir),
            "temporal_run_id": temporal_marker["run_id"],
            "temporal_file_hashes": temporal_hashes,
            "feature_input_source": feature_input.source if feature_input else "",
        },
        "selection": {
            "fold": fold,
            "role": role,
            "scenario_name": scenario.name,
            "scenario_rule": scenario.rule,
            "scenario_delay_hours": scenario.delay_hours,
        },
        "totals": {
            **join_audit,
            "unmatched_observations": unmatched_observations,
            "selection_excluded_observations": selection_excluded_observations,
            "unmatched_storm_ids": len(join_audit["unmatched_storm_ids"]),
            "zero_output_reason": zero_output_reason,
            "feature_rows_supplied": feature_row_count,
            "fit_rows": standardizer.fit_rows if standardizer else 0,
        },
        "exclusions": {"by_reason": exclusions},
        "feature_boundary": {
            "field_array_extraction": "not_implemented",
            "pixels_emitted": False,
            "synthetic_rows_emitted": False,
            "normalization_computed": normalization_computed,
            "normalization_note": normalization_note,
        },
        "invariants": {
            "exact_split_identity": all(
                row["fold"] == fold and row["role"] == role for row in joined
            ),
            "scenario_provenance_explicit": all(
                row["scenario_name"] == scenario.name and row["scenario_rule"] == scenario.rule
                for row in joined
            ),
            "output_observation_ids_unique": len({row["observation_id"] for row in joined})
            == len(joined),
            "all_output_rows_have_verified_availability": all(
                bool(row["available_at"]) for row in joined
            ),
            "no_field_arrays_emitted": all(
                row["feature_input_boundary"] == "metadata_only_no_field_array_extraction"
                for row in joined
            ),
            "fit_rows_are_explicit_and_fit_role": standardizer is None
            or standardizer.fit_rows == feature_row_count,
            "no_target_or_best_track_features": True,
            "zero_output_reason_explicit": zero_output_reason is not None or bool(joined),
        },
    }
    audit["all_invariants_hold"] = all(audit["invariants"].values())
    audit_text = _render_audit(audit)
    return PreprocessingBridgeResult(
        observations=tuple(joined),
        standardizer=standardizer,
        feature_names=feature_names,
        feature_row_keys=feature_row_keys,
        audit=audit,
        audit_text=audit_text,
    )


def _preprocessor_payload(result: PreprocessingBridgeResult) -> dict[str, Any]:
    """Serialize the fitted training transformation."""
    if result.standardizer is None:
        return {
            "schema": BRIDGE_SCHEMA,
            "normalization_computed": False,
            "reason": "no_explicit_real_numeric_training_feature_rows",
            "feature_names": list(result.feature_names),
            "fit_rows": 0,
            "fit_storm_ids": [],
            "feature_row_keys": [list(key) for key in result.feature_row_keys],
        }
    return {
        "schema": BRIDGE_SCHEMA,
        "normalization_computed": True,
        "standardizer": result.standardizer.to_dict(),
        "feature_row_keys": [list(key) for key in result.feature_row_keys],
    }


def _write_bytes_atomic(path: Path, content: bytes) -> None:
    """Write bytes atomic."""
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_preprocessing_bridge(
    result: PreprocessingBridgeResult,
    dest_dir: str | Path,
) -> dict[str, Path]:
    """Write the compact bridge and human audit under a confined directory."""
    if result.audit.get("all_invariants_hold") is not True:
        raise BridgeError("refusing to write a bridge with failed invariants")
    if not result.audit_text.rstrip().endswith("AUDIT_COMPLETE"):
        raise BridgeError("bridge human audit must end with AUDIT_COMPLETE")
    if Path(dest_dir).is_symlink():
        raise BridgeError("bridge destination must not be a symlink")
    directory = confine(dest_dir)
    directory.mkdir(parents=True, exist_ok=True)
    marker = directory / "audit.json"
    existing = [
        directory / name
        for name in (*BRIDGE_FILES, "audit.json")
        if os.path.lexists(directory / name)
    ]
    if existing:
        raise BridgeError(f"refusing to overwrite existing bridge files: {existing}")
    payloads = {
        "observations.json": _json_bytes(list(result.observations)),
        "preprocessor.json": _json_bytes(_preprocessor_payload(result)),
        "audit.txt": result.audit_text.encode("utf-8"),
    }
    for name, content in payloads.items():
        _write_bytes_atomic(directory / name, content)
    marker_payload = dict(result.audit)
    marker_payload["artifact_contract"] = {
        "schema": BRIDGE_SCHEMA,
        "files": {
            name: {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            for name, content in payloads.items()
        },
    }
    _write_bytes_atomic(marker, _json_bytes(marker_payload))
    return {
        "observations": directory / "observations.json",
        "preprocessor": directory / "preprocessor.json",
        "audit_txt": directory / "audit.txt",
        "audit": marker,
    }


def _workspace_artifact_dir(value: object, label: str) -> Path:
    """Resolve the artifact destination inside the workspace."""
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise BridgeError(f"bridge provenance has an invalid {label} path")
    if ".." in Path(value).parts:
        raise BridgeError(f"bridge provenance {label} path uses parent traversal")
    original = workspace_root() / value
    if original.is_symlink():
        raise BridgeError(f"bridge provenance {label} directory must not be a symlink")
    directory = confine(original, must_exist=True)
    if not directory.is_dir():
        raise BridgeError(f"bridge provenance {label} is not a directory")
    return directory


def _require_hash_map(value: object, names: set[str], label: str) -> dict[str, dict[str, Any]]:
    """Require hash map."""
    if not isinstance(value, dict) or set(value) != names:
        raise BridgeError(f"bridge provenance has an invalid {label} file set")
    normalized: dict[str, dict[str, Any]] = {}
    for name in sorted(names):
        spec = value[name]
        if (
            not isinstance(spec, dict)
            or type(spec.get("bytes")) is not int
            or spec["bytes"] < 0
            or not isinstance(spec.get("sha256"), str)
            or re.fullmatch(r"[0-9a-f]{64}", spec["sha256"]) is None
        ):
            raise BridgeError(f"bridge provenance has an invalid hash for {label}/{name}")
        normalized[name] = {"bytes": spec["bytes"], "sha256": spec["sha256"]}
    return normalized


def _load_and_validate_upstream_for_bridge(
    marker: Mapping[str, Any],
) -> PreprocessingBridgeResult:
    """Load and validate upstream for bridge."""
    provenance = marker.get("provenance")
    if not isinstance(provenance, dict):
        raise BridgeError("bridge completion marker has no provenance object")
    splits_dir = _workspace_artifact_dir(provenance.get("splits_artifact"), "splits")
    temporal_dir = _workspace_artifact_dir(provenance.get("temporal_artifact"), "temporal")
    expected_split_hashes = _require_hash_map(
        provenance.get("splits_file_hashes"),
        {"splits.csv", "counts.csv", "audit.txt"},
        "splits",
    )
    expected_temporal_hashes = _require_hash_map(
        provenance.get("temporal_file_hashes"),
        {"records.json", "verified_observations.json", "audit.txt", "audit.json"},
        "temporal",
    )
    try:
        split_input = load_completed_splits(splits_dir)
    except BridgeError as exc:
        raise BridgeError(f"split upstream artifact is invalid or changed: {exc}") from exc
    if split_input.file_hashes != expected_split_hashes:
        raise BridgeError("split upstream artifact has changed since bridge creation")
    try:
        temporal_dir_loaded, _records, temporal_marker, temporal_hashes = (
            _temporal_artifact_input(temporal_dir)
        )
    except BridgeError as exc:
        raise BridgeError(f"temporal upstream artifact is invalid or changed: {exc}") from exc
    if temporal_dir_loaded != temporal_dir or temporal_hashes != expected_temporal_hashes:
        raise BridgeError("temporal upstream artifact has changed since bridge creation")
    if temporal_marker.get("run_id") != provenance.get("temporal_run_id"):
        raise BridgeError("temporal upstream run ID changed since bridge creation")

    selection = marker.get("selection")
    if not isinstance(selection, dict):
        raise BridgeError("bridge completion marker has no selection object")
    try:
        scenario = AvailabilityScenario(
            name=selection["scenario_name"],
            rule=selection["scenario_rule"],
            delay_hours=selection["scenario_delay_hours"],
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise BridgeError("bridge completion marker has an invalid scenario") from exc
    _validate_scenario(scenario)
    fold = selection.get("fold")
    role = selection.get("role")
    if not isinstance(fold, str) or not isinstance(role, str):
        raise BridgeError("bridge completion marker has invalid fold/role selection")
    return build_preprocessing_bridge(
        temporal_dir_loaded,
        splits_dir,
        scenario=scenario,
        fold=fold,
        role=role,
        run_id=marker["run_id"],
    )


def _parse_output_time(
    value: object, field: str, *, optional: bool = False
) -> datetime | None:
    """Parse output time."""
    if optional and value == "":
        return None
    if not isinstance(value, str) or not value:
        raise BridgeError(f"bridge observation {field!r} is not a timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise BridgeError(f"bridge observation {field!r} is not a timestamp") from exc
    if parsed.tzinfo is None:
        raise BridgeError(f"bridge observation {field!r} is naive")
    return parsed.astimezone(UTC)


def _validate_bridge_observations(
    observations: object,
    marker: Mapping[str, Any],
    expected_observations: tuple[dict[str, Any], ...],
) -> None:
    """Validate bridge observations."""
    if not isinstance(observations, list):
        raise BridgeError("bridge observations must be a JSON list")
    if observations != list(expected_observations):
        raise BridgeError("bridge observations disagree with current upstream artifacts")
    selection = marker.get("selection")
    if not isinstance(selection, dict):
        raise BridgeError("bridge completion marker has no selection object")
    ids: set[str] = set()
    for row in observations:
        if not isinstance(row, dict) or set(row) != _OBSERVATION_OUTPUT_KEYS:
            raise BridgeError("bridge observation has an invalid output schema")
        if _contains_forbidden_key(row):
            raise BridgeError("bridge observations contain target/best-track fields")
        for field in (
            "observation_id",
            "storm_id",
            "sid",
            "identifier_source",
            "basin",
            "fold",
            "role",
            "scenario_name",
            "scenario_rule",
            "modality",
            "source",
            "sensor",
            "product",
            "processing_level",
            "uri",
            "center_source",
            "feature_input_boundary",
        ):
            if not isinstance(row[field], str) or (field != "name" and not row[field]):
                raise BridgeError(f"bridge observation {field!r} is invalid")
        if row["fold"] != selection.get("fold") or row["role"] != selection.get("role"):
            raise BridgeError("bridge observation has the wrong split identity")
        if row["scenario_name"] != selection.get("scenario_name"):
            raise BridgeError("bridge observation has the wrong scenario name")
        if row["scenario_rule"] != selection.get("scenario_rule"):
            raise BridgeError("bridge observation has the wrong scenario rule")
        delay = row["scenario_delay_hours"]
        if (
            isinstance(delay, bool)
            or not isinstance(delay, (int, float))
            or not math.isfinite(float(delay))
        ):
            raise BridgeError("bridge observation has an invalid scenario delay")
        if float(delay) != float(selection.get("scenario_delay_hours")):
            raise BridgeError("bridge observation has the wrong scenario delay")
        if type(row["season"]) is not int:
            raise BridgeError("bridge observation season must be an integer")
        if not isinstance(row["center_is_causal"], bool):
            raise BridgeError("bridge observation center_is_causal must be boolean")
        if row["center_is_causal"] != (row["center_source"] in CAUSAL_CENTER_SOURCES):
            raise BridgeError("bridge observation center provenance is inconsistent")
        if row["feature_input_boundary"] != "metadata_only_no_field_array_extraction":
            raise BridgeError("bridge observation claims an unsupported feature boundary")
        uri = Path(row["uri"])
        if uri.is_absolute() or ".." in uri.parts or "\\" in row["uri"]:
            raise BridgeError("bridge observation URI is not a confined relative path")
        acquisition_start = _parse_output_time(row["acquisition_start"], "acquisition_start")
        acquisition_end = _parse_output_time(row["acquisition_end"], "acquisition_end")
        product_created = _parse_output_time(
            row["product_created"], "product_created", optional=True
        )
        available_at = _parse_output_time(row["available_at"], "available_at")
        if acquisition_start is None or acquisition_end is None or available_at is None:
            raise BridgeError("bridge observation is missing a required timestamp")
        if acquisition_end < acquisition_start or available_at < acquisition_end:
            raise BridgeError("bridge observation timestamps violate availability order")
        if product_created is not None and not isinstance(product_created, datetime):
            raise BridgeError("bridge observation has an invalid creation timestamp")
        observation_id = row["observation_id"]
        if observation_id in ids:
            raise BridgeError("bridge observations contain duplicate IDs")
        ids.add(observation_id)
    totals = marker.get("totals")
    if not isinstance(totals, dict) or totals.get("resolved_observations") != len(
        observations
    ):
        raise BridgeError("bridge observations do not match completion totals")


def _validate_bridge_preprocessor(
    preprocessor: Mapping[str, Any],
    marker: Mapping[str, Any],
    observations: list[dict[str, Any]],
) -> bool:
    """Validate bridge preprocessor."""
    if preprocessor.get("schema") != BRIDGE_SCHEMA:
        raise BridgeError("bridge preprocessor has the wrong schema")
    normalization_computed = preprocessor.get("normalization_computed")
    if not isinstance(normalization_computed, bool):
        raise BridgeError("bridge preprocessor has no normalization state")
    feature_row_keys = preprocessor.get("feature_row_keys")
    if not isinstance(feature_row_keys, list):
        raise BridgeError("bridge preprocessor has no feature-row identity list")
    totals = marker.get("totals")
    if not isinstance(totals, dict):
        raise BridgeError("bridge completion marker has no totals object")
    if normalization_computed:
        standardizer = preprocessor.get("standardizer")
        expected_keys = {
            "feature_names",
            "means",
            "scales",
            "fit_storm_ids",
            "fit_rows",
            "fit_role",
            "target_fields_used",
        }
        if not isinstance(standardizer, dict) or set(standardizer) != expected_keys:
            raise BridgeError("bridge preprocessor has invalid fit statistics")
        if (
            standardizer.get("fit_role") != "fit"
            or standardizer.get("target_fields_used") is not False
        ):
            raise BridgeError("bridge preprocessor has invalid fit-role/leakage claims")
        standardizer_names = standardizer.get("feature_names")
        if not isinstance(standardizer_names, list):
            raise BridgeError("bridge preprocessor feature_names must be a list")
        names = _validate_feature_names(standardizer_names)
        means = standardizer.get("means")
        scales = standardizer.get("scales")
        storm_ids = standardizer.get("fit_storm_ids")
        fit_rows = standardizer.get("fit_rows")
        if (
            not isinstance(means, list)
            or not isinstance(scales, list)
            or len(means) != len(names)
            or len(scales) != len(names)
            or not isinstance(storm_ids, list)
            or any(not isinstance(value, str) or not value for value in storm_ids)
            or type(fit_rows) is not int
            or fit_rows < 1
        ):
            raise BridgeError("bridge preprocessor has malformed fit statistics")
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            for value in (*means, *scales)
        ) or any(float(value) <= 0.0 for value in scales):
            raise BridgeError("bridge preprocessor has non-finite fit statistics")
        if len(feature_row_keys) != fit_rows:
            raise BridgeError("bridge preprocessor feature-row count disagrees with fit_rows")
        observation_map = {row["observation_id"]: row for row in observations}
        key_values: list[tuple[str, str, str, str]] = []
        for key in feature_row_keys:
            if (
                not isinstance(key, list)
                or len(key) != 4
                or not all(isinstance(value, str) and value for value in key)
            ):
                raise BridgeError("bridge preprocessor has an invalid feature-row identity")
            key_tuple = tuple(key)
            row = observation_map.get(key_tuple[0])
            if (
                row is None
                or tuple(
                    row[field] for field in ("observation_id", "storm_id", "fold", "role")
                )
                != key_tuple
            ):
                raise BridgeError("bridge preprocessor feature-row identity is not selected")
            key_values.append(key_tuple)
        if len(set(key_values)) != len(key_values):
            raise BridgeError("bridge preprocessor has duplicate feature-row identities")
        if tuple(sorted(set(key_values[i][1] for i in range(len(key_values))))) != tuple(
            sorted(storm_ids)
        ):
            raise BridgeError("bridge preprocessor fit storm IDs disagree with feature rows")
        if (
            totals.get("fit_rows") != fit_rows
            or totals.get("feature_rows_supplied") != fit_rows
        ):
            raise BridgeError("bridge fit totals disagree with preprocessor")
    else:
        expected_keys = {
            "schema",
            "normalization_computed",
            "reason",
            "feature_names",
            "fit_rows",
            "fit_storm_ids",
            "feature_row_keys",
        }
        if set(preprocessor) != expected_keys:
            raise BridgeError("bridge preprocessor has invalid no-normalization fields")
        feature_names = preprocessor.get("feature_names")
        if not isinstance(feature_names, list):
            raise BridgeError("bridge preprocessor feature_names must be a list")
        if feature_names:
            _validate_feature_names(feature_names)
        if (
            preprocessor.get("reason") != "no_explicit_real_numeric_training_feature_rows"
            or preprocessor.get("fit_rows") != 0
            or preprocessor.get("fit_storm_ids") != []
            or feature_row_keys != []
        ):
            raise BridgeError("bridge preprocessor reports fit rows without normalization")
        if totals.get("fit_rows") != 0 or totals.get("feature_rows_supplied") != 0:
            raise BridgeError("bridge no-normalization totals are inconsistent")
    return normalization_computed


def _validate_bridge_audit(
    marker: Mapping[str, Any], audit_text: str, expected: Mapping[str, Any]
) -> None:
    """Validate bridge audit."""
    for key in ("selection", "invariants"):
        if marker.get(key) != expected.get(key):
            raise BridgeError(f"bridge {key} disagrees with current upstream artifacts")
    if marker.get("exclusions") != expected.get("exclusions"):
        raise BridgeError("bridge exclusions disagree with current upstream artifacts")
    expected_totals = expected["totals"]
    actual_totals = marker.get("totals")
    if not isinstance(actual_totals, dict):
        raise BridgeError("bridge completion marker has no totals object")
    for key in (
        "verified_observations",
        "selected_fold_role_matches",
        "resolved_observations",
        "unmatched_observations",
        "selection_excluded_observations",
        "unmatched_storm_ids",
        "excluded_observations_by_reason",
        "zero_output_reason",
    ):
        if actual_totals.get(key) != expected_totals.get(key):
            raise BridgeError(f"bridge totals disagree for {key}")
    expected_provenance = expected["provenance"]
    actual_provenance = marker.get("provenance")
    if not isinstance(actual_provenance, dict):
        raise BridgeError("bridge completion marker has invalid provenance")
    for key in (
        "splits_artifact",
        "splits_file_hashes",
        "temporal_artifact",
        "temporal_run_id",
        "temporal_file_hashes",
    ):
        if actual_provenance.get(key) != expected_provenance.get(key):
            raise BridgeError(f"bridge provenance disagrees for {key}")
    feature_boundary = marker.get("feature_boundary")
    if not isinstance(feature_boundary, dict):
        raise BridgeError("bridge completion marker has no feature boundary")
    if not isinstance(feature_boundary.get("normalization_computed"), bool):
        raise BridgeError("bridge feature boundary has no normalization state")
    for key in ("field_array_extraction", "pixels_emitted", "synthetic_rows_emitted"):
        if feature_boundary.get(key) != expected["feature_boundary"].get(key):
            raise BridgeError(f"bridge feature boundary disagrees for {key}")
    expected_note = (
        "computed only from explicit real numeric fit rows"
        if feature_boundary["normalization_computed"]
        else "no explicit real numeric training feature rows supplied"
    )
    if feature_boundary.get("normalization_note") != expected_note:
        raise BridgeError("bridge feature boundary has an invalid normalization note")
    if audit_text != _render_audit(marker):
        raise BridgeError("bridge audit.txt disagrees with audit.json")


def load_preprocessing_bridge(artifact_dir: str | Path) -> dict[str, Any]:
    """Validate and load a completed bridge artifact without loading any arrays."""
    if Path(artifact_dir).is_symlink():
        raise BridgeError("bridge artifact directory must not be a symlink")
    directory = confine(artifact_dir, must_exist=True)
    if not directory.is_dir():
        raise BridgeError(f"bridge artifact is not a directory: {directory}")
    paths = {name: directory / name for name in (*BRIDGE_FILES, "audit.json")}
    for name, path in paths.items():
        _regular_artifact_file(path, f"bridge {name}")
    try:
        marker = json.loads(paths["audit.json"].read_text(encoding="utf-8"))
        observations = json.loads(paths["observations.json"].read_text(encoding="utf-8"))
        preprocessor = json.loads(paths["preprocessor.json"].read_text(encoding="utf-8"))
        audit_text = paths["audit.txt"].read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BridgeError(f"could not read completed bridge artifact: {exc}") from exc
    if not isinstance(marker, dict) or marker.get("product") != BRIDGE_PRODUCT:
        raise BridgeError("bridge completion marker has the wrong product")
    if (
        marker.get("schema") != BRIDGE_SCHEMA
        or marker.get("all_invariants_hold") is not True
        or not isinstance(marker.get("run_id"), str)
        or not marker["run_id"].strip()
    ):
        raise BridgeError("bridge completion marker is incomplete or failed")
    if not audit_text.endswith("AUDIT_COMPLETE\n"):
        raise BridgeError("bridge human audit is incomplete")
    contract = marker.get("artifact_contract")
    files = contract.get("files") if isinstance(contract, dict) else None
    if not isinstance(contract, dict) or contract.get("schema") != BRIDGE_SCHEMA:
        raise BridgeError("bridge artifact contract is missing")
    if not isinstance(files, dict) or set(files) != set(BRIDGE_FILES):
        raise BridgeError("bridge artifact contract has an invalid file set")
    for name in BRIDGE_FILES:
        content = paths[name].read_bytes()
        spec = files.get(name)
        if (
            not isinstance(spec, dict)
            or spec.get("bytes") != len(content)
            or spec.get("sha256") != hashlib.sha256(content).hexdigest()
        ):
            raise BridgeError(f"bridge artifact integrity check failed for {name}")
    if not isinstance(observations, list) or not isinstance(preprocessor, dict):
        raise BridgeError("bridge payloads have invalid JSON shapes")
    expected = _load_and_validate_upstream_for_bridge(marker)
    _validate_bridge_observations(observations, marker, expected.observations)
    normalization_computed = _validate_bridge_preprocessor(preprocessor, marker, observations)
    _validate_bridge_audit(marker, audit_text, expected.audit)
    if marker["feature_boundary"].get("normalization_computed") is not normalization_computed:
        raise BridgeError("bridge feature boundary disagrees with preprocessor")
    return {
        "observations": tuple(observations),
        "preprocessor": preprocessor,
        "audit": marker,
        "audit_text": audit_text,
    }


__all__ = [
    "BRIDGE_PRODUCT",
    "BRIDGE_SCHEMA",
    "FEATURE_INPUT_SCHEMA",
    "BridgeError",
    "CompletedSplits",
    "NumericFeatureInput",
    "PreprocessingBridgeResult",
    "SplitMembership",
    "build_preprocessing_bridge",
    "load_completed_splits",
    "load_feature_input",
    "load_preprocessing_bridge",
    "write_preprocessing_bridge",
]
