"""Fail-closed ingestion and evidence for ATCF operational fixes.

ATCF ``DTG`` is a cycle/valid time.  The preserved archive does not establish an
issue, dissemination, or receipt time for an individual record, so this module never
turns archive retrieval time or DTG into ``available_at``.  The bounded evidence
contract therefore retains the parsed fixes while leaving their causal availability
unverified.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, BinaryIO

from ..evaluation.temporal_audit import TemporalAuditError, load_verified_observations
from ..paths import PathConfinementError, confine, workspace_root
from ..schema import Modality, ObservationRecord

ACQUISITION_SCHEMA = "aifs_tcint.operational_fix_acquisition.v2"
OPERATIONAL_FIX_PRODUCT = "aifs_tcint.operational_fix_evidence"
OPERATIONAL_FIX_SCHEMA = "aifs_tcint.operational_fix_evidence.v2"

_ATCF_FILENAME = re.compile(
    r"^a(?P<basin>[a-z]{2})(?P<number>\d{2})(?P<season>\d{4})\.dat(?:\.gz)?$",
    re.IGNORECASE,
)
_STORM_ID = re.compile(r"^[A-Z]{2}\d{6}$")
_DTG = re.compile(r"^\d{10}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_COORDINATE = re.compile(r"^(?P<value>[0-9]+(?:\.[0-9]+)?)(?P<hemisphere>[NSEW])$")
_INTEGER = re.compile(r"^[+-]?\d+$")
_CANDIDATE_TECHNIQUES = frozenset({"CARQ", "OFCL"})
_DEFAULT_SELECTED_TECHNIQUES = ("CARQ", "OFCL")
_EVIDENCE_FILES = ("fixes.json", "matches.json", "audit.txt")


class OperationalFixError(ValueError):
    """Raised when an operational-fix input or artifact violates its contract."""


def _utc(value: datetime, field: str) -> datetime:
    """Represent a time in UTC before comparing observations."""
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise OperationalFixError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


def _optional_utc(value: datetime | None, field: str) -> datetime | None:
    """Convert a supplied timestamp to UTC when present."""
    return None if value is None else _utc(value, field)


def _iso(value: datetime | None) -> str | None:
    """Format the timestamp for the serialized record."""
    return None if value is None else value.astimezone(UTC).isoformat()


def _sha256_bytes(payload: bytes) -> str:
    """Return the hexadecimal SHA-256 digest of the supplied bytes."""
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    """Compute a file digest without changing its contents."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(payload: object) -> bytes:
    """Encode a reproducible JSON payload for persistence and hashing."""
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _reject_symlink_components(path: str | Path, *, field: str) -> None:
    """Reject symlink components."""
    lexical = Path(path)
    if not lexical.is_absolute():
        lexical = workspace_root() / lexical
    lexical = Path(os.path.abspath(lexical))
    root = workspace_root()
    cursor = lexical
    while True:
        if cursor.is_symlink():
            raise OperationalFixError(f"{field} contains symlinks: {path!r}")
        if cursor == root:
            return
        if cursor.parent == cursor:
            raise OperationalFixError(f"{field} escaped workspace: {path!r}")
        cursor = cursor.parent


def _confined(path: str | Path, *, must_exist: bool, field: str) -> Path:
    """Resolve the source path within the allowed workspace."""
    raw = Path(path)
    if raw.is_symlink():
        raise OperationalFixError(f"{field} may not contain symlinks: {path!r}")
    try:
        resolved = confine(raw, must_exist=must_exist)
        _reject_symlink_components(raw, field=field)
    except OperationalFixError:
        raise
    except (FileNotFoundError, OSError, PathConfinementError, ValueError) as exc:
        raise OperationalFixError(f"{field} is not confined or unavailable") from exc
    return resolved


def _regular_file(path: str | Path, *, field: str) -> Path:
    """Resolve a file and reject inputs that violate the workspace contract."""
    resolved = _confined(path, must_exist=True, field=field)
    if resolved.is_symlink() or not resolved.is_file():
        raise OperationalFixError(f"{field} must be a regular file")
    return resolved


def _relative(path: Path) -> str:
    """Express the path relative to the workspace."""
    try:
        return path.relative_to(workspace_root()).as_posix()
    except ValueError as exc:
        raise OperationalFixError(f"path is outside the workspace: {path}") from exc


def _canonical_source_uri(path: Path) -> str:
    """Return the established data-relative URI for raw data sources."""
    data_root = workspace_root() / "data"
    try:
        return path.relative_to(data_root).as_posix()
    except ValueError:
        return _relative(path)


def _validate_relative_uri(value: object, field: str) -> str:
    """Validate relative URI."""
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise OperationalFixError(f"{field} must be a relative path")
    if "\\" in value or ".." in Path(value).parts:
        raise OperationalFixError(f"{field} must not use parent traversal")
    return value


@dataclass(frozen=True)
class AtcfOperationalFix:
    """One validated ATCF record retained as an operational-fix event."""

    fix_id: str
    storm_id: str
    technique: str
    tau_hours: int
    cycle_time: datetime
    valid_time: datetime
    center_lat: float
    center_lon: float
    max_wind_kt: int
    min_pressure_hpa: int
    source_uri: str
    source_sha256: str
    source_line_numbers: tuple[int, ...]
    issue_time: datetime | None = None
    available_at: datetime | None = None
    availability_scenario: str = "unverified"

    def __post_init__(self) -> None:
        """Normalize timestamps and validate the operational fix."""
        storm_id = str(self.storm_id).strip().upper()
        technique = str(self.technique).strip().upper()
        if not _STORM_ID.fullmatch(storm_id):
            raise OperationalFixError(f"invalid ATCF storm identity: {self.storm_id!r}")
        if not technique:
            raise OperationalFixError("ATCF technique is empty")
        if type(self.tau_hours) is not int:
            raise OperationalFixError("ATCF tau must be an integer")
        cycle = _utc(self.cycle_time, "cycle_time")
        valid = _utc(self.valid_time, "valid_time")
        expected_valid = cycle + timedelta(hours=self.tau_hours)
        if valid != expected_valid:
            raise OperationalFixError("ATCF valid time does not equal cycle time plus tau")
        if not isinstance(self.fix_id, str) or self.fix_id != _fix_id(
            storm_id, cycle, technique, self.tau_hours
        ):
            raise OperationalFixError("ATCF fix_id does not match the record identity")
        if not _valid_coordinates(self.center_lat, self.center_lon):
            raise OperationalFixError("ATCF center coordinates are invalid")
        if type(self.max_wind_kt) is not int or not _valid_wind(self.max_wind_kt):
            raise OperationalFixError("ATCF maximum wind is out of range")
        if type(self.min_pressure_hpa) is not int or not _valid_pressure(
            self.min_pressure_hpa
        ):
            raise OperationalFixError("ATCF minimum pressure is out of range")
        source_uri = _validate_relative_uri(self.source_uri, "source_uri")
        source_sha256 = str(self.source_sha256).lower()
        if not _SHA256.fullmatch(source_sha256):
            raise OperationalFixError("ATCF source SHA-256 is invalid")
        try:
            line_numbers = tuple(self.source_line_numbers)
        except TypeError as exc:
            raise OperationalFixError("ATCF source line numbers are invalid") from exc
        if (
            not line_numbers
            or any(type(line) is not int or line < 1 for line in line_numbers)
            or tuple(sorted(set(line_numbers))) != line_numbers
        ):
            raise OperationalFixError("ATCF source line numbers are invalid")
        issue_time = _optional_utc(self.issue_time, "issue_time")
        available_at = _optional_utc(self.available_at, "available_at")
        scenario = str(self.availability_scenario).strip()
        if not scenario:
            raise OperationalFixError("availability scenario is empty")
        if scenario == "unverified" and (issue_time is not None or available_at is not None):
            raise OperationalFixError("unverified fix cannot carry availability timestamps")
        if scenario != "unverified" and available_at is None:
            raise OperationalFixError("verified/scenario fix has no availability timestamp")
        if issue_time is not None and issue_time < cycle:
            raise OperationalFixError("issue time precedes ATCF cycle time")
        if available_at is not None:
            if available_at < valid:
                raise OperationalFixError("availability time precedes ATCF valid time")
            if issue_time is not None and available_at < issue_time:
                raise OperationalFixError("availability time precedes issue time")

        object.__setattr__(self, "storm_id", storm_id)
        object.__setattr__(self, "technique", technique)
        object.__setattr__(self, "cycle_time", cycle)
        object.__setattr__(self, "valid_time", valid)
        object.__setattr__(self, "source_uri", source_uri)
        object.__setattr__(self, "source_sha256", source_sha256)
        object.__setattr__(self, "source_line_numbers", line_numbers)
        object.__setattr__(self, "issue_time", issue_time)
        object.__setattr__(self, "available_at", available_at)
        object.__setattr__(self, "availability_scenario", scenario)

    def to_observation_record(self) -> ObservationRecord:
        """Adapt this fix to the canonical FIX observation schema."""
        issue_verified = self.issue_time is not None
        availability_verified = self.available_at is not None
        if self.availability_scenario == "unverified":
            issue_semantics = "not independently established from the A-deck"
            availability_semantics = "not independently established from the A-deck"
        else:
            issue_semantics = "independently evidenced when present"
            availability_semantics = "independently evidenced availability timestamp"
        provenance = {
            "source_authority": "NOAA/NWS/NHC",
            "deck_type": "A-deck",
            "record_technique": self.technique,
            "record_tau_hours": self.tau_hours,
            "cycle_time": self.cycle_time.isoformat(),
            "valid_time_semantics": "ATCF DTG plus tau; tau-0 is valid at the cycle DTG",
            "issue_time_semantics": issue_semantics,
            "availability_semantics": availability_semantics,
            "availability_scenario": self.availability_scenario,
            "realtime_dissemination_proven": False,
            "cycle_time_verified": True,
            "issue_time_verified": issue_verified,
            "availability_time_verified": availability_verified,
            "atcf_identifier_verified": True,
            "data_role": "operational_fix_input",
            "max_wind_kt": self.max_wind_kt,
            "min_pressure_hpa": self.min_pressure_hpa,
            "source_uri": self.source_uri,
            "source_sha256": self.source_sha256,
            "source_line_numbers": list(self.source_line_numbers),
        }
        return ObservationRecord(
            observation_id=self.fix_id,
            storm_id=self.storm_id,
            modality=Modality.FIX,
            source="NHC_ATCF_A_DECK",
            sensor="ATCF",
            product=f"A-deck_{self.technique}",
            processing_level="operational",
            acquisition_start=self.cycle_time,
            acquisition_end=self.valid_time,
            uri=self.source_uri,
            center_lat=self.center_lat,
            center_lon=self.center_lon,
            center_source="operational_fix",
            available_at=self.available_at,
            provenance=provenance,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize the fix and its embedded canonical observation."""
        return {
            "fix_id": self.fix_id,
            "storm_id": self.storm_id,
            "technique": self.technique,
            "tau_hours": self.tau_hours,
            "cycle_time": self.cycle_time.isoformat(),
            "issue_time": _iso(self.issue_time),
            "valid_time": self.valid_time.isoformat(),
            "available_at": _iso(self.available_at),
            "availability_scenario": self.availability_scenario,
            "center_lat": self.center_lat,
            "center_lon": self.center_lon,
            "max_wind_kt": self.max_wind_kt,
            "min_pressure_hpa": self.min_pressure_hpa,
            "source_uri": self.source_uri,
            "source_sha256": self.source_sha256,
            "source_line_numbers": list(self.source_line_numbers),
            "observation": self.to_observation_record().to_dict(),
        }


@dataclass(frozen=True)
class AtcfDeckParse:
    """Deterministic ATCF parse result and row-level coverage counts."""

    fixes: tuple[AtcfOperationalFix, ...]
    total_rows: int
    blank_rows: int
    technique_counts: dict[str, int]
    candidate_counts: dict[str, int]
    ignored_row_counts: dict[str, int]


@dataclass(frozen=True)
class LoadedAcquisitionManifest:
    """Validated bounded acquisition manifest and its source provenance."""

    path: Path
    sha256: str
    payload: dict[str, Any]
    sources: tuple[dict[str, Any], ...]

    @property
    def manifest(self) -> dict[str, Any]:
        """Compatibility alias for callers that use the manifest name."""
        return self.payload

    @property
    def manifest_path(self) -> Path:
        """Return the acquisition manifest path."""
        return self.path

    @property
    def manifest_sha256(self) -> str:
        """Return the acquisition manifest digest."""
        return self.sha256


@dataclass(frozen=True)
class OperationalFixEvidence:
    """Parsed operational fixes, causal matches, and reproducible audit data."""

    fixes: tuple[AtcfOperationalFix, ...]
    matches: tuple[dict[str, Any], ...]
    audit: dict[str, Any]
    audit_text: str

    def fixes_payload(self) -> list[dict[str, object]]:
        """Return serialized operational fixes."""
        return [fix.to_dict() for fix in self.fixes]

    def matches_payload(self) -> list[dict[str, Any]]:
        """Return defensive copies of reconciliation matches."""
        return [dict(match) for match in self.matches]


def _valid_coordinates(lat: float, lon: float) -> bool:
    """Check for valid coordinates."""
    return (
        isinstance(lat, (int, float))
        and isinstance(lon, (int, float))
        and math.isfinite(float(lat))
        and math.isfinite(float(lon))
        and -90.0 <= float(lat) <= 90.0
        and -180.0 <= float(lon) <= 180.0
    )


def _valid_wind(value: int) -> bool:
    """Check for valid wind."""
    return value == 0 or 0 < value <= 250


def _valid_pressure(value: int) -> bool:
    """Check for valid pressure."""
    return value == 0 or 800 <= value <= 1100


def _fix_id(storm_id: str, cycle_time: datetime, technique: str, tau_hours: int) -> str:
    """Construct a stable key for an operational fix."""
    sign = "+" if tau_hours >= 0 else "-"
    return (
        f"nhc-atcf-{storm_id}-{cycle_time:%Y%m%d%H}-{technique}-tau{sign}{abs(tau_hours):02d}"
    )


def _parse_coordinate(value: str, *, latitude: bool) -> float:
    """Parse coordinate."""
    match = _COORDINATE.fullmatch(value.strip().upper())
    if match is None:
        raise OperationalFixError(f"invalid ATCF coordinate {value!r}")
    numeric_text = match.group("value")
    numeric = float(numeric_text)
    if "." not in numeric_text:
        numeric /= 10.0
    hemisphere = match.group("hemisphere")
    if hemisphere in {"S", "W"}:
        numeric = -numeric
    limit = 90.0 if latitude else 180.0
    if not math.isfinite(numeric) or not -limit <= numeric <= limit:
        raise OperationalFixError("ATCF coordinate is outside its valid range")
    if latitude and hemisphere not in {"N", "S"}:
        raise OperationalFixError("ATCF latitude has an invalid hemisphere")
    if not latitude and hemisphere not in {"E", "W"}:
        raise OperationalFixError("ATCF longitude has an invalid hemisphere")
    return numeric


def _integer(value: str, field: str) -> int:
    """Parse an integer field from a track record."""
    value = value.strip()
    if not _INTEGER.fullmatch(value):
        raise OperationalFixError(f"invalid ATCF {field}: {value!r}")
    try:
        return int(value)
    except ValueError as exc:
        raise OperationalFixError(f"invalid ATCF {field}: {value!r}") from exc


def _intensity(value: str, *, field: str) -> int:
    """Extract reported intensity from the operational deck."""
    value = value.strip()
    if not value:
        return 0
    parsed = _integer(value, field)
    valid = _valid_wind(parsed) if field == "VMAX" else _valid_pressure(parsed)
    if not valid:
        raise OperationalFixError(f"ATCF {field} is out of range")
    return parsed


def _decode_fields(line: bytes, count: int) -> list[str]:
    """Decode fields."""
    fields = line.rstrip(b"\r\n").split(b",")
    if len(fields) < count:
        raise OperationalFixError(f"ATCF row has fewer than {count} fields")
    try:
        return [field.decode("ascii", errors="strict").strip() for field in fields[:count]]
    except UnicodeDecodeError as exc:
        raise OperationalFixError("ATCF row contains non-ASCII core fields") from exc


def _open_deck(path: Path) -> BinaryIO:
    """Open deck."""
    if path.name.lower().endswith(".gz"):
        return gzip.open(path, "rb")
    return path.open("rb")


def _source_storm_id(path: Path) -> str:
    """Read the cyclone identifier attached to the source file."""
    match = _ATCF_FILENAME.fullmatch(path.name)
    if match is None:
        raise OperationalFixError(f"unexpected ATCF source filename: {path.name}")
    return f"{match.group('basin').upper()}{match.group('number')}{match.group('season')}"


def _core(fix: AtcfOperationalFix) -> tuple[object, ...]:
    """Collect the identifying fields of the operational report."""
    return (
        fix.fix_id,
        fix.storm_id,
        fix.technique,
        fix.tau_hours,
        fix.cycle_time,
        fix.valid_time,
        fix.center_lat,
        fix.center_lon,
        fix.max_wind_kt,
        fix.min_pressure_hpa,
    )


def parse_atcf_a_deck(
    source_path: str | Path,
    *,
    expected_storm_id: str,
    source_uri: str,
    source_sha256: str,
    selected_techniques: tuple[str, ...] = _DEFAULT_SELECTED_TECHNIQUES,
) -> AtcfDeckParse:
    """Parse and deduplicate selected tau-0 ATCF A-deck records.

    Radius rows that repeat the same technique/cycle/position/intensity core are
    collapsed while retaining all source line numbers.  A second row with a different
    core is a hard conflict.  Counts include CARQ and OFCL tau-0 candidates even when a
    caller selects only one technique, so the audit cannot hide available alternatives.
    """
    path = _regular_file(source_path, field="ATCF source")
    expected = str(expected_storm_id).strip().upper()
    if not _STORM_ID.fullmatch(expected):
        raise OperationalFixError(f"invalid expected storm identity: {expected_storm_id!r}")
    if _source_storm_id(path) != expected:
        raise OperationalFixError("ATCF filename identifier does not match expected storm")
    expected_uris = {_relative(path), _canonical_source_uri(path)}
    if source_uri not in expected_uris:
        raise OperationalFixError("ATCF source URI does not match local source path")
    canonical_uri = _canonical_source_uri(path)
    digest = str(source_sha256).lower()
    if not _SHA256.fullmatch(digest):
        raise OperationalFixError("ATCF source SHA-256 is invalid")
    if _sha256_file(path) != digest:
        raise OperationalFixError("ATCF source hash mismatch")
    selected = tuple(dict.fromkeys(str(item).strip().upper() for item in selected_techniques))
    if not selected or any(not item for item in selected):
        raise OperationalFixError("selected ATCF techniques cannot be empty")

    technique_counts: Counter[str] = Counter()
    candidate_counts: Counter[str] = Counter()
    ignored_counts: Counter[str] = Counter()
    parsed: dict[str, AtcfOperationalFix] = {}
    total_rows = 0
    blank_rows = 0
    try:
        with _open_deck(path) as handle:
            for line_number, raw_line in enumerate(handle, start=1):
                total_rows += 1
                if not raw_line.strip():
                    blank_rows += 1
                    continue
                prefix = _decode_fields(raw_line, 5)
                basin, number, dtg, _technique_number, technique = prefix
                if not re.fullmatch(r"[A-Z]{2}", basin) or not _INTEGER.fullmatch(number):
                    raise OperationalFixError(
                        f"ATCF row {line_number} has an invalid basin or cyclone number"
                    )
                if not _DTG.fullmatch(dtg):
                    raise OperationalFixError(f"ATCF row {line_number} has an invalid DTG")
                if dtg[:4] != expected[4:]:
                    raise OperationalFixError(
                        f"ATCF row {line_number} season mismatch for {expected}"
                    )
                row_storm_id = f"{basin}{int(number):02d}{dtg[:4]}"
                if row_storm_id != expected:
                    raise OperationalFixError(
                        f"ATCF row {line_number} identity does not match expected storm"
                    )
                cycle_time = datetime.strptime(dtg, "%Y%m%d%H").replace(tzinfo=UTC)
                if not technique:
                    ignored_counts["blank_technique"] += 1
                    continue
                technique_counts[technique] += 1
                if len(raw_line.rstrip(b"\r\n").split(b",")) < 6:
                    if technique in selected:
                        raise OperationalFixError(
                            f"ATCF selected row {line_number} is missing tau"
                        )
                    ignored_counts["malformed_unselected"] += 1
                    continue
                fields = _decode_fields(raw_line, 10)
                tau = _integer(fields[5], "tau")
                if technique in _CANDIDATE_TECHNIQUES and tau == 0:
                    candidate_counts[technique] += 1
                if technique not in selected:
                    ignored_counts["unselected_technique"] += 1
                    continue
                if tau != 0:
                    ignored_counts["nonzero_tau"] += 1
                    continue
                lat = _parse_coordinate(fields[6], latitude=True)
                lon = _parse_coordinate(fields[7], latitude=False)
                max_wind = _intensity(fields[8], field="VMAX")
                min_pressure = _intensity(fields[9], field="MSLP")
                fix = AtcfOperationalFix(
                    fix_id=_fix_id(expected, cycle_time, technique, tau),
                    storm_id=expected,
                    technique=technique,
                    tau_hours=tau,
                    cycle_time=cycle_time,
                    valid_time=cycle_time + timedelta(hours=tau),
                    center_lat=lat,
                    center_lon=lon,
                    max_wind_kt=max_wind,
                    min_pressure_hpa=min_pressure,
                    source_uri=canonical_uri,
                    source_sha256=digest,
                    source_line_numbers=(line_number,),
                )
                previous = parsed.get(fix.fix_id)
                if previous is None:
                    parsed[fix.fix_id] = fix
                elif _core(previous) != _core(fix):
                    raise OperationalFixError(
                        f"conflicting duplicate ATCF core for {fix.fix_id}"
                    )
                else:
                    parsed[fix.fix_id] = replace(
                        previous,
                        source_line_numbers=tuple(
                            sorted(set(previous.source_line_numbers + (line_number,)))
                        ),
                    )
    except OperationalFixError:
        raise
    except (OSError, EOFError, UnicodeDecodeError, ValueError) as exc:
        raise OperationalFixError("could not read the ATCF source") from exc

    return AtcfDeckParse(
        fixes=tuple(
            sorted(
                parsed.values(),
                key=lambda fix: (fix.cycle_time, fix.technique, fix.tau_hours, fix.fix_id),
            )
        ),
        total_rows=total_rows,
        blank_rows=blank_rows,
        technique_counts=dict(sorted(technique_counts.items())),
        candidate_counts=dict(sorted(candidate_counts.items())),
        ignored_row_counts=dict(sorted(ignored_counts.items())),
    )


def _validate_timestamp_text(value: object, field: str) -> None:
    """Validate timestamp text."""
    if not isinstance(value, str):
        raise OperationalFixError(f"acquisition source {field} is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise OperationalFixError(f"acquisition source {field} is invalid") from exc
    if parsed.tzinfo is None:
        raise OperationalFixError(f"acquisition source {field} is naive")


def _validate_source_entry(
    source: object, *, source_ids: set[str], local_paths: set[str]
) -> dict[str, Any]:
    """Validate source entry."""
    if not isinstance(source, dict):
        raise OperationalFixError("acquisition manifest source must be an object")
    source_id = source.get("source_id")
    if not isinstance(source_id, str) or not source_id.strip():
        raise OperationalFixError("acquisition manifest source has no source_id")
    if source_id in source_ids:
        raise OperationalFixError("acquisition manifest has duplicate source IDs")
    source_ids.add(source_id)
    local_path = source.get("local_path")
    local_uri = _validate_relative_uri(local_path, "acquisition source local_path")
    if local_uri in local_paths:
        raise OperationalFixError("acquisition manifest repeats local source")
    local_paths.add(local_uri)
    url = source.get("url")
    if not isinstance(url, str) or not url.startswith("https://"):
        raise OperationalFixError(f"acquisition source URL is not HTTPS: {source_id}")
    digest = source.get("sha256")
    if not isinstance(digest, str) or not _SHA256.fullmatch(digest.lower()):
        raise OperationalFixError(f"acquisition source hash is invalid: {source_id}")
    size = source.get("bytes")
    if type(size) is not int or size < 1:
        raise OperationalFixError(f"acquisition source byte count is invalid: {source_id}")
    _validate_timestamp_text(source.get("retrieved_at_utc"), "retrieved_at_utc")
    local = _regular_file(local_uri, field=f"acquisition source {source_id}")
    if local.stat().st_size != size or _sha256_file(local) != digest.lower():
        raise OperationalFixError(f"acquisition source hash mismatch: {source_id}")
    role = source.get("role")
    if not isinstance(role, str) or not role:
        raise OperationalFixError(f"acquisition source role is invalid: {source_id}")
    if role == "raw_operational_a_deck":
        expected_storm_id = source.get("expected_storm_id")
        if not isinstance(expected_storm_id, str) or not _STORM_ID.fullmatch(
            expected_storm_id.upper()
        ):
            raise OperationalFixError(
                f"raw acquisition source storm identity is invalid: {source_id}"
            )
        expected_storm_id = expected_storm_id.upper()
        if local.name.lower() != f"a{expected_storm_id.lower()}.dat.gz":
            raise OperationalFixError(f"raw acquisition source filename mismatch: {source_id}")
    return dict(source, sha256=digest.lower(), local_path=local_uri)


def load_acquisition_manifest(path: str | Path) -> LoadedAcquisitionManifest:
    """Load and revalidate the immutable bounded acquisition manifest."""
    manifest_path = _regular_file(path, field="acquisition manifest")
    if manifest_path.name != "acquisition_manifest.json":
        raise OperationalFixError("acquisition manifest has an unexpected filename")
    sidecar_path = manifest_path.with_name("acquisition_manifest.sha256")
    try:
        sidecar_tokens = sidecar_path.read_text(encoding="ascii").strip().split()
    except (OSError, UnicodeDecodeError) as exc:
        raise OperationalFixError(
            "acquisition manifest sidecar is missing or invalid"
        ) from exc
    payload_bytes = manifest_path.read_bytes()
    if sidecar_tokens != [_sha256_bytes(payload_bytes), manifest_path.name]:
        raise OperationalFixError("acquisition manifest sidecar mismatch")
    try:
        payload = json.loads(payload_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OperationalFixError("acquisition manifest is not valid JSON") from exc
    if not isinstance(payload, dict) or payload.get("schema") != ACQUISITION_SCHEMA:
        raise OperationalFixError("wrong operational acquisition schema")
    contract = payload.get("availability_contract")
    if not isinstance(contract, dict):
        raise OperationalFixError("acquisition manifest has no availability contract")
    if (
        contract.get("archive_retrieval_time_used_as_availability") is not False
        or contract.get("cycle_time_is_not_issue_or_availability") is not True
        or contract.get("operational_fix_availability") != "unverified"
    ):
        raise OperationalFixError(
            "acquisition manifest availability contract is not fail-closed"
        )
    sources_payload = payload.get("sources")
    if not isinstance(sources_payload, list) or not sources_payload:
        raise OperationalFixError("acquisition manifest has no sources")
    source_ids: set[str] = set()
    local_paths: set[str] = set()
    sources = tuple(
        _validate_source_entry(source, source_ids=source_ids, local_paths=local_paths)
        for source in sources_payload
    )
    if not any(source.get("role") == "raw_operational_a_deck" for source in sources):
        raise OperationalFixError("acquisition manifest has no raw A-deck source")
    return LoadedAcquisitionManifest(
        path=manifest_path,
        sha256=_sha256_bytes(payload_bytes),
        payload=payload,
        sources=sources,
    )


def _temporal_input(path: str | Path) -> tuple[Path, Path]:
    """Identify the timing audit used to select reports."""
    candidate = _confined(path, must_exist=True, field="temporal audit")
    if candidate.is_symlink():
        raise OperationalFixError("temporal audit contains symlinks")
    directory = candidate if candidate.is_dir() else candidate.parent
    _reject_symlink_components(directory, field="temporal audit")
    verified = candidate if candidate.is_file() else directory / "verified_observations.json"
    if verified.name != "verified_observations.json":
        raise OperationalFixError("temporal audit input must be verified_observations.json")
    for name in ("audit.json", "records.json", "audit.txt", "verified_observations.json"):
        _regular_file(directory / name, field=f"temporal audit {name}")
    return directory, verified


def _match_row(observation: ObservationRecord, fix: AtcfOperationalFix) -> dict[str, Any]:
    """Build one match row after applying distinct availability and validity gates."""
    if observation.storm_id != fix.storm_id:
        raise OperationalFixError("operational-fix match crosses storm identities")
    if observation.available_at is None or fix.available_at is None:
        raise OperationalFixError("causal match requires explicit availability timestamps")
    if fix.available_at > observation.available_at:
        raise OperationalFixError(
            "operational-fix availability is after observation availability"
        )
    if fix.issue_time is not None and fix.issue_time > observation.available_at:
        raise OperationalFixError(
            "operational-fix issue time is after observation availability"
        )
    return {
        "satellite_observation_id": observation.observation_id,
        "satellite_storm_id": observation.storm_id,
        "satellite_modality": observation.modality.value,
        "satellite_uri": observation.uri,
        "satellite_acquisition_start": observation.acquisition_start.isoformat(),
        "satellite_acquisition_end": observation.acquisition_end.isoformat(),
        "satellite_available_at": observation.available_at.isoformat(),
        "satellite_center_used": False,
        "fix_id": fix.fix_id,
        "fix_storm_id": fix.storm_id,
        "fix_technique": fix.technique,
        "fix_issue_time": _iso(fix.issue_time),
        "fix_valid_time": fix.valid_time.isoformat(),
        "fix_available_at": fix.available_at.isoformat(),
        "center_lat": fix.center_lat,
        "center_lon": fix.center_lon,
        "center_source": "operational_fix",
        "best_track_used": False,
        "ibtracs_used": False,
        "causal_ordering": {
            "fix_available_at_le_satellite_available_at": fix.available_at
            <= observation.available_at,
            "fix_valid_time_le_satellite_acquisition_end": fix.valid_time
            <= observation.acquisition_end,
        },
    }


def _choose_match(
    observation: ObservationRecord, fixes: tuple[AtcfOperationalFix, ...]
) -> AtcfOperationalFix | None:
    """Choose match."""
    eligible = []
    for fix in fixes:
        if fix.storm_id != observation.storm_id:
            continue
        if observation.available_at is None or fix.available_at is None:
            continue
        if fix.available_at > observation.available_at:
            continue
        if fix.valid_time > observation.acquisition_end:
            continue
        if fix.issue_time is not None and fix.issue_time > observation.available_at:
            continue
        eligible.append(fix)
    if not eligible:
        return None
    eligible.sort(
        key=lambda fix: (fix.valid_time, fix.available_at or fix.valid_time, fix.fix_id)
    )
    return eligible[-1]


def _render_audit(audit: dict[str, Any]) -> str:
    """Summarize the recorded evidence for human review."""
    coverage = audit["source_coverage"]
    totals = audit["totals"]
    lines = [
        "AIFS-TCINT operational ATCF A-deck cycle/availability audit",
        "===============================================================",
        f"run_id: {audit['run_id']}",
        f"acquisition_manifest: {audit['upstream']['acquisition_manifest_path']}",
        f"temporal_verified_path: {audit['upstream']['temporal_verified_path']}",
        "",
        "Source coverage",
        "---------------",
        f"raw A-deck sources:       {coverage['raw_a_deck_sources']}",
        f"storm IDs:                {', '.join(coverage['source_storm_ids'])}",
        f"selected techniques:      {', '.join(coverage['selected_techniques'])}",
        "cycle time range:         "
        f"{coverage['fix_cycle_time_min']} to {coverage['fix_cycle_time_max']}",
        f"parsed rows:              {coverage['parsed_rows']}",
        f"deduplicated fixes:       {coverage['fixes']}",
        "",
        "Satellite reconciliation",
        "------------------------",
        f"satellite observations:   {totals['satellite_observations_considered']}",
        f"causal matches:           {totals['matched_satellite_observations']}",
        f"unmatched observations:   {totals['unmatched_satellite_observations']}",
        f"exclusions:               {audit['excluded_satellite_observations']}",
        "",
        "Boundary",
        "--------",
        "selected tau-0 center techniques: "
        + "; ".join(coverage["selected_techniques"])
        + ";",
        "unselected CARQ/OFCL tau-0 rows remain audit counts only.",
        "ATCF DTG is cycle/valid time only; issue and availability remain unverified.",
        "Satellite matches require explicit observation and fix availability timestamps.",
        "NHC revision caveat: this does not prove real-time dissemination.",
        "B-deck, IBTrACS, satellite filename centers, crops, and",
        "feature tensors are not used.",
        f"all_invariants_hold:      {audit['invariants']['all_invariants_hold']}",
        "AUDIT_COMPLETE",
        "",
    ]
    return "\n".join(lines)


def build_operational_fix_evidence(
    acquisition_manifest: str | Path,
    temporal_audit: str | Path,
    *,
    selected_techniques: tuple[str, ...] = ("CARQ",),
    run_id: str | None = None,
    availability_mode: str = "unverified",
) -> OperationalFixEvidence:
    """Build bounded fix evidence without inferring operational availability."""
    normalized_mode = str(availability_mode).strip().lower()
    if normalized_mode != "unverified":
        raise OperationalFixError(
            "availability mode must be 'unverified'; DTG/retrieval-time promotion is forbidden"
        )
    selected = tuple(dict.fromkeys(str(item).strip().upper() for item in selected_techniques))
    if not selected or any(not item for item in selected):
        raise OperationalFixError("selected techniques cannot be empty")
    manifest = load_acquisition_manifest(acquisition_manifest)
    temporal_dir, verified_path = _temporal_input(temporal_audit)
    try:
        observations = load_verified_observations(verified_path)
    except (TemporalAuditError, OSError, ValueError) as exc:
        raise OperationalFixError("could not load the completed temporal audit") from exc

    parsed_decks: list[AtcfDeckParse] = []
    raw_sources = [
        source for source in manifest.sources if source.get("role") == "raw_operational_a_deck"
    ]
    for source in raw_sources:
        parsed_decks.append(
            parse_atcf_a_deck(
                source["local_path"],
                expected_storm_id=source["expected_storm_id"],
                source_uri=source["local_path"],
                source_sha256=source["sha256"],
                selected_techniques=selected,
            )
        )
    fixes = tuple(
        sorted(
            (fix for parsed in parsed_decks for fix in parsed.fixes),
            key=lambda fix: (fix.storm_id, fix.cycle_time, fix.technique, fix.fix_id),
        )
    )
    if len({fix.fix_id for fix in fixes}) != len(fixes):
        raise OperationalFixError("duplicate operational-fix identifiers across sources")

    matches: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    for observation in observations:
        storm_fixes = tuple(fix for fix in fixes if fix.storm_id == observation.storm_id)
        if not storm_fixes:
            exclusions["no_matching_operational_deck"] += 1
            continue
        fix = _choose_match(observation, storm_fixes)
        if fix is None:
            exclusions["operational_fix_availability_unverified"] += 1
            continue
        matches.append(_match_row(observation, fix))

    candidate_counts: Counter[str] = Counter()
    technique_counts: Counter[str] = Counter()
    ignored_counts: Counter[str] = Counter()
    parsed_rows = 0
    blank_rows = 0
    for parsed in parsed_decks:
        parsed_rows += parsed.total_rows
        blank_rows += parsed.blank_rows
        technique_counts.update(parsed.technique_counts)
        candidate_counts.update(parsed.candidate_counts)
        ignored_counts.update(parsed.ignored_row_counts)
    source_storm_ids = sorted({fix.storm_id for fix in fixes})
    fix_min = min((fix.cycle_time for fix in fixes), default=None)
    fix_max = max((fix.cycle_time for fix in fixes), default=None)
    upstream = {
        "acquisition_manifest_path": _relative(manifest.path),
        "acquisition_manifest_sha256": manifest.sha256,
        "temporal_audit_sha256": _sha256_file(temporal_dir / "audit.json"),
        "temporal_verified_path": _relative(verified_path),
        "temporal_verified_sha256": _sha256_file(verified_path),
    }
    audit: dict[str, Any] = {
        "product": OPERATIONAL_FIX_PRODUCT,
        "schema": OPERATIONAL_FIX_SCHEMA,
        "run_id": run_id or "operational-fix-evidence",
        "upstream": upstream,
        "source_coverage": {
            "raw_a_deck_sources": len(raw_sources),
            "source_storm_ids": source_storm_ids,
            "selected_techniques": list(selected),
            "fix_cycle_time_min": _iso(fix_min),
            "fix_cycle_time_max": _iso(fix_max),
            "parsed_rows": parsed_rows,
            "parsed_blank_rows": blank_rows,
            "fixes": len(fixes),
            "technique_counts": dict(sorted(technique_counts.items())),
            "candidate_row_counts": dict(sorted(candidate_counts.items())),
            "ignored_row_counts": dict(sorted(ignored_counts.items())),
        },
        "totals": {
            "fixes": len(fixes),
            "satellite_observations_considered": len(observations),
            "matched_satellite_observations": len(matches),
            "unmatched_satellite_observations": len(observations) - len(matches),
        },
        "excluded_satellite_observations": dict(sorted(exclusions.items())),
        "temporal_semantics": {
            "cycle_time": (
                "ATCF YYYYMMDDHH Warning Date-Time-Group / warning or forecast cycle; "
                "not an issue or availability timestamp"
            ),
            "valid_time": "cycle_time plus tau; tau-0 records are valid at the cycle DTG",
            "issue_time": "unverified; the preserved A-deck has no dissemination timestamp",
            "available_at": "unverified; the preserved A-deck has no dissemination timestamp",
            "satellite_match_time": (
                "ObservationRecord.available_at; acquisition_end is not used as a "
                "proxy when availability is unassigned"
            ),
            "availability_mode": normalized_mode,
            "archive_revision_caveat": (
                "NHC warns archived data can be revised; version history is unavailable, "
                "so the archive is not proof of real-time dissemination"
            ),
        },
        "identifier_contract": {
            "source_identity": "filename basin/cyclone/year and every row are cross-checked",
            "storm_join": "exact ATCF storm_id equality only",
            "aliases_or_best_track": False,
        },
        "claims": {
            "operational_tracker_records_parsed": True,
            "operational_fix_feed_available": bool(matches),
            "causal_centers_available": bool(matches),
            "realtime_dissemination_proven": False,
            "best_track_used": False,
            "ibtracs_used": False,
            "satellite_centers_used": False,
            "derived_sar_fix_used": False,
            "crop_inputs_emitted": False,
            "feature_inputs_emitted": False,
        },
        "invariants": {
            "all_fix_identifiers_exact": True,
            "all_matches_same_storm": all(
                row["satellite_storm_id"] == row["fix_storm_id"] for row in matches
            ),
            "all_matches_causal": all(
                row["causal_ordering"]["fix_available_at_le_satellite_available_at"]
                and row["causal_ordering"]["fix_valid_time_le_satellite_acquisition_end"]
                for row in matches
            ),
            "cycle_time_semantics_recorded": True,
            "no_unverified_availability_used": all(
                fix.available_at is not None
                for fix in fixes
                if fix.fix_id in {row["fix_id"] for row in matches}
            ),
            "no_best_track_or_ibtracs_fields": True,
            "raw_hashes_verified": True,
            "archive_revision_history_unavailable": True,
            "all_invariants_hold": True,
        },
    }
    audit["invariants"]["all_invariants_hold"] = all(
        value is True for value in audit["invariants"].values()
    )
    audit_text = _render_audit(audit)
    return OperationalFixEvidence(
        fixes=fixes,
        matches=tuple(matches),
        audit=audit,
        audit_text=audit_text,
    )


def _artifact_contract(payloads: dict[str, bytes]) -> dict[str, Any]:
    """Return the provenance and file checks required for a complete artifact."""
    return {
        "schema": OPERATIONAL_FIX_SCHEMA,
        "files": {
            name: {"bytes": len(payloads[name]), "sha256": _sha256_bytes(payloads[name])}
            for name in (*_EVIDENCE_FILES,)
        },
    }


def _atomic_bytes(path: Path, payload: bytes) -> None:
    """Write one artifact file through a same-directory temporary file."""
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def write_operational_fix_evidence(
    result: OperationalFixEvidence, destination: str | Path
) -> dict[str, Path]:
    """Atomically publish an immutable operational-fix evidence directory."""
    if result.audit.get("invariants", {}).get("all_invariants_hold") is not True:
        raise OperationalFixError("refusing to write failed operational-fix evidence")
    output = _confined(destination, must_exist=False, field="operational-fix evidence output")
    if output.exists() or output.is_symlink():
        raise OperationalFixError(f"refusing to overwrite operational-fix evidence: {output}")
    output.mkdir(parents=True, exist_ok=False)
    payloads = {
        "fixes.json": _json_bytes(result.fixes_payload()),
        "matches.json": _json_bytes(result.matches_payload()),
        "audit.txt": result.audit_text.encode("utf-8"),
    }
    marker = dict(result.audit)
    marker["artifact_contract"] = _artifact_contract(payloads)
    payloads["audit.json"] = _json_bytes(marker)
    paths = {name: output / name for name in payloads}
    try:
        for name in ("fixes.json", "matches.json", "audit.txt", "audit.json"):
            _atomic_bytes(paths[name], payloads[name])
    except Exception:
        for path in output.iterdir():
            if path.is_file() or path.is_symlink():
                path.unlink(missing_ok=True)
        raise
    return {
        "fixes": paths["fixes.json"],
        "matches": paths["matches.json"],
        "audit_txt": paths["audit.txt"],
        "audit": paths["audit.json"],
    }


def _read_artifact_file(directory: Path, name: str) -> bytes:
    """Read artifact file."""
    path = directory / name
    if path.is_symlink() or not path.is_file():
        raise OperationalFixError(f"operational-fix evidence file is not regular: {name}")
    try:
        return path.read_bytes()
    except OSError as exc:
        raise OperationalFixError(
            f"could not read operational-fix evidence file: {name}"
        ) from exc


def load_operational_fix_evidence(path: str | Path) -> OperationalFixEvidence:
    """Reload evidence only when its payload and rebuilt upstream evidence agree."""
    directory = _confined(path, must_exist=True, field="operational-fix evidence directory")
    if directory.is_symlink() or not directory.is_dir():
        raise OperationalFixError(
            "operational-fix evidence directory has symlinks or is not a directory"
        )
    entries = list(directory.iterdir())
    if any(entry.name.endswith(".tmp") for entry in entries):
        raise OperationalFixError("operational-fix evidence contains temporary files")
    expected = {"fixes.json", "matches.json", "audit.txt", "audit.json"}
    if {entry.name for entry in entries} != expected:
        raise OperationalFixError("operational-fix evidence has unexpected files")
    fixes_bytes = _read_artifact_file(directory, "fixes.json")
    matches_bytes = _read_artifact_file(directory, "matches.json")
    audit_text_bytes = _read_artifact_file(directory, "audit.txt")
    marker_bytes = _read_artifact_file(directory, "audit.json")
    try:
        fixes_payload = json.loads(fixes_bytes)
        matches_payload = json.loads(matches_bytes)
        marker = json.loads(marker_bytes)
        audit_text = audit_text_bytes.decode("utf-8")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OperationalFixError("operational-fix evidence is not valid JSON/text") from exc
    if not isinstance(marker, dict) or marker.get("product") != OPERATIONAL_FIX_PRODUCT:
        raise OperationalFixError("not an operational-fix evidence artifact")
    contract = marker.get("artifact_contract")
    if contract != _artifact_contract(
        {
            "fixes.json": fixes_bytes,
            "matches.json": matches_bytes,
            "audit.txt": audit_text_bytes,
        }
    ):
        raise OperationalFixError("operational-fix evidence hash mismatch")
    if not isinstance(fixes_payload, list) or not isinstance(matches_payload, list):
        raise OperationalFixError("operational-fix evidence payloads must be lists")
    upstream = marker.get("upstream")
    coverage = marker.get("source_coverage")
    semantics = marker.get("temporal_semantics")
    if (
        not isinstance(upstream, dict)
        or not isinstance(coverage, dict)
        or not isinstance(semantics, dict)
    ):
        raise OperationalFixError("operational-fix evidence marker is incomplete")
    manifest_path = upstream.get("acquisition_manifest_path")
    temporal_path = upstream.get("temporal_verified_path")
    selected = coverage.get("selected_techniques")
    run_id = marker.get("run_id")
    mode = semantics.get("availability_mode")
    if (
        not isinstance(manifest_path, str)
        or not isinstance(temporal_path, str)
        or not isinstance(selected, list)
        or not isinstance(run_id, str)
        or not isinstance(mode, str)
    ):
        raise OperationalFixError("operational-fix evidence upstream provenance is incomplete")
    try:
        rebuilt = build_operational_fix_evidence(
            manifest_path,
            temporal_path,
            selected_techniques=tuple(selected),
            run_id=run_id,
            availability_mode=mode,
        )
    except OperationalFixError:
        raise
    except Exception as exc:
        raise OperationalFixError("operational-fix evidence cannot be rebuilt") from exc
    if (
        fixes_payload != rebuilt.fixes_payload()
        or matches_payload != rebuilt.matches_payload()
    ):
        raise OperationalFixError("operational-fix evidence payload does not reproduce")
    if audit_text != rebuilt.audit_text:
        raise OperationalFixError("human audit does not reproduce")
    expected_marker = dict(rebuilt.audit)
    expected_marker["artifact_contract"] = contract
    if marker != expected_marker:
        raise OperationalFixError("operational-fix evidence audit does not reproduce")
    return rebuilt


__all__ = [
    "ACQUISITION_SCHEMA",
    "AtcfDeckParse",
    "AtcfOperationalFix",
    "LoadedAcquisitionManifest",
    "OPERATIONAL_FIX_PRODUCT",
    "OPERATIONAL_FIX_SCHEMA",
    "OperationalFixError",
    "OperationalFixEvidence",
    "build_operational_fix_evidence",
    "load_acquisition_manifest",
    "load_operational_fix_evidence",
    "parse_atcf_a_deck",
    "write_operational_fix_evidence",
]
