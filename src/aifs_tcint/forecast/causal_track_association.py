"""Causal issue-time positions from authoritative ATCF A-deck records.

Only CARQ tau-0 identity and position fields are read.  Fields after the ATCF
longitude are deliberately not parsed because they contain intensity and other
information that is not needed to associate a global forecast track.
"""

from __future__ import annotations

import gzip
import hashlib
import math
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from ..paths import PathConfinementError, confine, workspace_root

_ATCF_FILENAME = re.compile(
    r"^a(?P<basin>al|ep|cp)(?P<number>\d{2})(?P<season>\d{4})\.dat\.gz$"
)
_DTG = re.compile(r"^\d{10}$")
_COORDINATE = re.compile(r"^(?P<value>[0-9]+(?:\.[0-9]+)?)(?P<hemisphere>[NSEW])$")


class OperationalFixError(ValueError):
    """Raised when an authoritative issue-time A-deck record is unusable."""


@dataclass(frozen=True)
class CausalIssuePosition:
    """One unique CARQ tau-0 issue-time position and its source evidence."""

    storm_id: str
    valid_time: datetime
    available_at: datetime
    lat: float
    lon: float
    source_uri: str
    source_sha256: str
    source_bytes: int
    duplicate_rows: int


def _regular_file(path: str | Path) -> Path:
    """Resolve a file and reject inputs that violate the workspace contract."""
    raw = Path(path)
    if raw.is_symlink():
        raise OperationalFixError("operational-fix source must not be a symlink")
    try:
        resolved = confine(raw, must_exist=True)
    except (FileNotFoundError, OSError, PathConfinementError, ValueError) as exc:
        raise OperationalFixError(
            "operational-fix source is not confined or unavailable"
        ) from exc
    if resolved.is_symlink() or not resolved.is_file():
        raise OperationalFixError("operational-fix source must be a regular file")
    return resolved


def _sha256_file(path: Path) -> str:
    """Compute a file digest without changing its contents."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _first_eight_atcf_fields(line: bytes) -> tuple[str, ...] | None:
    """Decode ATCF fields through longitude without parsing later fields."""
    fields: list[str] = []
    start = 0
    for index, value in enumerate(line):
        if value != ord(","):
            continue
        fields.append(line[start:index].decode("ascii", errors="strict").strip())
        start = index + 1
        if len(fields) == 7:
            break
    if len(fields) != 7:
        return None
    end = line.find(b",", start)
    if end < 0:
        end = len(line.rstrip(b"\r\n"))
    fields.append(line[start:end].decode("ascii", errors="strict").strip())
    return tuple(fields)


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
    if not math.isfinite(numeric):
        raise OperationalFixError("ATCF coordinate is non-finite")
    limit = 90.0 if latitude else 180.0
    if not -limit <= numeric <= limit:
        raise OperationalFixError("ATCF coordinate is outside its valid range")
    if latitude and hemisphere not in {"N", "S"}:
        raise OperationalFixError("ATCF latitude has an invalid hemisphere")
    if not latitude and hemisphere not in {"E", "W"}:
        raise OperationalFixError("ATCF longitude has an invalid hemisphere")
    return numeric


def _storm_id_from_filename(path: Path) -> str:
    """Recover the cyclone identifier encoded in the track filename."""
    match = _ATCF_FILENAME.fullmatch(path.name)
    if match is None:
        raise OperationalFixError(f"unexpected ATCF source filename: {path.name}")
    return f"{match.group('basin').upper()}{match.group('number')}{match.group('season')}"


def _normalise_time(value: datetime) -> datetime:
    """Normalise time."""
    if value.tzinfo is None:
        raise OperationalFixError("cycle time must be timezone-aware")
    return value.astimezone(UTC)


def read_causal_tau0_positions(
    source_path: str | Path,
    *,
    storm_id: str,
    cycle_time: datetime,
) -> tuple[CausalIssuePosition, ...]:
    """Read unique CARQ tau-0 positions for exactly one issue-time cycle.

    The parser filters on the cycle DTG before reading any position and never
    parses fields after ATCF longitude.  Duplicate CARQ rows are retained as a
    count; distinct positions are returned separately so association can fail
    closed instead of choosing one silently.
    """
    path = _regular_file(source_path)
    normalized_time = _normalise_time(cycle_time)
    expected_storm_id = storm_id.strip().upper()
    if _storm_id_from_filename(path) != expected_storm_id:
        raise OperationalFixError("ATCF source filename does not match storm identity")

    positions: dict[tuple[float, float], int] = {}
    try:
        with gzip.open(path, "rb") as handle:
            for raw_line in handle:
                try:
                    fields = _first_eight_atcf_fields(raw_line)
                except UnicodeDecodeError as exc:
                    raise OperationalFixError("ATCF source has a non-ASCII prefix") from exc
                if fields is None:
                    continue
                (
                    basin,
                    number,
                    dtg,
                    _technique_number,
                    technique,
                    tau,
                    raw_lat,
                    raw_lon,
                ) = fields
                if technique.upper() != "CARQ" or tau not in {"0", "+0", "00"}:
                    continue
                if not _DTG.fullmatch(dtg) or dtg != normalized_time.strftime("%Y%m%d%H"):
                    continue
                row_storm_id = f"{basin.upper()}{number.zfill(2)}{dtg[:4]}"
                if row_storm_id != expected_storm_id:
                    raise OperationalFixError("ATCF row identity does not match source storm")
                row_time = datetime.strptime(dtg, "%Y%m%d%H").replace(tzinfo=UTC)
                if row_time != normalized_time:
                    continue
                lat = _parse_coordinate(raw_lat, latitude=True)
                lon = _parse_coordinate(raw_lon, latitude=False)
                key = (lat, lon)
                positions[key] = positions.get(key, 0) + 1
    except OperationalFixError:
        raise
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise OperationalFixError("could not read the ATCF source") from exc

    source_uri = path.relative_to(workspace_root()).as_posix()
    source_sha256 = _sha256_file(path)
    return tuple(
        CausalIssuePosition(
            storm_id=expected_storm_id,
            valid_time=normalized_time,
            available_at=normalized_time,
            lat=lat,
            lon=lon,
            source_uri=source_uri,
            source_sha256=source_sha256,
            source_bytes=path.stat().st_size,
            duplicate_rows=count,
        )
        for (lat, lon), count in sorted(positions.items())
    )


def causal_issue_position_dict(position: CausalIssuePosition) -> dict[str, object]:
    """Serialize a causal issue-time position without target fields."""
    return {
        "storm_id": position.storm_id,
        "valid_time": position.valid_time.isoformat(),
        "available_at": position.available_at.isoformat(),
        "lat": position.lat,
        "lon": position.lon,
        "source_uri": position.source_uri,
        "source_sha256": position.source_sha256,
        "source_bytes": position.source_bytes,
        "duplicate_rows": position.duplicate_rows,
    }


__all__ = [
    "CausalIssuePosition",
    "OperationalFixError",
    "causal_issue_position_dict",
    "read_causal_tau0_positions",
]
