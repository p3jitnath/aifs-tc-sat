"""Validated AIFS anchor and issue context for causal episode construction.

The AIFS anchor is a frozen retrospective hindcast input to an episode.  This module
keeps that boundary explicit: an anchor may provide an AIFS track for causal centering,
but it never establishes operational dissemination or availability and it cannot carry
targets or retrospective best-track positions.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..observations.centering import CenterCandidate
from ..paths import PathConfinementError, confine, workspace_root

ANCHOR_CONTEXT_PRODUCT = "aifs_tcint.aifs_anchor_context"
ANCHOR_CONTEXT_SCHEMA = "aifs_tcint.aifs_anchor_context.v1"
ANCHOR_CONTEXT_FILENAME = "anchor_context.json"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FORBIDDEN_KEYS = (
    "ibtrac",
    "best_track",
    "besttrack",
    "usa_wind",
    "usa_pres",
    "wmo_wind",
    "wmo_pres",
    "target_",
    "ri_label",
)
_ALLOWED_BOUNDARY_KEYS = frozenset({"best_track_used", "ibtracs_used", "target_fields_used"})
_TRACK_POINT_FIELDS = frozenset({"point_id", "valid_time", "available_at", "lat", "lon"})
_CONTEXT_FIELDS = frozenset(
    {
        "anchor_id",
        "storm_id",
        "initialization_time",
        "issue_time",
        "model_version",
        "source_uri",
        "source_sha256",
        "track_points",
        "provenance",
    }
)


class AIFSAnchorError(ValueError):
    """Raised when an AIFS anchor context cannot satisfy the causal contract."""


def _utc(value: datetime, field: str) -> datetime:
    """Represent a time in UTC before comparing observations."""
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise AIFSAnchorError(f"{field} must be timezone-aware")
    return value.astimezone(UTC)


def _timestamp(value: object, field: str) -> datetime:
    """Return the time value used by the event contract."""
    if not isinstance(value, str) or not value:
        raise AIFSAnchorError(f"{field} must be a non-empty ISO-8601 timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise AIFSAnchorError(f"{field} is not ISO-8601") from exc
    return _utc(parsed, field)


def _relative_uri(value: object, field: str) -> str:
    """Format the path for storage in a portable record."""
    if (
        not isinstance(value, str)
        or not value
        or Path(value).is_absolute()
        or "\\" in value
        or ".." in Path(value).parts
    ):
        raise AIFSAnchorError(f"{field} must be a confined relative POSIX path")
    return value


def _coordinates(lat: object, lon: object) -> tuple[float, float]:
    """Extract a latitude and longitude pair."""
    try:
        parsed_lat = float(lat)
        parsed_lon = float(lon)
    except (TypeError, ValueError) as exc:
        raise AIFSAnchorError("AIFS track coordinates must be numeric") from exc
    if (
        not math.isfinite(parsed_lat)
        or not math.isfinite(parsed_lon)
        or not -90.0 <= parsed_lat <= 90.0
        or not -180.0 <= parsed_lon <= 180.0
    ):
        raise AIFSAnchorError("AIFS track coordinates are outside geophysical bounds")
    return parsed_lat, parsed_lon


def _reject_forbidden_keys(value: object) -> None:
    """Reject forbidden keys."""
    if isinstance(value, Mapping):
        for key, nested in value.items():
            lowered = str(key).lower()
            if lowered not in _ALLOWED_BOUNDARY_KEYS and any(
                token in lowered for token in _FORBIDDEN_KEYS
            ):
                raise AIFSAnchorError(f"forbidden target/best-track field: {key!r}")
            _reject_forbidden_keys(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _reject_forbidden_keys(nested)


@dataclass(frozen=True)
class AIFSTrackPoint:
    """One AIFS forecast-track position available from the anchor issue."""

    point_id: str
    valid_time: datetime
    available_at: datetime
    lat: float
    lon: float

    def __post_init__(self) -> None:
        """Validate and normalize the track point after initialization."""
        if not isinstance(self.point_id, str) or not self.point_id:
            raise AIFSAnchorError("AIFS track point_id must be non-empty")
        object.__setattr__(self, "valid_time", _utc(self.valid_time, "valid_time"))
        object.__setattr__(self, "available_at", _utc(self.available_at, "available_at"))
        lat, lon = _coordinates(self.lat, self.lon)
        object.__setattr__(self, "lat", lat)
        object.__setattr__(self, "lon", lon)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the track point to JSON-compatible values."""
        return {
            "point_id": self.point_id,
            "valid_time": self.valid_time.isoformat(),
            "available_at": self.available_at.isoformat(),
            "lat": self.lat,
            "lon": self.lon,
        }

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> AIFSTrackPoint:
        """Construct a track point from a validated mapping."""
        if not isinstance(row, Mapping):
            raise AIFSAnchorError("AIFS track points must be objects")
        if set(row) != _TRACK_POINT_FIELDS:
            raise AIFSAnchorError("AIFS track point has unexpected fields")
        return cls(
            point_id=row.get("point_id"),
            valid_time=_timestamp(row.get("valid_time"), "valid_time"),
            available_at=_timestamp(row.get("available_at"), "available_at"),
            lat=row.get("lat"),
            lon=row.get("lon"),
        )


@dataclass(frozen=True)
class AIFSAnchorContext:
    """A provenance-bound AIFS initialization and its causal forecast track.

    The context is deliberately retrospective: it is valid for controlled hindcast
    replay, not evidence that an AIFS forecast was operationally available.  Every
    track point must already be available by ``issue_time`` while its validity time is
    still gated by the episode ``as_of_time`` during center selection.
    """

    anchor_id: str
    storm_id: str
    initialization_time: datetime
    issue_time: datetime
    model_version: str
    source_uri: str
    source_sha256: str
    track_points: tuple[AIFSTrackPoint, ...]
    provenance: dict[str, Any]

    def __post_init__(self) -> None:
        """Validate and normalize the anchor context after initialization."""
        if (
            not isinstance(self.anchor_id, str)
            or not isinstance(self.storm_id, str)
            or not self.anchor_id
            or not self.storm_id
        ):
            raise AIFSAnchorError("anchor_id and storm_id must be non-empty")
        if not isinstance(self.model_version, str) or not self.model_version:
            raise AIFSAnchorError("model_version must be non-empty")
        object.__setattr__(
            self,
            "initialization_time",
            _utc(self.initialization_time, "initialization_time"),
        )
        object.__setattr__(self, "issue_time", _utc(self.issue_time, "issue_time"))
        if self.initialization_time > self.issue_time:
            raise AIFSAnchorError("initialization_time cannot follow issue_time")
        object.__setattr__(self, "source_uri", _relative_uri(self.source_uri, "source_uri"))
        if not isinstance(self.source_sha256, str) or not _SHA256_RE.fullmatch(
            self.source_sha256
        ):
            raise AIFSAnchorError("source_sha256 must be a lowercase 64-character hash")
        try:
            points = tuple(self.track_points)
        except TypeError as exc:
            raise AIFSAnchorError("track_points must be iterable") from exc
        if not points:
            raise AIFSAnchorError("AIFS anchor context requires at least one track point")
        if any(not isinstance(point, AIFSTrackPoint) for point in points):
            raise AIFSAnchorError("track_points must contain AIFSTrackPoint values")
        if len({point.point_id for point in points}) != len(points):
            raise AIFSAnchorError("AIFS track point IDs must be unique")
        if len({point.valid_time for point in points}) != len(points):
            raise AIFSAnchorError("AIFS track valid times must be unique")
        if any(point.valid_time < self.issue_time for point in points):
            raise AIFSAnchorError("AIFS track cannot contain a point before issue_time")
        if any(point.available_at > self.issue_time for point in points):
            raise AIFSAnchorError("AIFS track point is not available at issue_time")
        if not any(point.valid_time == self.issue_time for point in points):
            raise AIFSAnchorError("AIFS anchor track must contain an issue-time point")
        object.__setattr__(
            self, "track_points", tuple(sorted(points, key=lambda p: p.valid_time))
        )
        if not isinstance(self.provenance, dict):
            raise AIFSAnchorError("anchor provenance must be an object")
        object.__setattr__(self, "provenance", dict(self.provenance))
        self._validate_provenance()

    def _validate_provenance(self) -> None:
        """Recheck the immutable-boundary claims before any context is consumed."""
        _reject_forbidden_keys(self.provenance)
        required_false = (
            "operational_availability_claim",
            "operational_availability_verified",
            "best_track_used",
            "ibtracs_used",
            "target_fields_used",
        )
        for field in required_false:
            if self.provenance.get(field) is not False:
                raise AIFSAnchorError(f"anchor provenance must set {field}=false")
        if self.provenance.get("data_boundary") != "retrospective_era5_hindcast":
            raise AIFSAnchorError(
                "AIFS anchor data_boundary must be retrospective_era5_hindcast"
            )
        if self.provenance.get("availability_evidence_scope") == (
            "verified_operational_availability"
        ):
            raise AIFSAnchorError(
                "AIFS anchor cannot carry verified operational availability scope"
            )

    def validate_episode(self, *, storm_id: str, anchor_id: str, issue_time: datetime) -> None:
        """Require an episode to use exactly this anchor's identity and issue time."""
        self._validate_provenance()
        normalized_issue = _utc(issue_time, "episode issue_time")
        if storm_id != self.storm_id:
            raise AIFSAnchorError("episode storm_id does not match AIFS anchor context")
        if anchor_id != self.anchor_id:
            raise AIFSAnchorError("episode anchor_id does not match AIFS anchor context")
        if normalized_issue != self.issue_time:
            raise AIFSAnchorError("episode issue_time does not match AIFS anchor context")

    def center_candidates(self) -> tuple[CenterCandidate, ...]:
        """Convert the frozen track into causal-center candidates."""
        self._validate_provenance()
        return tuple(
            CenterCandidate(
                candidate_id=point.point_id,
                storm_id=self.storm_id,
                source="aifs_track",
                valid_time=point.valid_time,
                available_time=point.available_at,
                lat=point.lat,
                lon=point.lon,
            )
            for point in self.track_points
        )

    def metadata(self) -> dict[str, Any]:
        """Return compact provenance safe to copy into each episode snapshot."""
        self._validate_provenance()
        return {
            "anchor_id": self.anchor_id,
            "storm_id": self.storm_id,
            "initialization_time": self.initialization_time.isoformat(),
            "issue_time": self.issue_time.isoformat(),
            "model_version": self.model_version,
            "source_uri": self.source_uri,
            "source_sha256": self.source_sha256,
            "track_points": len(self.track_points),
            "data_boundary": self.provenance["data_boundary"],
            "operational_availability_claim": False,
            "operational_availability_verified": False,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the complete anchor context."""
        self._validate_provenance()
        return {
            "anchor_id": self.anchor_id,
            "storm_id": self.storm_id,
            "initialization_time": self.initialization_time.isoformat(),
            "issue_time": self.issue_time.isoformat(),
            "model_version": self.model_version,
            "source_uri": self.source_uri,
            "source_sha256": self.source_sha256,
            "track_points": [point.to_dict() for point in self.track_points],
            "provenance": dict(self.provenance),
        }

    @classmethod
    def from_dict(cls, row: Mapping[str, Any]) -> AIFSAnchorContext:
        """Construct an anchor context from a validated mapping."""
        if not isinstance(row, Mapping):
            raise AIFSAnchorError("AIFS anchor context must be an object")
        if set(row) != _CONTEXT_FIELDS:
            raise AIFSAnchorError("AIFS anchor context has unexpected fields")
        track_points = row.get("track_points")
        if not isinstance(track_points, list):
            raise AIFSAnchorError("AIFS anchor context track_points must be a list")
        provenance = row.get("provenance")
        if not isinstance(provenance, dict):
            raise AIFSAnchorError("AIFS anchor context provenance must be an object")
        return cls(
            anchor_id=row.get("anchor_id"),
            storm_id=row.get("storm_id"),
            initialization_time=_timestamp(
                row.get("initialization_time"), "initialization_time"
            ),
            issue_time=_timestamp(row.get("issue_time"), "issue_time"),
            model_version=row.get("model_version"),
            source_uri=row.get("source_uri"),
            source_sha256=row.get("source_sha256"),
            track_points=tuple(AIFSTrackPoint.from_dict(point) for point in track_points),
            provenance=provenance,
        )

    def verify_source(self) -> None:
        """Verify the immutable AIFS source named by this context."""
        self._validate_provenance()
        raw_source = workspace_root() / self.source_uri
        if raw_source.is_symlink():
            raise AIFSAnchorError("AIFS anchor source must not be a symlink")
        try:
            source = confine(raw_source, must_exist=True)
        except (FileNotFoundError, OSError, PathConfinementError, ValueError) as exc:
            raise AIFSAnchorError("AIFS anchor source is unavailable") from exc
        if source.is_symlink() or not source.is_file():
            raise AIFSAnchorError("AIFS anchor source must be a regular non-symlink file")
        actual = hashlib.sha256(source.read_bytes()).hexdigest()
        if actual != self.source_sha256:
            raise AIFSAnchorError("AIFS anchor source hash does not match context")


def _artifact_file(path: str | Path, *, must_exist: bool) -> Path:
    """Resolve a file belonging to the anchor artifact."""
    raw = Path(path)
    try:
        resolved = confine(raw, must_exist=must_exist)
    except (FileNotFoundError, OSError, PathConfinementError, ValueError) as exc:
        raise AIFSAnchorError(
            "AIFS anchor context path is not confined or unavailable"
        ) from exc
    if raw.is_symlink() or resolved.is_symlink():
        raise AIFSAnchorError("AIFS anchor context path must not be a symlink")
    if must_exist and not resolved.is_file():
        raise AIFSAnchorError("AIFS anchor context must be a regular file")
    return resolved


def load_aifs_anchor_context(path: str | Path) -> AIFSAnchorContext:
    """Load and verify a compact AIFS anchor context artifact."""
    artifact = _artifact_file(path, must_exist=True)
    try:
        payload = json.loads(artifact.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AIFSAnchorError(f"could not read AIFS anchor context: {exc}") from exc
    if not isinstance(payload, dict):
        raise AIFSAnchorError("AIFS anchor context artifact must be an object")
    if payload.get("product") != ANCHOR_CONTEXT_PRODUCT:
        raise AIFSAnchorError("wrong AIFS anchor context product")
    if payload.get("schema") != ANCHOR_CONTEXT_SCHEMA:
        raise AIFSAnchorError("wrong AIFS anchor context schema")
    if set(payload) != {"product", "schema", "context"}:
        raise AIFSAnchorError("AIFS anchor context artifact has unexpected fields")
    try:
        context = AIFSAnchorContext.from_dict(payload["context"])
        context.verify_source()
    except (KeyError, TypeError, ValueError, OSError) as exc:
        if isinstance(exc, AIFSAnchorError):
            raise
        raise AIFSAnchorError(f"invalid AIFS anchor context: {exc}") from exc
    return context


def write_aifs_anchor_context(context: AIFSAnchorContext, destination: str | Path) -> Path:
    """Publish one source-verified anchor context without overwriting an artifact."""
    context.verify_source()
    raw = Path(destination)
    if raw.is_symlink():
        raise AIFSAnchorError("AIFS anchor context destination must not be a symlink")
    resolved = confine(raw, must_exist=False)
    if resolved.exists() and resolved.is_dir():
        artifact = resolved / ANCHOR_CONTEXT_FILENAME
    elif resolved.suffix == ".json":
        artifact = resolved
    else:
        artifact = resolved / ANCHOR_CONTEXT_FILENAME
    artifact = confine(artifact, must_exist=False)
    if artifact.exists() or artifact.is_symlink():
        raise AIFSAnchorError(f"refusing to overwrite AIFS anchor context: {artifact}")
    artifact.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "product": ANCHOR_CONTEXT_PRODUCT,
        "schema": ANCHOR_CONTEXT_SCHEMA,
        "context": context.to_dict(),
    }
    temporary_fd, temporary_name = tempfile.mkstemp(
        prefix=f".{artifact.name}.", dir=artifact.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(temporary_fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, artifact)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return artifact


__all__ = [
    "ANCHOR_CONTEXT_FILENAME",
    "ANCHOR_CONTEXT_PRODUCT",
    "ANCHOR_CONTEXT_SCHEMA",
    "AIFSAnchorContext",
    "AIFSAnchorError",
    "AIFSTrackPoint",
    "load_aifs_anchor_context",
    "write_aifs_anchor_context",
]
