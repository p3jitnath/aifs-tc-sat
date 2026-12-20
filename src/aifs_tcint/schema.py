"""Causal schemas for AIFS-TCINT (PLAN.md §Public interfaces and §Causal data contract).

These dataclasses are the interchange types between phases. They are deliberately
CSV/JSON-friendly so the manifest can be persisted and audited. By construction an
``ObservationRecord`` carries NO IBTrACS target fields and NO best-track center: those
are leakage sources (see project_context.md §4) and are regenerated causally in Phase 1.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any


def _utc(dt: datetime) -> datetime:
    """Represent a time in UTC before comparing observations."""
    if dt.tzinfo is None:
        raise ValueError(f"naive datetime not allowed: {dt!r}; use timezone-aware UTC")
    return dt.astimezone(UTC)


def _iso(dt: datetime | None) -> str:
    """Format the timestamp for the serialized record."""
    return "" if dt is None else _utc(dt).isoformat()


def _parse_iso(s: str) -> datetime | None:
    """Parse iso."""
    if not s or not s.strip():
        return None
    dt = datetime.fromisoformat(s)
    return _utc(dt)


def _parse_required_iso(s: str, field: str) -> datetime:
    """Parse a timestamp that the contract requires, rejecting empty input.

    ``_parse_iso`` returns ``None`` for an empty string, which is correct for optional
    fields (``product_created``, ``available_at``) but would silently produce ``None``
    for the required ``acquisition_start``/``acquisition_end`` fields and then surface as
    a confusing ``TypeError`` in ``__post_init__``. This helper fails fast with a clear
    message instead.
    """
    if not s or not s.strip():
        raise ValueError(f"required timestamp {field!r} is empty")
    return _utc(datetime.fromisoformat(s))


class Modality(StrEnum):
    """Satellite/fix modalities. ``FIX`` is the operational storm fix (agency estimate)."""

    GEO = "geo"
    PMW = "pmw"
    SAR = "sar"
    FIX = "fix"


# Center-position sources. Only the causal ones may feed an inference crop.
CAUSAL_CENTER_SOURCES = frozenset({"operational_fix", "aifs_track", "causal_extrapolation"})
NON_CAUSAL_CENTER_SOURCES = frozenset({"best_track", "ibtracs", "filename_unknown"})


class CausalityError(ValueError):
    """Raised when a record or episode violates the causal data contract."""


@dataclass(frozen=True)
class ObservationRecord:
    """One timestamped observation event usable only when ``available_at <= as_of``.

    ``available_at`` is scenario-specific and computed by ``AvailabilityScenario``. The
    record intentionally stores a ``center_source`` tag so auditors can reject
    non-causal centers; it never stores IBTrACS targets or best-track positions.
    """

    observation_id: str
    storm_id: str
    modality: Modality
    source: str  # e.g. "GOES-16_ABI", "GMI_GPM", "RCM-1_SAR"
    sensor: str  # e.g. "ABI", "GMI", "RCM-1"
    product: str  # e.g. "final", "CMI", "owi-cm"
    processing_level: str  # e.g. "L1b", "L2"
    acquisition_start: datetime
    acquisition_end: datetime
    uri: str  # relative to data root
    center_lat: float
    center_lon: float
    center_source: str  # one of CAUSAL/NON_CAUSAL center sources
    height: int = 0
    width: int = 0
    coverage_fraction: float = 0.0
    product_created: datetime | None = None
    available_at: datetime | None = None
    channels: list[str] = field(default_factory=list)
    channel_mask: dict[str, bool] = field(default_factory=dict)
    quality_flags: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Normalize timestamps and validate the observation record."""
        if not isinstance(self.modality, Modality):
            object.__setattr__(self, "modality", Modality(self.modality))
        # Normalize every timestamp to aware UTC so in-memory records and the serialized
        # form agree and comparisons are well defined. Naive datetimes are rejected.
        object.__setattr__(self, "acquisition_start", _utc(self.acquisition_start))
        object.__setattr__(self, "acquisition_end", _utc(self.acquisition_end))
        if self.product_created is not None:
            object.__setattr__(self, "product_created", _utc(self.product_created))
        if self.available_at is not None:
            object.__setattr__(self, "available_at", _utc(self.available_at))
        if self.acquisition_end < self.acquisition_start:
            raise ValueError(f"acquisition_end < acquisition_start for {self.observation_id}")
        if self.center_source not in (CAUSAL_CENTER_SOURCES | NON_CAUSAL_CENTER_SOURCES):
            raise ValueError(f"unknown center_source {self.center_source!r}")
        if self.available_at is not None and self.available_at < self.acquisition_end:
            raise CausalityError(
                f"available_at < acquisition_end for {self.observation_id}: "
                "an observation cannot be available before it is acquired"
            )

    @property
    def is_center_causal(self) -> bool:
        """Return whether the declared crop centre is causally available."""
        return self.center_source in CAUSAL_CENTER_SOURCES

    def to_dict(self) -> dict[str, str]:
        """Flat CSV row with JSON-encoded complex fields, no leakage columns."""
        return {
            "observation_id": self.observation_id,
            "storm_id": self.storm_id,
            "modality": self.modality.value,
            "source": self.source,
            "sensor": self.sensor,
            "product": self.product,
            "processing_level": self.processing_level,
            "acquisition_start": _iso(self.acquisition_start),
            "acquisition_end": _iso(self.acquisition_end),
            "product_created": _iso(self.product_created),
            "available_at": _iso(self.available_at),
            "uri": self.uri,
            "center_lat": repr(self.center_lat),
            "center_lon": repr(self.center_lon),
            "center_source": self.center_source,
            "is_center_causal": str(self.is_center_causal),
            "height": str(self.height),
            "width": str(self.width),
            "coverage_fraction": repr(self.coverage_fraction),
            "channels": json.dumps(self.channels),
            "channel_mask": json.dumps(self.channel_mask),
            "quality_flags": json.dumps(self.quality_flags, default=str),
            "provenance": json.dumps(self.provenance, default=str),
        }

    @classmethod
    def from_dict(cls, row: dict[str, str]) -> ObservationRecord:
        """Deserialize an observation record from a flat CSV row."""
        return cls(
            observation_id=row["observation_id"],
            storm_id=row["storm_id"],
            modality=Modality(row["modality"]),
            source=row["source"],
            sensor=row["sensor"],
            product=row["product"],
            processing_level=row["processing_level"],
            acquisition_start=_parse_required_iso(
                row["acquisition_start"], "acquisition_start"
            ),
            acquisition_end=_parse_required_iso(row["acquisition_end"], "acquisition_end"),
            product_created=_parse_iso(row.get("product_created", "")),
            available_at=_parse_iso(row.get("available_at", "")),
            uri=row["uri"],
            center_lat=float(row["center_lat"]),
            center_lon=float(row["center_lon"]),
            center_source=row["center_source"],
            height=int(row.get("height", 0) or 0),
            width=int(row.get("width", 0) or 0),
            coverage_fraction=float(row.get("coverage_fraction", 0) or 0.0),
            channels=json.loads(row.get("channels", "[]")),
            channel_mask=json.loads(row.get("channel_mask", "{}")),
            quality_flags=json.loads(row.get("quality_flags", "{}")),
            provenance=json.loads(row.get("provenance", "{}")),
        )


@dataclass(frozen=True)
class AvailabilityScenario:
    """Computes scenario-specific ``available_at`` per PLAN.md §Causal data contract.

    - acquisition_time: available_at = acquisition_end (all modalities)
    - pseudo_operational_geo: available_at = max(acquisition_end, product_created)
      (GEO only)
    - pseudo_operational_pmw_sar: available_at = acquisition_end + delay_hours
      (PMW/SAR only; delay must be non-negative)
    - validated_promotion: preserve an independently verified promotion timestamp
      already attached to a FIX record

    Products missing the timestamp required by a scenario are excluded (caller counts
    them). A negative delay or a modality/scenario mismatch is a contract violation and
    is rejected rather than silently producing a wrong availability time.
    """

    name: str
    rule: str
    delay_hours: float = 0.0

    def __post_init__(self) -> None:
        """Validate the availability scenario after initialization."""
        if self.delay_hours < 0:
            raise ValueError(
                f"negative delay_hours not allowed for scenario {self.name!r}: "
                f"{self.delay_hours}"
            )

    @property
    def evidence_scope(self) -> str:
        """Return the claim boundary attached to this availability rule.

        Acquisition-time and pseudo-operational rules are sensitivity experiments. They
        describe an assumed upper bound or latency, not verified operational delivery.
        Only an independently promoted FIX can carry the operational scope.
        """
        if self.rule == "validated_promotion":
            return "verified_operational_availability"
        if self.rule == "acquisition_time":
            return "acquisition_time_upper_bound_sensitivity"
        if self.rule in {"pseudo_operational_geo", "pseudo_operational_pmw_sar"}:
            return "pseudo_operational_latency_sensitivity"
        raise ValueError(f"unknown availability rule: {self.rule!r}")

    @property
    def operational_availability_verified(self) -> bool:
        """Whether this scenario is allowed to claim verified operational delivery."""
        return self.rule == "validated_promotion"

    def available_at(self, rec: ObservationRecord) -> datetime | None:
        """Resolve event availability under this scenario."""
        if self.rule == "acquisition_time":
            return rec.acquisition_end
        if self.rule == "validated_promotion":
            if rec.modality is not Modality.FIX:
                raise CausalityError(
                    "validated_promotion applies to FIX only, "
                    f"got modality {rec.modality.value} for {rec.observation_id}"
                )
            return rec.available_at
        if self.rule == "pseudo_operational_geo":
            if rec.modality is not Modality.GEO:
                raise CausalityError(
                    f"pseudo_operational_geo applies to GEO only, "
                    f"got modality {rec.modality.value} for {rec.observation_id}"
                )
            if rec.product_created is None:
                return None
            return max(rec.acquisition_end, rec.product_created)
        if self.rule == "pseudo_operational_pmw_sar":
            if rec.modality not in (Modality.PMW, Modality.SAR):
                raise CausalityError(
                    f"pseudo_operational_pmw_sar applies to PMW/SAR only, "
                    f"got modality {rec.modality.value} for {rec.observation_id}"
                )
            return rec.acquisition_end + timedelta(hours=self.delay_hours)
        raise ValueError(f"unknown availability rule: {self.rule!r}")


@dataclass(frozen=True)
class StormRecord:
    """A complete storm and its rolling-origin split assignment."""

    storm_id: str  # e.g. "AL092022" (ATCF id without trailing zero)
    sid: str  # IBTrACS SID, e.g. "2022231N25154"
    basin: str  # e.g. "AL", "EP", "WP", "IO", "SH"
    season: int
    name: str
    split: str  # "train" | "val" | "test" | "calibration"
    final_test_year: int | None = None  # which rolling-origin fold this split belongs to


@dataclass(frozen=True)
class ForecastEpisode:
    """One forecast episode anchored to a single AIFS initialization."""

    episode_id: str
    storm_id: str
    anchor_id: str  # AIFS initialization identifier
    issue_time: datetime  # +0 h issuance
    as_of_time: datetime  # current as-of (>= issue_time) for this snapshot
    causal_position_source: str
    available_observation_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Normalize times and enforce causal episode invariants."""
        object.__setattr__(self, "issue_time", _utc(self.issue_time))
        object.__setattr__(self, "as_of_time", _utc(self.as_of_time))
        if self.as_of_time < self.issue_time:
            raise CausalityError(f"as_of_time < issue_time for episode {self.episode_id}")
        if self.causal_position_source not in CAUSAL_CENTER_SOURCES:
            raise CausalityError(
                f"non-causal position source {self.causal_position_source!r} "
                f"for episode {self.episode_id}"
            )


@dataclass(frozen=True)
class ForecastResult:
    """A forecast at one issue/valid time, with the events and scenario that produced it."""

    model_version: str
    run_id: str
    storm_id: str
    issue_time: datetime
    valid_time: datetime
    wind_kt: float
    pressure_hpa: float
    ri_probability: float
    anchor_wind_kt: float
    anchor_pressure_hpa: float
    applied_observation_ids: tuple[str, ...] = ()
    scenario_name: str = ""

    def __post_init__(self) -> None:
        """Normalize times and validate forecast provenance."""
        object.__setattr__(self, "issue_time", _utc(self.issue_time))
        object.__setattr__(self, "valid_time", _utc(self.valid_time))
        if self.valid_time < self.issue_time:
            raise ValueError("valid_time < issue_time")
        if not (0.0 <= self.ri_probability <= 1.0):
            raise ValueError("ri_probability out of [0, 1]")


def select_available(
    records: list[ObservationRecord], as_of: datetime
) -> list[ObservationRecord]:
    """Return only records whose ``available_at`` is set and ``<= as_of`` (causal contract)."""
    as_of = _utc(as_of)
    return [r for r in records if r.available_at is not None and r.available_at <= as_of]
