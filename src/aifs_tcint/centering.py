"""Causal storm-center selection (PLAN.md §Causal data contract, storm centering).

At a given ``as_of`` instant, choose a crop center for one storm from a pool of causal
candidates. Precedence follows the PLAN storm-centering rule:

1. the latest *available* operational-fix position (a FIX-modality observation),
2. else the latest available AIFS-track position,
3. else the latest available causal extrapolation.

A candidate is eligible only when both ``available_time <= as_of`` (the causal
availability gate, consistent with ``aifs_tcint.schema.select_available``) and
``valid_time <= as_of`` (the causal validity gate) hold. The validity gate prevents a
future-valid position -- e.g. an AIFS-track or extrapolation point whose lead time is
ahead of ``as_of`` but that is already available at issuance -- from centering an
earlier crop. Non-causal sources (``best_track``, ``ibtracs``, ``filename_unknown``)
can never become candidates, naive datetimes are rejected, and non-finite/out-of-range
coordinates are rejected. Best-track fields are kept entirely outside this API: a center
is just ``lat``/``lon`` tagged by its causal ``source``.

Selection is a pure function of the candidate set: it does not mutate its inputs and is
invariant under reordering. When no eligible candidate exists it returns ``None`` rather
than fabricating a center.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime

from aifs_tcint.schema import (
    CAUSAL_CENTER_SOURCES,
    Modality,
    ObservationRecord,
)

# Source precedence for centering: operational fix first, then AIFS track, then a causal
# extrapolation. This enumerates CAUSAL_CENTER_SOURCES in precedence order; non-causal
# sources are rejected at CenterCandidate construction and never reach selection.
SOURCE_PRECEDENCE: tuple[str, ...] = (
    "operational_fix",
    "aifs_track",
    "causal_extrapolation",
)


def _as_utc(dt: datetime) -> datetime:
    """Return ``dt`` normalized to aware UTC, rejecting naive datetimes."""
    if dt.tzinfo is None:
        raise ValueError(f"naive datetime not allowed: {dt!r}; use timezone-aware UTC")
    return dt.astimezone(UTC)


def _valid_coords(lat: float, lon: float) -> bool:
    """Return whether coordinates are finite and within geophysical ranges."""
    return (
        math.isfinite(lat)
        and math.isfinite(lon)
        and -90.0 <= lat <= 90.0
        and -180.0 <= lon <= 180.0
    )


@dataclass(frozen=True)
class CenterCandidate:
    """An immutable, validated causal center candidate for one storm.

    ``valid_time`` is the instant the position applies to (a fix's observation time, an
    AIFS track point's valid lead time) and is the causal validity gate
    (``valid_time <= as_of``). ``available_time`` is when it became usable and is the
    causal availability gate (``available_time <= as_of``); both gates must hold for a
    candidate to be selected. Both fields must be UTC-aware.
    """

    candidate_id: str
    storm_id: str
    source: str
    valid_time: datetime
    available_time: datetime
    lat: float
    lon: float

    def __post_init__(self) -> None:
        """Normalize times and validate the centre candidate."""
        if not self.candidate_id:
            raise ValueError("candidate_id must be non-empty")
        if not self.storm_id:
            raise ValueError("storm_id must be non-empty")
        if self.source not in CAUSAL_CENTER_SOURCES:
            raise ValueError(f"non-causal/unknown center source not allowed: {self.source!r}")
        object.__setattr__(self, "valid_time", _as_utc(self.valid_time))
        object.__setattr__(self, "available_time", _as_utc(self.available_time))
        if not _valid_coords(self.lat, self.lon):
            raise ValueError(f"invalid center coordinates: lat={self.lat!r} lon={self.lon!r}")


@dataclass(frozen=True)
class CenterPosition:
    """The selected causal crop center for one storm at one ``as_of`` instant."""

    candidate_id: str
    storm_id: str
    source: str
    valid_time: datetime
    available_time: datetime
    lat: float
    lon: float

    def __post_init__(self) -> None:
        """Normalize times and validate the selected centre."""
        if self.source not in CAUSAL_CENTER_SOURCES:
            raise ValueError(f"non-causal/unknown center source not allowed: {self.source!r}")
        object.__setattr__(self, "valid_time", _as_utc(self.valid_time))
        object.__setattr__(self, "available_time", _as_utc(self.available_time))
        if not _valid_coords(self.lat, self.lon):
            raise ValueError(f"invalid center coordinates: lat={self.lat!r} lon={self.lon!r}")


def candidate_from_observation_record(
    rec: ObservationRecord,
) -> CenterCandidate | None:
    """Adapt a FIX-modality ``ObservationRecord`` into an ``operational_fix`` candidate.

    Returns ``None`` (the record is not an appropriate operational fix) when the record
    is not a FIX observation, has a non-causal or non-fix ``center_source``, has no
    availability time, or carries invalid coordinates. Best-track, IBTrACS, and
    filename-unknown records therefore never produce a candidate, and a non-FIX
    observation can never be selected as an operational fix. AIFS-track and
    causal-extrapolation candidates are not derived from observation records here;
    construct them directly from AIFS track points or extrapolation outputs.
    """
    if rec.modality is not Modality.FIX:
        return None
    if rec.center_source != "operational_fix":
        return None
    if rec.available_at is None:
        return None
    if not _valid_coords(rec.center_lat, rec.center_lon):
        return None
    return CenterCandidate(
        candidate_id=rec.observation_id,
        storm_id=rec.storm_id,
        source="operational_fix",
        valid_time=rec.acquisition_end,
        available_time=rec.available_at,
        lat=rec.center_lat,
        lon=rec.center_lon,
    )


def _latest(pool: list[CenterCandidate]) -> CenterCandidate:
    """Pick the latest candidate: max valid_time, then max available_time, then min id.

    The tie-break is a total order on candidate fields, so it is independent of the
    input ordering of ``pool``. "Latest" is by ``valid_time`` (the most recent storm
    position) among candidates already gated as available and valid.
    """
    best = max((c.valid_time, c.available_time) for c in pool)
    tied = [c for c in pool if (c.valid_time, c.available_time) == best]
    return min(tied, key=lambda c: c.candidate_id)


def select_center(
    candidates: Iterable[CenterCandidate],
    *,
    storm_id: str,
    as_of: datetime,
) -> CenterPosition | None:
    """Select the causal crop center for ``storm_id`` that is available and valid by ``as_of``.

    Applies the PLAN precedence (operational fix -> AIFS track -> causal extrapolation)
    and, within the highest-precedence source that has any eligible candidate, returns
    the latest position. A candidate is eligible only if it belongs to ``storm_id`` and
    satisfies both ``available_time <= as_of`` and ``valid_time <= as_of``. Candidates
    that are not yet available, or whose validity is in the future (e.g. an
    already-available AIFS-track or extrapolation point with a lead time ahead of
    ``as_of``), are ignored, so injecting them cannot change the result. The input
    iterable is not mutated and the result is independent of input order. Returns
    ``None`` when no candidate is eligible rather than fabricating a center.
    """
    if not storm_id:
        raise ValueError("storm_id must be non-empty")
    as_of = _as_utc(as_of)
    eligible = [
        c
        for c in candidates
        if c.storm_id == storm_id and c.available_time <= as_of and c.valid_time <= as_of
    ]
    for source in SOURCE_PRECEDENCE:
        pool = [c for c in eligible if c.source == source]
        if pool:
            winner = _latest(pool)
            return CenterPosition(
                candidate_id=winner.candidate_id,
                storm_id=winner.storm_id,
                source=winner.source,
                valid_time=winner.valid_time,
                available_time=winner.available_time,
                lat=winner.lat,
                lon=winner.lon,
            )
    return None
