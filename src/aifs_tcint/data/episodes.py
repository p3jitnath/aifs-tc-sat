"""Causal availability resolution and forecast-episode snapshots.

This module turns already identified observations and causal center candidates into
deterministic snapshots. It deliberately does not discover operational fixes, infer
centers from filenames, or read target fields. A provisional filename manifest must
therefore be rejected until a separate audit marks its acquisition timestamps as
verified.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..observations.centering import (
    CenterCandidate,
    CenterPosition,
    candidate_from_observation_record,
    select_center,
)
from ..paths import confine
from ..schema import (
    CAUSAL_CENTER_SOURCES,
    AvailabilityScenario,
    CausalityError,
    ForecastEpisode,
    ObservationRecord,
    select_available,
)
from .anchors import AIFSAnchorContext

DEFAULT_CHECKPOINT_HOURS: tuple[int, ...] = (0, 3, 6, 12, 24)


def _utc(value: datetime) -> datetime:
    """Represent a time in UTC before comparing observations."""
    if value.tzinfo is None:
        raise ValueError(f"naive datetime not allowed: {value!r}; use timezone-aware UTC")
    return value.astimezone(UTC)


def _verified_acquisition(rec: ObservationRecord) -> bool:
    """Return whether an independent temporal audit verified acquisition times."""
    return rec.provenance.get("acquisition_time_verified") is True


def _verified_promotion(rec: ObservationRecord) -> bool:
    """Return whether a FIX record came from a validated promotion artifact."""
    provenance = rec.provenance
    identity = provenance.get("source_identity")
    boundary = provenance.get("causal_boundary")
    return (
        rec.modality.value == "fix"
        and provenance.get("promotion_artifact_verified") is True
        and provenance.get("promotion_product") == "aifs_tcint.operational_fix_promotion"
        and provenance.get("promotion_schema") == "aifs_tcint.operational_fix_promotion.v1"
        and provenance.get("identity_verified") is True
        and provenance.get("promotion_event_id") == rec.observation_id
        and provenance.get("availability_scenario")
        in {"independent_issue", "independent_dissemination", "independent_receipt"}
        and provenance.get("availability_status") == "verified"
        and provenance.get("availability_time_verified") is True
        and provenance.get("availability_evidence_scope")
        == "verified_operational_availability"
        and provenance.get("operational_availability_verified") is True
        and isinstance(provenance.get("promotion_provenance"), dict)
        and isinstance(identity, dict)
        and identity.get("event_id") == rec.observation_id
        and identity.get("fix_id") == rec.observation_id
        and isinstance(provenance.get("evidence_ids"), list)
        and bool(provenance["evidence_ids"])
        and isinstance(boundary, dict)
        and boundary.get("atcf_dtg_is_cycle_or_valid_only") is True
        and boundary.get("archive_retrieval_time_used_as_availability") is False
        and boundary.get("independent_issue_or_receipt_evidence_present") is True
        and boundary.get("causal_match_created") is True
    )


@dataclass(frozen=True)
class AvailabilityResolution:
    """Scenario-assigned records and explicit exclusions from that assignment."""

    scenario_name: str
    records: tuple[ObservationRecord, ...]
    excluded_by_reason: dict[str, int]


def resolve_availability(
    records: Iterable[ObservationRecord],
    scenario: AvailabilityScenario,
) -> AvailabilityResolution:
    """Assign scenario-specific availability without consuming provisional times.

    ``ObservationRecord`` timestamps from the current filename manifest are provisional
    and do not carry ``provenance["acquisition_time_verified"]``. Such records are
    excluded. This prevents the acquisition-time scenario from silently
    converting an unverified filename timestamp into causal evidence. Products missing
    a timestamp required by a scenario are excluded and counted, as required by PLAN.

    The input order is not part of the result: resolved records are sorted by
    ``(available_at, observation_id)``. A modality/rule mismatch remains an error rather
    than being silently treated as a missing product.
    """
    resolved: list[ObservationRecord] = []
    excluded: Counter[str] = Counter()
    for rec in records:
        # Validate the scenario rule before provenance filtering so a modality/rule
        # mismatch remains an error even for an otherwise unusable record.
        available_at = scenario.available_at(rec)
        if scenario.rule == "validated_promotion":
            if not _verified_promotion(rec):
                excluded["unverified_promotion_artifact"] += 1
                continue
        elif not _verified_acquisition(rec):
            excluded["unverified_acquisition_time"] += 1
            continue
        if available_at is None:
            excluded["missing_required_timestamp"] += 1
            continue
        if (
            scenario.rule == "pseudo_operational_geo"
            and rec.provenance.get("product_created_time_verified") is not True
        ):
            excluded["unverified_product_created_time"] += 1
            continue
        provenance = dict(rec.provenance)
        provenance["availability_scenario"] = scenario.name
        provenance["availability_time_verified"] = True
        provenance["availability_evidence_scope"] = scenario.evidence_scope
        provenance["operational_availability_verified"] = (
            scenario.operational_availability_verified
        )
        resolved.append(replace(rec, available_at=available_at, provenance=provenance))
    resolved.sort(key=lambda rec: (rec.available_at, rec.observation_id))
    return AvailabilityResolution(
        scenario_name=scenario.name,
        records=tuple(resolved),
        excluded_by_reason=dict(sorted(excluded.items())),
    )


@dataclass(frozen=True)
class CausalSnapshot:
    """One causal episode state at an issue/checkpoint time.

    ``observations`` contains the complete event set available at ``as_of_time`` for
    this storm and scenario. It is retained as immutable records so later model code
    can encode the set without reconstructing it from a future state.
    """

    episode: ForecastEpisode
    scenario_name: str
    as_of_time: datetime
    center: CenterPosition
    observations: tuple[ObservationRecord, ...]
    anchor_context: AIFSAnchorContext | None = None

    def __post_init__(self) -> None:
        """Normalize time and enforce snapshot causality invariants."""
        as_of = _utc(self.as_of_time)
        object.__setattr__(self, "as_of_time", as_of)
        if self.episode.as_of_time != as_of:
            raise CausalityError("snapshot as_of_time does not match its episode")
        if self.center.storm_id != self.episode.storm_id:
            raise CausalityError("snapshot center belongs to a different storm")
        if self.center.source not in CAUSAL_CENTER_SOURCES:
            raise CausalityError("snapshot center is not causal")
        if self.center.available_time > as_of or self.center.valid_time > as_of:
            raise CausalityError("snapshot center is not available and valid by as_of_time")
        if self.anchor_context is not None:
            try:
                self.anchor_context.validate_episode(
                    storm_id=self.episode.storm_id,
                    anchor_id=self.episode.anchor_id,
                    issue_time=self.episode.issue_time,
                )
            except ValueError as exc:
                raise CausalityError(f"invalid AIFS anchor context: {exc}") from exc
        observation_ids = tuple(rec.observation_id for rec in self.observations)
        if observation_ids != self.episode.available_observation_ids:
            raise CausalityError("snapshot observation IDs do not match its episode")
        if any(
            rec.storm_id != self.episode.storm_id
            or rec.available_at is None
            or rec.available_at > as_of
            for rec in self.observations
        ):
            raise CausalityError("snapshot contains an unavailable or cross-storm observation")

    def to_dict(self) -> dict[str, Any]:
        """Return compact JSON metadata without field arrays or target fields."""
        return {
            "episode_id": self.episode.episode_id,
            "storm_id": self.episode.storm_id,
            "anchor_id": self.episode.anchor_id,
            "issue_time": self.episode.issue_time.isoformat(),
            "as_of_time": self.as_of_time.isoformat(),
            "scenario_name": self.scenario_name,
            "anchor_context": (
                self.anchor_context.metadata() if self.anchor_context is not None else None
            ),
            "causal_position_source": self.episode.causal_position_source,
            "center": {
                "candidate_id": self.center.candidate_id,
                "source": self.center.source,
                "valid_time": self.center.valid_time.isoformat(),
                "available_time": self.center.available_time.isoformat(),
                "lat": self.center.lat,
                "lon": self.center.lon,
            },
            "available_observation_ids": list(self.episode.available_observation_ids),
        }


@dataclass(frozen=True)
class SnapshotBuildResult:
    """Snapshots plus enough audit information to state what was not built."""

    snapshots: tuple[CausalSnapshot, ...]
    audit: dict[str, Any]


def _checkpoint_times(
    issue_time: datetime, checkpoint_hours: Iterable[int]
) -> tuple[datetime, ...]:
    """Enumerate issue times for the forecast episode."""
    issue_time = _utc(issue_time)
    hours = tuple(checkpoint_hours)
    if any(type(hours_value) is not int for hours_value in hours):
        raise ValueError("checkpoint hours must be integers")
    if any(hours_value < 0 for hours_value in hours):
        raise ValueError("checkpoint hours must be non-negative")
    if len(set(hours)) != len(hours):
        raise ValueError("checkpoint hours must be unique")
    return tuple(issue_time + timedelta(hours=hours_value) for hours_value in sorted(hours))


def _candidate_pool(
    records: Iterable[ObservationRecord],
    candidates: Iterable[CenterCandidate],
) -> tuple[CenterCandidate, ...]:
    """Combine explicit AIFS/extrapolation candidates with honest FIX records."""
    combined: dict[str, CenterCandidate] = {}
    for candidate in candidates:
        if candidate.source == "operational_fix":
            raise CausalityError(
                "operational_fix candidates must come from FIX observation records"
            )
        if (
            candidate.candidate_id in combined
            and combined[candidate.candidate_id] != candidate
        ):
            raise CausalityError(f"conflicting center candidates: {candidate.candidate_id!r}")
        combined[candidate.candidate_id] = candidate
    for rec in records:
        candidate = candidate_from_observation_record(rec)
        if candidate is not None:
            if (
                candidate.candidate_id in combined
                and combined[candidate.candidate_id] != candidate
            ):
                raise CausalityError(
                    f"conflicting center candidates: {candidate.candidate_id!r}"
                )
            combined[candidate.candidate_id] = candidate
    return tuple(combined[key] for key in sorted(combined))


def build_causal_snapshots(
    records: Iterable[ObservationRecord],
    scenario: AvailabilityScenario,
    *,
    storm_id: str,
    anchor_id: str,
    issue_time: datetime,
    center_candidates: Iterable[CenterCandidate] = (),
    anchor_context: AIFSAnchorContext | None = None,
    checkpoint_hours: Iterable[int] = DEFAULT_CHECKPOINT_HOURS,
) -> SnapshotBuildResult:
    """Build deterministic snapshots at the requested checkpoints.

    Events sharing an ``available_at`` timestamp are included together because each
    snapshot applies the complete ``<= as_of`` set. A snapshot is omitted when no
    causal center exists; no filename, best-track, or retrospective center is
    fabricated. The audit distinguishes unavailable inputs from missing centers and
    explicitly reports whether a usable operational-fix candidate was present.
    """
    if not storm_id:
        raise ValueError("storm_id must be non-empty")
    if not anchor_id:
        raise ValueError("anchor_id must be non-empty")
    issue_time = _utc(issue_time)
    if anchor_context is not None:
        try:
            anchor_context.verify_source()
            anchor_context.validate_episode(
                storm_id=storm_id,
                anchor_id=anchor_id,
                issue_time=issue_time,
            )
        except ValueError as exc:
            raise CausalityError(f"invalid AIFS anchor context: {exc}") from exc
    checkpoints = _checkpoint_times(issue_time, checkpoint_hours)
    input_records = tuple(records)
    resolution = resolve_availability(
        input_records,
        scenario,
    )
    storm_records = tuple(rec for rec in resolution.records if rec.storm_id == storm_id)
    explicit_candidates = tuple(center_candidates)
    if anchor_context is not None:
        explicit_candidates += anchor_context.center_candidates()
    candidates = _candidate_pool(resolution.records, explicit_candidates)
    fix_candidates = tuple(
        c for c in candidates if c.storm_id == storm_id and c.source == "operational_fix"
    )
    snapshots: list[CausalSnapshot] = []
    excluded_snapshots: Counter[str] = Counter()

    for as_of in checkpoints:
        available = tuple(
            sorted(
                select_available(list(storm_records), as_of),
                key=lambda rec: (rec.available_at, rec.observation_id),
            )
        )
        center = select_center(candidates, storm_id=storm_id, as_of=as_of)
        if center is None:
            excluded_snapshots["no_causal_center"] += 1
            continue
        episode = ForecastEpisode(
            episode_id=f"{anchor_id}/{scenario.name}/{as_of:%Y%m%dT%H%M%S%z}",
            storm_id=storm_id,
            anchor_id=anchor_id,
            issue_time=issue_time,
            as_of_time=as_of,
            causal_position_source=center.source,
            available_observation_ids=tuple(rec.observation_id for rec in available),
        )
        snapshots.append(
            CausalSnapshot(
                episode=episode,
                scenario_name=scenario.name,
                as_of_time=as_of,
                center=center,
                observations=available,
                anchor_context=anchor_context,
            )
        )

    all_events_causal = all(
        rec.available_at is not None and rec.available_at >= rec.acquisition_end
        for snapshot in snapshots
        for rec in snapshot.observations
    )
    audit = {
        "product": "causal_episode_snapshots",
        "scenario_name": scenario.name,
        "availability_evidence_scope": scenario.evidence_scope,
        "storm_id": storm_id,
        "anchor_id": anchor_id,
        "issue_time": issue_time.isoformat(),
        "anchor_context": (anchor_context.metadata() if anchor_context is not None else None),
        "requested_checkpoints": len(checkpoints),
        "snapshots_built": len(snapshots),
        "resolved_records": len(resolution.records),
        "resolved_storm_records": len(storm_records),
        "excluded_records_by_reason": resolution.excluded_by_reason,
        "excluded_snapshots_by_reason": dict(sorted(excluded_snapshots.items())),
        "candidate_counts": {
            "all_causal": len(candidates),
            "operational_fix": len(fix_candidates),
        },
        "claims": {
            "operational_fix_feed_available": bool(fix_candidates),
            "causal_centers_available": bool(snapshots),
            "aifs_anchor_context_supplied": anchor_context is not None,
            "operational_availability_verified": scenario.operational_availability_verified,
            "acquisition_time_sensitivity": scenario.rule == "acquisition_time",
            "pseudo_operational_latency_sensitivity": scenario.rule
            in {"pseudo_operational_geo", "pseudo_operational_pmw_sar"},
            "best_track_used": False,
            "derived_sar_fix_used": False,
        },
        "invariants": {
            "all_events_available_by_as_of": all_events_causal,
            "all_centers_causal": all(
                snapshot.center.source in CAUSAL_CENTER_SOURCES for snapshot in snapshots
            ),
            "sensitivity_not_marked_operational": (
                scenario.operational_availability_verified
                or all(
                    record.provenance.get("operational_availability_verified") is False
                    for record in resolution.records
                )
            ),
            "anchor_context_matches_episode": all(
                snapshot.anchor_context is None
                or (
                    snapshot.anchor_context.anchor_id == anchor_id
                    and snapshot.anchor_context.storm_id == storm_id
                    and snapshot.anchor_context.issue_time == issue_time
                )
                for snapshot in snapshots
            ),
            "events_grouped_by_timestamp_atomically": True,
        },
    }
    return SnapshotBuildResult(snapshots=tuple(snapshots), audit=audit)


def _atomic_json(path: Path, payload: object) -> None:
    """Publish the JSON artifact through an atomic rename."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def write_snapshot_artifact(
    result: SnapshotBuildResult, dest_dir: str | Path
) -> dict[str, Path]:
    """Write compact snapshots and an audit under a confined workspace directory."""
    output_dir = confine(dest_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    snapshots_path = output_dir / "snapshots.json"
    audit_path = output_dir / "audit.json"
    _atomic_json(snapshots_path, [snapshot.to_dict() for snapshot in result.snapshots])
    _atomic_json(audit_path, result.audit)
    return {"snapshots": snapshots_path, "audit": audit_path}


__all__ = [
    "DEFAULT_CHECKPOINT_HOURS",
    "AvailabilityResolution",
    "CausalSnapshot",
    "SnapshotBuildResult",
    "build_causal_snapshots",
    "resolve_availability",
    "write_snapshot_artifact",
]
