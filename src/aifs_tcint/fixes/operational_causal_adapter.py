"""Adapt validated operational-fix promotions into causal episode interfaces.

The promotion artifact is the only accepted upstream for this adapter.  Unpromoted
replay rows are never converted into ``ObservationRecord`` objects, and the adapter
does not discover, re-index, or infer timestamps from operational-fix sources.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..data.anchors import AIFSAnchorContext, load_aifs_anchor_context
from ..data.episodes import CausalSnapshot, build_causal_snapshots
from ..paths import confine, workspace_root
from ..schema import AvailabilityScenario, Modality, ObservationRecord
from .operational_availability import load_operational_fix_promotion

ADAPTER_PRODUCT = "aifs_tcint.operational_fix_causal_adapter"
ADAPTER_SCHEMA = "aifs_tcint.operational_fix_causal_adapter.v1"
ADAPTER_FILES = ("observations.json", "snapshots.json", "audit.txt")
_ADAPTER_ARTIFACT_FILES = (*ADAPTER_FILES, "audit.json")
PROMOTION_SCENARIO = "validated_promotion"
_IDENTITY_FIELDS = (
    "event_id",
    "fix_id",
    "storm_id",
    "technique",
    "tau_hours",
    "cycle_time",
    "valid_time",
    "source_uri",
    "source_sha256",
    "source_line_numbers",
)


class OperationalCausalAdapterError(ValueError):
    """Raised when a promotion cannot be adapted without weakening causality."""


@dataclass(frozen=True)
class OperationalCausalAdapterResult:
    """Causal FIX observations, episode snapshots, and their audit."""

    observations: tuple[ObservationRecord, ...]
    snapshots: tuple[CausalSnapshot, ...]
    audit: dict[str, Any]
    audit_text: str


def _json_bytes(payload: object) -> bytes:
    """Encode a reproducible JSON payload for persistence and hashing."""
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _sha256(payload: bytes) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    return hashlib.sha256(payload).hexdigest()


def _relative(path: Path) -> str:
    """Express the path relative to the workspace."""
    try:
        return path.relative_to(workspace_root()).as_posix()
    except ValueError as exc:
        raise OperationalCausalAdapterError(f"path is outside the workspace: {path}") from exc


def _confined_artifact_path(path: str | Path, *, must_exist: bool) -> Path:
    """Confine an artifact while rejecting a symlink at its final path."""
    raw = Path(path)
    if not raw.is_absolute():
        raw = workspace_root() / raw
    confined = confine(raw, must_exist=must_exist)
    if raw.is_symlink():
        raise OperationalCausalAdapterError(f"artifact path must not be a symlink: {path}")
    return confined


def _normalize_checkpoints(checkpoint_hours: object) -> tuple[int, ...]:
    """Normalize checkpoints."""
    try:
        checkpoints = tuple(checkpoint_hours)  # type: ignore[arg-type]
    except TypeError as exc:
        raise OperationalCausalAdapterError(
            "checkpoint_hours must be a non-empty iterable of integers"
        ) from exc
    if not checkpoints:
        raise OperationalCausalAdapterError("checkpoint_hours must not be empty")
    if any(type(value) is not int for value in checkpoints):
        raise OperationalCausalAdapterError("checkpoint_hours must contain integers")
    if any(value < 0 for value in checkpoints):
        raise OperationalCausalAdapterError("checkpoint_hours must be non-negative")
    if len(set(checkpoints)) != len(checkpoints):
        raise OperationalCausalAdapterError("checkpoint_hours must be unique")
    return tuple(sorted(checkpoints))


def _timestamp(value: object, field: str) -> datetime:
    """Return the time value used by the event contract."""
    if not isinstance(value, str):
        raise OperationalCausalAdapterError(f"promoted event {field} is not a timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise OperationalCausalAdapterError(f"promoted event {field} is not ISO-8601") from exc
    if parsed.tzinfo is None:
        raise OperationalCausalAdapterError(f"promoted event {field} is naive")
    return parsed.astimezone(UTC)


def _promoted_observation(
    event: dict[str, Any], promotion_audit: dict[str, Any]
) -> ObservationRecord:
    """Convert one loader-validated promoted row without changing its evidence."""
    if (
        event["event_id"] != event["fix_id"]
        or not event["evidence_ids"]
        or event["availability_status"] != "verified"
        or event["availability_scenario"]
        not in {
            "independent_issue",
            "independent_dissemination",
            "independent_receipt",
        }
        or any(
            event[field] is not True
            for field in (
                "causal_eligible",
                "episode_center_eligible",
                "crop_input_eligible",
                "model_input_eligible",
            )
        )
    ):
        raise OperationalCausalAdapterError("promotion row is not fully causal and verified")
    boundary = event["causal_boundary"]
    if (
        boundary["atcf_dtg_is_cycle_or_valid_only"] is not True
        or boundary["archive_retrieval_time_used_as_availability"] is not False
        or boundary["independent_issue_or_receipt_evidence_present"] is not True
        or boundary["causal_match_created"] is not True
    ):
        raise OperationalCausalAdapterError("promotion row violates its causal boundary")

    cycle_time = _timestamp(event["cycle_time"], "cycle_time")
    valid_time = _timestamp(event["valid_time"], "valid_time")
    available_at = _timestamp(event["available_at"], "available_at")
    if valid_time != cycle_time or available_at < valid_time:
        raise OperationalCausalAdapterError(
            "promoted FIX timing is not an exact tau-0 interval"
        )
    source_uri = event["source_uri"]
    if (
        not isinstance(source_uri, str)
        or Path(source_uri).is_absolute()
        or ".." in Path(source_uri).parts
    ):
        raise OperationalCausalAdapterError("promoted source URI is not confined")

    identity = {field: event[field] for field in _IDENTITY_FIELDS}
    provenance = {
        "promotion_artifact_verified": True,
        "promotion_product": promotion_audit["product"],
        "promotion_schema": promotion_audit["schema"],
        "promotion_provenance": promotion_audit["provenance"],
        "promotion_event_id": event["event_id"],
        "evidence_ids": list(event["evidence_ids"]),
        "availability_scenario": event["availability_scenario"],
        "availability_status": event["availability_status"],
        "availability_time_verified": True,
        "availability_evidence_scope": "verified_operational_availability",
        "operational_availability_verified": True,
        "identity_verified": True,
        "issue_time": event["issue_time"],
        "source_identity": identity,
        "causal_boundary": dict(boundary),
        "acquisition_interval_semantics": (
            "ATCF cycle/valid time only; not an availability or dissemination timestamp"
        ),
    }
    return ObservationRecord(
        observation_id=event["event_id"],
        storm_id=event["storm_id"],
        modality=Modality.FIX,
        source="NOAA/NHC",
        sensor="ATCF",
        product=event["technique"],
        processing_level="operational",
        acquisition_start=cycle_time,
        acquisition_end=valid_time,
        uri=source_uri,
        center_lat=event["center_lat"],
        center_lon=event["center_lon"],
        center_source="operational_fix",
        available_at=available_at,
        provenance=provenance,
    )


def _render_audit(audit: dict[str, Any]) -> str:
    """Summarize the recorded evidence for human review."""
    totals = audit["totals"]
    lines = [
        "AIFS-TCINT operational-fix causal adapter audit",
        "===============================================",
        f"promotion_artifact: {audit['provenance']['promotion_artifact']}",
        "",
        "Causal adapter",
        "---------------",
        f"aifs anchor artifact:              {audit['episode_context']['anchor_artifact']}",
        f"promoted events retained upstream: {totals['promoted_events']}",
        f"storm-selected promoted events:    {totals['selected_promoted_events']}",
        f"causal observations emitted:       {totals['causal_observations']}",
        f"causal snapshots emitted:          {totals['causal_snapshots']}",
        "",
        "Causal boundary",
        "---------------",
        "Only loader-validated promoted_events.json rows are adapted.",
        "Availability is copied from verified promotion evidence; ATCF DTG is not used.",
        "Archive retrieval, advisory nearby-time matching, directory mtime, B-deck, "
        "IBTrACS, best-track, retrospective, and satellite centers are not used.",
        f"all_invariants_hold: {audit['all_invariants_hold']}",
        "AUDIT_COMPLETE",
        "",
    ]
    return "\n".join(lines)


def build_operational_fix_causal_adapter(
    promotion_artifact: str | Path,
    *,
    anchor_artifact: str | Path | None = None,
    storm_id: str | None = None,
    anchor_id: str | None = None,
    issue_time: datetime | None = None,
    checkpoint_hours: tuple[int, ...] = (0, 3, 6, 12, 24),
) -> OperationalCausalAdapterResult:
    """Adapt one source-verified AIFS episode from a validated promotion.

    A zero-promotion artifact returns an honest zero-output result without an anchor.
    Supplying an anchor artifact builds the AIFS-only snapshots even when no promoted
    FIX is available. Any promoted event requires a loaded anchor artifact so a free-form
    ``anchor_id`` cannot make an unverified or invented AIFS episode look operational.
    """
    promotion_dir = _confined_artifact_path(promotion_artifact, must_exist=True)
    try:
        loaded = load_operational_fix_promotion(promotion_dir)
    except (OSError, TypeError, ValueError) as exc:
        raise OperationalCausalAdapterError(
            f"validated promotion artifact is invalid: {exc}"
        ) from exc
    promotion_audit = loaded["audit"]
    if promotion_audit.get("all_invariants_hold") is not True:
        raise OperationalCausalAdapterError("promotion artifact invariants are incomplete")
    promoted_events = tuple(loaded["promoted_events"])
    checkpoints = _normalize_checkpoints(checkpoint_hours)

    explicit_context = any(value is not None for value in (storm_id, anchor_id, issue_time))
    if explicit_context and (not isinstance(storm_id, str) or not storm_id):
        raise OperationalCausalAdapterError(
            "storm_id must be provided with complete episode context"
        )
    if explicit_context and (not isinstance(anchor_id, str) or not anchor_id):
        raise OperationalCausalAdapterError(
            "anchor_id must be provided with complete episode context"
        )
    if explicit_context and (
        not isinstance(issue_time, datetime) or issue_time.tzinfo is None
    ):
        raise OperationalCausalAdapterError(
            "issue_time must be an aware datetime with complete episode context"
        )

    anchor_path: Path | None = None
    anchor_context: AIFSAnchorContext | None = None
    anchor_artifact_sha256: str | None = None
    if anchor_artifact is not None:
        try:
            anchor_path = _confined_artifact_path(anchor_artifact, must_exist=True)
            anchor_context = load_aifs_anchor_context(anchor_path)
            anchor_artifact_sha256 = _sha256(anchor_path.read_bytes())
        except (OSError, TypeError, ValueError) as exc:
            raise OperationalCausalAdapterError(
                f"AIFS anchor artifact is invalid: {exc}"
            ) from exc

        if not explicit_context:
            storm_id = anchor_context.storm_id
            anchor_id = anchor_context.anchor_id
            issue_time = anchor_context.issue_time

    has_context = any(value is not None for value in (storm_id, anchor_id, issue_time))
    if promoted_events and not has_context:
        raise OperationalCausalAdapterError(
            "storm_id, anchor_id, and issue_time are required for promoted events"
        )
    promoted_storm_ids = {event["storm_id"] for event in promoted_events}
    if promoted_events and storm_id not in promoted_storm_ids:
        raise OperationalCausalAdapterError(
            f"storm_id {storm_id!r} has no promoted events in the promotion artifact"
        )
    if has_context and anchor_context is None:
        raise OperationalCausalAdapterError(
            "anchor_artifact is required for an anchored causal episode"
        )
    if anchor_context is not None:
        try:
            anchor_context.validate_episode(
                storm_id=storm_id or "",
                anchor_id=anchor_id or "",
                issue_time=issue_time,
            )
        except ValueError as exc:
            raise OperationalCausalAdapterError(
                f"AIFS anchor artifact does not match episode context: {exc}"
            ) from exc

    observations: tuple[ObservationRecord, ...] = ()
    snapshots: tuple[CausalSnapshot, ...] = ()
    episode_audit: dict[str, Any] | None = None
    selected_events = (
        tuple(event for event in promoted_events if event["storm_id"] == storm_id)
        if storm_id
        else ()
    )
    if anchor_context is not None and storm_id:
        observations = tuple(
            _promoted_observation(event, promotion_audit) for event in selected_events
        )
        snapshot_result = build_causal_snapshots(
            observations,
            AvailabilityScenario(name=PROMOTION_SCENARIO, rule=PROMOTION_SCENARIO),
            storm_id=storm_id,
            anchor_id=anchor_id or "",
            issue_time=issue_time,
            anchor_context=anchor_context,
            checkpoint_hours=checkpoints,
        )
        snapshots = snapshot_result.snapshots
        episode_audit = snapshot_result.audit

    provenance = promotion_audit["provenance"]
    audit = {
        "product": ADAPTER_PRODUCT,
        "schema": ADAPTER_SCHEMA,
        "provenance": {
            "promotion_artifact": _relative(promotion_dir),
            "promotion_product": promotion_audit["product"],
            "promotion_schema": promotion_audit["schema"],
            "promotion_provenance": provenance,
        },
        "episode_context": {
            "storm_id": storm_id,
            "anchor_id": anchor_id,
            "issue_time": issue_time.isoformat() if issue_time else None,
            "anchor_artifact": _relative(anchor_path) if anchor_path else None,
            "anchor_artifact_sha256": anchor_artifact_sha256,
            "anchor_context": (
                anchor_context.metadata() if anchor_context is not None else None
            ),
            "checkpoint_hours": list(checkpoints),
        },
        "totals": {
            "promoted_events": len(promoted_events),
            "selected_promoted_events": len(selected_events),
            "causal_observations": len(observations),
            "causal_snapshots": len(snapshots),
        },
        "claims": {
            "only_validated_promoted_events_consumed": True,
            "unverified_events_consumed": False,
            "verified_availability_preserved": True,
            "evidence_ids_preserved": True,
            "aifs_anchor_context_loaded": anchor_context is not None,
            "aifs_anchor_source_verified": anchor_context is not None,
            "aifs_anchor_artifact_integrity_bound": anchor_artifact_sha256 is not None,
            "retrospective_aifs_boundary_preserved": (
                anchor_context is None
                or anchor_context.provenance.get("data_boundary")
                == "retrospective_era5_hindcast"
            ),
            "atcf_dtg_used_as_availability": False,
            "archive_retrieval_time_used_as_availability": False,
            "advisory_nearby_time_matching_used": False,
            "directory_mtime_used_as_availability": False,
            "b_deck_used": False,
            "ibtracs_used": False,
            "best_track_used": False,
            "retrospective_center_used": False,
            "satellite_derived_center_used": False,
        },
        "invariants": {
            "upstream_promotion_invariants_hold": True,
            "only_promoted_events_adapted": len(observations) == len(selected_events),
            "observation_ids_preserved": all(
                rec.observation_id == event["event_id"]
                for rec, event in zip(observations, selected_events, strict=True)
            ),
            "evidence_ids_preserved": all(
                rec.provenance["evidence_ids"] == event["evidence_ids"]
                for rec, event in zip(observations, selected_events, strict=True)
            ),
            "verified_availability_preserved": all(
                rec.available_at == _timestamp(event["available_at"], "available_at")
                for rec, event in zip(observations, selected_events, strict=True)
            ),
            "anchor_context_bound_to_episode": (
                anchor_context is None
                or (
                    anchor_context.storm_id == storm_id
                    and anchor_context.anchor_id == anchor_id
                    and anchor_context.issue_time == issue_time
                )
            ),
            "anchor_artifact_required_for_episode": (
                not has_context or anchor_context is not None
            ),
            "all_snapshots_causal": all(
                (
                    snapshot.episode.causal_position_source == "operational_fix"
                    or (
                        snapshot.episode.causal_position_source == "aifs_track"
                        and snapshot.anchor_context is not None
                    )
                )
                and all(
                    rec.provenance.get("promotion_artifact_verified") is True
                    for rec in snapshot.observations
                )
                for snapshot in snapshots
            ),
            "zero_output_without_promoted_events": bool(promoted_events)
            or anchor_context is not None
            or (not observations and not snapshots),
            "forbidden_source_substitution": True,
        },
        "episode_audit": episode_audit,
    }
    audit["all_invariants_hold"] = all(audit["invariants"].values())
    return OperationalCausalAdapterResult(
        observations=observations,
        snapshots=snapshots,
        audit=audit,
        audit_text=_render_audit(audit),
    )


def _write_file(path: Path, payload: bytes) -> None:
    """Write file."""
    with path.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def write_operational_fix_causal_adapter(
    result: OperationalCausalAdapterResult,
    destination: str | Path,
) -> dict[str, Path]:
    """Atomically publish the adapter observations, snapshots, and audit."""
    if result.audit.get("all_invariants_hold") is not True or not result.audit_text.endswith(
        "AUDIT_COMPLETE\n"
    ):
        raise OperationalCausalAdapterError("refusing to publish failed adapter invariants")
    dest = _confined_artifact_path(destination, must_exist=False)
    if dest.exists() or dest.is_symlink():
        raise OperationalCausalAdapterError(f"refusing to overwrite adapter artifact: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    payloads = {
        "observations.json": _json_bytes([record.to_dict() for record in result.observations]),
        "snapshots.json": _json_bytes([snapshot.to_dict() for snapshot in result.snapshots]),
        "audit.txt": result.audit_text.encode("utf-8"),
    }
    marker = dict(result.audit)
    marker["artifact_contract"] = {
        "schema": ADAPTER_SCHEMA,
        "files": {
            name: {"bytes": len(payload), "sha256": _sha256(payload)}
            for name, payload in payloads.items()
        },
    }
    temporary = Path(tempfile.mkdtemp(prefix=f".{dest.name}.", dir=dest.parent))
    try:
        for name, payload in payloads.items():
            _write_file(temporary / name, payload)
        _write_file(temporary / "audit.json", _json_bytes(marker))
        load_operational_fix_causal_adapter(temporary)
        os.replace(temporary, dest)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return {
        "observations": dest / "observations.json",
        "snapshots": dest / "snapshots.json",
        "audit_txt": dest / "audit.txt",
        "audit": dest / "audit.json",
    }


def _regular_file(path: Path, label: str) -> None:
    """Resolve a file and reject inputs that violate the workspace contract."""
    if path.is_symlink() or not path.is_file():
        raise OperationalCausalAdapterError(f"adapter {label} must be a regular file")


def load_operational_fix_causal_adapter(path: str | Path) -> OperationalCausalAdapterResult:
    """Reload and revalidate a published adapter artifact and its promotion upstream."""
    directory = _confined_artifact_path(path, must_exist=True)
    if directory.is_symlink() or not directory.is_dir():
        raise OperationalCausalAdapterError("adapter artifact must be a regular directory")
    expected_names = set(_ADAPTER_ARTIFACT_FILES)
    if {item.name for item in directory.iterdir()} != expected_names:
        raise OperationalCausalAdapterError("adapter artifact has an unexpected file set")
    paths = {name: directory / name for name in _ADAPTER_ARTIFACT_FILES}
    for name, item in paths.items():
        _regular_file(item, name)
    try:
        observations_payload = json.loads(
            paths["observations.json"].read_text(encoding="utf-8")
        )
        snapshots_payload = json.loads(paths["snapshots.json"].read_text(encoding="utf-8"))
        marker = json.loads(paths["audit.json"].read_text(encoding="utf-8"))
        audit_text = paths["audit.txt"].read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OperationalCausalAdapterError(f"could not read adapter artifact: {exc}") from exc
    if (
        not isinstance(observations_payload, list)
        or not isinstance(snapshots_payload, list)
        or not isinstance(marker, dict)
    ):
        raise OperationalCausalAdapterError("adapter payloads have invalid JSON shapes")
    if marker.get("product") != ADAPTER_PRODUCT or marker.get("schema") != ADAPTER_SCHEMA:
        raise OperationalCausalAdapterError("adapter marker is incomplete")
    contract = marker.get("artifact_contract")
    files = contract.get("files") if isinstance(contract, dict) else None
    if (
        not isinstance(contract, dict)
        or contract.get("schema") != ADAPTER_SCHEMA
        or not isinstance(files, dict)
        or set(files) != set(ADAPTER_FILES)
    ):
        raise OperationalCausalAdapterError("adapter artifact contract is missing or invalid")
    for name in ADAPTER_FILES:
        content = paths[name].read_bytes()
        spec = files[name]
        if (
            not isinstance(spec, dict)
            or spec.get("bytes") != len(content)
            or spec.get("sha256") != _sha256(content)
        ):
            raise OperationalCausalAdapterError(f"adapter integrity check failed: {name}")
    try:
        observations = tuple(ObservationRecord.from_dict(row) for row in observations_payload)
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise OperationalCausalAdapterError(
            f"adapter observations are invalid: {exc}"
        ) from exc
    provenance = marker.get("provenance")
    context = marker.get("episode_context")
    if not isinstance(provenance, dict) or not isinstance(context, dict):
        raise OperationalCausalAdapterError("adapter provenance or episode context is missing")
    promotion_artifact = provenance.get("promotion_artifact")
    if (
        not isinstance(promotion_artifact, str)
        or Path(promotion_artifact).is_absolute()
        or ".." in Path(promotion_artifact).parts
    ):
        raise OperationalCausalAdapterError("adapter promotion artifact path is not confined")
    anchor_artifact = context.get("anchor_artifact")
    if anchor_artifact is not None and (
        not isinstance(anchor_artifact, str)
        or Path(anchor_artifact).is_absolute()
        or ".." in Path(anchor_artifact).parts
    ):
        raise OperationalCausalAdapterError(
            "adapter AIFS anchor artifact path is not confined"
        )
    issue_value = context.get("issue_time")
    try:
        issue_time = datetime.fromisoformat(issue_value) if issue_value is not None else None
        expected = build_operational_fix_causal_adapter(
            promotion_artifact,
            anchor_artifact=anchor_artifact,
            storm_id=context.get("storm_id"),
            anchor_id=context.get("anchor_id"),
            issue_time=issue_time,
            checkpoint_hours=context.get("checkpoint_hours"),
        )
    except (KeyError, TypeError, ValueError, OSError, OperationalCausalAdapterError) as exc:
        raise OperationalCausalAdapterError(
            f"adapter artifact failed upstream revalidation: {exc}"
        ) from exc
    if (
        observations != expected.observations
        or snapshots_payload != [snapshot.to_dict() for snapshot in expected.snapshots]
        or audit_text != expected.audit_text
    ):
        raise OperationalCausalAdapterError(
            "adapter artifact does not reproduce its validated upstream identity"
        )
    expected_marker = dict(expected.audit)
    expected_marker["artifact_contract"] = contract
    if marker != expected_marker:
        raise OperationalCausalAdapterError("adapter audit does not reproduce its inputs")
    return expected


__all__ = [
    "ADAPTER_PRODUCT",
    "ADAPTER_SCHEMA",
    "OperationalCausalAdapterError",
    "OperationalCausalAdapterResult",
    "build_operational_fix_causal_adapter",
    "load_operational_fix_causal_adapter",
    "write_operational_fix_causal_adapter",
]
