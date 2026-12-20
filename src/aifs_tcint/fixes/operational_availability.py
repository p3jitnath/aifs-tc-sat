"""Independent operational-fix availability evidence and fail-closed promotion.

The NHC A-deck index and replay-preparation feed deliberately contain no causal
availability.  This module is the only boundary that can add it: a strict JSON
evidence contract must identify an indexed fix exactly and point to a separately
hashed source file under ``data/operational-fixes/availability-evidence``.
Archive retrieval times, ATCF DTG, and retrospective or satellite substitutes are
never accepted as evidence.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..paths import confine, workspace_root
from .operational_replay import load_operational_fix_replay_preparation

AVAILABILITY_EVIDENCE_PRODUCT = "aifs_tcint.operational_fix_availability_evidence"
AVAILABILITY_EVIDENCE_SCHEMA = "aifs_tcint.operational_fix_availability_evidence.v1"
PROMOTION_PRODUCT = "aifs_tcint.operational_fix_promotion"
PROMOTION_SCHEMA = "aifs_tcint.operational_fix_promotion.v1"
PROMOTION_FILES = ("events.json", "promoted_events.json", "audit.txt")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_EVIDENCE_TYPES = frozenset({"issue", "dissemination", "receipt"})
_CLAIM_KEYS = frozenset(
    {
        "independent_evidence_contract",
        "independent_evidence_present",
        "archive_retrieval_time_used_as_availability",
        "atcf_dtg_used_as_availability",
        "best_track_used",
        "ibtracs_used",
        "b_deck_used",
        "satellite_derived_center_used",
        "synthetic_evidence",
    }
)
_SOURCE_KEYS = frozenset(
    {"source_id", "authority", "role", "uri", "local_path", "bytes", "sha256", "format"}
)
_RECORD_KEYS = frozenset(
    {
        "evidence_id",
        "source_id",
        "record_locator",
        "evidence_type",
        "evidence_time",
        "fix_id",
        "storm_id",
        "technique",
        "tau_hours",
        "cycle_time",
        "valid_time",
        "source_uri",
        "source_sha256",
        "source_line_numbers",
    }
)
_EVENT_KEYS = frozenset(
    {
        "event_id",
        "fix_id",
        "storm_id",
        "technique",
        "tau_hours",
        "cycle_time",
        "valid_time",
        "issue_time",
        "available_at",
        "availability_scenario",
        "availability_status",
        "center_lat",
        "center_lon",
        "max_wind_kt",
        "min_pressure_hpa",
        "source_uri",
        "source_sha256",
        "source_line_numbers",
        "split_memberships",
        "causal_eligible",
        "episode_center_eligible",
        "crop_input_eligible",
        "model_input_eligible",
        "exclusion_reason",
        "causal_boundary",
        "evidence_ids",
    }
)


class OperationalAvailabilityError(ValueError):
    """Raised when evidence or a promotion artifact violates its contract."""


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
        raise OperationalAvailabilityError(f"path is outside the workspace: {path}") from exc


def _regular_file(path: str | Path, label: str, *, must_exist: bool = True) -> Path:
    """Resolve a file and reject inputs that violate the workspace contract."""
    candidate = confine(path, must_exist=must_exist)
    if candidate.is_symlink() or (must_exist and not candidate.is_file()):
        raise OperationalAvailabilityError(f"{label} must be a regular file: {path}")
    if not must_exist:
        return candidate
    root = workspace_root()
    cursor = candidate
    while cursor != root:
        if cursor.is_symlink():
            raise OperationalAvailabilityError(f"{label} may not contain symlinks: {path}")
        cursor = cursor.parent
    return candidate


def _source_file(value: object) -> Path:
    """Locate the original file for an availability claim."""
    if not isinstance(value, str) or Path(value).is_absolute() or ".." in Path(value).parts:
        raise OperationalAvailabilityError("availability evidence source path is not confined")
    if not value.startswith("data/operational-fixes/availability-evidence/"):
        raise OperationalAvailabilityError(
            "availability evidence source must be under "
            "data/operational-fixes/availability-evidence"
        )
    return _regular_file(value, "availability evidence source")


def _text(value: object, field: str) -> str:
    """Check the textual evidence field."""
    if not isinstance(value, str) or not value.strip():
        raise OperationalAvailabilityError(f"availability evidence {field} must be non-empty")
    return value


def _timestamp(value: object, field: str) -> datetime:
    """Return the time value used by the event contract."""
    if not isinstance(value, str):
        raise OperationalAvailabilityError(f"availability evidence {field} is not a timestamp")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise OperationalAvailabilityError(
            f"availability evidence {field} is not ISO-8601"
        ) from exc
    if parsed.tzinfo is None:
        raise OperationalAvailabilityError(f"availability evidence {field} is naive")
    return parsed.astimezone(UTC)


def _hash(value: object, field: str) -> str:
    """Validate the expected digest before accepting evidence."""
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise OperationalAvailabilityError(
            f"availability evidence {field} is not a SHA-256 hash"
        )
    return value


def _lines(value: object, field: str) -> tuple[int, ...]:
    """Read the evidence records in source order."""
    if (
        not isinstance(value, list)
        or not value
        or any(type(item) is not int or item < 1 for item in value)
        or tuple(sorted(set(value))) != tuple(value)
    ):
        raise OperationalAvailabilityError(f"availability evidence {field} are invalid")
    return tuple(value)


@dataclass(frozen=True)
class OperationalFixAvailabilityEvidence:
    """Strictly parsed independent evidence rows and their verified source files."""

    records: tuple[dict[str, Any], ...]
    sources: tuple[dict[str, Any], ...]
    claims: dict[str, Any]
    path: Path
    fingerprint: dict[str, Any]


def load_operational_fix_availability_evidence(
    path: str | Path,
) -> OperationalFixAvailabilityEvidence:
    """Parse a confined evidence JSON contract and verify every source hash."""
    contract_path = _regular_file(path, "availability evidence contract")
    content = contract_path.read_bytes()
    try:
        payload = json.loads(content)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OperationalAvailabilityError(
            f"availability evidence contract is invalid JSON: {exc}"
        ) from exc
    required = {"product", "schema", "sources", "records", "claims"}
    if (
        not isinstance(payload, dict)
        or set(payload) != required
        or payload.get("product") != AVAILABILITY_EVIDENCE_PRODUCT
        or payload.get("schema") != AVAILABILITY_EVIDENCE_SCHEMA
    ):
        raise OperationalAvailabilityError(
            "availability evidence contract has an invalid schema"
        )
    sources_payload = payload["sources"]
    records_payload = payload["records"]
    claims = payload["claims"]
    if not isinstance(sources_payload, list) or not isinstance(records_payload, list):
        raise OperationalAvailabilityError(
            "availability evidence sources/records are not lists"
        )
    if not isinstance(claims, dict) or set(claims) != _CLAIM_KEYS:
        raise OperationalAvailabilityError("availability evidence claims are incomplete")
    expected_claims = {
        "independent_evidence_contract": True,
        "independent_evidence_present": bool(records_payload),
        "archive_retrieval_time_used_as_availability": False,
        "atcf_dtg_used_as_availability": False,
        "best_track_used": False,
        "ibtracs_used": False,
        "b_deck_used": False,
        "satellite_derived_center_used": False,
        "synthetic_evidence": False,
    }
    if claims != expected_claims:
        raise OperationalAvailabilityError(
            "availability evidence claims admit retrieval, DTG, retrospective, "
            "or synthetic evidence"
        )

    sources: list[dict[str, Any]] = []
    source_ids: set[str] = set()
    source_identity: set[tuple[str, str]] = set()
    for source in sources_payload:
        if not isinstance(source, dict) or set(source) != _SOURCE_KEYS:
            raise OperationalAvailabilityError(
                "availability evidence source has an invalid schema"
            )
        source_id = _text(source["source_id"], "source_id")
        if not _ID_RE.fullmatch(source_id) or source_id in source_ids:
            raise OperationalAvailabilityError(
                "availability evidence source identity is duplicated"
            )
        source_ids.add(source_id)
        source_hash = _hash(source["sha256"], "source sha256")
        if type(source["bytes"]) is not int or source["bytes"] < 1:
            raise OperationalAvailabilityError(
                "availability evidence source byte count is invalid"
            )
        source_path = _source_file(source["local_path"])
        actual = source_path.read_bytes()
        if len(actual) != source["bytes"] or _sha256(actual) != source_hash:
            raise OperationalAvailabilityError(
                f"availability evidence source hash/byte count mismatch: {source_id}"
            )
        if source["role"] != "independent_operational_fix_availability_evidence":
            raise OperationalAvailabilityError(
                "availability evidence source role is not independent"
            )
        authority = _text(source["authority"], "authority")
        uri = _text(source["uri"], "uri")
        identity = (uri, source_hash)
        if identity in source_identity:
            raise OperationalAvailabilityError(
                "availability evidence source provenance is duplicated"
            )
        source_identity.add(identity)
        if source["format"] not in {"json", "jsonl", "csv", "text"}:
            raise OperationalAvailabilityError(
                "availability evidence source format is unsupported"
            )
        sources.append(
            {
                **source,
                "source_id": source_id,
                "authority": authority,
                "uri": uri,
                "sha256": source_hash,
                "bytes": len(actual),
            }
        )

    records: list[dict[str, Any]] = []
    evidence_ids: set[str] = set()
    evidence_identity: set[tuple[str, str]] = set()
    for record in records_payload:
        if not isinstance(record, dict) or set(record) != _RECORD_KEYS:
            raise OperationalAvailabilityError(
                "availability evidence record has an invalid schema"
            )
        evidence_id = _text(record["evidence_id"], "evidence_id")
        if not _ID_RE.fullmatch(evidence_id) or evidence_id in evidence_ids:
            raise OperationalAvailabilityError(
                "availability evidence IDs are duplicated or invalid"
            )
        evidence_ids.add(evidence_id)
        source_id = _text(record["source_id"], "source_id")
        if source_id not in source_ids:
            raise OperationalAvailabilityError(
                f"availability evidence references unknown source: {source_id}"
            )
        evidence_type = record["evidence_type"]
        if evidence_type not in _EVIDENCE_TYPES:
            raise OperationalAvailabilityError(
                "availability evidence type must be issue, dissemination, or receipt"
            )
        fix_id = _text(record["fix_id"], "fix_id")
        identity = (fix_id, evidence_type)
        if identity in evidence_identity:
            raise OperationalAvailabilityError(
                f"multiple evidence records for the same fix and evidence type: {fix_id}"
            )
        evidence_identity.add(identity)
        cycle = _timestamp(record["cycle_time"], "cycle_time")
        valid = _timestamp(record["valid_time"], "valid_time")
        evidence_time = _timestamp(record["evidence_time"], "evidence_time")
        if type(record["tau_hours"]) is not int or record["tau_hours"] != 0:
            raise OperationalAvailabilityError(
                "availability evidence tau must be integer zero"
            )
        source_uri = _text(record["source_uri"], "source_uri")
        if Path(source_uri).is_absolute() or ".." in Path(source_uri).parts:
            raise OperationalAvailabilityError(
                "availability evidence source URI is not relative"
            )
        if valid != cycle or evidence_time < cycle:
            raise OperationalAvailabilityError(
                f"availability evidence timing is inconsistent for {evidence_id}"
            )
        locator = _text(record["record_locator"], "record_locator")
        if ".." in Path(locator).parts or any(ord(char) < 32 for char in locator):
            raise OperationalAvailabilityError(
                "availability evidence record locator is invalid"
            )
        records.append(
            {
                **record,
                "evidence_id": evidence_id,
                "source_id": source_id,
                "record_locator": locator,
                "fix_id": fix_id,
                "storm_id": _text(record["storm_id"], "storm_id"),
                "technique": _text(record["technique"], "technique"),
                "tau_hours": record["tau_hours"],
                "cycle_time": cycle.isoformat(),
                "valid_time": valid.isoformat(),
                "evidence_time": evidence_time.isoformat(),
                "source_uri": source_uri,
                "source_sha256": _hash(record["source_sha256"], "source_sha256"),
                "source_line_numbers": list(
                    _lines(record["source_line_numbers"], "source_line_numbers")
                ),
            }
        )
    records.sort(key=lambda item: item["evidence_id"])
    return OperationalFixAvailabilityEvidence(
        records=tuple(records),
        sources=tuple(sources),
        claims=dict(claims),
        path=contract_path,
        fingerprint={"bytes": len(content), "sha256": _sha256(content)},
    )


@dataclass(frozen=True)
class OperationalFixPromotion:
    """All replay events plus the subset proven available by independent evidence."""

    events: tuple[dict[str, Any], ...]
    promoted_events: tuple[dict[str, Any], ...]
    audit: dict[str, Any]
    audit_text: str


def _identity(event: dict[str, Any]) -> tuple[Any, ...]:
    """Return the stable key for matching a report to its evidence."""
    return (
        event["fix_id"],
        event["storm_id"],
        event["technique"],
        event["tau_hours"],
        event["cycle_time"],
        event["valid_time"],
        event["source_uri"],
        event["source_sha256"],
        tuple(event["source_line_numbers"]),
    )


def _evidence_identity(record: dict[str, Any]) -> tuple[Any, ...]:
    """Return the matching key carried by the availability evidence."""
    return (
        record["fix_id"],
        record["storm_id"],
        record["technique"],
        record["tau_hours"],
        record["cycle_time"],
        record["valid_time"],
        record["source_uri"],
        record["source_sha256"],
        tuple(record["source_line_numbers"]),
    )


def _render_audit(audit: dict[str, Any]) -> str:
    """Summarize the recorded evidence for human review."""
    totals = audit["totals"]
    lines = [
        "AIFS-TCINT independent operational-fix promotion audit",
        "=======================================================",
        f"replay_preparation: {audit['provenance']['replay_preparation']}",
        f"availability_evidence: {audit['provenance']['availability_evidence']}",
        "",
        "Promotion",
        "---------",
        f"replay events retained:       {totals['replay_events']}",
        f"evidence records parsed:       {totals['evidence_records']}",
        f"identity-bound evidence:       {totals['identity_bound_evidence']}",
        f"promoted causal events:        {totals['promoted_events']}",
        f"unverified events retained:    {totals['unverified_events']}",
        "",
        "Causal boundary",
        "---------------",
        "Only independent issue, dissemination, or receipt timestamps can promote a fix.",
        "NHC archive retrieval time and ATCF DTG remain invalid availability evidence.",
        "B-deck, IBTrACS, best-track, retrospective, and satellite-derived "
        "centers are not used.",
        "JTWC request-gated entries and CP012019 remain upstream exclusions.",
        f"all_invariants_hold:          {audit['all_invariants_hold']}",
        "AUDIT_COMPLETE",
        "",
    ]
    return "\n".join(lines)


def _validate_promotion_event(event: object) -> None:
    """Validate promotion event."""
    if not isinstance(event, dict) or set(event) != _EVENT_KEYS:
        raise OperationalAvailabilityError("promotion event has an invalid schema")
    evidence_ids = event["evidence_ids"]
    if (
        not isinstance(evidence_ids, list)
        or any(not isinstance(item, str) for item in evidence_ids)
        or evidence_ids != sorted(set(evidence_ids))
    ):
        raise OperationalAvailabilityError("promotion event evidence IDs are invalid")
    if evidence_ids and event["causal_eligible"] is not True:
        raise OperationalAvailabilityError(
            "promotion evidence is not reflected in eligibility"
        )
    boundary = event["causal_boundary"]
    if (
        not isinstance(boundary, dict)
        or set(boundary)
        != {
            "atcf_dtg_is_cycle_or_valid_only",
            "archive_retrieval_time_used_as_availability",
            "independent_issue_or_receipt_evidence_present",
            "causal_match_created",
        }
        or boundary["atcf_dtg_is_cycle_or_valid_only"] is not True
        or boundary["archive_retrieval_time_used_as_availability"] is not False
        or boundary["independent_issue_or_receipt_evidence_present"] is not bool(evidence_ids)
        or boundary["causal_match_created"] is not bool(evidence_ids)
    ):
        raise OperationalAvailabilityError("promotion event causal boundary is invalid")
    cycle = _timestamp(event["cycle_time"], "promotion cycle_time")
    if event["causal_eligible"] is True:
        available = _timestamp(event["available_at"], "promotion available_at")
        if available < cycle:
            raise OperationalAvailabilityError("promoted event is available before its cycle")
        if event["issue_time"] is not None:
            issue = _timestamp(event["issue_time"], "promotion issue_time")
            if issue < cycle or available < issue:
                raise OperationalAvailabilityError(
                    "promoted event issue/availability timing is invalid"
                )
        if (
            event["available_at"] is None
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
            or event["exclusion_reason"] is not None
        ):
            raise OperationalAvailabilityError("promoted event is not fully eligible")
    else:
        if (
            event["issue_time"] is not None
            or event["available_at"] is not None
            or event["availability_status"] != "unverified"
            or event["availability_scenario"] != "unverified"
            or event["causal_eligible"] is not False
            or any(
                event[field] is not False
                for field in (
                    "episode_center_eligible",
                    "crop_input_eligible",
                    "model_input_eligible",
                )
            )
            or event["exclusion_reason"] != "operational_fix_availability_unverified"
        ):
            raise OperationalAvailabilityError("unverified promotion event was changed")


def build_operational_fix_promotion(
    replay: dict[str, Any],
    evidence: OperationalFixAvailabilityEvidence | None,
    *,
    replay_artifact: str | Path,
) -> OperationalFixPromotion:
    """Join independent evidence to replay events; no evidence means zero promotions."""
    replay_events = tuple(replay.get("events", ()))
    if not replay_events:
        raise OperationalAvailabilityError("replay-preparation feed is empty")
    if evidence is not None and evidence.claims != {
        "independent_evidence_contract": True,
        "independent_evidence_present": bool(evidence.records),
        "archive_retrieval_time_used_as_availability": False,
        "atcf_dtg_used_as_availability": False,
        "best_track_used": False,
        "ibtracs_used": False,
        "b_deck_used": False,
        "satellite_derived_center_used": False,
        "synthetic_evidence": False,
    }:
        raise OperationalAvailabilityError("promotion evidence claims are not fail-closed")
    for event in replay_events:
        if not isinstance(event, dict) or event.get("availability_status") != "unverified":
            raise OperationalAvailabilityError(
                "promotion input is not the unverified replay feed"
            )
    by_fix = {event["fix_id"]: event for event in replay_events}
    if len(by_fix) != len(replay_events):
        raise OperationalAvailabilityError("promotion input has duplicate fix IDs")
    evidence_by_fix: dict[str, list[dict[str, Any]]] = {}
    source_by_id = (
        {source["source_id"]: source for source in evidence.sources} if evidence else {}
    )
    for record in evidence.records if evidence else ():
        event = by_fix.get(record["fix_id"])
        if event is None:
            raise OperationalAvailabilityError(
                f"availability evidence references unknown indexed fix: {record['fix_id']}"
            )
        if _evidence_identity(record) != _identity(event):
            raise OperationalAvailabilityError(
                "availability evidence identity does not match indexed fix: "
                f"{record['fix_id']}"
            )
        source = source_by_id[record["source_id"]]
        if source["uri"] == event["source_uri"] or source["sha256"] == event["source_sha256"]:
            raise OperationalAvailabilityError(
                "availability evidence source is the raw A-deck source"
            )
        evidence_by_fix.setdefault(record["fix_id"], []).append(record)

    promoted: list[dict[str, Any]] = []
    output_events: list[dict[str, Any]] = []
    precedence = {"issue": 1, "dissemination": 2, "receipt": 3}
    for event in replay_events:
        candidates = evidence_by_fix.get(event["fix_id"], [])
        row = dict(event)
        row["evidence_ids"] = sorted(item["evidence_id"] for item in candidates)
        if candidates:
            selected = max(
                candidates,
                key=lambda item: (precedence[item["evidence_type"]], item["evidence_time"]),
            )
            issue = next(
                (item for item in candidates if item["evidence_type"] == "issue"), None
            )
            available = datetime.fromisoformat(selected["evidence_time"]).astimezone(UTC)
            issue_time = (
                datetime.fromisoformat(issue["evidence_time"]).astimezone(UTC)
                if issue
                else None
            )
            if issue_time is not None and available < issue_time:
                raise OperationalAvailabilityError(
                    f"availability evidence precedes issue evidence: {event['fix_id']}"
                )
            row.update(
                {
                    "issue_time": issue_time.isoformat() if issue_time else None,
                    "available_at": available.isoformat(),
                    "availability_scenario": f"independent_{selected['evidence_type']}",
                    "availability_status": "verified",
                    "causal_eligible": True,
                    "episode_center_eligible": True,
                    "crop_input_eligible": True,
                    "model_input_eligible": True,
                    "exclusion_reason": None,
                    "causal_boundary": {
                        "atcf_dtg_is_cycle_or_valid_only": True,
                        "archive_retrieval_time_used_as_availability": False,
                        "independent_issue_or_receipt_evidence_present": True,
                        "causal_match_created": True,
                    },
                }
            )
            promoted.append(row)
        output_events.append(row)
    output_events = sorted(
        output_events, key=lambda item: (item["storm_id"], item["cycle_time"], item["fix_id"])
    )
    promoted = sorted(
        promoted, key=lambda item: (item["storm_id"], item["cycle_time"], item["fix_id"])
    )
    replay_dir = confine(replay_artifact, must_exist=True)
    if not replay_dir.is_dir():
        raise OperationalAvailabilityError("replay-preparation artifact is not a directory")
    replay_hashes = {
        name: {
            "bytes": len((replay_dir / name).read_bytes()),
            "sha256": _sha256((replay_dir / name).read_bytes()),
        }
        for name in ("events.json", "audit.txt", "audit.json")
    }
    evidence_path = _relative(evidence.path) if evidence else None
    audit = {
        "product": PROMOTION_PRODUCT,
        "schema": PROMOTION_SCHEMA,
        "provenance": {
            "replay_preparation": _relative(replay_dir),
            "replay_file_hashes": replay_hashes,
            "availability_evidence": evidence_path,
            "availability_evidence_fingerprint": evidence.fingerprint if evidence else None,
        },
        "upstream_exclusions": {
            "jtwc_request_gated_entries_retained": True,
            "cp012019_retained_as_upstream_gap": True,
            "best_track_or_ibtracs_substitution": False,
        },
        "totals": {
            "replay_events": len(output_events),
            "evidence_records": len(evidence.records) if evidence else 0,
            "identity_bound_evidence": sum(
                len(ids) for ids in (row["evidence_ids"] for row in output_events)
            ),
            "promoted_events": len(promoted),
            "unverified_events": sum(not row["causal_eligible"] for row in output_events),
        },
        "claims": {
            "promotion_artifact_emitted": True,
            "causal_operational_fix_feed_available": bool(promoted),
            "independent_issue_dissemination_or_receipt_evidence_used": bool(promoted),
            "archive_retrieval_time_used_as_availability": False,
            "atcf_dtg_used_as_availability": False,
            "best_track_used": False,
            "ibtracs_used": False,
            "b_deck_used": False,
            "satellite_derived_center_used": False,
        },
        "invariants": {
            "all_replay_events_retained": len(output_events) == len(replay_events),
            "event_ids_unique": len({row["event_id"] for row in output_events})
            == len(output_events),
            "promoted_ids_unique": len({row["event_id"] for row in promoted}) == len(promoted),
            "only_identity_bound_events_promoted": all(
                row["causal_eligible"] == bool(row["evidence_ids"]) for row in output_events
            ),
            "all_promoted_events_fully_eligible": all(
                row["model_input_eligible"] for row in promoted
            ),
            "no_forbidden_evidence_claimed": True,
            "zero_promotion_without_evidence": bool(evidence and evidence.records)
            or not promoted,
            "upstream_exclusions_preserved": True,
        },
    }
    audit["all_invariants_hold"] = all(audit["invariants"].values())
    for row in output_events:
        _validate_promotion_event(row)
    return OperationalFixPromotion(
        events=tuple(output_events),
        promoted_events=tuple(promoted),
        audit=audit,
        audit_text=_render_audit(audit),
    )


def promote_operational_fixes(
    replay_artifact: str | Path,
    evidence_path: str | Path | None = None,
) -> OperationalFixPromotion:
    """Load the validated replay feed and optionally join an evidence contract."""
    replay_dir = confine(replay_artifact, must_exist=True)
    try:
        replay = load_operational_fix_replay_preparation(replay_dir)
        evidence = (
            load_operational_fix_availability_evidence(evidence_path)
            if evidence_path is not None
            else None
        )
    except (OSError, TypeError, ValueError) as exc:
        raise OperationalAvailabilityError(f"promotion upstream is invalid: {exc}") from exc
    return build_operational_fix_promotion(replay, evidence, replay_artifact=replay_dir)


def _write_file(path: Path, payload: bytes) -> None:
    """Write file."""
    with path.open("wb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def write_operational_fix_promotion(
    result: OperationalFixPromotion,
    destination: str | Path,
) -> dict[str, Path]:
    """Atomically publish a promotion artifact and never overwrite an existing one."""
    if result.audit.get("all_invariants_hold") is not True or not result.audit_text.endswith(
        "AUDIT_COMPLETE\n"
    ):
        raise OperationalAvailabilityError("refusing to publish failed promotion artifact")
    dest = confine(destination, must_exist=False)
    if dest.exists() or dest.is_symlink():
        raise OperationalAvailabilityError(f"refusing to overwrite promotion artifact: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    payloads = {
        "events.json": _json_bytes(list(result.events)),
        "promoted_events.json": _json_bytes(list(result.promoted_events)),
        "audit.txt": result.audit_text.encode("utf-8"),
    }
    marker = dict(result.audit)
    marker["artifact_contract"] = {
        "schema": PROMOTION_SCHEMA,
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
        os.replace(temporary, dest)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return {
        "events": dest / "events.json",
        "promoted": dest / "promoted_events.json",
        "audit_txt": dest / "audit.txt",
        "audit": dest / "audit.json",
    }


def load_operational_fix_promotion(path: str | Path) -> dict[str, Any]:
    """Reload a promotion artifact after revalidating replay and evidence upstream."""
    directory = confine(path, must_exist=True)
    if directory.is_symlink() or not directory.is_dir():
        raise OperationalAvailabilityError("promotion artifact must be a regular directory")
    paths = {name: directory / name for name in (*PROMOTION_FILES, "audit.json")}
    for name, item in paths.items():
        _regular_file(item, f"promotion {name}")
    try:
        events = json.loads(paths["events.json"].read_text(encoding="utf-8"))
        promoted = json.loads(paths["promoted_events.json"].read_text(encoding="utf-8"))
        marker = json.loads(paths["audit.json"].read_text(encoding="utf-8"))
        audit_text = paths["audit.txt"].read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OperationalAvailabilityError(
            f"could not read promotion artifact: {exc}"
        ) from exc
    if (
        not isinstance(events, list)
        or not isinstance(promoted, list)
        or not isinstance(marker, dict)
    ):
        raise OperationalAvailabilityError("promotion payloads have invalid JSON shapes")
    if marker.get("product") != PROMOTION_PRODUCT or marker.get("schema") != PROMOTION_SCHEMA:
        raise OperationalAvailabilityError("promotion marker is incomplete")
    contract = marker.get("artifact_contract")
    if not isinstance(contract, dict) or contract.get("schema") != PROMOTION_SCHEMA:
        raise OperationalAvailabilityError("promotion artifact contract is missing")
    files = contract.get("files")
    if not isinstance(files, dict) or set(files) != set(PROMOTION_FILES):
        raise OperationalAvailabilityError("promotion artifact contract has wrong files")
    for name in PROMOTION_FILES:
        content = paths[name].read_bytes()
        spec = files[name]
        if (
            not isinstance(spec, dict)
            or spec.get("bytes") != len(content)
            or spec.get("sha256") != _sha256(content)
        ):
            raise OperationalAvailabilityError(f"promotion integrity check failed: {name}")
    for event in events:
        _validate_promotion_event(event)
    if promoted != [event for event in events if event["causal_eligible"]]:
        raise OperationalAvailabilityError(
            "promotion promoted-events payload disagrees with events"
        )
    provenance = marker.get("provenance")
    if not isinstance(provenance, dict):
        raise OperationalAvailabilityError("promotion provenance is missing")
    replay_dir = confine(provenance.get("replay_preparation"), must_exist=True)
    replay_hashes = provenance.get("replay_file_hashes")
    actual_replay_hashes = {
        name: {
            "bytes": len((replay_dir / name).read_bytes()),
            "sha256": _sha256((replay_dir / name).read_bytes()),
        }
        for name in ("events.json", "audit.txt", "audit.json")
    }
    if replay_hashes != actual_replay_hashes:
        raise OperationalAvailabilityError("promotion replay identity has changed")
    evidence_path_value = provenance.get("availability_evidence")
    evidence = (
        load_operational_fix_availability_evidence(workspace_root() / evidence_path_value)
        if evidence_path_value is not None
        else None
    )
    if (evidence.fingerprint if evidence else None) != provenance.get(
        "availability_evidence_fingerprint"
    ):
        raise OperationalAvailabilityError("promotion evidence identity has changed")
    replay = load_operational_fix_replay_preparation(replay_dir)
    expected = build_operational_fix_promotion(replay, evidence, replay_artifact=replay_dir)
    expected_marker = dict(expected.audit)
    expected_marker["artifact_contract"] = contract
    if (
        tuple(events) != expected.events
        or promoted != list(expected.promoted_events)
        or audit_text != expected.audit_text
        or marker != expected_marker
    ):
        raise OperationalAvailabilityError(
            "promotion artifact does not reproduce its upstream identity"
        )
    return {
        "events": tuple(events),
        "promoted_events": tuple(promoted),
        "audit": marker,
        "audit_text": audit_text,
    }


__all__ = [
    "AVAILABILITY_EVIDENCE_PRODUCT",
    "AVAILABILITY_EVIDENCE_SCHEMA",
    "OperationalAvailabilityError",
    "OperationalFixAvailabilityEvidence",
    "OperationalFixPromotion",
    "PROMOTION_PRODUCT",
    "PROMOTION_SCHEMA",
    "build_operational_fix_promotion",
    "load_operational_fix_availability_evidence",
    "load_operational_fix_promotion",
    "promote_operational_fixes",
    "write_operational_fix_promotion",
]
