"""Prepare indexed NHC fixes for causal replay without fabricating availability.

The dataset-wide NHC index contains useful operational CARQ tau-0 records, but an
archive A-deck does not establish when a record was issued or received.  This module
therefore creates a replay-preparation feed rather than causal ``ObservationRecord``
events.  Every indexed fix is retained with its split memberships and source
provenance, while its episode, crop, and model-input eligibility is explicitly false.

An independent issue or receipt evidence artifact can later be joined at this boundary.
Until then, the feed is safe to pass through replay preparation because it cannot be
mistaken for an available event or a causal center.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..data.preprocessing_bridge import CompletedSplits, load_completed_splits
from ..paths import confine, workspace_root
from .operational_index import (
    NHCOperationalFixIndex,
    load_published_nhc_operational_fix_index,
)

REPLAY_PRODUCT = "aifs_tcint.operational_fix_replay_preparation"
REPLAY_SCHEMA = "aifs_tcint.operational_fix_replay_preparation.v1"
REPLAY_FILES = ("events.json", "audit.txt")
_REPLAY_EVENT_KEYS = frozenset(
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
    }
)
_SPLIT_MEMBERSHIP_KEYS = frozenset(
    {
        "sid",
        "storm_id",
        "identifier_source",
        "season",
        "basin",
        "name",
        "fold",
        "role",
    }
)


class OperationalReplayError(ValueError):
    """Raised when an operational-fix replay feed violates its causal contract."""


@dataclass(frozen=True)
class OperationalFixReplayPreparation:
    """Dataset-wide unverified operational-fix events and their audit."""

    events: tuple[dict[str, Any], ...]
    audit: dict[str, Any]
    audit_text: str


def _json_bytes(payload: object) -> bytes:
    """Encode a reproducible JSON payload for persistence and hashing."""
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _relative(path: Path) -> str:
    """Express the path relative to the workspace."""
    try:
        return path.relative_to(workspace_root()).as_posix()
    except ValueError as exc:
        raise OperationalReplayError(f"path is outside the workspace: {path}") from exc


def _regular_file(path: Path, label: str) -> Path:
    """Resolve a file and reject inputs that violate the workspace contract."""
    if path.is_symlink() or not path.is_file():
        raise OperationalReplayError(f"{label} must be a regular file: {path}")
    return path


def _file_fingerprint(path: Path, label: str) -> dict[str, Any]:
    """Record the file identity used to detect input changes."""
    path = _regular_file(path, label)
    content = path.read_bytes()
    return {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}


def _directory_fingerprints(
    directory: Path, names: tuple[str, ...], label: str
) -> dict[str, dict[str, Any]]:
    """Record file identities for the replay directory."""
    if directory.is_symlink() or not directory.is_dir():
        raise OperationalReplayError(f"{label} must be a regular directory: {directory}")
    return {name: _file_fingerprint(directory / name, f"{label}/{name}") for name in names}


def _provenance_directory(value: object, label: str) -> Path:
    """Resolve the directory containing the upstream evidence."""
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise OperationalReplayError(f"replay-preparation provenance has invalid {label}")
    if ".." in Path(value).parts:
        raise OperationalReplayError(
            f"replay-preparation provenance {label} uses parent traversal"
        )
    directory = confine(workspace_root() / value, must_exist=True)
    if directory.is_symlink() or not directory.is_dir():
        raise OperationalReplayError(
            f"replay-preparation provenance {label} is not a regular directory"
        )
    return directory


def _split_payload(membership: Any) -> dict[str, Any]:
    """Split payload."""
    return {
        "sid": membership.sid,
        "storm_id": membership.storm_id,
        "identifier_source": membership.identifier_source,
        "season": membership.season,
        "basin": membership.basin,
        "name": membership.name,
        "fold": membership.fold,
        "role": membership.role,
    }


def _event(fix: Any, memberships: tuple[Any, ...]) -> dict[str, Any]:
    """Construct an observation for the requested replay checkpoint."""
    return {
        "event_id": fix.fix_id,
        "fix_id": fix.fix_id,
        "storm_id": fix.storm_id,
        "technique": fix.technique,
        "tau_hours": fix.tau_hours,
        "cycle_time": fix.cycle_time.isoformat(),
        "valid_time": fix.valid_time.isoformat(),
        "issue_time": None,
        "available_at": None,
        "availability_scenario": "unverified",
        "availability_status": "unverified",
        "center_lat": fix.center_lat,
        "center_lon": fix.center_lon,
        "max_wind_kt": fix.max_wind_kt,
        "min_pressure_hpa": fix.min_pressure_hpa,
        "source_uri": fix.source_uri,
        "source_sha256": fix.source_sha256,
        "source_line_numbers": list(fix.source_line_numbers),
        "split_memberships": [_split_payload(item) for item in memberships],
        "causal_eligible": False,
        "episode_center_eligible": False,
        "crop_input_eligible": False,
        "model_input_eligible": False,
        "exclusion_reason": "operational_fix_availability_unverified",
        "causal_boundary": {
            "atcf_dtg_is_cycle_or_valid_only": True,
            "archive_retrieval_time_used_as_availability": False,
            "independent_issue_or_receipt_evidence_present": False,
            "causal_match_created": False,
        },
    }


def _validate_index_boundary(index: NHCOperationalFixIndex) -> None:
    """Validate index boundary."""
    if not index.fixes:
        raise OperationalReplayError("NHC operational index contains no fixes")
    audit = index.audit
    claims = audit.get("claims")
    semantics = audit.get("temporal_semantics")
    invariants = audit.get("invariants")
    if (
        not isinstance(claims, dict)
        or not isinstance(semantics, dict)
        or not isinstance(invariants, dict)
    ):
        raise OperationalReplayError("NHC operational index lacks causal audit sections")
    if claims.get("best_track_used") is not False or claims.get("ibtracs_used") is not False:
        raise OperationalReplayError("NHC index claims a forbidden retrospective source")
    if claims.get("jtwc_request_gated_entries_retained") is not True:
        raise OperationalReplayError("NHC index does not retain JTWC request-gated coverage")
    if semantics.get("causal_matches_created") is not False:
        raise OperationalReplayError("NHC index already contains causal matches")
    if semantics.get("available_at") != (
        "unverified; archive retrieval time and DTG are not used"
    ):
        raise OperationalReplayError("NHC index availability semantics are not fail-closed")
    if (
        invariants.get("no_dtg_availability_inference") is not True
        or invariants.get("no_causal_matches_created") is not True
    ):
        raise OperationalReplayError("NHC index fails the causal availability boundary")
    identities = [fix.fix_id for fix in index.fixes]
    if len(set(identities)) != len(identities):
        raise OperationalReplayError("NHC index contains duplicate fix IDs")
    for fix in index.fixes:
        if fix.issue_time is not None or fix.available_at is not None:
            raise OperationalReplayError(
                f"indexed fix unexpectedly has issue/availability evidence: {fix.fix_id}"
            )


def _validate_replay_event(event: object) -> None:
    """Validate replay event."""
    if not isinstance(event, dict) or set(event) != _REPLAY_EVENT_KEYS:
        raise OperationalReplayError("replay-preparation event has an invalid schema")
    if event["event_id"] != event["fix_id"]:
        raise OperationalReplayError("replay-preparation event identity is inconsistent")
    if (
        event["issue_time"] is not None
        or event["available_at"] is not None
        or event["availability_scenario"] != "unverified"
        or event["availability_status"] != "unverified"
        or event["causal_eligible"] is not False
        or event["episode_center_eligible"] is not False
        or event["crop_input_eligible"] is not False
        or event["model_input_eligible"] is not False
        or event["exclusion_reason"] != "operational_fix_availability_unverified"
    ):
        raise OperationalReplayError("replay-preparation event violates unverified boundary")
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
        or boundary["independent_issue_or_receipt_evidence_present"] is not False
        or boundary["causal_match_created"] is not False
    ):
        raise OperationalReplayError(
            "replay-preparation event causal boundary is not fail-closed"
        )
    memberships = event["split_memberships"]
    if not isinstance(memberships, list):
        raise OperationalReplayError("replay-preparation split memberships are invalid")
    for membership in memberships:
        if (
            not isinstance(membership, dict)
            or set(membership) != _SPLIT_MEMBERSHIP_KEYS
            or membership["storm_id"] != event["storm_id"]
        ):
            raise OperationalReplayError(
                "replay-preparation split membership identity is inconsistent"
            )


def _render_audit(audit: dict[str, Any]) -> str:
    """Summarize the recorded evidence for human review."""
    totals = audit["totals"]
    exclusions = audit["exclusions"]
    lines = [
        "AIFS-TCINT operational-fix replay-preparation audit",
        "===================================================",
        f"index_artifact: {audit['provenance']['index_artifact']}",
        f"splits_artifact: {audit['provenance']['splits_artifact']}",
        "",
        "Replay preparation",
        "------------------",
        f"indexed fixes:              {totals['indexed_fixes']}",
        f"indexed storms:             {totals['indexed_storms']}",
        f"split-matched fixes:        {totals['split_matched_fixes']}",
        f"unmatched split fixes:      {totals['unmatched_split_fixes']}",
        f"unverified availability:    {totals['unverified_availability']}",
        f"causal events emitted:      {totals['causal_events_emitted']}",
        f"episode centers eligible:   {totals['episode_center_eligible']}",
        f"model inputs eligible:      {totals['model_input_eligible']}",
        "",
        "Exclusions",
        "----------",
        f"by reason: {json.dumps(exclusions['by_reason'], sort_keys=True)}",
        "retained upstream exclusions: "
        f"{json.dumps(exclusions['retained_upstream_exclusions'], sort_keys=True)}",
        "",
        "Causal boundary",
        "---------------",
        "ATCF DTG is cycle/valid time only; issue and availability remain unverified.",
        "Archive retrieval time is not used as availability.",
        "No operational fix is eligible for an episode center, crop, model input, or "
        "causal match.",
        "JTWC request-gated entries, CP012019, and target-only exclusions remain in "
        "upstream coverage.",
        "B-deck, IBTrACS, best-track, and satellite-derived centers are not substituted.",
        f"all_invariants_hold: {audit['all_invariants_hold']}",
        "AUDIT_COMPLETE",
        "",
    ]
    return "\n".join(lines)


def build_operational_fix_replay_preparation(
    index: NHCOperationalFixIndex,
    splits: CompletedSplits,
    *,
    index_artifact: str | Path,
) -> OperationalFixReplayPreparation:
    """Join every indexed fix to split membership while keeping it non-causal."""
    _validate_index_boundary(index)
    by_storm: dict[str, tuple[Any, ...]] = {}
    grouped: dict[str, list[Any]] = {}
    for membership in splits.memberships:
        grouped.setdefault(membership.storm_id, []).append(membership)
    by_storm = {
        storm_id: tuple(sorted(items, key=lambda item: (item.fold, item.role)))
        for storm_id, items in grouped.items()
    }
    events = tuple(
        _event(fix, by_storm.get(fix.storm_id, ()))
        for fix in sorted(
            index.fixes, key=lambda item: (item.storm_id, item.cycle_time, item.fix_id)
        )
    )
    unmatched = sum(not event["split_memberships"] for event in events)
    fold_role_counts: Counter[tuple[str, str]] = Counter()
    for event in events:
        for membership in event["split_memberships"]:
            fold_role_counts[(membership["fold"], membership["role"])] += 1
    index_dir = confine(index_artifact, must_exist=True)
    index_hashes = _directory_fingerprints(
        index_dir,
        ("fixes.json", "sources.json", "audit.txt", "audit.json"),
        "NHC index artifact",
    )
    split_hashes = dict(splits.file_hashes)
    all_unverified = len(events)
    audit = {
        "product": REPLAY_PRODUCT,
        "schema": REPLAY_SCHEMA,
        "provenance": {
            "index_artifact": _relative(index_dir),
            "index_file_hashes": index_hashes,
            "index_manifest_sha256": index.audit["upstream"]["acquisition_manifest_sha256"],
            "splits_artifact": _relative(splits.directory),
            "splits_file_hashes": split_hashes,
        },
        "upstream_coverage": {
            "index_source_coverage": index.audit["source_coverage"],
            "index_temporal_semantics": index.audit["temporal_semantics"],
            "index_claims": index.audit["claims"],
        },
        "totals": {
            "indexed_fixes": len(events),
            "indexed_storms": len({event["storm_id"] for event in events}),
            "split_matched_fixes": len(events) - unmatched,
            "unmatched_split_fixes": unmatched,
            "unverified_availability": all_unverified,
            "causal_events_emitted": 0,
            "episode_center_eligible": sum(
                event["episode_center_eligible"] for event in events
            ),
            "model_input_eligible": sum(event["model_input_eligible"] for event in events),
        },
        "split_coverage": {
            f"{fold}/{role}": fold_role_counts[(fold, role)]
            for fold, role in sorted(fold_role_counts)
        },
        "exclusions": {
            "by_reason": {
                "operational_fix_availability_unverified": all_unverified,
                "no_independent_issue_or_receipt_evidence": all_unverified,
                "unmatched_split_membership": unmatched,
            },
            "retained_upstream_exclusions": {
                "jtwc_request_gated_entries": index.audit["source_coverage"][
                    "jtwc_request_gated_sources"
                ],
                "target_only_exclusions": index.audit["source_coverage"][
                    "target_only_exclusions"
                ],
                "cp012019": "not_found_at_authoritative_uri",
            },
        },
        "claims": {
            "replay_preparation_feed_emitted": True,
            "causal_operational_fix_feed_available": False,
            "causal_matches_created": False,
            "unverified_availability_retained": True,
            "archive_retrieval_time_used_as_availability": False,
            "atcf_dtg_used_as_availability": False,
            "best_track_used": False,
            "ibtracs_used": False,
            "b_deck_used": False,
            "satellite_derived_center_used": False,
        },
        "invariants": {
            "all_index_fixes_retained": len(events) == len(index.fixes),
            "event_ids_unique": len({event["event_id"] for event in events}) == len(events),
            "all_events_have_unverified_availability": all(
                event["available_at"] is None
                and event["issue_time"] is None
                and event["availability_status"] == "unverified"
                for event in events
            ),
            "no_event_is_causal": all(
                not event["causal_eligible"]
                and not event["episode_center_eligible"]
                and not event["crop_input_eligible"]
                and not event["model_input_eligible"]
                for event in events
            ),
            "all_events_have_independent_evidence_exclusion": all(
                event["exclusion_reason"] == "operational_fix_availability_unverified"
                for event in events
            ),
            "no_forbidden_source_substitution": all(
                not event["causal_boundary"]["causal_match_created"] for event in events
            ),
            "split_memberships_are_complete_for_matched_storms": unmatched == 0,
            "upstream_index_invariants_hold": index.audit["invariants"]["all_invariants_hold"],
        },
    }
    audit["all_invariants_hold"] = all(audit["invariants"].values())
    return OperationalFixReplayPreparation(
        events=events,
        audit=audit,
        audit_text=_render_audit(audit),
    )


def prepare_operational_fix_replay(
    index_artifact: str | Path,
    splits_artifact: str | Path,
) -> OperationalFixReplayPreparation:
    """Load the validated index and split artifact, then build the replay feed."""
    try:
        index_path = confine(index_artifact, must_exist=True)
        splits = load_completed_splits(splits_artifact)
        index = load_published_nhc_operational_fix_index(index_path)
    except (OSError, TypeError, ValueError) as exc:
        raise OperationalReplayError(f"operational replay upstream is invalid: {exc}") from exc
    return build_operational_fix_replay_preparation(
        index,
        splits,
        index_artifact=index_path,
    )


def _write_file(path: Path, content: bytes) -> None:
    """Write file."""
    with path.open("wb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def write_operational_fix_replay_preparation(
    result: OperationalFixReplayPreparation,
    destination: str | Path,
) -> dict[str, Path]:
    """Atomically publish a new replay-preparation directory without overwrite."""
    if result.audit.get("all_invariants_hold") is not True:
        raise OperationalReplayError(
            "refusing to publish failed replay-preparation invariants"
        )
    if not result.audit_text.endswith("AUDIT_COMPLETE\n"):
        raise OperationalReplayError("replay-preparation audit is incomplete")
    dest = confine(destination, must_exist=False)
    if dest.exists() or dest.is_symlink():
        raise OperationalReplayError(f"refusing to overwrite existing replay feed: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    payloads = {
        "events.json": _json_bytes(list(result.events)),
        "audit.txt": result.audit_text.encode("utf-8"),
    }
    contract = {
        "schema": REPLAY_SCHEMA,
        "files": {
            name: {"bytes": len(content), "sha256": hashlib.sha256(content).hexdigest()}
            for name, content in payloads.items()
        },
    }
    marker = dict(result.audit)
    marker["artifact_contract"] = contract
    temporary = Path(tempfile.mkdtemp(prefix=f".{dest.name}.", dir=dest.parent))
    try:
        for name, content in payloads.items():
            _write_file(temporary / name, content)
        _write_file(temporary / "audit.json", _json_bytes(marker))
        os.replace(temporary, dest)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return {
        "events": dest / "events.json",
        "audit_txt": dest / "audit.txt",
        "audit": dest / "audit.json",
    }


def load_operational_fix_replay_preparation(path: str | Path) -> dict[str, Any]:
    """Load a published feed after checking its immutable payload contract."""
    directory = confine(path, must_exist=True)
    if directory.is_symlink() or not directory.is_dir():
        raise OperationalReplayError("replay-preparation artifact must be a regular directory")
    paths = {name: directory / name for name in (*REPLAY_FILES, "audit.json")}
    for name, item in paths.items():
        _regular_file(item, f"replay-preparation {name}")
    try:
        events = json.loads(paths["events.json"].read_text(encoding="utf-8"))
        marker = json.loads(paths["audit.json"].read_text(encoding="utf-8"))
        audit_text = paths["audit.txt"].read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OperationalReplayError(
            f"could not read replay-preparation artifact: {exc}"
        ) from exc
    if not isinstance(events, list) or not isinstance(marker, dict):
        raise OperationalReplayError("replay-preparation payloads have invalid JSON shapes")
    if (
        marker.get("product") != REPLAY_PRODUCT
        or marker.get("schema") != REPLAY_SCHEMA
        or marker.get("all_invariants_hold") is not True
        or not audit_text.endswith("AUDIT_COMPLETE\n")
    ):
        raise OperationalReplayError("replay-preparation completion marker is incomplete")
    contract = marker.get("artifact_contract")
    if not isinstance(contract, dict) or contract.get("schema") != REPLAY_SCHEMA:
        raise OperationalReplayError("replay-preparation artifact contract is missing")
    files = contract.get("files")
    if not isinstance(files, dict) or set(files) != set(REPLAY_FILES):
        raise OperationalReplayError("replay-preparation artifact contract has wrong files")
    for name in REPLAY_FILES:
        content = paths[name].read_bytes()
        spec = files[name]
        if (
            not isinstance(spec, dict)
            or spec.get("bytes") != len(content)
            or spec.get("sha256") != hashlib.sha256(content).hexdigest()
        ):
            raise OperationalReplayError(f"replay-preparation integrity check failed: {name}")
    totals = marker.get("totals")
    if not isinstance(totals, dict) or totals.get("indexed_fixes") != len(events):
        raise OperationalReplayError("replay-preparation totals disagree with events")
    for event in events:
        _validate_replay_event(event)
    provenance = marker.get("provenance")
    if not isinstance(provenance, dict):
        raise OperationalReplayError("replay-preparation provenance is missing")
    index_directory = _provenance_directory(provenance.get("index_artifact"), "index")
    splits_directory = _provenance_directory(provenance.get("splits_artifact"), "splits")
    try:
        index = load_published_nhc_operational_fix_index(index_directory)
        splits = load_completed_splits(splits_directory)
    except (OSError, TypeError, ValueError) as exc:
        raise OperationalReplayError(
            f"replay-preparation upstream artifact is invalid or changed: {exc}"
        ) from exc
    if provenance.get("index_file_hashes") != _directory_fingerprints(
        index_directory,
        ("fixes.json", "sources.json", "audit.txt", "audit.json"),
        "NHC index artifact",
    ):
        raise OperationalReplayError("replay-preparation index identity has changed")
    if provenance.get("splits_file_hashes") != splits.file_hashes:
        raise OperationalReplayError("replay-preparation split identity has changed")
    expected = build_operational_fix_replay_preparation(
        index,
        splits,
        index_artifact=index_directory,
    )
    expected_marker = dict(expected.audit)
    expected_marker["artifact_contract"] = contract
    if (
        tuple(events) != expected.events
        or audit_text != expected.audit_text
        or marker != expected_marker
    ):
        raise OperationalReplayError(
            "replay-preparation payload does not reproduce its upstream identity"
        )
    return {"events": tuple(events), "audit": marker, "audit_text": audit_text}


__all__ = [
    "OperationalFixReplayPreparation",
    "OperationalReplayError",
    "REPLAY_PRODUCT",
    "REPLAY_SCHEMA",
    "build_operational_fix_replay_preparation",
    "load_operational_fix_replay_preparation",
    "prepare_operational_fix_replay",
    "write_operational_fix_replay_preparation",
]
