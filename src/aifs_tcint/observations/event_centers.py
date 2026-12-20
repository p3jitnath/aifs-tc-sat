"""Protocol-bound causal storm centres for selected satellite events."""

from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from ..data.preprocessing import PreprocessingError
from ..fixes.operational_fixes import OperationalFixError, parse_atcf_a_deck
from ..paths import confine, workspace_root
from ..updater.intermittent_replay import (
    MULTIYEAR_REPLAY_SCHEDULE_SCHEMA,
    REPLAY_SCHEDULE_SCHEMA,
)
from .satellite_events import MULTIYEAR_SATELLITE_EVENT_SCHEMA, SATELLITE_EVENT_SCHEMA

EVENT_CENTER_SCHEMA = "aifs_tcint.causal_satellite_event_centers_2023.v1"
MULTIYEAR_EVENT_CENTER_SCHEMA = "aifs_tcint.causal_satellite_event_centers_multiyear.v1"


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _regular_file(path: str | Path, label: str) -> Path:
    """Resolve a file and reject inputs that violate the workspace contract."""
    source = confine(path, must_exist=True)
    if source.is_symlink() or not source.is_file():
        raise PreprocessingError(f"{label} must be a regular workspace file")
    return source


def _json(path: Path, label: str) -> Any:
    """Read the JSON payload associated with an artifact."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreprocessingError(f"{label} is not valid JSON") from exc


def _time(value: object, label: str) -> datetime:
    """Parse a timestamp for chronological comparison."""
    if not isinstance(value, str):
        raise PreprocessingError(f"{label} is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PreprocessingError(f"{label} is invalid") from exc
    if parsed.tzinfo is None:
        raise PreprocessingError(f"{label} must be timezone-aware")
    return parsed.astimezone(UTC)


def _selected_ids(schedule_path: Path) -> set[str]:
    """Identify events retained by the causal selector."""
    schedule_audit_path = _regular_file(schedule_path.parent / "audit.json", "schedule audit")
    audit = _json(schedule_audit_path, "schedule audit")
    if audit.get("schema") not in {
        REPLAY_SCHEDULE_SCHEMA,
        MULTIYEAR_REPLAY_SCHEDULE_SCHEMA,
    } or audit.get("schedule_sha256") != _sha256(schedule_path):
        raise PreprocessingError("replay schedule hash mismatch")
    rows = _json(schedule_path, "replay schedule")
    if not isinstance(rows, list):
        raise PreprocessingError("replay schedule is not a list")
    selected: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            continue
        event_ids = row.get("available_satellite_event_ids")
        if event_ids is None:
            event_ids = row.get("available_event_ids", [])
        if not isinstance(event_ids, list):
            raise PreprocessingError("replay schedule satellite event IDs are invalid")
        selected.update(event_id for event_id in event_ids if isinstance(event_id, str))
    return selected


def _deck_path(storm_id: str, deck_root: Path) -> Path:
    """Locate the operational track file for a cyclone."""
    if len(storm_id) != 8:
        raise PreprocessingError(f"invalid NHC storm ID: {storm_id}")
    filename = f"a{storm_id[:2].lower()}{storm_id[2:4]}{storm_id[4:]}.dat.gz"
    candidates = [deck_root / filename, deck_root / storm_id[4:] / filename]
    matches = [candidate for candidate in candidates if candidate.is_file()]
    if len(matches) != 1:
        raise PreprocessingError(f"CARQ deck for {storm_id} is not uniquely available")
    return _regular_file(matches[0], f"CARQ deck for {storm_id}")


def build_event_centers(
    *, event_catalog_path: str | Path, schedule_path: str | Path, deck_root: str | Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Resolve each selected event to the latest prior same-storm CARQ position."""
    event_source = _regular_file(event_catalog_path, "satellite event catalog")
    event_audit_path = _regular_file(event_source.parent / "audit.json", "event audit")
    event_audit = _json(event_audit_path, "event audit")
    events = _json(event_source, "satellite event catalog")
    event_schema = event_audit.get("schema")
    if (
        not isinstance(events, list)
        or event_schema
        not in {SATELLITE_EVENT_SCHEMA, MULTIYEAR_SATELLITE_EVENT_SCHEMA}
        or event_audit.get("events_sha256") != _sha256(event_source)
    ):
        raise PreprocessingError("satellite event catalog is incomplete")
    schedule_source = _regular_file(schedule_path, "replay schedule")
    schedule_audit_path = _regular_file(
        schedule_source.parent / "audit.json", "schedule audit"
    )
    schedule_audit = _json(schedule_audit_path, "schedule audit")
    multiyear = event_schema == MULTIYEAR_SATELLITE_EVENT_SCHEMA
    expected_schedule_schema = (
        MULTIYEAR_REPLAY_SCHEDULE_SCHEMA if multiyear else REPLAY_SCHEDULE_SCHEMA
    )
    if schedule_audit.get("schema") != expected_schedule_schema:
        raise PreprocessingError("event catalogue and replay schedule protocols disagree")
    selected_ids = _selected_ids(schedule_source)
    event_by_id = {
        event["event_id"]: event
        for event in events
        if isinstance(event, dict) and event.get("event_id") in selected_ids
    }
    if set(event_by_id) != selected_ids:
        raise PreprocessingError("selected replay events do not reconcile with event catalog")
    freeze_record = schedule_audit.get("model_selection_freeze")
    if multiyear:
        from ..corrections.model_selection import verify_temporal_roles

        verify_temporal_roles(
            {event["storm_id"]: event.get("temporal_role") for event in event_by_id.values()},
            freeze_record,
        )
    source_root = confine(deck_root, must_exist=True)
    if source_root.is_symlink() or not source_root.is_dir():
        raise PreprocessingError("CARQ deck root must be a regular workspace directory")

    fixes_by_storm: dict[str, tuple[Any, ...]] = {}
    source_records: dict[str, dict[str, Any]] = {}
    for storm_id in sorted({str(event["storm_id"]) for event in event_by_id.values()}):
        source = _deck_path(storm_id, source_root)
        digest = _sha256(source)
        try:
            fixes = parse_atcf_a_deck(
                source,
                expected_storm_id=storm_id,
                source_uri=source.relative_to(workspace_root()).as_posix(),
                source_sha256=digest,
                selected_techniques=("CARQ",),
            ).fixes
        except OperationalFixError as exc:
            raise PreprocessingError(
                f"cannot parse causal CARQ centres for {storm_id}"
            ) from exc
        fixes_by_storm[storm_id] = fixes
        source_records[storm_id] = {
            "uri": source.relative_to(workspace_root()).as_posix(),
            "sha256": digest,
            "bytes": source.stat().st_size,
        }

    centers: list[dict[str, Any]] = []
    exclusions: Counter[str] = Counter()
    ages: list[float] = []
    for event_id in sorted(selected_ids):
        event = event_by_id[event_id]
        acquisition = _time(event["acquisition_end"], "event acquisition end")
        eligible = [
            fix
            for fix in fixes_by_storm[str(event["storm_id"])]
            if fix.cycle_time <= acquisition
        ]
        if not eligible:
            exclusions["no_prior_carq_position"] += 1
            continue
        fix = max(eligible, key=lambda value: (value.cycle_time, value.fix_id))
        age_hours = (acquisition - fix.cycle_time).total_seconds() / 3600.0
        ages.append(age_hours)
        centers.append(
            {
                "schema": (
                    MULTIYEAR_EVENT_CENTER_SCHEMA if multiyear else EVENT_CENTER_SCHEMA
                ),
                "event_id": event_id,
                "storm_id": event["storm_id"],
                "modality": event["modality"],
                "acquisition_end": acquisition.isoformat(),
                "center_valid_time": fix.valid_time.isoformat(),
                "center_available_at": fix.cycle_time.isoformat(),
                "center_lat": fix.center_lat,
                "center_lon": fix.center_lon,
                "center_age_hours": age_hours,
                "center_source": "operational_fix_carq_tau0",
                "availability_assumption": "cycle_time_pseudo_operational",
                "realtime_dissemination_proven": False,
                "fix_id": fix.fix_id,
                "fix_source_uri": fix.source_uri,
                "fix_source_sha256": fix.source_sha256,
                "fix_source_line_numbers": list(fix.source_line_numbers),
                "source_product_center_used": False,
                **(
                    {"temporal_role": event["temporal_role"]} if multiyear else {}
                ),
            }
        )
    audit = {
        "schema": MULTIYEAR_EVENT_CENTER_SCHEMA if multiyear else EVENT_CENTER_SCHEMA,
        "selected_events": len(selected_ids),
        "centers": len(centers),
        "excluded_events": len(selected_ids) - len(centers),
        "exclusions_by_reason": dict(sorted(exclusions.items())),
        "storms": len(fixes_by_storm),
        "center_age_hours": {
            "minimum": float(np.min(ages)) if ages else None,
            "median": float(np.median(ages)) if ages else None,
            "maximum": float(np.max(ages)) if ages else None,
        },
        "sources": {
            "event_catalog_sha256": _sha256(event_source),
            "event_catalog_audit_sha256": _sha256(event_audit_path),
            "schedule_sha256": _sha256(schedule_source),
            "schedule_audit_sha256": _sha256(schedule_audit_path),
            "carq_decks": source_records,
        },
        "causal_boundary": {
            "center_valid_no_later_than_acquisition": all(
                _time(center["center_valid_time"], "center valid time")
                <= _time(center["acquisition_end"], "event acquisition")
                for center in centers
            ),
            "center_available_no_later_than_acquisition": all(
                _time(center["center_available_at"], "center availability")
                <= _time(center["acquisition_end"], "event acquisition")
                for center in centers
            ),
            "source_product_center_used": False,
            "best_track_center_used": False,
            "carq_realtime_dissemination_proven": False,
        },
    }
    if freeze_record is not None:
        audit["model_selection_freeze"] = freeze_record
    return centers, audit


def write_event_centers(
    centers: list[dict[str, Any]], audit: dict[str, Any], output_dir: str | Path
) -> dict[str, Path]:
    """Publish immutable event-centre evidence with audit last."""
    if audit.get("schema") not in {
        EVENT_CENTER_SCHEMA,
        MULTIYEAR_EVENT_CENTER_SCHEMA,
    } or audit.get("centers") != len(centers):
        raise PreprocessingError("event-centre payload is inconsistent")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite event centres {destination}")
    destination.mkdir(parents=True)
    centers_path = destination / "centers.json"
    temporary = centers_path.with_name(centers_path.name + ".tmp")
    temporary.write_text(
        json.dumps(centers, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, centers_path)
    final_audit = dict(audit)
    final_audit["centers_sha256"] = _sha256(centers_path)
    audit_path = destination / "audit.json"
    temporary_audit = audit_path.with_name(audit_path.name + ".tmp")
    temporary_audit.write_text(
        json.dumps(final_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary_audit, audit_path)
    return {"centers": centers_path, "audit": audit_path}


__all__ = [
    "EVENT_CENTER_SCHEMA",
    "MULTIYEAR_EVENT_CENTER_SCHEMA",
    "build_event_centers",
    "write_event_centers",
]
