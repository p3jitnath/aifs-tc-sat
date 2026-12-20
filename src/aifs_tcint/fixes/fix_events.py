"""Pseudo-operational 2023 CARQ tau-0 events for matched forecast reissues."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from ..data.preprocessing import PreprocessingError
from ..paths import confine, workspace_root
from .operational_fixes import OperationalFixError, parse_atcf_a_deck

FIX_EVENT_SCHEMA = "aifs_tcint.carq_fix_events_2023.v2"


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _deck_path(deck_root: Path, storm_id: str) -> Path:
    """Locate the operational track file for a cyclone."""
    if len(storm_id) != 8:
        raise PreprocessingError(f"invalid NHC storm ID: {storm_id}")
    path = confine(
        deck_root / f"a{storm_id[:2].lower()}{storm_id[2:4]}{storm_id[4:]}.dat.gz",
        must_exist=True,
    )
    if path.is_symlink() or not path.is_file():
        raise PreprocessingError(f"CARQ deck for {storm_id} must be a regular file")
    return path


def build_fix_events(
    *, storm_ids: list[str], deck_root: str | Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Parse one causal scalar event for each unique CARQ tau-0 cycle."""
    root = confine(deck_root, must_exist=True)
    if root.is_symlink() or not root.is_dir():
        raise PreprocessingError("CARQ deck root must be a regular workspace directory")
    normalized_storms = sorted(set(storm_ids))
    events: list[dict[str, Any]] = []
    sources: dict[str, dict[str, Any]] = {}
    for storm_id in normalized_storms:
        source = _deck_path(root, storm_id)
        source_sha256 = _sha256(source)
        try:
            parsed = parse_atcf_a_deck(
                source,
                expected_storm_id=storm_id,
                source_uri=source.relative_to(workspace_root()).as_posix(),
                source_sha256=source_sha256,
                selected_techniques=("CARQ",),
            )
        except OperationalFixError as exc:
            raise PreprocessingError(f"cannot parse CARQ events for {storm_id}") from exc
        for fix in parsed.fixes:
            if fix.technique != "CARQ" or fix.tau_hours != 0:
                continue
            events.append(
                {
                    "schema": FIX_EVENT_SCHEMA,
                    "event_id": fix.fix_id,
                    "storm_id": fix.storm_id,
                    "modality": "fix",
                    "model_eligible": True,
                    "acquisition_end": fix.valid_time.isoformat(),
                    "available_at": fix.cycle_time.isoformat(),
                    "availability_assumption": "cycle_time_pseudo_operational",
                    "realtime_dissemination_proven": False,
                    "max_wind_kt": fix.max_wind_kt,
                    "min_pressure_hpa": fix.min_pressure_hpa,
                    "center_lat": fix.center_lat,
                    "center_lon": fix.center_lon,
                    "source_uri": fix.source_uri,
                    "source_sha256": fix.source_sha256,
                    "source_line_numbers": list(fix.source_line_numbers),
                }
            )
        sources[storm_id] = {
            "uri": source.relative_to(workspace_root()).as_posix(),
            "sha256": source_sha256,
            "bytes": source.stat().st_size,
        }
    events.sort(
        key=lambda event: (event["acquisition_end"], event["storm_id"], event["event_id"])
    )
    if len({event["event_id"] for event in events}) != len(events):
        raise PreprocessingError("CARQ event identities are not unique")
    audit = {
        "schema": FIX_EVENT_SCHEMA,
        "events": len(events),
        "storms": len(normalized_storms),
        "sources": sources,
        "causal_boundary": {
            "availability_assumption": "cycle_time_pseudo_operational",
            "realtime_dissemination_proven": False,
            "tau_zero_only": all(
                event["acquisition_end"] == event["available_at"] for event in events
            ),
            "best_track_fields_used": False,
        },
    }
    return events, audit


def write_fix_events(
    events: list[dict[str, Any]], audit: dict[str, Any], output_dir: str | Path
) -> dict[str, Path]:
    """Publish an immutable CARQ event catalog with the audit written last."""
    if audit.get("schema") != FIX_EVENT_SCHEMA or audit.get("events") != len(events):
        raise PreprocessingError("CARQ event payload is inconsistent")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite CARQ events {destination}")
    destination.mkdir(parents=True)
    events_path = destination / "events.json"
    temporary_events = events_path.with_name(events_path.name + ".tmp")
    temporary_events.write_text(
        json.dumps(events, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary_events, events_path)
    final_audit = dict(audit)
    final_audit["events_sha256"] = _sha256(events_path)
    audit_path = destination / "audit.json"
    temporary_audit = audit_path.with_name(audit_path.name + ".tmp")
    temporary_audit.write_text(
        json.dumps(final_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary_audit, audit_path)
    return {"events": events_path, "audit": audit_path}


__all__ = ["FIX_EVENT_SCHEMA", "build_fix_events", "write_fix_events"]
