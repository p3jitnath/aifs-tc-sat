"""Streaming construction of content-verified satellite events."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import ijson

from ..data.multiyear_splits import (
    CALIBRATION_YEARS,
    FIT_YEARS,
    MULTIYEAR_SPLIT_SCHEMA,
    TEST_YEARS,
)
from ..data.preprocessing import PreprocessingError
from ..data.splits_2023 import FOLD_SCHEMA
from ..paths import confine, workspace_root

SATELLITE_EVENT_SCHEMA = "aifs_tcint.satellite_event_catalog_2023.v1"
MULTIYEAR_SATELLITE_EVENT_SCHEMA = "aifs_tcint.satellite_event_catalog_multiyear.v1"
CANONICAL_MODALITY_CHANNELS = {
    "geo": tuple(f"CMI_C{index:02d}" for index in range(1, 17)),
    "pmw": ("37H", "37V", "89H", "89V"),
    "sar": ("wind_speed",),
}


class _StrictJSONReader:
    """Present legacy bare NaN metadata as JSON null without changing the source."""

    def __init__(self, handle: Any) -> None:
        """Initialize the instance with its configured inputs."""
        self._handle = handle
        self._pending = b""

    def read(self, size: int = -1) -> bytes:
        """Return up to the requested bytes after normalizing legacy NaN tokens."""
        if size < 0:
            return self._pending + self._handle.read().replace(b": NaN", b": null")
        while len(self._pending) < size:
            line = self._handle.readline()
            if not line:
                break
            self._pending += line.replace(b": NaN", b": null")
        output = self._pending[:size]
        self._pending = self._pending[size:]
        return output


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular_file(path: str | Path, label: str) -> Path:
    """Resolve a file and reject inputs that violate the workspace contract."""
    source = confine(path, must_exist=True)
    if source.is_symlink() or not source.is_file():
        raise PreprocessingError(f"{label} must be a regular workspace file")
    return source


def _read_json(path: Path, label: str) -> dict[str, Any]:
    """Decode the stored JSON document."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreprocessingError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise PreprocessingError(f"{label} is not a JSON object")
    return payload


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


def _manifest_candidates(path: Path, eligible_storms: set[str]) -> dict[str, dict[str, str]]:
    """Identify indexed products eligible for this forecast."""
    candidates: dict[str, dict[str, str]] = {}
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"observation_id", "storm_id", "modality", "uri"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise PreprocessingError("satellite manifest lacks event identity columns")
        for row in reader:
            if row["storm_id"] not in eligible_storms or row["modality"] not in {
                "geo",
                "pmw",
                "sar",
            }:
                continue
            if row["uri"] in candidates:
                raise PreprocessingError(f"duplicate satellite manifest URI: {row['uri']}")
            candidates[row["uri"]] = row
    return candidates


def _content_times(
    inspection: dict[str, Any], manifest_row: dict[str, str]
) -> tuple[datetime, datetime, datetime | None, str]:
    """Recover observation times recorded in the product."""
    modality = manifest_row["modality"]
    metadata = inspection.get("time_metadata")
    if not isinstance(metadata, dict):
        raise PreprocessingError("satellite inspection lacks time metadata")
    if modality == "geo":
        start = _time(metadata.get("time_coverage_start"), "GEO acquisition start")
        end = _time(metadata.get("time_coverage_end"), "GEO acquisition end")
        created_value = metadata.get("date_created")
        created = _time(created_value, "GEO product creation") if created_value else None
        source = "content_time_coverage"
    elif modality == "pmw":
        units = metadata.get("time_var_units")
        raw = metadata.get("time_var_raw_value")
        if (
            units != "seconds since 1970-01-01T00:00:00Z"
            or not isinstance(raw, list)
            or len(raw) != 1
        ):
            raise PreprocessingError("PMW content time is not one Unix timestamp")
        try:
            timestamp = float(raw[0])
        except (TypeError, ValueError) as exc:
            raise PreprocessingError("PMW content time is invalid") from exc
        if not math.isfinite(timestamp):
            raise PreprocessingError("PMW content time is not finite")
        start = end = datetime.fromtimestamp(timestamp, tz=UTC)
        created_value = metadata.get("date_created")
        created = _time(created_value, "PMW product creation") if created_value else None
        source = "content_overpass_time"
    else:
        measurement = _time(metadata.get("measurementDate"), "SAR measurement time")
        start = _time(manifest_row["acquisition_start"], "SAR filename interval start")
        end = _time(manifest_row["acquisition_end"], "SAR filename interval end")
        if not start <= measurement <= end:
            raise PreprocessingError("SAR measurement time is outside its source interval")
        created_value = metadata.get("l2ProcessingUtcTime")
        created = _time(created_value, "SAR product creation") if created_value else None
        source = "content_measurement_with_source_interval"
    if end < start:
        raise PreprocessingError("satellite acquisition interval is reversed")
    return start, end, created, source


def _selected_channels(inspection: dict[str, Any], modality: str) -> tuple[list[str], bool]:
    """Map the product variables to the requested sensor channels."""
    selected = inspection.get("selected_channel_candidates")
    excluded = inspection.get("excluded_fields")
    if not isinstance(selected, list) or not all(isinstance(value, str) for value in selected):
        raise PreprocessingError("satellite inspection selected channels are invalid")
    if not isinstance(excluded, dict) or set(selected) & set(excluded):
        raise PreprocessingError("satellite selected channels intersect excluded fields")
    if modality == "geo":
        eligible = tuple(selected) == CANONICAL_MODALITY_CHANNELS["geo"]
    elif modality == "pmw":
        provenance = inspection.get("provenance")
        selection = (
            provenance.get("pmw_channel_selection") if isinstance(provenance, dict) else None
        )
        eligible = (
            isinstance(selection, dict)
            and set(selection) == set(CANONICAL_MODALITY_CHANNELS["pmw"])
            and all(
                isinstance(selection[channel], dict)
                and selection[channel].get("available") is True
                and selection[channel].get("selected_field") in selected
                for channel in CANONICAL_MODALITY_CHANNELS["pmw"]
            )
            and len(selected) == 4
        )
    else:
        eligible = selected == ["wind_speed"]
    return selected, eligible


def _protocol_assignment(protocol: dict[str, Any]) -> dict[str, Any]:
    """Validate a frozen split protocol and return its event assignment contract."""
    schema = protocol.get("schema")
    rows = protocol.get("rows")
    if not isinstance(rows, list):
        raise PreprocessingError("satellite split protocol lacks rows")
    if schema == FOLD_SCHEMA:
        assignments = {
            row["storm_id"]: row["outer_fold"]
            for row in rows
            if isinstance(row, dict)
            and isinstance(row.get("storm_id"), str)
            and type(row.get("outer_fold")) is int
        }
        if len(assignments) != len(rows):
            raise PreprocessingError("2023 fold protocol contains malformed assignments")
        return {
            "assignments": assignments,
            "assignment_field": "outer_fold",
            "allowed_years": {2023},
            "event_schema": SATELLITE_EVENT_SCHEMA,
            "legacy_2023": True,
        }
    if schema != MULTIYEAR_SPLIT_SCHEMA:
        raise PreprocessingError("satellite split protocol schema is unsupported")
    boundary = protocol.get("causal_boundary")
    if (
        not isinstance(boundary, dict)
        or boundary.get("future_information_used") is not False
        or boundary.get("target_values_used") is not False
        or boundary.get("best_track_centers_used") is not False
        or boundary.get("complete_storm_roles") is not True
        or boundary.get("test_years_used_for_model_selection") is not False
    ):
        raise PreprocessingError("multiyear split protocol violates its claim boundary")
    role_by_year = {
        **{year: "fit" for year in FIT_YEARS},
        **{year: "calibration" for year in CALIBRATION_YEARS},
        **{year: "test" for year in TEST_YEARS},
    }
    assignments: dict[str, str] = {}
    allowed_years: set[int] = set()
    for row in rows:
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("storm_id"), str)
            or type(row.get("season")) is not int
            or row.get("role") != role_by_year.get(row.get("season"))
            or row["storm_id"] in assignments
        ):
            raise PreprocessingError("multiyear split protocol contains malformed rows")
        assignments[row["storm_id"]] = row["role"]
        allowed_years.add(row["season"])
    return {
        "assignments": assignments,
        "assignment_field": "temporal_role",
        "allowed_years": allowed_years,
        "event_schema": MULTIYEAR_SATELLITE_EVENT_SCHEMA,
        "legacy_2023": False,
    }


def build_satellite_event_catalog(
    *, manifest_csv: str | Path, inspections_json: str | Path, fold_protocol_path: str | Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stream inspections and retain events admitted by a frozen storm protocol."""
    manifest_source = _regular_file(manifest_csv, "satellite manifest")
    manifest_audit_path = _regular_file(
        manifest_source.parent / "audit.json", "manifest audit"
    )
    manifest_audit = _read_json(manifest_audit_path, "manifest audit")
    if manifest_audit.get("totals", {}).get("observations") is None:
        raise PreprocessingError("satellite manifest audit is incomplete")
    inspection_source = _regular_file(inspections_json, "satellite inspections")
    inspection_audit_path = _regular_file(
        inspection_source.parent / "audit.json", "inspection audit"
    )
    inspection_audit = _read_json(inspection_audit_path, "inspection audit")
    if (
        inspection_audit.get("product") != "netcdf_content_inspection"
        or inspection_audit.get("totals", {}).get("errors") != 0
    ):
        raise PreprocessingError("satellite inspection audit is not a complete clean run")
    protocol_source = _regular_file(fold_protocol_path, "satellite split protocol")
    protocol = _read_json(protocol_source, "satellite split protocol")
    assignment = _protocol_assignment(protocol)
    assignment_by_storm = assignment["assignments"]
    candidates = _manifest_candidates(manifest_source, set(assignment_by_storm))
    matched: set[str] = set()
    events: list[dict[str, Any]] = []
    time_exclusions: list[dict[str, str]] = []
    counts: Counter[str] = Counter()
    with inspection_source.open("rb") as handle:
        for inspection in ijson.items(_StrictJSONReader(handle), "item", use_float=True):
            if not isinstance(inspection, dict):
                raise PreprocessingError("satellite inspection entry is not an object")
            uri = inspection.get("uri")
            if uri not in candidates:
                continue
            if uri in matched:
                raise PreprocessingError(f"duplicate satellite inspection URI: {uri}")
            matched.add(uri)
            row = candidates[uri]
            if inspection.get("modality") != row["modality"]:
                raise PreprocessingError("satellite inspection modality mismatch")
            try:
                start, end, created, time_source = _content_times(inspection, row)
            except PreprocessingError as exc:
                if assignment["legacy_2023"]:
                    raise
                reason = (
                    "missing_content_time_metadata"
                    if "missing" in str(exc).lower()
                    else "invalid_content_time_metadata"
                )
                time_exclusions.append(
                    {
                        "uri": str(uri),
                        "storm_id": row["storm_id"],
                        "modality": row["modality"],
                        "reason": reason,
                        "detail": str(exc),
                    }
                )
                counts[f"{row['modality']}_{reason}"] += 1
                continue
            if start.year not in assignment["allowed_years"]:
                outside_key = (
                    "outside_2023_content_time"
                    if assignment["legacy_2023"]
                    else "outside_protocol_content_year"
                )
                counts[outside_key] += 1
                continue
            selected, model_eligible = _selected_channels(inspection, row["modality"])
            if row["modality"] == "pmw" and model_eligible:
                channel_mapping = {
                    channel: inspection["provenance"]["pmw_channel_selection"][channel][
                        "selected_field"
                    ]
                    for channel in CANONICAL_MODALITY_CHANNELS["pmw"]
                }
            elif model_eligible:
                channel_mapping = {
                    channel: source
                    for channel, source in zip(
                        CANONICAL_MODALITY_CHANNELS[row["modality"]], selected, strict=False
                    )
                }
            else:
                channel_mapping = {}
            spatial = inspection.get("spatial_coordinate_fields")
            quality = inspection.get("quality_mask_fields")
            if not isinstance(spatial, list) or not isinstance(quality, list):
                raise PreprocessingError("satellite inspection lacks crop metadata")
            source_path = _regular_file(workspace_root() / "data" / uri, "satellite source")
            event_id = "sat-" + hashlib.sha256(uri.encode("utf-8")).hexdigest()[:24]
            reason = "" if model_eligible else "canonical_channels_unavailable"
            event = {
                "schema": assignment["event_schema"],
                "event_id": event_id,
                "storm_id": row["storm_id"],
                "modality": row["modality"],
                "source": row["source"],
                "sensor": row["sensor"],
                "product": inspection["product"],
                "acquisition_start": start.isoformat(),
                "acquisition_end": end.isoformat(),
                "product_created_at": created.isoformat() if created else None,
                "time_evidence": time_source,
                "uri": uri,
                "source_bytes": source_path.stat().st_size,
                "selected_channels": selected,
                "canonical_channel_mapping": channel_mapping,
                "quality_mask_fields": quality,
                "spatial_coordinate_fields": spatial,
                "model_eligible": model_eligible,
                "exclusion_reason": reason,
                "source_product_center_used": False,
                "causal_recrop_required": True,
                "availability": {
                    "acquisition_time_upper_bound": end.isoformat(),
                    "historical_delivery_verified": False,
                    "pseudo_operational_delay_applied": False,
                },
            }
            event[assignment["assignment_field"]] = assignment_by_storm[row["storm_id"]]
            events.append(event)
            counts[f"{row['modality']}_events"] += 1
            counts[f"{row['modality']}_model_eligible"] += int(model_eligible)
    missing = set(candidates) - matched
    if missing:
        raise PreprocessingError(
            f"{len(missing)} eligible-storm manifest records lack content inspections"
        )
    events.sort(key=lambda event: (event["acquisition_end"], event["event_id"]))
    if len({event["event_id"] for event in events}) != len(events):
        raise PreprocessingError("satellite event IDs are not unique")
    audit = {
        "schema": assignment["event_schema"],
        "storms_with_events": len({event["storm_id"] for event in events}),
        "events": len(events),
        "model_eligible_events": sum(event["model_eligible"] for event in events),
        "counts": dict(sorted(counts.items())),
        "sources": {
            "manifest_uri": manifest_source.relative_to(workspace_root()).as_posix(),
            "manifest_sha256": _sha256(manifest_source),
            "manifest_audit_sha256": _sha256(manifest_audit_path),
            "inspections_uri": inspection_source.relative_to(workspace_root()).as_posix(),
            "inspections_bytes": inspection_source.stat().st_size,
            "inspections_sha256": _sha256(inspection_source),
            "inspection_audit_sha256": _sha256(inspection_audit_path),
        },
        "causal_boundary": {
            "content_acquisition_time_verified": True,
            "historical_delivery_time_verified": False,
            "source_product_center_used": False,
            "causal_recrop_required": True,
            "ibtracs_fields_used": False,
            "nwp_ancillary_fields_used": False,
        },
    }
    if assignment["legacy_2023"]:
        audit["sources"]["fold_protocol_sha256"] = _sha256(protocol_source)
        audit["year"] = 2023
        audit["storms_in_fold_protocol"] = len(assignment_by_storm)
    else:
        audit["sources"]["split_protocol_sha256"] = _sha256(protocol_source)
        audit["years"] = sorted(assignment["allowed_years"])
        audit["storms_in_split_protocol"] = len(assignment_by_storm)
        audit["temporal_role_counts"] = {
            role: sum(value == role for value in assignment_by_storm.values())
            for role in ("fit", "calibration", "test")
        }
        outside = counts.get("outside_protocol_content_year", 0)
        audit["time_evidence_exclusions"] = time_exclusions
        audit["reconciliation"] = {
            "candidate_manifest_records": len(candidates),
            "matched_inspections": len(matched),
            "events": len(events),
            "time_evidence_exclusions": len(time_exclusions),
            "outside_protocol_content_year": outside,
            "all_candidates_reconcile": (
                len(candidates) == len(events) + len(time_exclusions) + outside
            ),
        }
    return events, audit


def write_satellite_event_catalog(
    events: list[dict[str, Any]], audit: dict[str, Any], output_dir: str | Path
) -> dict[str, Path]:
    """Publish events immutably, with the audit completion marker last."""
    if audit.get("schema") not in {
        SATELLITE_EVENT_SCHEMA,
        MULTIYEAR_SATELLITE_EVENT_SCHEMA,
    } or audit.get("events") != len(events):
        raise PreprocessingError("satellite event catalog payload is inconsistent")
    if (
        audit.get("schema") == MULTIYEAR_SATELLITE_EVENT_SCHEMA
        and audit.get("reconciliation", {}).get("all_candidates_reconcile") is not True
    ):
        raise PreprocessingError("multiyear satellite event candidates do not reconcile")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(
            f"refusing to overwrite satellite event catalog {destination}"
        )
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


__all__ = [
    "CANONICAL_MODALITY_CHANNELS",
    "MULTIYEAR_SATELLITE_EVENT_SCHEMA",
    "SATELLITE_EVENT_SCHEMA",
    "build_satellite_event_catalog",
    "write_satellite_event_catalog",
]
