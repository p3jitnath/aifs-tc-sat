"""Deterministic 2016–2025 AIFS-Single bulk inventories and resumable runner.

The inventory uses only the complete-storm split identity fields and the first six
ATCF A-deck fields (basin, cyclone number, cycle date, technique number, technique,
and tau).  It deliberately stops parsing before the position and intensity fields.
The runner keeps every attempt immutable, records the exact runtime and CDS cache
evidence, and never replaces a completed forecast or tracker artifact.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
import time
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from netCDF4 import Dataset, num2date

from ..paths import PathConfinementError, confine, workspace_root
from .aifs_pilot import (
    OFFICIAL_CHECKPOINT_BYTES,
    OFFICIAL_CHECKPOINT_REVISION,
    OFFICIAL_CHECKPOINT_SHA256,
    OFFICIAL_CHECKPOINT_URI,
    _cds_environment,
)
from .causal_track_association import (
    CausalIssuePosition,
    OperationalFixError,
    read_causal_tau0_positions,
)
from .tempest_tracker import (
    REQUIRED_FORECAST_FIELDS,
    TEMPEST_RELEASE,
    TEMPEST_SOURCE_REVISION,
    TEMPEST_SOURCE_URI,
    StitchedTrackPoint,
    associate_tracks_to_storms,
    build_connectivity,
    executable_probe,
    forecast_times,
    read_stitched_csv,
    run_tempest_tracker,
    sha256_file,
)

INVENTORY_PRODUCT = "aifs_tcint.aifs_2023_cycle_inventory"
INVENTORY_SCHEMA = "aifs_tcint.aifs_2023_cycle_inventory.v1"
MULTIYEAR_INVENTORY_PRODUCT = "aifs_tcint.aifs_cycle_inventory"
MULTIYEAR_INVENTORY_SCHEMA = "aifs_tcint.aifs_cycle_inventory.v2"
BULK_PRODUCT = "aifs_tcint.aifs_bulk_run"
BULK_SCHEMA = "aifs_tcint.aifs_bulk_run.v1"
RECLASSIFICATION_SCHEMA = "aifs_tcint.aifs_bulk_reclassification.v1"
REQUIRED_BULK_FIELDS = REQUIRED_FORECAST_FIELDS
_SPLIT_COLUMNS = {
    "sid",
    "storm_id",
    "identifier_source",
    "season",
    "basin",
    "fold",
    "role",
}
_EXTERNAL_FORBIDDEN_TOKENS = (
    "best_track",
    "besttrack",
    "ibtrac",
    "target",
    "center",
    "usa_lat",
    "usa_lon",
    "wmo_lat",
    "wmo_lon",
)
_INVENTORY_FORBIDDEN_TOKENS = _EXTERNAL_FORBIDDEN_TOKENS + (
    "intensity",
    "wind",
    "pressure",
    "msl",
    "latitude",
    "longitude",
    "u_",
    "v_",
    "z_",
)
_BOUNDARY_FIELDS = {
    "best_track_centers_used",
    "data_boundary",
    "fields_after_atcf_tau_parsed",
    "future_information_used",
    "operational_availability_claim",
    "payloads_are_era5_reanalysis",
    "selection_is_date_only",
    "target_values_used",
}
_NHC_FILENAME = re.compile(
    r"^a(?P<basin>al|ep|cp)(?P<number>\d{2})(?P<season>\d{4})\.dat\.gz$"
)
_DTG = re.compile(r"^\d{10}$")
_RUNTIME_PYTHON_URI = "runtime/.venv-aifs/bin/python"
_RUNTIME_PYTHON_LINK = Path("/opt/cray/pe/python/3.11.7/bin/python")
_SHARD_ASSIGNMENT_METHOD = "sha256(initialization_id) mod shard_count"
_STATE_SHARD_FILENAME = re.compile(
    r"^state-shard-(?P<index>\d{4,})-of-(?P<count>\d{4,})"
    r"(?:-worker-(?P<worker_index>\d{4,})-of-(?P<worker_count>\d{4,}))?\.json$"
)

# Measured from the two real pilots and the retained pilot logs/artifact timestamps.
# The forecast value is the complete first-pilot wall interval (13:02:08--13:06:44).
# The tracker value includes connectivity, DetectNodes, StitchNodes, and publication
# (13:49:34--13:49:43 for the second pilot), so it is intentionally conservative.
MEASURED_PILOT = {
    "forecast_seconds": 276.0,
    "tracker_seconds": 9.0,
    "forecast_bytes": 1_084_496_021,
    "tracker_bytes": 62_763_213,
    "source": [
        "runtime/aifs-pilot-session44-retry.log",
        "outputs/aifs-pilots/2023-one-initialization/aifs_forecast.nc",
        "outputs/aifs-pilots/20260809T134931317942Z/",
    ],
}


class AIFSBulkError(ValueError):
    """Raised when an inventory or bulk artifact cannot be accepted."""


def _validate_shard_arguments(shard_count: int, shard_index: int) -> tuple[int, int]:
    """Validate shard arguments."""
    if isinstance(shard_count, bool) or not isinstance(shard_count, int) or shard_count < 1:
        raise AIFSBulkError("shard_count must be an integer greater than or equal to 1")
    if (
        isinstance(shard_index, bool)
        or not isinstance(shard_index, int)
        or shard_index < 0
        or shard_index >= shard_count
    ):
        raise AIFSBulkError("shard_index must be an integer in the range [0, shard_count)")
    return shard_count, shard_index


def cycle_shard_index(initialization_id: str, shard_count: int) -> int:
    """Return a process-independent shard for one canonical initialization ID.

    Assignment uses the big-endian integer represented by the SHA-256 digest of the
    immutable UTF-8 ``initialization_id``, reduced modulo ``shard_count``.  It never
    uses Python's randomized ``hash`` and therefore does not depend on process timing
    or interpreter state.
    """
    _validate_shard_arguments(shard_count, 0)
    if not isinstance(initialization_id, str) or not initialization_id:
        raise AIFSBulkError("initialization_id must be a nonempty string")
    try:
        digest = hashlib.sha256(initialization_id.encode("utf-8")).digest()
    except UnicodeEncodeError as exc:
        raise AIFSBulkError("initialization_id must be valid UTF-8") from exc
    return int.from_bytes(digest, byteorder="big") % shard_count


def shard_cycles(
    cycles: list[dict[str, Any]], *, shard_count: int, shard_index: int
) -> list[dict[str, Any]]:
    """Select one complete, non-overlapping shard in canonical ID order."""
    shard_count, shard_index = _validate_shard_arguments(shard_count, shard_index)
    canonical_cycles: list[tuple[str, dict[str, Any]]] = []
    seen_ids: set[str] = set()
    for cycle in cycles:
        if not isinstance(cycle, dict):
            raise AIFSBulkError("cycle inventory contains a malformed cycle")
        initialization_id = cycle.get("initialization_id")
        if not isinstance(initialization_id, str) or not initialization_id:
            raise AIFSBulkError("cycle inventory initialization identity is malformed")
        if initialization_id in seen_ids:
            raise AIFSBulkError("cycle inventory contains duplicate initialization IDs")
        seen_ids.add(initialization_id)
        canonical_cycles.append((initialization_id, cycle))

    selected: list[dict[str, Any]] = []
    for initialization_id, cycle in sorted(canonical_cycles):
        if cycle_shard_index(initialization_id, shard_count) == shard_index:
            selected.append(cycle)
    return selected


def _regular_file(path: str | Path, label: str) -> Path:
    """Resolve a file and reject inputs that violate the workspace contract."""
    raw = Path(path)
    if raw.is_symlink():
        raise AIFSBulkError(f"{label} must not be a symlink")
    try:
        resolved = confine(raw, must_exist=True)
    except (FileNotFoundError, OSError, PathConfinementError, ValueError) as exc:
        raise AIFSBulkError(f"{label} is not confined or unavailable") from exc
    if resolved.is_symlink() or not resolved.is_file():
        raise AIFSBulkError(f"{label} must be a regular file")
    return resolved


def _runtime_python_path() -> Path:
    """Return the pinned runtime interpreter and verify its known launcher link."""
    path = workspace_root() / _RUNTIME_PYTHON_URI
    if path.is_symlink():
        if path.readlink() != _RUNTIME_PYTHON_LINK:
            raise AIFSBulkError("AIFS runtime Python has an unexpected symlink target")
        return path
    return _regular_file(path, "AIFS runtime Python")


def _directory(path: str | Path, label: str, *, create: bool = False) -> Path:
    """Require a workspace directory for the bulk run."""
    raw = Path(path)
    if raw.is_symlink():
        raise AIFSBulkError(f"{label} must not be a symlink")
    try:
        resolved = confine(raw, must_exist=False)
    except (OSError, PathConfinementError, ValueError) as exc:
        raise AIFSBulkError(f"{label} is not confined") from exc
    if resolved.exists() and (resolved.is_symlink() or not resolved.is_dir()):
        raise AIFSBulkError(f"{label} must be a regular directory")
    if create:
        resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _sha256_file(path: Path) -> str:
    """Compute a file digest without changing its contents."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_sha256(payload: object) -> str:
    """Hash the canonical JSON representation of a record."""
    encoded = json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n"
    return hashlib.sha256(encoded).hexdigest()


def _write_immutable_json(path: Path, payload: object) -> Path:
    """Write immutable JSON."""
    destination = confine(path, must_exist=False)
    if destination.exists() or destination.is_symlink():
        raise AIFSBulkError(f"refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def _write_atomic_json(path: Path, payload: object) -> Path:
    """Write atomic JSON."""
    destination = confine(path, must_exist=False)
    if destination.is_symlink():
        raise AIFSBulkError(f"refusing to overwrite symlink {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def _write_text_immutable(path: Path, text: str) -> Path:
    """Write text immutable."""
    destination = confine(path, must_exist=False)
    if destination.exists() or destination.is_symlink():
        raise AIFSBulkError(f"refusing to overwrite {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination


def _check_safe_payload(
    value: object,
    *,
    label: str,
    forbidden_tokens: tuple[str, ...] = _EXTERNAL_FORBIDDEN_TOKENS,
) -> None:
    """Reject external verification data from a provenance payload.

    The check is structural. A result may legitimately contain model track fields
    such as ``wind`` and explicit false-valued boundary claims, while an inventory is
    checked with the stricter inventory token set.
    """
    if isinstance(value, dict):
        for key, nested in value.items():
            lowered = str(key).lower().replace("-", "_")
            if key not in _BOUNDARY_FIELDS and any(
                token in lowered for token in forbidden_tokens
            ):
                raise AIFSBulkError(f"{label} contains forbidden field {key!r}")
            _check_safe_payload(nested, label=label, forbidden_tokens=forbidden_tokens)
    elif isinstance(value, list):
        for nested in value:
            _check_safe_payload(nested, label=label, forbidden_tokens=forbidden_tokens)


def _split_rows(
    path: str | Path, *, fold: str, role: str, season: int
) -> list[dict[str, str]]:
    """Split rows."""
    source = _regular_file(path, "split map")
    with source.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not _SPLIT_COLUMNS.issubset(reader.fieldnames):
            raise AIFSBulkError("split map is missing the required identity columns")
        rows = []
        for row in reader:
            if row.get("fold") != fold or row.get("role") != role:
                continue
            if row.get("season") != str(season):
                continue
            rows.append({key: str(row.get(key, "")) for key in _SPLIT_COLUMNS})
    if not rows:
        raise AIFSBulkError(
            f"the requested season={season}, fold={fold}, role={role} storm scope is empty"
        )
    return rows


def _first_six_atcf_fields(line: bytes) -> tuple[str, ...] | None:
    """Extract only ATCF fields through TAU; never materialize later fields."""
    fields: list[str] = []
    start = 0
    comma_count = 0
    for index, value in enumerate(line):
        if value != ord(","):
            continue
        fields.append(line[start:index].decode("ascii", errors="strict").strip())
        start = index + 1
        comma_count += 1
        if comma_count == 5:
            break
    if comma_count != 5:
        return None
    end = line.find(b",", start)
    if end < 0:
        end = len(line.rstrip(b"\r\n"))
    fields.append(line[start:end].decode("ascii", errors="strict").strip())
    return tuple(fields)


def _source_identity(path: Path) -> tuple[str, str, int]:
    """Identify the analysis data used to initialize the forecast."""
    match = _NHC_FILENAME.fullmatch(path.name)
    if match is None:
        raise AIFSBulkError(f"unexpected NHC source filename: {path.name}")
    storm_id = f"{match.group('basin').upper()}{match.group('number')}{match.group('season')}"
    return storm_id, _sha256_file(path), path.stat().st_size


def _scan_date_cycles(
    path: Path, expected_storm_id: str, *, season: int = 2023
) -> tuple[set[str], dict[str, int]]:
    """Scan date cycles."""
    cycles: set[str] = set()
    counts = {"carq_tau0_rows": 0, "duplicate_storm_cycles": 0, "malformed_prefix_rows": 0}
    with gzip.open(path, "rb") as handle:
        for raw_line in handle:
            try:
                fields = _first_six_atcf_fields(raw_line)
            except UnicodeDecodeError as exc:
                raise AIFSBulkError(f"non-ASCII ATCF prefix in {path.name}") from exc
            if fields is None:
                counts["malformed_prefix_rows"] += 1
                continue
            basin, number, dtg, _technique_number, technique, tau = fields
            basin = basin.upper()
            number = number.zfill(2)
            technique = technique.upper()
            if technique != "CARQ" or tau not in {"0", "+0", "00"}:
                continue
            if f"{basin}{number}{dtg[:4]}".replace(" ", "") != expected_storm_id:
                raise AIFSBulkError(f"CARQ identity mismatch in {path.name}")
            if not _DTG.fullmatch(dtg) or not dtg.startswith(str(season)):
                raise AIFSBulkError(f"invalid {season} CARQ cycle in {path.name}")
            try:
                parsed = datetime.strptime(dtg, "%Y%m%d%H").replace(tzinfo=UTC)
            except ValueError as exc:
                raise AIFSBulkError(f"invalid CARQ cycle timestamp in {path.name}") from exc
            cycle = parsed.isoformat()
            counts["carq_tau0_rows"] += 1
            if cycle in cycles:
                counts["duplicate_storm_cycles"] += 1
            cycles.add(cycle)
    return cycles, counts


def build_cycle_inventory(
    *,
    splits_csv: str | Path,
    raw_nhc_root: str | Path = "data/operational-fixes/raw/nhc/2023",
    fold: str = "2023",
    role: str = "test",
    season: int = 2023,
) -> dict[str, Any]:
    """Build a complete date-only NHC-backed initialization inventory for one season."""
    if not 2016 <= season <= 2025:
        raise AIFSBulkError("the bulk inventory season must be between 2016 and 2025")
    if fold not in {"2023", "2024", "2025"}:
        raise AIFSBulkError("the bulk inventory fold must be 2023, 2024, or 2025")
    if role not in {"fit", "calibration", "test"}:
        raise AIFSBulkError("the bulk inventory role is invalid")
    legacy_scope = season == 2023 and fold == "2023" and role == "test"
    rows = _split_rows(splits_csv, fold=fold, role=role, season=season)
    storm_rows = {row["storm_id"]: row for row in rows}
    if len(storm_rows) != len(rows):
        raise AIFSBulkError("split scope contains duplicate storm identities")

    source_root = _directory(raw_nhc_root, "NHC source directory")
    sources: list[dict[str, Any]] = []
    source_by_storm: dict[str, dict[str, Any]] = {}
    cycles_by_date: defaultdict[str, set[str]] = defaultdict(set)
    source_cycle_rows = 0
    duplicate_storm_cycles = 0
    malformed_prefix_rows = 0
    matched_storms: set[str] = set()

    for path in sorted(source_root.glob("*.dat.gz"), key=lambda value: value.name):
        if path.is_symlink():
            raise AIFSBulkError(f"NHC source is a symlink: {path.name}")
        match = _NHC_FILENAME.fullmatch(path.name)
        if match is None or match.group("season") != str(season):
            continue
        storm_id, source_hash, source_bytes = _source_identity(path)
        if storm_id not in storm_rows:
            continue
        matched_storms.add(storm_id)
        date_cycles, counts = _scan_date_cycles(path, storm_id, season=season)
        source_cycle_rows += counts["carq_tau0_rows"]
        duplicate_storm_cycles += counts["duplicate_storm_cycles"]
        malformed_prefix_rows += counts["malformed_prefix_rows"]
        source_uri = path.relative_to(workspace_root()).as_posix()
        source_record = {
            "storm_id": storm_id,
            "source_uri": source_uri,
            "source_bytes": source_bytes,
            "source_sha256": source_hash,
            "date_field_contract": "CARQ tau-0 cycle_time only; fields after TAU not parsed",
            "cycle_count": len(date_cycles),
        }
        sources.append(source_record)
        source_by_storm[storm_id] = source_record
        for cycle in date_cycles:
            cycles_by_date[cycle].add(storm_id)

    excluded = []
    for storm_id, row in sorted(storm_rows.items()):
        if storm_id in matched_storms:
            continue
        reason = (
            "no_authoritative_agency_identifier"
            if row["identifier_source"] != "USA_ATCF_ID"
            else f"no_local_nhc_a_deck_for_{season}"
        )
        excluded.append(
            {
                "sid": row["sid"],
                "storm_id": storm_id,
                "identifier_source": row["identifier_source"],
                "reason": reason,
            }
        )

    split_path = _regular_file(splits_csv, "split map")
    cycles = [
        {
            "initialization_id": f"{season}-{datetime.fromisoformat(cycle):%Y%m%d%H}",
            "cycle_time": cycle,
            "storm_ids": sorted(storm_ids),
            "storm_count": len(storm_ids),
            "source_refs": [
                {
                    "storm_id": storm_id,
                    "source_uri": source_by_storm[storm_id]["source_uri"],
                    "source_sha256": source_by_storm[storm_id]["source_sha256"],
                    "technique": "CARQ",
                    "tau": 0,
                }
                for storm_id in sorted(storm_ids)
            ],
        }
        for cycle, storm_ids in sorted(cycles_by_date.items())
    ]
    inventory = {
        "product": INVENTORY_PRODUCT if legacy_scope else MULTIYEAR_INVENTORY_PRODUCT,
        "schema": INVENTORY_SCHEMA if legacy_scope else MULTIYEAR_INVENTORY_SCHEMA,
        "scope": {
            "season": season,
            "split_fold": fold,
            "split_role": role,
            "storm_count": len(storm_rows),
            "matched_nhc_storm_count": len(matched_storms),
            "excluded_storm_count": len(excluded),
            "storm_scope_fields": [
                "sid",
                "storm_id",
                "identifier_source",
                "season",
                "basin",
                "fold",
                "role",
            ],
            "initialization_fields": [
                "technique",
                "tau",
                "cycle_time",
                "source_uri",
                "source_sha256",
            ],
        },
        "split_source": {
            "uri": split_path.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256_file(split_path),
            "selection_rule": (
                f"season={season}, fold={fold}, role={role}; identity fields only"
            ),
        },
        "sources": sources,
        "excluded_storms": excluded,
        "cycles": cycles,
        "counts": {
            "split_storms": len(storm_rows),
            "matched_nhc_storms": len(matched_storms),
            "excluded_storms": len(excluded),
            "source_files": len(sources),
            "carq_tau0_rows": source_cycle_rows,
            "duplicate_storm_cycle_rows": duplicate_storm_cycles,
            "malformed_prefix_rows": malformed_prefix_rows,
            "deduplicated_storm_cycles": sum(source["cycle_count"] for source in sources),
            "unique_initialization_cycles": len(cycles),
        },
        "causal_boundary": {
            "future_information_used": False,
            "target_values_used": False,
            "best_track_centers_used": False,
            "fields_after_atcf_tau_parsed": False,
            "selection_is_date_only": True,
        },
        "ordering": "cycle_time ascending; storm_ids and sources lexicographically sorted",
    }
    _check_safe_payload(
        inventory,
        label="cycle inventory",
        forbidden_tokens=_INVENTORY_FORBIDDEN_TOKENS,
    )
    return inventory


def write_cycle_inventory(
    inventory: dict[str, Any], output_dir: str | Path
) -> dict[str, Path]:
    """Publish an immutable inventory and human-readable reconciliation audit."""
    _check_safe_payload(
        inventory,
        label="cycle inventory",
        forbidden_tokens=_INVENTORY_FORBIDDEN_TOKENS,
    )
    destination = _directory(output_dir, "inventory output", create=True)
    inventory_path = _write_immutable_json(destination / "inventory.json", inventory)
    counts = inventory["counts"]
    lines = [
        f"AIFS-TCINT {inventory['scope']['season']} date-only AIFS initialization inventory",
        "scope: "
        f"season={inventory['scope']['season']} "
        f"fold={inventory['scope']['split_fold']} "
        f"role={inventory['scope']['split_role']}",
        f"split_storms: {counts['split_storms']}",
        f"matched_nhc_storms: {counts['matched_nhc_storms']}",
        f"excluded_storms: {counts['excluded_storms']}",
        f"source_files: {counts['source_files']}",
        f"carq_tau0_rows: {counts['carq_tau0_rows']}",
        f"deduplicated_storm_cycles: {counts['deduplicated_storm_cycles']}",
        f"unique_initialization_cycles: {counts['unique_initialization_cycles']}",
        "fields_after_atcf_tau_parsed: false",
        "target_values_used: false",
        "best_track_centers_used: false",
        "future_information_used: false",
        "AUDIT_COMPLETE",
    ]
    audit_path = _write_text_immutable(destination / "audit.txt", "\n".join(lines) + "\n")
    return {"inventory": inventory_path, "audit": audit_path}


def load_cycle_inventory(path: str | Path) -> dict[str, Any]:
    """Load and validate the immutable date-only inventory."""
    source = _regular_file(path, "cycle inventory")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AIFSBulkError("cycle inventory is not valid JSON") from exc
    if not isinstance(payload, dict) or payload.get("schema") not in {
        INVENTORY_SCHEMA,
        MULTIYEAR_INVENTORY_SCHEMA,
    }:
        raise AIFSBulkError("cycle inventory schema is not supported")
    _check_safe_payload(
        payload,
        label="cycle inventory",
        forbidden_tokens=_INVENTORY_FORBIDDEN_TOKENS,
    )
    boundary = payload.get("causal_boundary")
    if not isinstance(boundary, dict):
        raise AIFSBulkError("cycle inventory is missing its causal boundary")
    for field in ("future_information_used", "target_values_used", "best_track_centers_used"):
        if boundary.get(field) is not False:
            raise AIFSBulkError(f"cycle inventory boundary {field} is not false")
    if boundary.get("fields_after_atcf_tau_parsed") is not False:
        raise AIFSBulkError("cycle inventory parsed fields after TAU")
    if boundary.get("selection_is_date_only") is not True:
        raise AIFSBulkError("cycle inventory is not marked date-only")
    scope = payload.get("scope")
    season = scope.get("season") if isinstance(scope, dict) else None
    if type(season) is not int or not 2016 <= season <= 2025:
        raise AIFSBulkError("cycle inventory has an invalid season")
    if payload.get("schema") == INVENTORY_SCHEMA and season != 2023:
        raise AIFSBulkError("legacy cycle inventory schema is restricted to 2023")
    cycles = payload.get("cycles")
    if not isinstance(cycles, list) or not cycles:
        raise AIFSBulkError("cycle inventory has no cycles")
    previous = None
    seen = set()
    for cycle in cycles:
        if not isinstance(cycle, dict):
            raise AIFSBulkError("cycle inventory contains a malformed cycle")
        identity = cycle.get("initialization_id")
        value = cycle.get("cycle_time")
        if not isinstance(identity, str) or not isinstance(value, str):
            raise AIFSBulkError("cycle inventory cycle identity is malformed")
        try:
            parsed = datetime.fromisoformat(value).astimezone(UTC)
        except ValueError as exc:
            raise AIFSBulkError("cycle inventory has an invalid cycle time") from exc
        if parsed.year != season or parsed.minute or parsed.second or parsed.microsecond:
            raise AIFSBulkError(f"cycle inventory cycle is not an hourly {season} UTC date")
        if identity != f"{season}-{parsed:%Y%m%d%H}":
            raise AIFSBulkError("cycle inventory initialization identity disagrees with time")
        if previous is not None and parsed <= previous:
            raise AIFSBulkError("cycle inventory cycles are not strictly sorted")
        if identity in seen:
            raise AIFSBulkError("cycle inventory contains duplicate initialization IDs")
        previous = parsed
        seen.add(identity)
        storm_ids = cycle.get("storm_ids")
        source_refs = cycle.get("source_refs")
        if not isinstance(storm_ids, list) or sorted(storm_ids) != storm_ids:
            raise AIFSBulkError("cycle inventory storm IDs are not sorted")
        if (
            not isinstance(source_refs, list)
            or [ref.get("storm_id") for ref in source_refs if isinstance(ref, dict)]
            != storm_ids
        ):
            raise AIFSBulkError("cycle inventory source references do not match storms")
    return payload


def _runtime_provenance() -> dict[str, Any]:
    """Identify the software and configuration used by the forecast process."""
    runtime_python = _runtime_python_path()
    anemoi = _regular_file("runtime/.venv-aifs/bin/anemoi-inference", "Anemoi executable")
    lock = _regular_file("runtime/aifs-single-v1-arm64-gh200.lock", "AIFS runtime lock")
    probe = subprocess.run(
        [
            str(runtime_python),
            "-c",
            "import importlib.metadata as m, json, platform, sys; "
            "names=['anemoi-inference','anemoi-models','anemoi-utils','torch','flash-attn']; "
            "print(json.dumps({'python':sys.version.split()[0],'machine':platform.machine(),"
            "'packages':{n:m.version(n) for n in names}} , sort_keys=True))",
        ],
        cwd=workspace_root(),
        capture_output=True,
        text=True,
        check=False,
        env={
            key: value for key, value in os.environ.items() if "CREDENTIAL" not in key.upper()
        },
    )
    if probe.returncode != 0:
        raise AIFSBulkError("AIFS runtime package probe failed")
    try:
        packages = json.loads(probe.stdout.strip())
    except json.JSONDecodeError as exc:
        raise AIFSBulkError("AIFS runtime package probe was not JSON") from exc
    return {
        "python_uri": runtime_python.relative_to(workspace_root()).as_posix(),
        "python_launcher_path": str(_RUNTIME_PYTHON_LINK),
        "anemoi_uri": anemoi.relative_to(workspace_root()).as_posix(),
        "anemoi_sha256": _sha256_file(anemoi),
        "lock_uri": lock.relative_to(workspace_root()).as_posix(),
        "lock_sha256": _sha256_file(lock),
        "python": packages.get("python"),
        "machine": packages.get("machine"),
        "packages": packages.get("packages"),
    }


def _parse_stop_time(value: str) -> datetime:
    """Parse stop time."""
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise AIFSBulkError("stop time is not ISO-8601") from exc
    if parsed.tzinfo is None:
        raise AIFSBulkError("stop time must be timezone-aware")
    return parsed.astimezone(UTC)


def build_bulk_preflight(
    inventory: dict[str, Any],
    *,
    output_dir: str | Path,
    stop_at: str,
    reserve_seconds: int = 900,
    safety_factor: float = 1.25,
    inventory_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate the real runtime/tracker gates and estimate a safe tranche."""
    if safety_factor < 1.0 or reserve_seconds < 0:
        raise AIFSBulkError("invalid bulk safety parameters")
    runtime = _runtime_provenance()
    _cds_environment()
    checkpoint = _regular_file(
        "downloads/aifs-single-1.0/aifs-single-mse-1.0.ckpt", "AIFS checkpoint"
    )
    if (
        checkpoint.stat().st_size != OFFICIAL_CHECKPOINT_BYTES
        or _sha256_file(checkpoint) != OFFICIAL_CHECKPOINT_SHA256
    ):
        raise AIFSBulkError("pinned AIFS checkpoint does not match the official artifact")
    detect = _regular_file(
        "runtime/tempestextremes-v2.4.2-arm64/bin/DetectNodes", "DetectNodes"
    )
    stitch = _regular_file(
        "runtime/tempestextremes-v2.4.2-arm64/bin/StitchNodes", "StitchNodes"
    )
    build = _regular_file(
        "runtime/tempestextremes-v2.4.2-arm64/build-provenance.json",
        "TempestExtremes build provenance",
    )
    stop_time = _parse_stop_time(stop_at)
    measured_seconds = MEASURED_PILOT["forecast_seconds"] + MEASURED_PILOT["tracker_seconds"]
    safe_seconds = measured_seconds * safety_factor
    now = datetime.now(UTC)
    available_seconds = max(0.0, (stop_time - now).total_seconds() - reserve_seconds)
    safe_cycles = max(0, int(available_seconds // safe_seconds))
    forecast_bytes = MEASURED_PILOT["forecast_bytes"]
    tracker_bytes = MEASURED_PILOT["tracker_bytes"]
    inventory_cycle_count = len(inventory["cycles"])
    storage_per_cycle = forecast_bytes + tracker_bytes
    preflight = {
        "product": BULK_PRODUCT,
        "schema": BULK_SCHEMA,
        "inventory": {
            "cycle_count": inventory_cycle_count,
            "inventory_sha256": inventory_sha256 or _json_sha256(inventory),
            "scope": inventory["scope"],
        },
        "checkpoint": {
            "source_uri": OFFICIAL_CHECKPOINT_URI,
            "revision": OFFICIAL_CHECKPOINT_REVISION,
            "bytes": OFFICIAL_CHECKPOINT_BYTES,
            "sha256": OFFICIAL_CHECKPOINT_SHA256,
            "local_uri": checkpoint.relative_to(workspace_root()).as_posix(),
        },
        "runtime": runtime,
        "tempest_extremes": {
            "release": TEMPEST_RELEASE,
            "source_uri": TEMPEST_SOURCE_URI,
            "source_revision": TEMPEST_SOURCE_REVISION,
            "build_uri": build.relative_to(workspace_root()).as_posix(),
            "build_sha256": _sha256_file(build),
            "detect": executable_probe(detect),
            "stitch": executable_probe(stitch),
        },
        "measured_pilots": MEASURED_PILOT,
        "estimate": {
            "measured_seconds_per_cycle": measured_seconds,
            "safety_factor": safety_factor,
            "safe_seconds_per_cycle": safe_seconds,
            "reserve_seconds": reserve_seconds,
            "stop_at": stop_time.isoformat(),
            "calculated_safe_tranche_cycles": safe_cycles,
            "forecast_bytes_per_cycle": forecast_bytes,
            "tracker_bytes_per_cycle": tracker_bytes,
            "known_bytes_per_cycle": storage_per_cycle,
            "known_storage_for_safe_tranche_bytes": storage_per_cycle * safe_cycles,
            "era5_response_storage": (
                "measured after each real run; old pilots did not retain response payloads"
            ),
        },
        "causal_boundary": {
            "target_values_used": False,
            "best_track_centers_used": False,
            "future_information_used": False,
            "operational_availability_claim": False,
            "data_boundary": "retrospective_era5_hindcast",
        },
        "output_dir": _directory(output_dir, "bulk output")
        .relative_to(workspace_root())
        .as_posix(),
    }
    _check_safe_payload(preflight, label="bulk preflight")
    return preflight


def write_bulk_preflight(preflight: dict[str, Any], output_dir: str | Path) -> Path:
    """Write an immutable bulk preflight artifact."""
    if preflight.get("schema") != BULK_SCHEMA:
        raise AIFSBulkError("bulk preflight schema is not supported")
    _check_safe_payload(preflight, label="bulk preflight")
    destination = _directory(output_dir, "bulk output", create=True)
    return _write_immutable_json(destination / "preflight.json", preflight)


def _validate_config(
    config_path: Path, cycle_time: datetime, output_path: Path
) -> dict[str, Any]:
    """Validate config."""
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise AIFSBulkError("generated AIFS config is unreadable") from exc
    if not isinstance(payload, dict):
        raise AIFSBulkError("generated AIFS config is not a mapping")
    _check_safe_payload(payload, label="generated AIFS config")
    expected_date = cycle_time.strftime("%Y-%m-%dT%H:%M")
    if payload.get("date") != expected_date:
        raise AIFSBulkError("generated AIFS config date mismatch")
    if payload.get("lead_time") != 24 or payload.get("device") != "cuda":
        raise AIFSBulkError("generated AIFS config has an invalid execution gate")
    input_config = payload.get("input", {}).get("cds", {})
    if input_config.get("product_type") != "reanalysis":
        raise AIFSBulkError("generated AIFS config is not a reanalysis request")
    output_config = payload.get("output", {}).get("netcdf", {})
    expected_output = output_path.relative_to(workspace_root()).as_posix()
    if output_config.get("path") != expected_output:
        raise AIFSBulkError("generated AIFS output path mismatch")
    return payload


def _make_aifs_config(cycle_time: datetime, output_path: Path, destination: Path) -> Path:
    """Make AIFS config."""
    config = {
        "checkpoint": (
            workspace_root() / "downloads/aifs-single-1.0/aifs-single-mse-1.0.ckpt"
        ).as_posix(),
        "date": cycle_time.strftime("%Y-%m-%dT%H:%M"),
        "lead_time": 24,
        "device": "cuda",
        "input": {
            "cds": {
                "dataset": {
                    "levtype": {
                        "pl": "reanalysis-era5-pressure-levels",
                        "sfc": "reanalysis-era5-single-levels",
                    }
                },
                "product_type": "reanalysis",
            }
        },
        "output": {
            "netcdf": {
                "path": output_path.relative_to(workspace_root()).as_posix(),
                "output_frequency": "6h",
                "write_initial_state": True,
            }
        },
    }
    _check_safe_payload(config, label="generated AIFS config")
    config_path = destination / "aifs_config.yaml"
    if config_path.exists():
        raise AIFSBulkError("attempt config already exists")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")
    _validate_config(config_path, cycle_time, output_path)
    return config_path


def _earthkit_config(attempt: Path) -> Path:
    """Prepare the Earthkit settings for the forecast worker."""
    cache = attempt / "era5-cache"
    temp = attempt / "earthkit-tmp"
    cache.mkdir(parents=True, exist_ok=False)
    temp.mkdir(parents=True, exist_ok=False)
    path = attempt / "earthkit.yaml"
    payload = {
        "cache-policy": "user",
        "user-cache-directory": cache.as_posix(),
        "temporary-directory-root": temp.as_posix(),
        "number-of-download-threads": 5,
    }
    path.write_text(yaml.safe_dump(payload, sort_keys=True), encoding="utf-8")
    return path


def _earthkit_cache_rows(database: Path) -> list[tuple[str, str, str]]:
    """Read the Earthkit cache index with the pinned runtime's SQLite module."""
    runtime_python = _runtime_python_path()
    probe = subprocess.run(
        [
            str(runtime_python),
            "-c",
            "import json, sqlite3, sys; "
            "connection=sqlite3.connect(sys.argv[1]); "
            "rows=connection.execute("
            "'SELECT path, owner, args FROM cache ORDER BY path'"
            ").fetchall(); "
            "print(json.dumps(rows))",
            str(database),
        ],
        cwd=workspace_root(),
        capture_output=True,
        text=True,
        check=False,
        env={
            key: value for key, value in os.environ.items() if "CREDENTIAL" not in key.upper()
        },
    )
    if probe.returncode != 0:
        raise AIFSBulkError("could not read the Earthkit cache index")
    try:
        rows = json.loads(probe.stdout)
    except json.JSONDecodeError as exc:
        raise AIFSBulkError("Earthkit cache index probe was not JSON") from exc
    if not isinstance(rows, list):
        raise AIFSBulkError("Earthkit cache index probe returned an invalid row list")
    return [tuple(row) for row in rows]


def _response_manifest(attempt: Path, log_path: Path) -> dict[str, Any]:
    """Describe the response files recorded for this cycle."""
    cache_dir = attempt / "era5-cache"
    database = cache_dir / "cache-2.db"
    if not database.is_file():
        raise AIFSBulkError("AIFS run produced no Earthkit cache database")
    entries = []
    for row in _earthkit_cache_rows(database):
        if len(row) != 3:
            raise AIFSBulkError("Earthkit cache index contains a malformed row")
        raw_path, owner, raw_args = row
        response = Path(raw_path)
        if not response.is_absolute():
            response = cache_dir / response
        try:
            response = confine(response, must_exist=True)
            response.relative_to(cache_dir)
        except (FileNotFoundError, OSError, PathConfinementError, ValueError) as exc:
            raise AIFSBulkError("Earthkit cache response is outside the attempt") from exc
        if response.is_symlink() or not response.is_file():
            raise AIFSBulkError("Earthkit cache contains a non-regular response")
        try:
            args = json.loads(raw_args)
        except (TypeError, json.JSONDecodeError) as exc:
            raise AIFSBulkError("Earthkit cache request metadata is invalid") from exc
        _check_safe_payload(args, label="CDS request")
        entries.append(
            {
                "owner": owner,
                "request": args,
                "response_uri": response.relative_to(workspace_root()).as_posix(),
                "response_bytes": response.stat().st_size,
                "response_sha256": _sha256_file(response),
            }
        )
    if not entries:
        raise AIFSBulkError("AIFS run produced no cached ERA5 responses")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    request_ids = sorted(set(re.findall(r"Request ID is ([A-Za-z0-9-]+)", log_text)))
    payload = {
        "product": "aifs_tcint.era5_cds_request_response",
        "schema": "aifs_tcint.era5_cds_request_response.v1",
        "endpoint": "https://cds.climate.copernicus.eu/api",
        "request_ids": request_ids,
        "responses": entries,
        "log": {
            "uri": log_path.relative_to(workspace_root()).as_posix(),
            "bytes": log_path.stat().st_size,
            "sha256": _sha256_file(log_path),
        },
        "causal_boundary": {
            "target_values_used": False,
            "best_track_centers_used": False,
            "future_information_used": False,
            "payloads_are_era5_reanalysis": True,
        },
    }
    _check_safe_payload(payload, label="ERA5 request/response manifest")
    return payload


def _validate_forecast(path: Path, cycle_time: datetime) -> dict[str, Any]:
    """Validate forecast."""
    if path.is_symlink() or not path.is_file():
        raise AIFSBulkError("AIFS forecast is not a regular file")
    expected_times = tuple(cycle_time + timedelta(hours=hours) for hours in (0, 6, 12, 18, 24))
    try:
        with Dataset(path, "r") as dataset:
            names = set(dataset.variables)
            if any(
                any(token in name.lower() for token in _EXTERNAL_FORBIDDEN_TOKENS)
                for name in names
            ):
                raise AIFSBulkError("AIFS forecast contains a forbidden external field")
            missing = sorted(set(REQUIRED_BULK_FIELDS) - names)
            if missing or "time" not in names or "time" not in dataset.dimensions:
                raise AIFSBulkError(f"AIFS forecast is missing required fields: {missing}")
            time_var = dataset.variables["time"]
            values = num2date(
                time_var[:],
                units=time_var.units,
                calendar=getattr(time_var, "calendar", "standard"),
                only_use_cftime_datetimes=False,
                only_use_python_datetimes=True,
            )
            actual_times = tuple(
                (value if value.tzinfo else value.replace(tzinfo=UTC)).astimezone(UTC)
                for value in values
            )
            if actual_times != expected_times:
                raise AIFSBulkError("AIFS forecast time coordinate does not match the cycle")
            for name in REQUIRED_BULK_FIELDS:
                array = np.asarray(dataset.variables[name][:])
                if array.size == 0 or not np.isfinite(array).all():
                    raise AIFSBulkError(f"AIFS forecast field {name!r} is empty or non-finite")
            if "latitude" not in names or "longitude" not in names:
                raise AIFSBulkError("AIFS forecast is missing its global grid coordinates")
            latitude = np.asarray(dataset.variables["latitude"][:])
            longitude = np.asarray(dataset.variables["longitude"][:])
            if latitude.ndim != 1 or longitude.ndim != 1 or latitude.size != longitude.size:
                raise AIFSBulkError("AIFS forecast grid coordinates are not one-dimensional")
    except AIFSBulkError:
        raise
    except (AttributeError, OSError, RuntimeError, ValueError) as exc:
        raise AIFSBulkError("AIFS forecast NetCDF cannot be independently reloaded") from exc
    return {
        "uri": path.relative_to(workspace_root()).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
        "time_steps": len(expected_times),
        "required_fields": list(REQUIRED_BULK_FIELDS),
        "grid_points": int(latitude.size),
        "reload_validation": "required fields, finite arrays, exact five times, global grid",
    }


def _cycle_storm_positions(
    cycle: dict[str, Any], *, issue_time: datetime
) -> dict[str, tuple[CausalIssuePosition, ...]]:
    """Read exactly one issue-time CARQ source reference per inventory storm."""
    storm_ids = tuple(str(storm_id) for storm_id in cycle.get("storm_ids", ()))
    source_refs = cycle.get("source_refs")
    if not storm_ids or not isinstance(source_refs, list):
        raise AIFSBulkError("bulk cycle is missing its per-storm CARQ source references")

    refs_by_storm: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    source_owners: dict[str, str] = {}
    for raw_ref in source_refs:
        if not isinstance(raw_ref, dict):
            raise AIFSBulkError("bulk cycle has a malformed CARQ source reference")
        storm_id = str(raw_ref.get("storm_id", ""))
        if storm_id not in storm_ids:
            raise AIFSBulkError("bulk cycle CARQ reference is outside its storm scope")
        source_uri = str(raw_ref.get("source_uri", ""))
        owner = source_owners.setdefault(source_uri, storm_id)
        if owner != storm_id:
            raise AIFSBulkError("bulk cycle shares one CARQ source across storms")
        refs_by_storm[storm_id].append(raw_ref)

    positions: dict[str, tuple[CausalIssuePosition, ...]] = {}
    for storm_id in storm_ids:
        refs = refs_by_storm.get(storm_id, [])
        if len(refs) != 1:
            raise AIFSBulkError(
                f"bulk cycle requires exactly one CARQ source reference for {storm_id}"
            )
        ref = refs[0]
        technique = str(ref.get("technique", "")).upper()
        tau = ref.get("tau")
        if technique != "CARQ" or tau not in {0, "0", "+0", "00"}:
            raise AIFSBulkError(
                f"bulk cycle source reference for {storm_id} is not CARQ tau-0"
            )
        source = _regular_file(ref.get("source_uri", ""), f"CARQ source for {storm_id}")
        expected_hash = str(ref.get("source_sha256", ""))
        if len(expected_hash) != 64 or _sha256_file(source) != expected_hash:
            raise AIFSBulkError(f"CARQ source hash changed for {storm_id}")
        try:
            positions[storm_id] = read_causal_tau0_positions(
                source,
                storm_id=storm_id,
                cycle_time=issue_time,
            )
        except OperationalFixError as exc:
            raise AIFSBulkError(f"CARQ evidence is unusable for {storm_id}") from exc
    return positions


def _associate_cycle_tracks(
    cycle: dict[str, Any], points: tuple[StitchedTrackPoint, ...], *, issue_time: datetime
) -> dict[str, object]:
    """Associate one global Tempest output with every storm in an inventory cycle."""
    storm_positions = _cycle_storm_positions(cycle, issue_time=issue_time)
    return associate_tracks_to_storms(
        points,
        issue_time=issue_time,
        storm_positions=storm_positions,
        minimum_duration=timedelta(hours=12),
    )


def _association_flags(association: dict[str, object]) -> tuple[bool, bool]:
    """Return aggregate association and associated-track forecast validity flags."""
    storm_associations = association.get("storm_associations")
    if not isinstance(storm_associations, list) or not storm_associations:
        return False, False
    association_valid = association.get("aggregate_status") == "associated"
    forecast_track_valid = all(
        isinstance(item, dict)
        and item.get("association_valid") is True
        and item.get("forecast_valid") is True
        for item in storm_associations
    )
    return association_valid, forecast_track_valid


def _track_artifact_payload(association: dict[str, object]) -> dict[str, object]:
    """Serialize per-storm associated tracks without restoring global ranking."""
    storm_tracks = []
    for item in association.get("storm_associations", []):
        if not isinstance(item, dict) or item.get("selected_track_id") is None:
            continue
        storm_tracks.append(
            {
                "storm_id": item["storm_id"],
                "track_id": item["selected_track_id"],
                "association_valid": item["association_valid"],
                "forecast_valid": item["forecast_valid"],
                "forecast_invalid_reasons": item["forecast_invalid_reasons"],
                "points": item.get("aifs_track_points", []),
            }
        )
    return {
        "selection_rule": "unique causal issue-time CARQ proximity per storm",
        "storm_tracks": storm_tracks,
        "association_validity": association.get("association_validity"),
        "forecast_validity": association.get("forecast_validity"),
    }


def _tracker_config(base_path: Path, forecast: dict[str, Any], destination: Path) -> Path:
    """Prepare the parameters passed to the cyclone tracker."""
    try:
        config = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise AIFSBulkError("pinned TempestExtremes config is unreadable") from exc
    if not isinstance(config, dict):
        raise AIFSBulkError("pinned TempestExtremes config is not a mapping")
    config["forecast"] = {
        "path": forecast["uri"],
        "sha256": forecast["sha256"],
        "required_fields": list(REQUIRED_BULK_FIELDS),
    }
    config.pop("causal_episode", None)
    _check_safe_payload(config, label="TempestExtremes config")
    path = destination / "tempest_tracker.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=True), encoding="utf-8")
    return path


def _relative_command(command: tuple[str, ...] | list[str]) -> list[str]:
    """Express the invocation with workspace-relative paths."""
    result = []
    for value in command:
        try:
            result.append(Path(value).relative_to(workspace_root()).as_posix())
        except ValueError:
            result.append(value)
    return result


def _attempt_number(cycle_dir: Path) -> int:
    """Extract the numeric run attempt from the directory name."""
    numbers = []
    for path in cycle_dir.glob("attempt-*"):
        if path.is_dir() and path.name.removeprefix("attempt-").isdigit():
            numbers.append(int(path.name.removeprefix("attempt-")))
    return max(numbers, default=0) + 1


def _reclassification_path(result_path: Path) -> Path:
    """Locate the audit recording the updated run classification."""
    return result_path.with_name("association_reclassification.json")


def _read_json(path: Path, label: str) -> dict[str, Any]:
    """Decode the stored JSON document."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise AIFSBulkError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise AIFSBulkError(f"{label} is not a JSON object")
    return payload


def _state_path(
    root: Path, *, shard_count: int, shard_index: int,
    worker_count: int = 1, worker_index: int = 0,
) -> Path:
    """Locate the saved progress record for the worker."""
    if shard_count == 1 and worker_count == 1:
        return root / "state.json"
    stem = f"state-shard-{shard_index:04d}-of-{shard_count:04d}"
    if worker_count > 1:
        stem += f"-worker-{worker_index:04d}-of-{worker_count:04d}"
    return root / f"{stem}.json"


def _worker_metadata(worker_count: int, worker_index: int) -> dict[str, Any]:
    """Describe the worker and its assigned cycles."""
    return {
        "worker_count": worker_count,
        "worker_index": worker_index,
        "assignment": "canonical ordinal within original shard mod worker_count",
    }


def _shard_state_metadata(
    *, shard_count: int, shard_index: int, assigned_cycle_count: int
) -> dict[str, Any]:
    """Collect the parameters that identify the shard and its inputs."""
    return {
        "shard_count": shard_count,
        "shard_index": shard_index,
        "assignment": _SHARD_ASSIGNMENT_METHOD,
        "assigned_cycle_count": assigned_cycle_count,
    }


def _validate_state_payload(
    state: dict[str, Any],
    *,
    state_path: Path,
    root: Path,
    inventory_cycle_count: int,
    assigned_cycle_count: int,
    assigned_ids: set[str],
    inventory_sha256: str,
    shard_count: int,
    shard_index: int,
    require_shard_metadata: bool,
) -> None:
    """Validate state payload."""
    metadata_present = "shard" in state
    strict = require_shard_metadata or metadata_present
    if state.get("product") != BULK_PRODUCT:
        raise AIFSBulkError(f"{state_path.name} has an unsupported bulk state product")
    if state.get("schema") != BULK_SCHEMA:
        raise AIFSBulkError(f"{state_path.name} has an unsupported bulk state schema")
    _check_safe_payload(state, label="bulk state")

    expected_output_uri = root.relative_to(workspace_root()).as_posix()
    if "output_uri" not in state:
        if strict:
            raise AIFSBulkError(f"{state_path.name} is missing its output binding")
    elif not isinstance(state["output_uri"], str) or (
        state["output_uri"] != expected_output_uri
    ):
        raise AIFSBulkError(f"{state_path.name} is bound to a different bulk output")

    if "inventory_sha256" not in state:
        if strict:
            raise AIFSBulkError(f"{state_path.name} is missing its inventory binding")
    elif not isinstance(state["inventory_sha256"], str) or (
        state["inventory_sha256"] != inventory_sha256
    ):
        raise AIFSBulkError(f"{state_path.name} is bound to a different inventory")

    if "inventory_cycle_count" not in state:
        if strict:
            raise AIFSBulkError(f"{state_path.name} is missing its inventory count")
    elif (
        type(state["inventory_cycle_count"]) is not int
        or state["inventory_cycle_count"] != inventory_cycle_count
    ):
        raise AIFSBulkError(f"{state_path.name} has incompatible inventory counts")

    counter_names = (
        "processed_this_invocation",
        "successes_this_invocation",
        "failures_this_invocation",
        "skipped_completed_or_failed",
    )
    counters: dict[str, int] = {}
    for name in counter_names:
        if name not in state:
            if strict:
                raise AIFSBulkError(f"{state_path.name} is missing {name}")
            continue
        value = state[name]
        if type(value) is not int or value < 0:
            raise AIFSBulkError(f"{state_path.name} has an invalid {name}")
        counters[name] = value

    if "stopped" not in state:
        if strict:
            raise AIFSBulkError(f"{state_path.name} is missing its stop status")
    elif state["stopped"] not in {
        "running",
        "inventory_exhausted",
        "max_cycles",
        "stop_at_reserve",
    }:
        raise AIFSBulkError(f"{state_path.name} has an invalid stop status")

    if "result_ids" not in state:
        if strict:
            raise AIFSBulkError(f"{state_path.name} is missing result IDs")
        result_ids = None
    else:
        result_ids = state["result_ids"]
        if not isinstance(result_ids, list) or any(
            not isinstance(initialization_id, str) for initialization_id in result_ids
        ):
            raise AIFSBulkError(f"{state_path.name} has malformed result IDs")
        if len(set(result_ids)) != len(result_ids) or not set(result_ids).issubset(
            assigned_ids
        ):
            raise AIFSBulkError(f"{state_path.name} contains a cycle outside its shard")

    processed = counters.get("processed_this_invocation")
    if processed is not None and result_ids is not None and processed != len(result_ids):
        raise AIFSBulkError(f"{state_path.name} has inconsistent processed cycle counts")
    if (
        processed is not None
        and counters.get("successes_this_invocation") is not None
        and counters.get("failures_this_invocation") is not None
        and processed
        != counters["successes_this_invocation"] + counters["failures_this_invocation"]
    ):
        raise AIFSBulkError(f"{state_path.name} has inconsistent result status counts")
    if (
        processed is not None
        and counters.get("skipped_completed_or_failed") is not None
        and processed + counters["skipped_completed_or_failed"] > assigned_cycle_count
    ):
        raise AIFSBulkError(f"{state_path.name} exceeds its assigned cycle count")

    if not metadata_present:
        if require_shard_metadata:
            raise AIFSBulkError(f"{state_path.name} is missing shard metadata")
        return
    metadata = state["shard"]
    if not isinstance(metadata, dict):
        raise AIFSBulkError(f"{state_path.name} has malformed shard metadata")
    expected = _shard_state_metadata(
        shard_count=shard_count,
        shard_index=shard_index,
        assigned_cycle_count=assigned_cycle_count,
    )
    for key, value in expected.items():
        if metadata.get(key) != value or (
            key in {"shard_count", "shard_index", "assigned_cycle_count"}
            and type(metadata.get(key)) is not int
        ):
            raise AIFSBulkError(f"{state_path.name} has incompatible shard metadata")


def _validate_existing_state(
    root: Path,
    inventory: dict[str, Any],
    *,
    inventory_sha256: str,
    shard_count: int,
) -> None:
    """Reject state files that could make a resumed shard ambiguous or unsafe."""
    inventory_cycle_count = len(inventory["cycles"])

    state_path = root / "state.json"
    if state_path.exists() or state_path.is_symlink():
        if state_path.is_symlink():
            raise AIFSBulkError("bulk state must not be a symlink")
        legacy_state = _read_json(state_path, "bulk state")
        metadata = legacy_state.get("shard")
        if metadata is not None and (
            not isinstance(metadata, dict)
            or metadata.get("shard_count") != 1
            or metadata.get("shard_index") != 0
        ):
            raise AIFSBulkError("state.json has incompatible shard metadata")
        _validate_state_payload(
            legacy_state,
            state_path=state_path,
            root=root,
            inventory_cycle_count=inventory_cycle_count,
            assigned_cycle_count=inventory_cycle_count,
            assigned_ids={cycle["initialization_id"] for cycle in inventory["cycles"]},
            inventory_sha256=inventory_sha256,
            shard_count=1,
            shard_index=0,
            require_shard_metadata=False,
        )
        if shard_count > 1 and legacy_state.get("stopped") == "running":
            raise AIFSBulkError(
                "sharded resumption is incompatible with a running default state"
            )

    for path in sorted(root.glob("state-shard-*.json"), key=lambda value: value.name):
        if path.is_symlink():
            raise AIFSBulkError(f"bulk state must not be a symlink: {path.name}")
        match = _STATE_SHARD_FILENAME.fullmatch(path.name)
        if match is None:
            raise AIFSBulkError(f"invalid bulk shard state filename: {path.name}")
        file_index = int(match.group("index"))
        file_count = int(match.group("count"))
        _validate_shard_arguments(file_count, file_index)
        worker_count = int(match.group("worker_count") or 1)
        worker_index = int(match.group("worker_index") or 0)
        _validate_shard_arguments(worker_count, worker_index)
        expected_path = _state_path(
            root, shard_count=file_count, shard_index=file_index,
            worker_count=worker_count, worker_index=worker_index,
        )
        if path.name != expected_path.name:
            raise AIFSBulkError(f"invalid bulk shard state filename: {path.name}")
        if file_count != shard_count:
            raise AIFSBulkError(f"{path.name} is incompatible with shard_count={shard_count}")
        file_cycles = shard_cycles(
            inventory["cycles"], shard_count=file_count, shard_index=file_index
        )[worker_index::worker_count]
        state = _read_json(path, "bulk state")
        expected_worker = (
            _worker_metadata(worker_count, worker_index) if worker_count > 1 else None
        )
        if state.get("worker") != expected_worker:
            raise AIFSBulkError(f"{path.name} has incompatible worker metadata")
        _validate_state_payload(
            state,
            state_path=path,
            root=root,
            inventory_cycle_count=inventory_cycle_count,
            assigned_cycle_count=len(file_cycles),
            assigned_ids={cycle["initialization_id"] for cycle in file_cycles},
            inventory_sha256=inventory_sha256,
            shard_count=file_count,
            shard_index=file_index,
            require_shard_metadata=True,
        )


def _load_reclassification(result_path: Path, result: dict[str, Any]) -> dict[str, Any]:
    """Load reclassification."""
    path = _reclassification_path(result_path)
    if not path.is_file() or path.is_symlink():
        raise AIFSBulkError("bulk reclassification artifact is missing")
    payload = _read_json(path, "bulk reclassification")
    if payload.get("schema") != RECLASSIFICATION_SCHEMA:
        raise AIFSBulkError("bulk reclassification schema is not supported")
    result_uri = result_path.relative_to(workspace_root()).as_posix()
    if payload.get("source_result_uri") != result_uri:
        raise AIFSBulkError("bulk reclassification source URI mismatch")
    if payload.get("source_result_sha256") != _sha256_file(result_path):
        raise AIFSBulkError("bulk reclassification source hash mismatch")
    if payload.get("legacy_status") != result.get("status"):
        raise AIFSBulkError("bulk reclassification legacy status mismatch")
    points = _validate_bulk_evidence(result_path, result)
    stored_association = payload.get("association")
    if not isinstance(stored_association, dict):
        raise AIFSBulkError("bulk reclassification lacks its association")
    source_refs = []
    for item in stored_association.get("storm_associations", []):
        if not isinstance(item, dict):
            raise AIFSBulkError("bulk reclassification has a malformed storm association")
        positions = item.get("issue_positions")
        if not isinstance(positions, list) or len(positions) != 1:
            raise AIFSBulkError("bulk reclassification has invalid issue positions")
        position = positions[0]
        if not isinstance(position, dict):
            raise AIFSBulkError("bulk reclassification has a malformed issue position")
        source_refs.append(
            {
                "storm_id": item.get("storm_id"),
                "source_uri": position.get("source_uri"),
                "source_sha256": position.get("source_sha256"),
                "technique": "CARQ",
                "tau": 0,
            }
        )
    expected_association = _associate_cycle_tracks(
        {"storm_ids": result.get("storm_ids", []), "source_refs": source_refs},
        points,
        issue_time=datetime.fromisoformat(result["cycle_time"]).astimezone(UTC),
    )
    if expected_association != stored_association:
        raise AIFSBulkError("bulk reclassification association mismatch")
    association_valid, forecast_track_valid = _association_flags(expected_association)
    effective_status = "success" if association_valid and forecast_track_valid else "failure"
    if (
        payload.get("association_valid") is not association_valid
        or payload.get("forecast_track_valid") is not forecast_track_valid
        or payload.get("effective_status") != effective_status
    ):
        raise AIFSBulkError("bulk reclassification effective status mismatch")
    return payload


def _valid_reclassification(result_path: Path, result: dict[str, Any]) -> bool:
    """Check for valid reclassification."""
    try:
        return _load_reclassification(result_path, result).get("effective_status") == "success"
    except (AIFSBulkError, OSError, ValueError):
        return False


def _completed_result(cycle_dir: Path) -> dict[str, Any] | None:
    """Recover an existing result only if its completion checks pass."""
    for path in sorted(cycle_dir.glob("attempt-*/result.json")):
        try:
            result = _read_json(path, "bulk result")
        except AIFSBulkError:
            continue
        if isinstance(result, dict) and result.get("status") == "success":
            if _reclassification_path(path).exists():
                if _valid_reclassification(path, result):
                    return result
                continue
            try:
                load_bulk_result(path)
            except AIFSBulkError:
                continue
            return result
    return None


def _failed_attempt_exists(cycle_dir: Path) -> bool:
    """Check whether an earlier attempt recorded a failure."""
    for path in cycle_dir.glob("attempt-*/result.json"):
        try:
            result = _read_json(path, "bulk result")
        except AIFSBulkError:
            continue
        if isinstance(result, dict) and result.get("status") == "failure":
            return True
        reclassification = _reclassification_path(path)
        if reclassification.is_file() and not reclassification.is_symlink():
            try:
                payload = _read_json(reclassification, "bulk reclassification")
            except AIFSBulkError:
                continue
            if payload.get("effective_status") == "failure":
                return True
    return False


def _retryable_cds_failure(cycle_dir: Path, *, max_attempts: int = 2) -> bool:
    """Return whether the latest immutable attempt is one bounded CDS job failure."""
    result_paths = sorted(cycle_dir.glob("attempt-*/result.json"))
    if not result_paths or len(result_paths) >= max_attempts:
        return False
    latest = result_paths[-1]
    try:
        result = _read_json(latest, "bulk result")
    except AIFSBulkError:
        return False
    if (
        result.get("status") != "failure"
        or result.get("error") != "anemoi-inference failed with exit code 1"
        or result.get("forecast_artifact_valid") is not False
        or result.get("tracker") is not None
    ):
        return False
    log_path = latest.parent / "anemoi.log"
    if log_path.is_symlink() or not log_path.is_file():
        return False
    try:
        log = log_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    failed_cds_job = (
        "status has been updated to failed" in log
        and "requests.exceptions.HTTPError" in log
        and "The job has failed" in log
        and "cds.climate.copernicus.eu" in log
    )
    empty_cds_download = (
        "earthkit/data/sources/cds.py" in log
        and re.search(
            r"ecmwf\.datastores\.processing\.DownloadError: Download failed: "
            r"downloaded 0 byte\(s\) out of [1-9][0-9]*\b",
            log,
        ) is not None
    )
    return failed_cds_job or empty_cds_download


def _retryable_gpu_failure(cycle_dir: Path, *, max_attempts: int = 2) -> bool:
    """Identify one bounded retry for an observed GPU-placement failure.

    Parameters
    ----------
    cycle_dir
        Directory containing the immutable attempts for one forecast cycle.
    max_attempts
        Maximum number of terminal attempt records allowed, including the retry.

    Returns
    -------
    bool
        ``True`` when the latest terminal attempt failed before producing a
        forecast and its log contains an observed CUDA placement signature.
    """
    result_paths = sorted(cycle_dir.glob("attempt-*/result.json"))
    if not result_paths or len(result_paths) >= max_attempts:
        return False
    latest = result_paths[-1]
    try:
        result = _read_json(latest, "bulk result")
    except AIFSBulkError:
        return False
    if (
        result.get("status") != "failure"
        or result.get("error") != "anemoi-inference failed with exit code 1"
        or result.get("forecast_artifact_valid") is not False
        or result.get("tracker") is not None
    ):
        return False
    log_path = latest.parent / "anemoi.log"
    if log_path.is_symlink() or not log_path.is_file():
        return False
    try:
        log = log_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    return "CUDA out of memory" in log or (
        "Attempting to deserialize object on a CUDA device" in log
        and "torch.cuda.is_available() is False" in log
    )


def _prepared_cycle_attempt(cycle_dir: Path) -> Path | None:
    """Find an untouched preparation with verified configuration and response hashes.

    Parameters
    ----------
    cycle_dir : Path
        Cycle directory whose immutable preparations may be reused.

    Returns
    -------
    Path or None
        Verified prepared attempt, or no reusable preparation.
    """
    for record_path in sorted(cycle_dir.glob("attempt-*/prefetch.json"), reverse=True):
        attempt = _directory(record_path.parent, "prepared attempt")
        if any(
            (attempt / name).exists()
            for name in ("result.json", "anemoi.log", "aifs_forecast.nc")
        ):
            continue
        record = _read_json(record_path, "prefetch record")
        if record.get("returncode") != 0 or "prepared_artifacts" not in record:
            continue
        if record.get("initialization_id") != cycle_dir.name:
            raise AIFSBulkError("prepared cycle identity mismatch")
        artifacts = record["prepared_artifacts"]
        if isinstance(artifacts, dict) and "era5-cache/cache-2.db" not in artifacts:
            continue
        if not isinstance(artifacts, dict) or not {
            "aifs_config.yaml", "earthkit.yaml", "prefetch.log", "era5-cache/cache-2.db"
        }.issubset(artifacts) or not any(
            name.startswith("era5-cache/") and name != "era5-cache/cache-2.db"
            for name in artifacts
        ):
            raise AIFSBulkError("prepared artifact inventory is incomplete")
        for name, digest in artifacts.items():
            if Path(name).is_absolute() or ".." in Path(name).parts:
                raise AIFSBulkError("prepared artifact path is not attempt-relative")
            artifact = _regular_file(attempt / name, "prepared artifact")
            artifact.relative_to(attempt)
            if _sha256_file(artifact) != digest:
                raise AIFSBulkError("prepared artifact hash mismatch")
        return attempt
    return None


def _prefetch_cycle(cycle: dict[str, Any], root: Path, stop_time: datetime) -> Path:
    """Populate an isolated attempt cache before GPU inference.

    Parameters
    ----------
    cycle : dict
        Inventory cycle containing its initialization identifier and timestamp.
    root : Path
        Validated bulk output directory.
    stop_time : datetime
        UTC deadline for input retrieval.

    Returns
    -------
    Path
        Newly reserved or verified reusable attempt directory. Failed
        retrievals are retained for the inference stage to classify.
    """
    cycle_time = datetime.fromisoformat(cycle["cycle_time"]).astimezone(UTC)
    cycle_dir = root / "cycles" / cycle["initialization_id"]
    cycle_dir.mkdir(parents=True, exist_ok=True)
    prepared = _prepared_cycle_attempt(cycle_dir)
    if prepared is not None:
        _validate_config(
            prepared / "aifs_config.yaml", cycle_time, prepared / "aifs_forecast.nc"
        )
        return prepared
    attempt = cycle_dir / f"attempt-{_attempt_number(cycle_dir):04d}"
    attempt.mkdir(exist_ok=False)
    config = _make_aifs_config(cycle_time, attempt / "aifs_forecast.nc", attempt)
    earthkit = _earthkit_config(attempt)
    environment = _cds_environment()
    environment.update(
        EARTHKIT_DATA_CONFIG_FILE=str(earthkit),
        TMPDIR=str(attempt / "earthkit-tmp"),
        TEMP=str(attempt / "earthkit-tmp"),
        TMP=str(attempt / "earthkit-tmp"),
        CUDA_VISIBLE_DEVICES="",
    )
    started = time.monotonic()
    with (attempt / "prefetch.log").open("x", encoding="utf-8") as log:
        try:
            completed = subprocess.run(
                [
                    str(_runtime_python_path()),
                    str(workspace_root() / "src/aifs_tcint/forecast/aifs_prefetch.py"),
                    str(config),
                ],
                cwd=workspace_root(),
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
                timeout=max(1.0, (stop_time - datetime.now(UTC)).total_seconds()),
            )
            returncode = completed.returncode
        except subprocess.TimeoutExpired:
            returncode = 124
            log.write("Input prefetch reached the production cutoff.\n")
    prepared_artifacts = {}
    if returncode == 0:
        responses = _response_manifest(attempt, attempt / "prefetch.log")
        for name in (
            "aifs_config.yaml", earthkit.name, "prefetch.log", "era5-cache/cache-2.db"
        ):
            prepared_artifacts[name] = _sha256_file(attempt / name)
        for response in responses["responses"]:
            response_path = workspace_root() / response["response_uri"]
            prepared_artifacts[str(response_path.relative_to(attempt))] = response[
                "response_sha256"
            ]
    _write_immutable_json(
        attempt / "prefetch.json",
        {
            "returncode": returncode,
            "duration_seconds": round(time.monotonic() - started, 3),
            "initialization_id": cycle["initialization_id"],
            "prepared_artifacts": prepared_artifacts,
        },
    )
    return attempt


def _prefetched_cycles(cycles, root: Path, stop_time: datetime, estimate: float):
    """Yield ready attempts with at most two concurrent CPU retrievals.

    Parameters
    ----------
    cycles : iterable of dict
        Eligible inventory cycles, in deterministic admission order.
    root : Path
        Validated bulk output directory.
    stop_time : datetime
        UTC production cutoff.
    estimate : float
        Conservative seconds required to admit another cycle.

    Yields
    ------
    tuple
        Inventory cycle and its prepared attempt directory.
    """
    remaining = iter(cycles)
    pending = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        try:
            while True:
                while len(pending) < 2:
                    if datetime.now(UTC) + timedelta(seconds=estimate) > stop_time:
                        break
                    cycle = next(remaining, None)
                    if cycle is None:
                        break
                    pending.append(
                        (cycle, executor.submit(_prefetch_cycle, cycle, root, stop_time))
                    )
                if not pending:
                    return
                ready, _ = wait(
                    [future for _, future in pending], return_when=FIRST_COMPLETED
                )
                index = next(
                    index for index, (_, future) in enumerate(pending) if future in ready
                )
                cycle, future = pending.pop(index)
                yield cycle, future.result()
        finally:
            for _, future in pending:
                future.cancel()


def _run_cycle(
    cycle: dict[str, Any], root: Path, preflight: dict[str, Any],
    *, prepared_attempt: Path | None = None,
) -> dict[str, Any]:
    """Run cycle."""
    cycle_time = datetime.fromisoformat(cycle["cycle_time"]).astimezone(UTC)
    cycle_dir = root / "cycles" / cycle["initialization_id"]
    cycle_dir.mkdir(parents=True, exist_ok=True)
    if prepared_attempt is None:
        attempt = cycle_dir / f"attempt-{_attempt_number(cycle_dir):04d}"
        attempt.mkdir(parents=False, exist_ok=False)
    else:
        attempt = _directory(prepared_attempt, "prefetched attempt")
        if attempt.parent != cycle_dir or (attempt / "result.json").exists():
            raise AIFSBulkError("prefetched attempt is completed or belongs to another cycle")
    started = time.monotonic()
    started_utc = datetime.now(UTC)
    forecast_path = attempt / "aifs_forecast.nc"
    log_path = attempt / "anemoi.log"
    result: dict[str, Any] = {
        "product": BULK_PRODUCT,
        "schema": BULK_SCHEMA,
        "status": "failure",
        "initialization_id": cycle["initialization_id"],
        "cycle_time": cycle["cycle_time"],
        "storm_ids": cycle["storm_ids"],
        "source_refs": cycle.get("source_refs", []),
        "inventory_sha256": preflight["inventory"]["inventory_sha256"],
        "checkpoint": preflight["checkpoint"],
        "runtime": preflight["runtime"],
        "attempt_uri": attempt.relative_to(workspace_root()).as_posix(),
        "started_utc": started_utc.isoformat(),
        "forecast_artifact_valid": False,
        "association_valid": False,
        "forecast_track_valid": False,
        "causal_boundary": {
            "target_values_used": False,
            "best_track_centers_used": False,
            "future_information_used": False,
            "operational_availability_claim": False,
        },
    }
    try:
        if prepared_attempt is None:
            config_path = _make_aifs_config(cycle_time, forecast_path, attempt)
        else:
            config_path = attempt / "aifs_config.yaml"
            _validate_config(config_path, cycle_time, forecast_path)
        result["aifs_config"] = {
            "uri": config_path.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256_file(config_path),
        }
        earthkit_config = (
            _earthkit_config(attempt)
            if prepared_attempt is None else attempt / "earthkit.yaml"
        )
        result["earthkit_config"] = {
            "uri": earthkit_config.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256_file(earthkit_config),
        }
        if preflight["runtime"]["python_uri"] != _RUNTIME_PYTHON_URI:
            raise AIFSBulkError("bulk preflight runtime Python URI is not pinned")
        runtime_python = _runtime_python_path()
        if prepared_attempt is not None:
            prefetch = _read_json(attempt / "prefetch.json", "prefetch result")
            result["prefetch"] = {
                "uri": (attempt / "prefetch.json").relative_to(workspace_root()).as_posix(),
                "sha256": _sha256_file(attempt / "prefetch.json"),
                "duration_seconds": prefetch.get("duration_seconds"),
            }
            if prefetch.get("initialization_id") != cycle["initialization_id"]:
                raise AIFSBulkError("prefetch result belongs to another cycle")
            if prefetch.get("returncode") != 0:
                log_path.write_text(
                    (attempt / "prefetch.log").read_text(encoding="utf-8"),
                    encoding="utf-8",
                )
                raise AIFSBulkError(
                    f"anemoi-inference failed with exit code {prefetch.get('returncode')}"
                )
        environment = _cds_environment()
        environment.update(
            {
                "EARTHKIT_DATA_CONFIG_FILE": earthkit_config.as_posix(),
                "TMPDIR": (attempt / "earthkit-tmp").as_posix(),
                "TEMP": (attempt / "earthkit-tmp").as_posix(),
                "TMP": (attempt / "earthkit-tmp").as_posix(),
                "PYTHONUNBUFFERED": "1",
            }
        )
        completed = subprocess.run(
            [str(runtime_python), "-m", "anemoi.inference", "run", str(config_path)],
            cwd=workspace_root(),
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        prefetch_log = (
            (attempt / "prefetch.log").read_text(encoding="utf-8")
            if prepared_attempt is not None else ""
        )
        log_path.write_text(
            prefetch_log + completed.stdout + completed.stderr, encoding="utf-8"
        )
        if completed.returncode != 0:
            raise AIFSBulkError(
                f"anemoi-inference failed with exit code {completed.returncode}"
            )
        result["forecast"] = _validate_forecast(forecast_path, cycle_time)
        result["forecast_artifact_valid"] = True
        request_manifest = _response_manifest(attempt, log_path)
        request_path = _write_immutable_json(
            attempt / "era5_request_response.json", request_manifest
        )
        result["era5_request_response"] = {
            "uri": request_path.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256_file(request_path),
            "request_count": len(request_manifest["responses"]),
            "response_bytes": sum(
                item["response_bytes"] for item in request_manifest["responses"]
            ),
        }
        tracker_base = _regular_file(
            "configs/aifs_tempest_tracker_2023_second.yaml", "pinned TempestExtremes config"
        )
        tracker_config = _tracker_config(tracker_base, result["forecast"], attempt)
        connectivity, grid = build_connectivity(
            forecast_path,
            attempt / "aifs_grid_connectivity.txt",
            latitude_name="latitude",
            longitude_name="longitude",
        )
        tracker_output = run_tempest_tracker(
            forecast_path=forecast_path,
            output_dir=attempt / "tempest-extremes",
            connectivity_path=connectivity,
            detect_executable="runtime/tempestextremes-v2.4.2-arm64/bin/DetectNodes",
            stitch_executable="runtime/tempestextremes-v2.4.2-arm64/bin/StitchNodes",
            detect_options={
                "searchbymin": "msl",
                "closedcontourcmd": "msl,200.0,6.5,0;_DIFF(z_300,z_500),-58.8,5.5,1.0",
                "mergedist": 6.0,
                "outputcmd": "msl,min,0;_VECMAG(u_850,v_850),max,2;z_850,max,0",
                "latname": "latitude",
                "lonname": "longitude",
                "out_header": True,
                "verbosity": 0,
            },
            stitch_options={
                "in_fmt": "lon,lat,msl,wind,z_850",
                "range": 8.0,
                "mintime": "12h",
                "maxgap": 3,
                "threshold": "wind,>=,10,1;lat,<=,50,1;lat,>=,-50,1",
                "caltype": "standard",
                "out_file_format": "csv",
            },
        )
        times = forecast_times(forecast_path)
        association = _associate_cycle_tracks(
            cycle,
            tracker_output["points"],
            issue_time=times[0],
        )
        association_path = _write_immutable_json(
            attempt / "storm_association.json", association
        )
        association_valid, forecast_track_valid = _association_flags(association)
        result["association_valid"] = association_valid
        result["forecast_track_valid"] = forecast_track_valid
        track_path = _write_immutable_json(
            attempt / "aifs_track.json",
            _track_artifact_payload(association),
        )
        selected_tracks = [
            item
            for item in association["storm_associations"]
            if item["selected_track_id"] is not None
        ]
        result["tracker"] = {
            "config_uri": tracker_config.relative_to(workspace_root()).as_posix(),
            "config_sha256": _sha256_file(tracker_config),
            "release": TEMPEST_RELEASE,
            "source_uri": TEMPEST_SOURCE_URI,
            "source_revision": TEMPEST_SOURCE_REVISION,
            "build_uri": preflight["tempest_extremes"]["build_uri"],
            "build_sha256": preflight["tempest_extremes"]["build_sha256"],
            "base_config_uri": tracker_base.relative_to(workspace_root()).as_posix(),
            "base_config_sha256": _sha256_file(tracker_base),
            "connectivity_uri": connectivity.relative_to(workspace_root()).as_posix(),
            "connectivity_sha256": _sha256_file(connectivity),
            "connectivity_grid_points": grid.size,
            "detect_output_uri": tracker_output["detect_output"]
            .relative_to(workspace_root())
            .as_posix(),
            "detect_output_sha256": sha256_file(tracker_output["detect_output"]),
            "stitch_output_uri": tracker_output["stitch_output"]
            .relative_to(workspace_root())
            .as_posix(),
            "stitch_output_sha256": sha256_file(tracker_output["stitch_output"]),
            "detect": executable_probe("runtime/tempestextremes-v2.4.2-arm64/bin/DetectNodes"),
            "stitch": executable_probe("runtime/tempestextremes-v2.4.2-arm64/bin/StitchNodes"),
            "track_uri": track_path.relative_to(workspace_root()).as_posix(),
            "track_sha256": _sha256_file(track_path),
            "association_uri": association_path.relative_to(workspace_root()).as_posix(),
            "association_sha256": _sha256_file(association_path),
            "track_ids": {
                str(item["storm_id"]): item["selected_track_id"] for item in selected_tracks
            },
            "track_points": {
                str(item["storm_id"]): len(item.get("aifs_track_points", []))
                for item in selected_tracks
            },
        }
        if association_valid and forecast_track_valid:
            result["status"] = "success"
        elif not association_valid:
            result["error"] = "storm association failed closed"
        else:
            result["error"] = "associated forecast track failed validity gates"
    except Exception as exc:
        result["error"] = str(exc)
    result["duration_seconds"] = round(time.monotonic() - started, 3)
    result["completed_utc"] = datetime.now(UTC).isoformat()
    _check_safe_payload(result, label="bulk result")
    _write_immutable_json(attempt / "result.json", result)
    return result


def _validate_bulk_forecast_evidence(result_path: Path, result: dict[str, Any]) -> None:
    """Reload atmospheric fields and their input evidence independently of tracking."""
    attempt = result_path.parent
    for artifact_key in ("aifs_config", "earthkit_config"):
        artifact_meta = result.get(artifact_key)
        if not isinstance(artifact_meta, dict):
            raise AIFSBulkError(f"bulk result is missing {artifact_key} metadata")
        artifact = _regular_file(artifact_meta["uri"], f"bulk {artifact_key}")
        if _sha256_file(artifact) != artifact_meta["sha256"]:
            raise AIFSBulkError(f"bulk {artifact_key} hash changed")
    forecast = _regular_file(attempt / "aifs_forecast.nc", "bulk forecast")
    forecast_meta = _validate_forecast(
        forecast, datetime.fromisoformat(result["cycle_time"]).astimezone(UTC)
    )
    if forecast_meta != result.get("forecast"):
        raise AIFSBulkError("bulk forecast reload metadata disagrees with result")
    request_path = _regular_file(
        attempt / "era5_request_response.json", "ERA5 request/response manifest"
    )
    if _sha256_file(request_path) != result["era5_request_response"]["sha256"]:
        raise AIFSBulkError("ERA5 request/response manifest hash changed")
    request = json.loads(request_path.read_text(encoding="utf-8"))
    _check_safe_payload(request, label="ERA5 request/response manifest")
    for response in request.get("responses", []):
        response_path = _regular_file(response["response_uri"], "ERA5 response")
        if _sha256_file(response_path) != response["response_sha256"]:
            raise AIFSBulkError("ERA5 response hash changed")


def _validate_bulk_evidence(
    result_path: Path, result: dict[str, Any]
) -> tuple[StitchedTrackPoint, ...]:
    """Reload forecast, CDS, and Tempest artifacts without selecting a storm track."""
    _validate_bulk_forecast_evidence(result_path, result)
    tracker = result.get("tracker", {})
    if not isinstance(tracker, dict):
        raise AIFSBulkError("bulk result is missing tracker metadata")
    config = _regular_file(tracker["config_uri"], "bulk tracker config")
    if _sha256_file(config) != tracker["config_sha256"]:
        raise AIFSBulkError("bulk tracker config hash changed")
    base_config = _regular_file(tracker["base_config_uri"], "bulk tracker base config")
    if _sha256_file(base_config) != tracker["base_config_sha256"]:
        raise AIFSBulkError("bulk tracker base config hash changed")
    build = _regular_file(tracker["build_uri"], "TempestExtremes build provenance")
    if _sha256_file(build) != tracker["build_sha256"]:
        raise AIFSBulkError("TempestExtremes build provenance hash changed")
    for key, hash_key in (
        ("connectivity_uri", "connectivity_sha256"),
        ("detect_output_uri", "detect_output_sha256"),
        ("stitch_output_uri", "stitch_output_sha256"),
        ("track_uri", "track_sha256"),
    ):
        artifact = _regular_file(tracker[key], f"bulk tracker {key}")
        if _sha256_file(artifact) != tracker[hash_key]:
            raise AIFSBulkError(f"bulk tracker hash changed for {key}")
    for executable_key in ("detect", "stitch"):
        probe = tracker[executable_key]
        executable = _regular_file(probe["path"], f"bulk {executable_key} executable")
        if _sha256_file(executable) != probe["sha256"]:
            raise AIFSBulkError(f"bulk {executable_key} executable hash changed")
    return read_stitched_csv(tracker["stitch_output_uri"])


def _validate_current_association(
    result_path: Path, result: dict[str, Any], points: tuple[StitchedTrackPoint, ...]
) -> None:
    """Recompute and validate the causal association bound to a current result."""
    source_refs = result.get("source_refs")
    tracker = result.get("tracker")
    if not isinstance(source_refs, list) or not isinstance(tracker, dict):
        raise AIFSBulkError("bulk result has no causal per-storm association contract")
    association_uri = tracker.get("association_uri")
    association_sha256 = tracker.get("association_sha256")
    if not isinstance(association_uri, str) or not isinstance(association_sha256, str):
        raise AIFSBulkError("bulk result is missing its causal association artifact")
    association_path = _regular_file(association_uri, "bulk storm association")
    if _sha256_file(association_path) != association_sha256:
        raise AIFSBulkError("bulk storm association hash changed")
    stored_association = _read_json(association_path, "bulk storm association")
    _check_safe_payload(stored_association, label="bulk storm association")
    cycle = {
        "storm_ids": result.get("storm_ids", []),
        "source_refs": source_refs,
    }
    issue_time = datetime.fromisoformat(result["cycle_time"]).astimezone(UTC)
    expected_association = _associate_cycle_tracks(
        cycle,
        points,
        issue_time=issue_time,
    )
    if stored_association != expected_association:
        raise AIFSBulkError("bulk storm association reload disagrees with result")
    association_valid, forecast_track_valid = _association_flags(expected_association)
    if result.get("association_valid") is not association_valid:
        raise AIFSBulkError("bulk association validity disagrees with result")
    if result.get("forecast_track_valid") is not forecast_track_valid:
        raise AIFSBulkError("bulk forecast-track validity disagrees with result")
    track_path = _regular_file(tracker["track_uri"], "bulk track artifact")
    track_payload = _read_json(track_path, "bulk track artifact")
    selection_rule = str(track_payload.get("selection_rule", "")).lower()
    if "longest" in selection_rule:
        raise AIFSBulkError("legacy longest-track selection is not a bulk association")
    if track_payload != _track_artifact_payload(expected_association):
        raise AIFSBulkError("bulk track artifact disagrees with causal association")


def load_bulk_result(path: str | Path) -> dict[str, Any]:
    """Independently reload a successful attempt and its causal storm association."""
    result_path = _regular_file(path, "bulk result")
    result = _read_json(result_path, "bulk result")
    if result.get("schema") != BULK_SCHEMA:
        raise AIFSBulkError("bulk result schema is not supported")
    _check_safe_payload(result, label="bulk result")
    if result.get("status") != "success":
        return result
    points = _validate_bulk_evidence(result_path, result)
    _validate_current_association(result_path, result, points)
    return result


def load_effective_bulk_result(path: str | Path) -> dict[str, Any]:
    """Load current or immutably reclassified causal association evidence."""
    result_path = _regular_file(path, "bulk result")
    result = _read_json(result_path, "bulk result")
    reclassification_path = _reclassification_path(result_path)
    if reclassification_path.is_file() and not reclassification_path.is_symlink():
        reclassification = _load_reclassification(result_path, result)
        association = reclassification.get("association")
        if not isinstance(association, dict):
            raise AIFSBulkError("bulk reclassification lacks its causal association")
        return {
            "result": result,
            "effective_status": reclassification.get("effective_status"),
            "association": association,
            "association_uri": reclassification_path.relative_to(workspace_root()).as_posix(),
            "association_sha256": _sha256_file(reclassification_path),
            "association_schema": RECLASSIFICATION_SCHEMA,
        }
    result = load_bulk_result(result_path)
    tracker = result.get("tracker")
    if not isinstance(tracker, dict):
        raise AIFSBulkError("bulk result lacks tracker provenance")
    if result.get("status") != "success":
        points = _validate_bulk_evidence(result_path, result)
        _validate_current_association(result_path, result, points)
    association_path = _regular_file(tracker.get("association_uri"), "bulk association")
    return {
        "result": result,
        "effective_status": result.get("status"),
        "association": _read_json(association_path, "bulk association"),
        "association_uri": association_path.relative_to(workspace_root()).as_posix(),
        "association_sha256": _sha256_file(association_path),
        "association_schema": BULK_SCHEMA,
    }


def _apply_reclassification_state(root: Path, manifest: dict[str, Any]) -> None:
    """Apply reclassification state."""
    state_path = root / "state.json"
    if not state_path.is_file() or state_path.is_symlink():
        return
    state = _read_json(state_path, "bulk state")
    counts = manifest.get("counts")
    if not isinstance(counts, dict):
        raise AIFSBulkError("bulk reclassification manifest has invalid counts")
    state.setdefault(
        "legacy_successes_this_invocation", state.get("successes_this_invocation", 0)
    )
    state.setdefault(
        "legacy_failures_this_invocation", state.get("failures_this_invocation", 0)
    )
    state["successes_this_invocation"] = counts.get("effective_successes", 0)
    state["failures_this_invocation"] = counts.get("effective_failures", 0)
    state["reclassification_uri"] = (
        root.joinpath("association_reclassification.json")
        .relative_to(workspace_root())
        .as_posix()
    )
    state["reclassification_schema"] = manifest.get("schema")
    state["effective_status_counts"] = {
        "success": counts.get("effective_successes", 0),
        "failure": counts.get("effective_failures", 0),
    }
    state["legacy_successes_superseded"] = counts.get("legacy_successes_superseded", 0)
    _write_atomic_json(state_path, state)


def reclassify_completed_bulk(
    *, inventory_path: str | Path, output_dir: str | Path
) -> dict[str, Any]:
    """Reclassify legacy successful cycles using retained tracks and issue-time CARQ."""
    inventory = load_cycle_inventory(inventory_path)
    root = _directory(output_dir, "bulk output", create=True)
    manifest_path = root / "association_reclassification.json"
    if manifest_path.is_file() and not manifest_path.is_symlink():
        manifest = _read_json(manifest_path, "bulk reclassification manifest")
        _apply_reclassification_state(root, manifest)
        return manifest

    inventory_source = _regular_file(inventory_path, "cycle inventory")
    inventory_sha256 = _sha256_file(inventory_source)
    cycle_summaries: list[dict[str, Any]] = []
    for cycle in inventory["cycles"]:
        cycle_dir = root / "cycles" / cycle["initialization_id"]
        result_paths = []
        for result_path in sorted(cycle_dir.glob("attempt-*/result.json")):
            try:
                result = _read_json(result_path, "bulk result")
            except AIFSBulkError:
                continue
            if result.get("status") == "success":
                result_paths.append((result_path, result))
        if not result_paths:
            continue
        if len(result_paths) != 1:
            raise AIFSBulkError(
                f"cycle {cycle['initialization_id']} has multiple successful attempts"
            )

        result_path, result = result_paths[0]
        if _reclassification_path(result_path).exists():
            raise AIFSBulkError(
                f"cycle {cycle['initialization_id']} already has a reclassification"
            )
        points = _validate_bulk_evidence(result_path, result)
        issue_time = datetime.fromisoformat(cycle["cycle_time"]).astimezone(UTC)
        association = _associate_cycle_tracks(cycle, points, issue_time=issue_time)
        association_valid, forecast_track_valid = _association_flags(association)
        effective_status = (
            "success" if association_valid and forecast_track_valid else "failure"
        )
        failures = [
            str(item.get("status"))
            for item in association.get("storm_associations", [])
            if isinstance(item, dict) and item.get("association_valid") is not True
        ]
        if association_valid and not forecast_track_valid:
            failures.extend(
                str(item.get("forecast_invalid_reasons"))
                for item in association.get("storm_associations", [])
                if isinstance(item, dict) and item.get("forecast_valid") is not True
            )
        tracker = result.get("tracker", {})
        legacy_track_id = None
        legacy_selection_rule = None
        if isinstance(tracker, dict) and tracker.get("track_uri"):
            legacy_track = _read_json(
                _regular_file(tracker["track_uri"], "legacy bulk track artifact"),
                "legacy bulk track artifact",
            )
            legacy_track_id = legacy_track.get("track_id")
            legacy_selection_rule = legacy_track.get("selection_rule")
        reclassification = {
            "product": BULK_PRODUCT,
            "schema": RECLASSIFICATION_SCHEMA,
            "initialization_id": cycle["initialization_id"],
            "cycle_time": cycle["cycle_time"],
            "storm_ids": cycle["storm_ids"],
            "source_result_uri": result_path.relative_to(workspace_root()).as_posix(),
            "source_result_sha256": _sha256_file(result_path),
            "legacy_status": result["status"],
            "legacy_track_id": legacy_track_id,
            "legacy_selection_rule": legacy_selection_rule,
            "legacy_success_superseded": True,
            "forecast_artifact_valid": True,
            "association_valid": association_valid,
            "forecast_track_valid": forecast_track_valid,
            "effective_status": effective_status,
            "failure_reasons": failures,
            "association": association,
            "causal_boundary": {
                "target_values_used": False,
                "best_track_centers_used": False,
                "future_information_used": False,
                "operational_availability_claim": False,
                "issue_time_carq_only": True,
            },
        }
        _check_safe_payload(reclassification, label="bulk reclassification")
        sidecar_path = _write_immutable_json(
            _reclassification_path(result_path), reclassification
        )
        selected_tracks = {
            str(item["storm_id"]): item["selected_track_id"]
            for item in association.get("storm_associations", [])
            if isinstance(item, dict) and item.get("selected_track_id") is not None
        }
        cycle_summaries.append(
            {
                "initialization_id": cycle["initialization_id"],
                "cycle_time": cycle["cycle_time"],
                "legacy_result_uri": reclassification["source_result_uri"],
                "legacy_result_sha256": reclassification["source_result_sha256"],
                "legacy_track_id": legacy_track_id,
                "causal_track_ids": selected_tracks,
                "aggregate_status": association["aggregate_status"],
                "association_valid": association_valid,
                "forecast_artifact_valid": True,
                "forecast_track_valid": forecast_track_valid,
                "effective_status": effective_status,
                "reclassification_uri": sidecar_path.relative_to(workspace_root()).as_posix(),
            }
        )

    counts = {
        "legacy_successes_superseded": len(cycle_summaries),
        "effective_successes": sum(
            item["effective_status"] == "success" for item in cycle_summaries
        ),
        "effective_failures": sum(
            item["effective_status"] == "failure" for item in cycle_summaries
        ),
    }
    state_path = root / "state.json"
    state_sha256 = _sha256_file(state_path) if state_path.is_file() else None
    manifest = {
        "product": BULK_PRODUCT,
        "schema": RECLASSIFICATION_SCHEMA,
        "inventory": {
            "uri": inventory_source.relative_to(workspace_root()).as_posix(),
            "sha256": inventory_sha256,
        },
        "superseded_state_sha256": state_sha256,
        "cycles": cycle_summaries,
        "counts": counts,
        "causal_boundary": {
            "target_values_used": False,
            "best_track_centers_used": False,
            "future_information_used": False,
            "future_positions_used_for_association": False,
            "issue_time_carq_only": True,
        },
    }
    _check_safe_payload(manifest, label="bulk reclassification manifest")
    manifest_path = _write_immutable_json(manifest_path, manifest)
    _apply_reclassification_state(root, manifest)
    return manifest


def _state(
    root: Path,
    inventory: dict[str, Any],
    results: list[dict[str, Any]],
    *,
    stopped: str,
    assigned_cycles: list[dict[str, Any]],
    skipped: int,
    inventory_sha256: str,
    shard_count: int,
    shard_index: int,
    worker_count: int = 1,
    worker_index: int = 0,
) -> dict[str, Any]:
    """Locate the state of an individual cycle."""
    successes = sum(result.get("status") == "success" for result in results)
    failures = sum(result.get("status") == "failure" for result in results)
    state = {
        "product": BULK_PRODUCT,
        "schema": BULK_SCHEMA,
        "inventory_sha256": inventory_sha256,
        "inventory_cycle_count": len(inventory["cycles"]),
        "processed_this_invocation": len(results),
        "successes_this_invocation": successes,
        "failures_this_invocation": failures,
        "skipped_completed_or_failed": skipped,
        "stopped": stopped,
        "updated_utc": datetime.now(UTC).isoformat(),
        "result_ids": [result["initialization_id"] for result in results],
        "shard": _shard_state_metadata(
            shard_count=shard_count,
            shard_index=shard_index,
            assigned_cycle_count=len(assigned_cycles),
        ),
        "output_uri": root.relative_to(workspace_root()).as_posix(),
    }
    if worker_count > 1:
        state["worker"] = _worker_metadata(worker_count, worker_index)
    reclassification_path = root / "association_reclassification.json"
    if reclassification_path.is_file() and not reclassification_path.is_symlink():
        manifest = _read_json(reclassification_path, "bulk reclassification manifest")
        counts = manifest.get("counts")
        if isinstance(counts, dict):
            state["reclassification_uri"] = reclassification_path.relative_to(
                workspace_root()
            ).as_posix()
            state["reclassification_schema"] = manifest.get("schema")
            state["effective_status_counts"] = {
                "success": counts.get("effective_successes", 0),
                "failure": counts.get("effective_failures", 0),
            }
            state["legacy_successes_superseded"] = counts.get("legacy_successes_superseded", 0)
    return state


def run_bulk(
    *,
    inventory_path: str | Path,
    output_dir: str | Path,
    stop_at: str,
    max_cycles: int = 0,
    retry_failed: bool = False,
    retry_transient_cds: bool = False,
    retry_transient_gpu: bool = False,
    prefetch: bool = False,
    reserve_seconds: int = 900,
    safety_factor: float = 1.25,
    shard_count: int = 1,
    shard_index: int = 0,
    worker_count: int = 1,
    worker_index: int = 0,
) -> dict[str, Any]:
    """Resume the real bulk run until the safe time/cycle boundary.

    Parameters
    ----------
    inventory_path : str or pathlib.Path
        Immutable date-only cycle inventory.
    output_dir : str or pathlib.Path
        Inventory-bound bulk result directory to resume.
    stop_at : str
        Timezone-aware deadline; new cycles must fit the measured safety budget.
    max_cycles : int, default=0
        Maximum eligible cycles for this invocation; zero means all available.
    retry_failed : bool, default=False
        Retry terminal failures regardless of classification. Normal production
        leaves this disabled and uses the bounded transient retry flags.
    retry_transient_cds, retry_transient_gpu : bool, default=False
        Permit the existing single retry for classified transient failures.
    prefetch : bool, default=False
        Prepare up to two cycle inputs concurrently while inference runs.
    reserve_seconds : int, default=900
        Reserve used when constructing a new preflight estimate.
    safety_factor : float, default=1.25
        Multiplier used when constructing a new cycle-time estimate.
    shard_count, shard_index : int, default=1, 0
        Original logical shard count and its zero-based index. Existing state
        binds these assignments to the inventory.
    worker_count : int, default=1
        Number of disjoint workers within the existing logical shard. Stop the
        original worker before subdividing it; do not mix subdivision counts.
    worker_index : int, default=0
        Zero-based position among those workers. Canonical cycle ordinals, not
        the remaining queue, determine membership so resumes cannot overlap.

    Returns
    -------
    dict
        Invocation counts and the inventory-bound shard and worker assignments.
    """
    shard_count, shard_index = _validate_shard_arguments(shard_count, shard_index)
    _validate_shard_arguments(worker_count, worker_index)
    inventory = load_cycle_inventory(inventory_path)
    root = _directory(output_dir, "bulk output", create=True)
    preflight_path = root / "preflight.json"
    inventory_source = _regular_file(inventory_path, "cycle inventory")
    inventory_sha256 = _sha256_file(inventory_source)
    assigned_cycles = shard_cycles(
        inventory["cycles"], shard_count=shard_count, shard_index=shard_index
    )
    state_path = _state_path(
        root, shard_count=shard_count, shard_index=shard_index,
        worker_count=worker_count, worker_index=worker_index,
    )
    _validate_existing_state(
        root,
        inventory,
        inventory_sha256=inventory_sha256,
        shard_count=shard_count,
    )
    if preflight_path.exists() or preflight_path.is_symlink():
        preflight_file = _regular_file(preflight_path, "bulk preflight")
        try:
            preflight = json.loads(preflight_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AIFSBulkError("bulk preflight is not valid JSON") from exc
        if not isinstance(preflight, dict) or preflight.get("schema") != BULK_SCHEMA:
            raise AIFSBulkError("bulk preflight schema is not supported")
        _check_safe_payload(preflight, label="bulk preflight")
    else:
        preflight = build_bulk_preflight(
            inventory,
            output_dir=root,
            stop_at=stop_at,
            reserve_seconds=reserve_seconds,
            safety_factor=safety_factor,
            inventory_sha256=inventory_sha256,
        )
        write_bulk_preflight(preflight, root)
    if (
        not isinstance(preflight.get("inventory"), dict)
        or preflight["inventory"].get("inventory_sha256") != inventory_sha256
    ):
        raise AIFSBulkError("bulk output is bound to a different inventory")
    preflight_output = preflight.get("output_dir")
    if preflight_output is not None and (
        not isinstance(preflight_output, str)
        or preflight_output != root.relative_to(workspace_root()).as_posix()
    ):
        raise AIFSBulkError("bulk preflight is bound to a different output")
    estimate_payload = preflight.get("estimate")
    if not isinstance(estimate_payload, dict):
        raise AIFSBulkError("bulk preflight has a malformed estimate")
    safe_seconds_value = estimate_payload.get("safe_seconds_per_cycle")
    if isinstance(safe_seconds_value, bool):
        raise AIFSBulkError("bulk preflight has an invalid cycle estimate")
    try:
        estimate = float(safe_seconds_value)
    except (TypeError, ValueError) as exc:
        raise AIFSBulkError("bulk preflight has an invalid cycle estimate") from exc
    if not math.isfinite(estimate) or estimate <= 0:
        raise AIFSBulkError("bulk preflight has an invalid cycle estimate")
    preflight_shard = preflight.get("shard")
    if "shard" in preflight:
        if not isinstance(preflight_shard, dict):
            raise AIFSBulkError("bulk preflight has malformed shard metadata")
        if (
            type(preflight_shard.get("shard_count")) is not int
            or type(preflight_shard.get("shard_index")) is not int
            or preflight_shard.get("shard_count") != shard_count
            or preflight_shard.get("shard_index") != shard_index
            or preflight_shard.get("assignment") != _SHARD_ASSIGNMENT_METHOD
            or (
                "assigned_cycle_count" in preflight_shard
                and (
                    type(preflight_shard["assigned_cycle_count"]) is not int
                    or preflight_shard["assigned_cycle_count"] != len(assigned_cycles)
                )
            )
        ):
            raise AIFSBulkError("bulk preflight has incompatible shard metadata")
    assigned_cycles = assigned_cycles[worker_index::worker_count]
    stop_time = _parse_stop_time(stop_at)
    results: list[dict[str, Any]] = []
    skipped = 0
    stopped = "inventory_exhausted"
    eligible = []
    for cycle in assigned_cycles:
        cycle_dir = root / "cycles" / cycle["initialization_id"]
        completed = _completed_result(cycle_dir) if cycle_dir.exists() else None
        if completed is not None:
            skipped += 1
            continue
        if _failed_attempt_exists(cycle_dir) and not retry_failed:
            retryable_cds = retry_transient_cds and _retryable_cds_failure(cycle_dir)
            retryable_gpu = retry_transient_gpu and _retryable_gpu_failure(cycle_dir)
            if not retryable_cds and not retryable_gpu:
                skipped += 1
                continue
        eligible.append(cycle)
    selected = eligible[:max_cycles] if max_cycles else eligible
    stream = (
        _prefetched_cycles(selected, root, stop_time, estimate)
        if prefetch else ((cycle, None) for cycle in selected)
    )
    with closing(stream):
        for cycle, prepared_attempt in stream:
            if datetime.now(UTC) + timedelta(seconds=estimate) > stop_time:
                stopped = "stop_at_reserve"
                break
            result = (
                _run_cycle(cycle, root, preflight)
                if prepared_attempt is None
                else _run_cycle(cycle, root, preflight, prepared_attempt=prepared_attempt)
            )
            results.append(result)
            _write_atomic_json(
                state_path,
                _state(
                    root,
                    inventory,
                    results,
                    stopped="running",
                    assigned_cycles=assigned_cycles,
                    skipped=skipped,
                    inventory_sha256=inventory_sha256,
                    shard_count=shard_count,
                    shard_index=shard_index,
                    worker_count=worker_count,
                    worker_index=worker_index,
                ),
            )
    if stopped == "inventory_exhausted":
        stopped = (
            "stop_at_reserve" if len(results) < len(selected)
            else "max_cycles" if len(selected) < len(eligible)
            else "inventory_exhausted"
        )
    state = _state(
        root,
        inventory,
        results,
        stopped=stopped,
        assigned_cycles=assigned_cycles,
        skipped=skipped,
        inventory_sha256=inventory_sha256,
        shard_count=shard_count,
        shard_index=shard_index,
        worker_count=worker_count,
        worker_index=worker_index,
    )
    _write_atomic_json(state_path, state)
    return state


__all__ = [
    "AIFSBulkError",
    "BULK_PRODUCT",
    "BULK_SCHEMA",
    "INVENTORY_PRODUCT",
    "INVENTORY_SCHEMA",
    "build_bulk_preflight",
    "build_cycle_inventory",
    "cycle_shard_index",
    "load_bulk_result",
    "load_effective_bulk_result",
    "load_cycle_inventory",
    "reclassify_completed_bulk",
    "run_bulk",
    "shard_cycles",
    "write_bulk_preflight",
    "write_cycle_inventory",
]
