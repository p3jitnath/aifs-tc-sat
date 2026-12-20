"""Inventory and acquire authoritative operational-fix source files.

The project split artifact is the only source of the storm universe.  NHC AL/EP/CP
A-decks have deterministic public archive URLs.  JTWC's operational A-deck is an
authoritative source, but the official documentation says the forecast database is
available on request; its request endpoint is recorded without pretending that a
best-track file is an operational fix.

Completed downloads are written to a same-directory ``.part`` file and atomically
renamed only after the byte count, gzip payload, and SHA-256 have been verified.  The
manifest is rewritten after every source, so an interrupted run can resume without
replacing a completed source.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import socket
import tempfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ..paths import confine

ACQUISITION_SCHEMA = "aifs_tcint.operational_fix_acquisition_inventory.v1"
MANIFEST_FILENAME = "dataset_acquisition_manifest.json"
MANIFEST_SIDECAR = "dataset_acquisition_manifest.sha256"
NHC_PREFIXES = frozenset({"AL", "EP", "CP"})
JTWC_PREFIXES = frozenset({"WP", "IO", "SH"})
EXPECTED_YEARS = tuple(range(2016, 2026))
EXPECTED_PROJECT_BASINS = frozenset({"EP", "NA", "NI", "SI", "SP", "WP"})
JTWC_A_DECK_REQUEST_URI = "https://pzal.metoc.navy.mil/php/rds/login.php"
JTWC_BEST_TRACK_URI = "https://www.metoc.navy.mil/jtwc/jtwc.html?best-tracks"
NHC_ARCHIVE_TEMPLATE = (
    "https://ftp.nhc.noaa.gov/atcf/archive/{year}/a{prefix}{number}{year}.dat.gz"
)
NHC_AUTHORITY_NOTES = [
    "NOAA/NWS/NHC official ATCF archive; the archive is post-season and may be revised.",
    "CARQ tau-0 rows are operational tracker candidates; ATCF DTG is cycle/valid time only.",
    "Archive retrieval time is not used as issue or availability time.",
]
JTWC_AUTHORITY_NOTES = [
    "US DoD Joint Typhoon Warning Center official forecast database (A-deck).",
    (
        "The official NRL/JTWC documentation states that the forecast database A-deck "
        "is available online upon request."
    ),
    (
        "The public JTWC best-track site is recorded for authority discovery only and "
        "is not substituted for an A-deck."
    ),
]


class OperationalAcquisitionError(ValueError):
    """Raised when inventory or acquisition provenance is invalid."""


def _utc_now() -> str:
    """Record the current time in UTC."""
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _sha256_bytes(payload: bytes) -> str:
    """Return the hexadecimal SHA-256 digest of the supplied bytes."""
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    """Compute a file digest without changing its contents."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(payload: object) -> bytes:
    """Encode a reproducible JSON payload for persistence and hashing."""
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _atomic_bytes(path: Path, payload: bytes) -> None:
    """Publish the byte payload through an atomic rename."""
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _relative(path: Path) -> str:
    """Express the path relative to the workspace."""
    return path.relative_to(confine(".")).as_posix()


def _reject_symlink_components(path: Path) -> None:
    """Reject symlink components."""
    lexical = path if path.is_absolute() else confine(".") / path
    lexical = Path(os.path.abspath(lexical))
    root = confine(".")
    cursor = lexical
    while True:
        if cursor.is_symlink():
            raise OperationalAcquisitionError(f"path contains a symlink: {path}")
        if cursor == root:
            return
        if cursor.parent == cursor:
            raise OperationalAcquisitionError(f"path escaped workspace: {path}")
        cursor = cursor.parent


def _confined(path: str | Path, *, must_exist: bool = False) -> Path:
    """Resolve the source path within the allowed workspace."""
    resolved = confine(path, must_exist=must_exist)
    lexical = Path(path)
    if not lexical.is_absolute():
        lexical = confine(".") / lexical
    _reject_symlink_components(Path(os.path.abspath(lexical)))
    return resolved


def _parse_storm_id(storm_id: str) -> tuple[str, int, int]:
    """Parse storm ID."""
    if not isinstance(storm_id, str) or len(storm_id) != 8:
        raise OperationalAcquisitionError(f"invalid storm identifier: {storm_id!r}")
    prefix = storm_id[:2].upper()
    if prefix not in NHC_PREFIXES | JTWC_PREFIXES:
        raise OperationalAcquisitionError(f"unsupported agency storm identifier: {storm_id!r}")
    if not storm_id[2:4].isdigit() or not storm_id[4:].isdigit():
        raise OperationalAcquisitionError(f"invalid storm identifier: {storm_id!r}")
    number = int(storm_id[2:4])
    year = int(storm_id[4:])
    if number == 0:
        raise OperationalAcquisitionError(f"invalid storm number: {storm_id!r}")
    return prefix, number, year


def _read_universe(
    splits_path: str | Path, expected_years: tuple[int, ...]
) -> list[dict[str, Any]]:
    """Read universe."""
    path = _confined(splits_path, must_exist=True)
    if not path.is_file():
        raise OperationalAcquisitionError(f"splits input is not a file: {path}")
    required = {"storm_id", "season", "basin"}
    rows: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise OperationalAcquisitionError("splits input lacks storm_id, season, or basin")
        for row in reader:
            storm_id = str(row.get("storm_id", "")).strip().upper()
            if not storm_id:
                raise OperationalAcquisitionError("splits input contains a blank storm_id")
            season_text = str(row.get("season", "")).strip()
            basin = str(row.get("basin", "")).strip().upper()
            try:
                season = int(season_text)
            except ValueError as exc:
                raise OperationalAcquisitionError(f"invalid season for {storm_id}") from exc
            if season not in expected_years:
                continue
            row_identity = {"storm_id": storm_id, "season": season, "project_basin": basin}
            previous = rows.get(storm_id)
            if previous is not None and previous != row_identity:
                raise OperationalAcquisitionError(
                    f"inconsistent split identity for {storm_id}"
                )
            rows[storm_id] = row_identity
    if not rows:
        raise OperationalAcquisitionError("splits input contains no requested-season storms")
    for row in rows.values():
        if row["project_basin"] not in EXPECTED_PROJECT_BASINS:
            raise OperationalAcquisitionError(
                f"unexpected project basin for {row['storm_id']}: {row['project_basin']!r}"
            )
        if row["storm_id"].startswith("IBTRACS:"):
            continue
        prefix, _number, year = _parse_storm_id(row["storm_id"])
        if year != row["season"]:
            raise OperationalAcquisitionError(f"storm season mismatch for {row['storm_id']}")
        if prefix in NHC_PREFIXES | JTWC_PREFIXES:
            continue
        raise OperationalAcquisitionError(f"unsupported storm prefix for {row['storm_id']}")
    return sorted(rows.values(), key=lambda row: (row["season"], row["storm_id"]))


def _legacy_sources(path: str | Path | None) -> dict[str, dict[str, Any]]:
    """List the previously archived operational sources."""
    if not path:
        return {}
    candidate = _confined(path, must_exist=False)
    if not candidate.exists():
        return {}
    try:
        payload = json.loads(candidate.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OperationalAcquisitionError(
            f"cannot read legacy acquisition manifest: {exc}"
        ) from exc
    return {
        str(source.get("local_path")): dict(source)
        for source in payload.get("sources", [])
        if isinstance(source, dict) and isinstance(source.get("local_path"), str)
    }


def _file_provenance(path: Path) -> tuple[int, str, str]:
    """Record the location and digest of the input file."""
    if not path.is_file() or path.is_symlink():
        raise OperationalAcquisitionError(f"downloaded source is not a regular file: {path}")
    stat = path.stat()
    retrieved = datetime.fromtimestamp(stat.st_mtime, UTC).replace(microsecond=0)
    return stat.st_size, _sha256_file(path), retrieved.isoformat().replace("+00:00", "Z")


def _nhc_entry(storm: dict[str, Any], legacy: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Describe the NHC track file for a cyclone."""
    prefix, number, year = _parse_storm_id(storm["storm_id"])
    filename = f"a{prefix.lower()}{number:02d}{year}.dat.gz"
    local_path = f"data/operational-fixes/raw/nhc/{year}/{filename}"
    url = NHC_ARCHIVE_TEMPLATE.format(prefix=prefix.lower(), number=f"{number:02d}", year=year)
    entry = {
        "source_id": f"nhc-a{prefix.lower()}{number:02d}{year}",
        "role": "raw_operational_a_deck",
        "authority": "NOAA/NWS/NHC",
        "source_uri": url,
        "url": url,
        "local_path": local_path,
        "format": "gzip-compressed comma-delimited ATCF A-deck",
        "expected_storm_id": storm["storm_id"],
        "season": storm["season"],
        "project_basin": storm["project_basin"],
        "agency_basin": prefix,
        "status": "planned",
        "bytes": None,
        "sha256": None,
        "retrieved_at_utc": None,
        "retrieval_timestamp_source": None,
        "authority_access_notes": list(NHC_AUTHORITY_NOTES),
        "record_semantics_used": "CARQ tau-0 tracker candidate; cycle/valid time only",
        "record_semantics_not_used": "B-deck, IBTrACS, and nonzero-tau forecasts",
    }
    previous = legacy.get(local_path)
    local = _confined(local_path, must_exist=False)
    if previous is not None and local.exists():
        if previous.get("sha256") and previous.get("bytes"):
            bytes_count, digest, _mtime = _file_provenance(local)
            if bytes_count != previous["bytes"] or digest != previous["sha256"]:
                raise OperationalAcquisitionError(
                    f"legacy manifest provenance does not match local source: {local_path}"
                )
            entry.update(
                {
                    "status": "downloaded",
                    "bytes": bytes_count,
                    "sha256": digest,
                    "retrieved_at_utc": previous.get("retrieved_at_utc"),
                    "retrieval_timestamp_source": previous.get("retrieval_timestamp_source"),
                    "inherited_from_manifest": _relative(
                        _confined("data/operational-fixes/acquisition_manifest.json")
                    ),
                }
            )
    elif local.exists():
        bytes_count, digest, mtime = _file_provenance(local)
        entry.update(
            {
                "status": "downloaded",
                "bytes": bytes_count,
                "sha256": digest,
                "retrieved_at_utc": mtime,
                "retrieval_timestamp_source": "filesystem_mtime_of_existing_preserved_source",
            }
        )
    return entry


def _jtwc_entry(storm: dict[str, Any]) -> dict[str, Any]:
    """Describe the JTWC track file for a cyclone."""
    prefix, number, year = _parse_storm_id(storm["storm_id"])
    filename = f"a{prefix.lower()}{number:02d}{year}.dat"
    return {
        "source_id": f"jtwc-a{prefix.lower()}{number:02d}{year}",
        "role": "jtwc_operational_a_deck_request",
        "authority": "US DoD/JTWC",
        "source_uri": JTWC_A_DECK_REQUEST_URI,
        "url": JTWC_A_DECK_REQUEST_URI,
        "local_path": f"data/operational-fixes/raw/jtwc/{year}/{filename}",
        "format": "ATCF A-deck requested from JTWC forecast database",
        "expected_storm_id": storm["storm_id"],
        "season": storm["season"],
        "project_basin": storm["project_basin"],
        "agency_basin": prefix,
        "status": "access_request_required",
        "bytes": None,
        "sha256": None,
        "retrieved_at_utc": None,
        "retrieval_timestamp_source": None,
        "authority_access_notes": list(JTWC_AUTHORITY_NOTES),
        "best_track_source_uri": JTWC_BEST_TRACK_URI,
        "substitution_forbidden": True,
    }


def _fallback_entry(storm: dict[str, Any]) -> dict[str, Any]:
    """Describe the alternative source when the primary deck is absent."""
    return {
        "source_id": f"excluded-target-only-{storm['storm_id'].replace(':', '-')}",
        "role": "excluded_target_only_no_agency_identifier",
        "authority": "NOAA/NCEI/IBTrACS",
        "source_uri": "https://www.ncei.noaa.gov/products/international-best-track-archive",
        "url": "https://www.ncei.noaa.gov/products/international-best-track-archive",
        "local_path": None,
        "format": "exclusion record; no operational-fix bytes acquired",
        "expected_storm_id": storm["storm_id"],
        "season": storm["season"],
        "project_basin": storm["project_basin"],
        "agency_basin": None,
        "status": "excluded_no_agency_identifier",
        "bytes": None,
        "sha256": None,
        "retrieved_at_utc": None,
        "retrieval_timestamp_source": None,
        "authority_access_notes": [
            "No valid agency ATCF identifier exists in the accepted split artifact.",
            (
                "IBTrACS is target/verification data only and is not substituted as an "
                "operational fix."
            ),
        ],
        "substitution_forbidden": True,
    }


def _assert_duplicate_contract(sources: list[dict[str, Any]]) -> None:
    """Assert duplicate contract."""
    ids: set[str] = set()
    local_paths: set[str] = set()
    downloaded_hashes: dict[str, str] = {}
    for source in sources:
        if not isinstance(source, dict):
            raise OperationalAcquisitionError("acquisition source must be an object")
        source_id = source.get("source_id")
        if not isinstance(source_id, str) or not source_id or source_id in ids:
            raise OperationalAcquisitionError("duplicate or invalid acquisition source_id")
        ids.add(source_id)
        local_path = source.get("local_path")
        if isinstance(local_path, str):
            if local_path in local_paths:
                raise OperationalAcquisitionError(
                    f"duplicate acquisition local_path: {local_path}"
                )
            local_paths.add(local_path)
        if source.get("status") == "downloaded":
            digest = source.get("sha256")
            if not isinstance(digest, str) or len(digest) != 64:
                raise OperationalAcquisitionError(
                    f"downloaded source lacks SHA-256: {source_id}"
                )
            previous = downloaded_hashes.get(digest)
            if previous is not None and previous != source_id:
                raise OperationalAcquisitionError(
                    f"duplicate downloaded content: {previous} and {source_id}"
                )
            downloaded_hashes[digest] = source_id


def build_inventory(
    splits_path: str | Path,
    *,
    expected_years: tuple[int, ...] = EXPECTED_YEARS,
    legacy_manifest: str | Path | None = None,
) -> dict[str, Any]:
    """Build the full storm/source inventory from the accepted split artifact."""
    if tuple(sorted(set(expected_years))) != tuple(expected_years):
        raise OperationalAcquisitionError("expected years must be sorted and unique")
    storms = _read_universe(splits_path, expected_years)
    legacy = _legacy_sources(legacy_manifest)
    sources: list[dict[str, Any]] = []
    for storm in storms:
        storm_id = storm["storm_id"]
        if storm_id.startswith("IBTRACS:"):
            sources.append(_fallback_entry(storm))
            continue
        prefix = storm_id[:2]
        if prefix in NHC_PREFIXES:
            sources.append(_nhc_entry(storm, legacy))
        elif prefix in JTWC_PREFIXES:
            sources.append(_jtwc_entry(storm))
    _assert_duplicate_contract(sources)
    counts = Counter(source["status"] for source in sources)
    authority_counts = Counter(
        "NHC"
        if source["authority"] == "NOAA/NWS/NHC"
        else "JTWC"
        if source["authority"] == "US DoD/JTWC"
        else "target-only-excluded"
        for source in sources
    )
    splits = _confined(splits_path, must_exist=True)
    return {
        "schema": ACQUISITION_SCHEMA,
        "acquisition_id": f"operational-fixes-{_sha256_file(splits)[:16]}",
        "created_at_utc": _utc_now(),
        "updated_at_utc": _utc_now(),
        "retrieval_host": socket.gethostname(),
        "source_authority": "NOAA/NWS/NHC and US DoD/JTWC",
        "scope": {
            "years": list(expected_years),
            "project_basins": sorted(EXPECTED_PROJECT_BASINS),
            "storm_count": len(storms),
            "agency_identifier_storm_count": sum(
                not storm["storm_id"].startswith("IBTRACS:") for storm in storms
            ),
            "authority_counts": dict(sorted(authority_counts.items())),
            "status_counts": dict(sorted(counts.items())),
        },
        "universe_source": {
            "source_uri": _relative(splits),
            "bytes": splits.stat().st_size,
            "sha256": _sha256_file(splits),
            "selection": "unique storm_id rows from accepted rolling-origin split artifact",
        },
        "availability_contract": {
            "archive_retrieval_time_used_as_availability": False,
            "cycle_time_is_not_issue_or_availability": True,
            "operational_fix_availability": "unverified",
            "best_track_or_ibtracs_substitution_allowed": False,
        },
        "authority_sources": [
            {
                "authority": "NOAA/NWS/NHC",
                "source_uri": "https://ftp.nhc.noaa.gov/atcf/archive/",
                "role": "public ATCF A-deck archive",
                "access_notes": list(NHC_AUTHORITY_NOTES),
            },
            {
                "authority": "US DoD/JTWC",
                "source_uri": JTWC_A_DECK_REQUEST_URI,
                "role": "official JTWC forecast database A-deck request endpoint",
                "access_notes": list(JTWC_AUTHORITY_NOTES),
            },
            {
                "authority": "US DoD/JTWC",
                "source_uri": JTWC_BEST_TRACK_URI,
                "role": "authority discovery only; not an operational-fix source",
                "access_notes": [
                    "Recorded to make the non-substitution boundary auditable.",
                    "Best-track bytes are not acquired or used as operational fixes.",
                ],
            },
        ],
        "raw_preservation": {
            "raw_downloads_preserved": True,
            "compressed_sources_preserved": True,
            "completed_inspections_json_read": False,
            "completed_inspections_json_rescanned": False,
            "completed_inspections_json_copied": False,
            "completed_inspections_json_rewritten": False,
        },
        "sources": sources,
    }


def write_manifest(manifest: dict[str, Any], path: str | Path) -> tuple[Path, Path]:
    """Atomically write the manifest and canonical SHA-256 sidecar."""
    destination = _confined(path, must_exist=False)
    if destination.name != MANIFEST_FILENAME:
        raise OperationalAcquisitionError(f"manifest must be named {MANIFEST_FILENAME}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(manifest)
    sources = manifest.get("sources")
    scope = manifest.get("scope")
    if isinstance(sources, list) and isinstance(scope, dict):
        scope = dict(scope)
        scope["status_counts"] = dict(
            sorted(Counter(source.get("status") for source in sources).items())
        )
        manifest["scope"] = scope
    manifest["updated_at_utc"] = _utc_now()
    payload = _json_bytes(manifest)
    sidecar = f"{_sha256_bytes(payload)} {destination.name}\n".encode("ascii")
    _atomic_bytes(destination, payload)
    _atomic_bytes(destination.with_name(MANIFEST_SIDECAR), sidecar)
    return destination, destination.with_name(MANIFEST_SIDECAR)


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load and validate a resumable acquisition manifest."""
    manifest_path = _confined(path, must_exist=True)
    if manifest_path.name != MANIFEST_FILENAME:
        raise OperationalAcquisitionError(f"manifest must be named {MANIFEST_FILENAME}")
    payload_bytes = manifest_path.read_bytes()
    sidecar_path = manifest_path.with_name(MANIFEST_SIDECAR)
    sidecar = sidecar_path.read_text(encoding="ascii").strip().split()
    if sidecar != [_sha256_bytes(payload_bytes), manifest_path.name]:
        raise OperationalAcquisitionError("acquisition manifest sidecar mismatch")
    try:
        manifest = json.loads(payload_bytes)
    except json.JSONDecodeError as exc:
        raise OperationalAcquisitionError("acquisition manifest is not valid JSON") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != ACQUISITION_SCHEMA:
        raise OperationalAcquisitionError("wrong operational acquisition schema")
    sources = manifest.get("sources")
    if not isinstance(sources, list) or not sources:
        raise OperationalAcquisitionError("acquisition manifest has no sources")
    _assert_duplicate_contract(sources)
    for source in sources:
        status = source.get("status")
        if status not in {
            "planned",
            "downloaded",
            "failed",
            "not_found_at_authoritative_uri",
            "access_request_required",
            "excluded_no_agency_identifier",
        }:
            raise OperationalAcquisitionError(f"invalid source status: {status!r}")
        local_path = source.get("local_path")
        if isinstance(local_path, str):
            _confined(local_path, must_exist=False)
        if status == "downloaded":
            if not isinstance(local_path, str):
                raise OperationalAcquisitionError("downloaded source has no local path")
            local = _confined(local_path, must_exist=True)
            if not local.is_file() or local.is_symlink():
                raise OperationalAcquisitionError(
                    f"downloaded source is not regular: {local_path}"
                )
            if type(source.get("bytes")) is not int or source["bytes"] < 1:
                raise OperationalAcquisitionError(
                    f"downloaded source has invalid size: {source['source_id']}"
                )
            digest = source.get("sha256")
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or _sha256_file(local) != digest
            ):
                raise OperationalAcquisitionError(
                    f"downloaded source hash mismatch: {source['source_id']}"
                )
            if local.stat().st_size != source["bytes"]:
                raise OperationalAcquisitionError(
                    f"downloaded source size mismatch: {source['source_id']}"
                )
            if not isinstance(source.get("retrieved_at_utc"), str):
                raise OperationalAcquisitionError(
                    f"downloaded source timestamp missing: {source['source_id']}"
                )
        else:
            if source.get("bytes") is not None or source.get("sha256") is not None:
                raise OperationalAcquisitionError(
                    f"incomplete source has byte provenance: {source['source_id']}"
                )
    return manifest


def _verify_gzip(path: Path) -> None:
    """Verify gzip."""
    try:
        with gzip.open(path, "rb") as handle:
            while handle.read(1024 * 1024):
                pass
    except (OSError, EOFError) as exc:
        raise OperationalAcquisitionError(
            f"downloaded source is not a valid gzip stream: {path}"
        ) from exc


def _download_source(source: dict[str, Any], *, timeout: int = 60) -> None:
    """Download source."""
    local = _confined(source["local_path"], must_exist=False)
    local.parent.mkdir(parents=True, exist_ok=True)
    _reject_symlink_components(local.parent)
    partial = local.with_name(local.name + ".part")
    partial_size = partial.stat().st_size if partial.exists() else 0
    headers = {"User-Agent": "aifs-tcint-operational-acquisition/1"}
    if partial_size:
        headers["Range"] = f"bytes={partial_size}-"
    request = Request(source["url"], headers=headers)
    try:
        response = urlopen(request, timeout=timeout)
    except HTTPError as exc:
        source["status"] = "not_found_at_authoritative_uri" if exc.code == 404 else "failed"
        source["last_attempt_at_utc"] = _utc_now()
        source["last_error"] = str(exc)
        source["partial_bytes"] = partial_size
        raise OperationalAcquisitionError(
            f"download failed for {source['source_id']}: {exc}"
        ) from exc
    except (URLError, TimeoutError, OSError) as exc:
        source["status"] = "failed"
        source["last_attempt_at_utc"] = _utc_now()
        source["last_error"] = str(exc)
        source["partial_bytes"] = partial_size
        raise OperationalAcquisitionError(
            f"download failed for {source['source_id']}: {exc}"
        ) from exc
    status = getattr(response, "status", None) or response.getcode()
    append = partial_size > 0 and status == 206
    mode = "ab" if append else "wb"
    bytes_written = partial_size if append else 0
    try:
        with response, partial.open(mode) as handle:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                bytes_written += len(chunk)
            handle.flush()
            os.fsync(handle.fileno())
    except (OSError, URLError) as exc:
        source["status"] = "failed"
        source["last_attempt_at_utc"] = _utc_now()
        source["last_error"] = str(exc)
        source["partial_bytes"] = partial.stat().st_size if partial.exists() else 0
        raise OperationalAcquisitionError(
            f"stream failed for {source['source_id']}: {exc}"
        ) from exc
    if not partial.is_file() or partial.stat().st_size != bytes_written:
        raise OperationalAcquisitionError(
            f"partial byte count mismatch for {source['source_id']}"
        )
    _verify_gzip(partial)
    os.replace(partial, local)
    bytes_count, digest, _mtime = _file_provenance(local)
    source.update(
        {
            "status": "downloaded",
            "bytes": bytes_count,
            "sha256": digest,
            "retrieved_at_utc": _utc_now(),
            "retrieval_timestamp_source": "UTC wall clock captured after atomic rename",
            "http_status": status,
            "partial_bytes": None,
            "last_error": None,
        }
    )


def download_sources(manifest_path: str | Path, *, limit: int = 0) -> dict[str, int]:
    """Download pending public NHC A-decks, preserving failed transfers for resume."""
    if limit < 0:
        raise OperationalAcquisitionError("download limit cannot be negative")
    manifest = load_manifest(manifest_path)
    sources = manifest["sources"]
    pending = [
        source
        for source in sources
        if source.get("status") in {"planned", "failed"}
        and source.get("authority") == "NOAA/NWS/NHC"
    ]
    if limit:
        pending = pending[:limit]
    counts = Counter()
    for source in pending:
        try:
            _download_source(source)
            counts["downloaded"] += 1
            _assert_duplicate_contract(sources)
        except OperationalAcquisitionError:
            counts["not_found"] += source.get("status") == "not_found_at_authoritative_uri"
            counts["failed"] += source.get("status") == "failed"
        write_manifest(manifest, manifest_path)
    counts["remaining_nhc"] = sum(
        source.get("status") in {"planned", "failed"}
        and source.get("authority") == "NOAA/NWS/NHC"
        for source in sources
    )
    return dict(counts)


__all__ = [
    "ACQUISITION_SCHEMA",
    "EXPECTED_PROJECT_BASINS",
    "EXPECTED_YEARS",
    "OperationalAcquisitionError",
    "build_inventory",
    "download_sources",
    "load_manifest",
    "write_manifest",
]
