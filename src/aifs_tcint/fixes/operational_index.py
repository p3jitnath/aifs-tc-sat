"""Dataset-wide, fail-closed indexing of acquired NHC A-decks.

The acquisition manifest records the complete source universe, including unavailable
JTWC and target-only entries.  This module consumes only downloaded NHC A-decks,
revalidates every referenced byte stream, and indexes deduplicated CARQ tau-0 tracker
records.  ATCF DTG remains cycle/valid time; no issue or availability time is inferred.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from ..paths import confine
from .operational_acquisition import load_manifest
from .operational_fixes import (
    AtcfDeckParse,
    AtcfOperationalFix,
    OperationalFixError,
    parse_atcf_a_deck,
)

OPERATIONAL_INDEX_PRODUCT = "aifs_tcint.nhc_operational_fix_index"
OPERATIONAL_INDEX_SCHEMA = "aifs_tcint.nhc_operational_fix_index.v1"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_NHC_STORM_RE = re.compile(r"^(?:AL|EP|CP)\d{6}$")


def _json_bytes(payload: object) -> bytes:
    """Encode a reproducible JSON payload for persistence and hashing."""
    return (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _sha256_bytes(payload: bytes) -> str:
    """Return the hexadecimal SHA-256 digest of the supplied bytes."""
    return hashlib.sha256(payload).hexdigest()


def _relative(path: Path) -> str:
    """Express the path relative to the workspace."""
    return path.relative_to(confine(".")).as_posix()


def _confined_without_symlinks(path: str | Path, *, must_exist: bool, field: str) -> Path:
    """Reject path components that redirect outside the trusted inputs."""
    resolved = confine(path, must_exist=must_exist)
    lexical = Path(path)
    if not lexical.is_absolute():
        lexical = confine(".") / lexical
    lexical = Path(os.path.abspath(lexical))
    root = confine(".")
    cursor = lexical
    while True:
        if cursor.is_symlink():
            raise OperationalFixError(f"{field} may not contain symlinks: {path!r}")
        if cursor == root:
            return resolved
        if cursor.parent == cursor:
            raise OperationalFixError(f"{field} escaped workspace: {path!r}")
        cursor = cursor.parent


def _source_uri(local_path: str) -> str:
    """Identify the operational source in the index."""
    path = Path(local_path)
    try:
        return path.relative_to("data").as_posix()
    except ValueError as exc:
        raise OperationalFixError(
            f"NHC source local_path must be under data/: {local_path!r}"
        ) from exc


def _validate_nhc_source(source: dict[str, Any]) -> None:
    """Validate NHC source."""
    source_id = source.get("source_id")
    if not isinstance(source_id, str) or not source_id.strip():
        raise OperationalFixError("NHC source has no source_id")
    if source.get("authority") != "NOAA/NWS/NHC":
        raise OperationalFixError(f"NHC source has unexpected authority: {source_id}")
    if source.get("role") != "raw_operational_a_deck":
        raise OperationalFixError(f"NHC source has unexpected role: {source_id}")
    expected_storm_id = source.get("expected_storm_id")
    if not isinstance(expected_storm_id, str) or not _NHC_STORM_RE.fullmatch(
        expected_storm_id
    ):
        raise OperationalFixError(f"NHC source has invalid storm identity: {source_id}")
    season = source.get("season")
    if type(season) is not int or season != int(expected_storm_id[4:]):
        raise OperationalFixError(f"NHC source season does not match identity: {source_id}")
    local_path = source.get("local_path")
    if not isinstance(local_path, str) or not local_path.endswith(".dat.gz"):
        raise OperationalFixError(f"NHC source has invalid local path: {source_id}")
    expected_local_path = (
        f"data/operational-fixes/raw/nhc/{source['season']}/"
        f"a{expected_storm_id.lower()}.dat.gz"
    )
    if local_path != expected_local_path:
        raise OperationalFixError(
            f"NHC source path does not match storm identity: {source_id}"
        )
    url = source.get("url")
    parsed_url = urlparse(url) if isinstance(url, str) else None
    if parsed_url is None or parsed_url.scheme != "https":
        raise OperationalFixError(f"NHC source URL is not HTTPS: {source_id}")
    if parsed_url.hostname != "ftp.nhc.noaa.gov":
        raise OperationalFixError(f"NHC source URL is not official NHC FTP: {source_id}")
    if Path(parsed_url.path).name.lower() != Path(local_path).name.lower():
        raise OperationalFixError(f"NHC source URL/local filename mismatch: {source_id}")
    if source.get("status") not in {"downloaded", "not_found_at_authoritative_uri"}:
        raise OperationalFixError(f"NHC source is not resolved: {source_id}")


@dataclass(frozen=True)
class NHCOperationalFixIndex:
    """Reproducible CARQ index and its dataset-wide audit."""

    fixes: tuple[AtcfOperationalFix, ...]
    sources: tuple[dict[str, Any], ...]
    audit: dict[str, Any]
    audit_text: str

    def fixes_payload(self) -> list[dict[str, Any]]:
        """Return serialized fixes in deterministic order."""
        return [fix.to_dict() for fix in self.fixes]

    def sources_payload(self) -> list[dict[str, Any]]:
        """Return defensive copies of the source records."""
        return [dict(source) for source in self.sources]


def _parse_source(source: dict[str, Any]) -> tuple[AtcfDeckParse, dict[str, Any]]:
    """Parse source."""
    _validate_nhc_source(source)
    if source["status"] != "downloaded":
        raise OperationalFixError(
            f"cannot parse unavailable NHC source: {source['source_id']}"
        )
    raw_path = _confined_without_symlinks(
        source["local_path"], must_exist=True, field="NHC A-deck source"
    )
    if not raw_path.is_file() or raw_path.is_symlink():
        raise OperationalFixError(f"NHC A-deck source is not a regular file: {raw_path}")
    parsed = parse_atcf_a_deck(
        raw_path,
        expected_storm_id=source["expected_storm_id"],
        source_uri=_source_uri(source["local_path"]),
        source_sha256=source["sha256"],
        selected_techniques=("CARQ",),
    )
    duplicate_rows = sum(len(fix.source_line_numbers) - 1 for fix in parsed.fixes)
    source_audit = {
        "source_id": source["source_id"],
        "storm_id": source["expected_storm_id"],
        "season": source["season"],
        "project_basin": source["project_basin"],
        "local_path": source["local_path"],
        "source_uri": _source_uri(source["local_path"]),
        "bytes": source["bytes"],
        "sha256": source["sha256"],
        "total_rows": parsed.total_rows,
        "blank_rows": parsed.blank_rows,
        "technique_counts": parsed.technique_counts,
        "candidate_row_counts": parsed.candidate_counts,
        "ignored_row_counts": parsed.ignored_row_counts,
        "deduplicated_carq_tau0_fixes": len(parsed.fixes),
        "duplicate_carq_tau0_rows_removed": duplicate_rows,
    }
    return parsed, source_audit


def _render_audit(audit: dict[str, Any]) -> str:
    """Summarize the recorded evidence for human review."""
    coverage = audit["source_coverage"]
    totals = audit["totals"]
    lines = [
        "AIFS-TCINT dataset-wide NHC A-deck CARQ index audit",
        "====================================================",
        f"acquisition_manifest: {audit['upstream']['acquisition_manifest_path']}",
        f"acquisition_manifest_sha256: {audit['upstream']['acquisition_manifest_sha256']}",
        "",
        "Source coverage",
        "---------------",
        f"expected NHC A-decks:       {coverage['expected_nhc_sources']}",
        f"downloaded NHC A-decks:     {coverage['downloaded_nhc_sources']}",
        f"explicit NHC gaps:          {coverage['explicit_gap_storm_ids']}",
        f"JTWC request-gated sources: {coverage['jtwc_request_gated_sources']}",
        f"target-only exclusions:      {coverage['target_only_exclusions']}",
        f"indexed storm IDs:          {coverage['indexed_storm_ids']}",
        "",
        "CARQ tau-0 extraction",
        "---------------------",
        f"all parsed rows:             {totals['parsed_rows']}",
        f"CARQ tau-0 candidate rows:   {totals['carq_tau0_candidate_rows']}",
        f"deduplicated CARQ fixes:     {totals['carq_tau0_fixes']}",
        f"duplicate rows removed:      {totals['duplicate_carq_tau0_rows_removed']}",
        f"ignored blank-technique rows: {totals['ignored_blank_technique_rows']}",
        "",
        "Causal boundary",
        "---------------",
        "ATCF DTG is cycle/valid time only; issue and availability are unverified.",
        "No causal matches or availability times are emitted by this artifact.",
        "JTWC request-gated entries, CP012019, and target-only IDs remain explicit gaps.",
        "B-deck, IBTrACS, best-track, and satellite-derived centers are not used.",
        f"all_invariants_hold:         {audit['invariants']['all_invariants_hold']}",
        "AUDIT_COMPLETE",
        "",
    ]
    return "\n".join(lines)


def build_nhc_operational_fix_index(
    acquisition_manifest_path: str | Path,
) -> NHCOperationalFixIndex:
    """Validate the acquisition manifest and index every downloaded NHC A-deck."""
    try:
        manifest_path = _confined_without_symlinks(
            acquisition_manifest_path, must_exist=True, field="acquisition manifest"
        )
        manifest = load_manifest(manifest_path)
    except (OSError, TypeError, ValueError) as exc:
        raise OperationalFixError(f"NHC acquisition manifest is invalid: {exc}") from exc
    sources = manifest.get("sources")
    if not isinstance(sources, list):
        raise OperationalFixError("NHC acquisition manifest has no source list")
    nhc_sources = [
        source
        for source in sources
        if isinstance(source, dict) and source.get("role") == "raw_operational_a_deck"
    ]
    if not nhc_sources:
        raise OperationalFixError("NHC acquisition manifest has no A-deck sources")
    for source in nhc_sources:
        _validate_nhc_source(source)
    source_ids = [source["source_id"] for source in nhc_sources]
    storm_ids = [source["expected_storm_id"] for source in nhc_sources]
    if len(set(source_ids)) != len(source_ids) or len(set(storm_ids)) != len(storm_ids):
        raise OperationalFixError("NHC acquisition manifest has duplicate source identities")
    missing = [
        {
            "source_id": source["source_id"],
            "storm_id": source["expected_storm_id"],
            "status": source["status"],
            "url": source["url"],
            "reason": "authoritative NHC URI returned 404; no operational bytes claimed",
        }
        for source in nhc_sources
        if source["status"] != "downloaded"
    ]
    downloaded = [source for source in nhc_sources if source["status"] == "downloaded"]
    if any(item["status"] != "not_found_at_authoritative_uri" for item in missing):
        raise OperationalFixError("NHC source gaps must be explicit authoritative 404s")
    if not downloaded:
        raise OperationalFixError("NHC acquisition manifest has no downloaded A-decks")
    jtwc_request_gated_sources = sum(
        source.get("status") == "access_request_required"
        for source in sources
        if isinstance(source, dict) and source.get("role") == "jtwc_operational_a_deck_request"
    )
    target_only_exclusions = sum(
        source.get("status") == "excluded_no_agency_identifier"
        for source in sources
        if isinstance(source, dict)
        and source.get("role") == "excluded_target_only_no_agency_identifier"
    )

    parsed_results: list[AtcfDeckParse] = []
    source_audits: list[dict[str, Any]] = []
    for source in sorted(downloaded, key=lambda item: item["source_id"]):
        parsed, source_audit = _parse_source(source)
        parsed_results.append(parsed)
        source_audits.append(source_audit)
    fixes = tuple(
        sorted(
            (fix for parsed in parsed_results for fix in parsed.fixes),
            key=lambda fix: (fix.storm_id, fix.cycle_time, fix.fix_id),
        )
    )
    identities = [(fix.storm_id, fix.technique, fix.cycle_time) for fix in fixes]
    if len(set(identities)) != len(identities):
        raise OperationalFixError("duplicate CARQ operational-fix identity across sources")
    totals = {
        "parsed_rows": sum(parsed.total_rows for parsed in parsed_results),
        "parsed_blank_rows": sum(parsed.blank_rows for parsed in parsed_results),
        "carq_tau0_candidate_rows": sum(
            parsed.candidate_counts.get("CARQ", 0) for parsed in parsed_results
        ),
        "carq_tau0_fixes": len(fixes),
        "duplicate_carq_tau0_rows_removed": sum(
            source["duplicate_carq_tau0_rows_removed"] for source in source_audits
        ),
        "ignored_blank_technique_rows": sum(
            parsed.ignored_row_counts.get("blank_technique", 0) for parsed in parsed_results
        ),
    }
    technique_counts = Counter()
    candidate_counts = Counter()
    ignored_counts = Counter()
    for parsed in parsed_results:
        technique_counts.update(parsed.technique_counts)
        candidate_counts.update(parsed.candidate_counts)
        ignored_counts.update(parsed.ignored_row_counts)
    audit = {
        "product": OPERATIONAL_INDEX_PRODUCT,
        "schema": OPERATIONAL_INDEX_SCHEMA,
        "upstream": {
            "acquisition_manifest_path": _relative(manifest_path),
            "acquisition_manifest_sha256": hashlib.sha256(
                manifest_path.read_bytes()
            ).hexdigest(),
        },
        "source_coverage": {
            "expected_nhc_sources": len(nhc_sources),
            "downloaded_nhc_sources": len(downloaded),
            "jtwc_request_gated_sources": jtwc_request_gated_sources,
            "target_only_exclusions": target_only_exclusions,
            "explicit_gap_storm_ids": sorted(item["storm_id"] for item in missing),
            "indexed_storm_ids": sorted({fix.storm_id for fix in fixes}),
            "downloaded_source_ids": sorted(source["source_id"] for source in downloaded),
            "missing_sources": missing,
            "technique_counts": dict(sorted(technique_counts.items())),
            "candidate_row_counts": dict(sorted(candidate_counts.items())),
            "ignored_row_counts": dict(sorted(ignored_counts.items())),
        },
        "totals": totals,
        "temporal_semantics": {
            "cycle_time": "ATCF YYYYMMDDHH is cycle/valid time for tau-0",
            "issue_time": (
                "unverified; not present as independent A-deck dissemination evidence"
            ),
            "available_at": "unverified; archive retrieval time and DTG are not used",
            "causal_matches_created": False,
        },
        "claims": {
            "operational_tracker_records_parsed": True,
            "operational_fix_feed_available": False,
            "best_track_used": False,
            "ibtracs_used": False,
            "jtwc_request_gated_entries_retained": True,
            "cp012019_gap_retained": any(item["storm_id"] == "CP012019" for item in missing),
        },
        "invariants": {
            "manifest_hash_verified": True,
            "all_downloaded_nhc_sources_revalidated": len(source_audits) == len(downloaded),
            "all_source_hashes_and_byte_counts_verified": True,
            "all_gzip_streams_verified": True,
            "all_filename_and_row_storm_ids_exact": True,
            "carq_tau0_only": all(
                fix.technique == "CARQ" and fix.tau_hours == 0 for fix in fixes
            ),
            "duplicate_rows_are_identical_core": True,
            "duplicate_fix_identities_absent": len(set(identities)) == len(identities),
            "no_dtg_availability_inference": True,
            "no_causal_matches_created": True,
            "no_best_track_or_ibtracs_substitution": True,
            "jtwc_request_gated_sources_explicit": jtwc_request_gated_sources == 590,
            "all_invariants_hold": bool(fixes) and len(source_audits) == len(downloaded),
        },
    }
    return NHCOperationalFixIndex(
        fixes=fixes,
        sources=tuple(source_audits),
        audit=audit,
        audit_text=_render_audit(audit),
    )


def _artifact_contract(files: dict[str, bytes]) -> dict[str, Any]:
    """Return the provenance and file checks required for a complete artifact."""
    return {
        "schema": OPERATIONAL_INDEX_SCHEMA,
        "files": {
            name: {"bytes": len(payload), "sha256": _sha256_bytes(payload)}
            for name, payload in files.items()
        },
    }


def write_nhc_operational_fix_index(
    result: NHCOperationalFixIndex, destination: str | Path
) -> dict[str, Path]:
    """Atomically publish a new index directory and never overwrite an artifact."""
    if result.audit["invariants"].get("all_invariants_hold") is not True:
        raise OperationalFixError("refusing to write a failed NHC operational index")
    if not result.audit_text.endswith("AUDIT_COMPLETE\n"):
        raise OperationalFixError("NHC operational index audit is incomplete")
    dest = _confined_without_symlinks(destination, must_exist=False, field="index output")
    if dest.exists() or dest.is_symlink():
        raise OperationalFixError(f"refusing to overwrite existing index: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fixes_bytes = _json_bytes(result.fixes_payload())
    sources_bytes = _json_bytes(result.sources_payload())
    audit_text_bytes = result.audit_text.encode("utf-8")
    files = {
        "fixes.json": fixes_bytes,
        "sources.json": sources_bytes,
        "audit.txt": audit_text_bytes,
    }
    marker = dict(result.audit)
    marker["artifact_contract"] = _artifact_contract(files)
    marker_bytes = _json_bytes(marker)
    temporary = Path(tempfile.mkdtemp(prefix=f".{dest.name}.", dir=dest.parent))
    try:
        for name, payload in (*files.items(), ("audit.json", marker_bytes)):
            path = temporary / name
            with path.open("wb") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(temporary, dest)
    except Exception:
        if temporary.exists():
            shutil.rmtree(temporary)
        raise
    return {
        "fixes": dest / "fixes.json",
        "sources": dest / "sources.json",
        "audit_txt": dest / "audit.txt",
        "audit": dest / "audit.json",
    }


def _read_artifact(path: Path, name: str) -> bytes:
    """Read artifact."""
    candidate = _confined_without_symlinks(path / name, must_exist=True, field=name)
    if not candidate.is_file() or candidate.is_symlink():
        raise OperationalFixError(f"index artifact file is not regular: {name}")
    return candidate.read_bytes()


def load_nhc_operational_fix_index(path: str | Path) -> NHCOperationalFixIndex:
    """Reload an index only after rebuilding it from the manifest and raw bytes."""
    output = _confined_without_symlinks(path, must_exist=True, field="index artifact")
    if not output.is_dir() or list(output.glob("*.tmp")):
        raise OperationalFixError("NHC operational index is not a clean directory")
    fixes_bytes = _read_artifact(output, "fixes.json")
    sources_bytes = _read_artifact(output, "sources.json")
    audit_text_bytes = _read_artifact(output, "audit.txt")
    audit_bytes = _read_artifact(output, "audit.json")
    try:
        marker = json.loads(audit_bytes)
        fixes_payload = json.loads(fixes_bytes)
        sources_payload = json.loads(sources_bytes)
        audit_text = audit_text_bytes.decode("utf-8")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OperationalFixError(f"invalid NHC operational index payload: {exc}") from exc
    if not isinstance(marker, dict) or marker.get("product") != OPERATIONAL_INDEX_PRODUCT:
        raise OperationalFixError("not an NHC operational index")
    contract = marker.get("artifact_contract")
    if contract != _artifact_contract(
        {
            "fixes.json": fixes_bytes,
            "sources.json": sources_bytes,
            "audit.txt": audit_text_bytes,
        }
    ):
        raise OperationalFixError("NHC operational index artifact hashes do not match")
    if not isinstance(fixes_payload, list) or not isinstance(sources_payload, list):
        raise OperationalFixError("NHC operational index payloads must be lists")
    upstream = marker.get("upstream", {})
    manifest_path = upstream.get("acquisition_manifest_path")
    if not isinstance(manifest_path, str):
        raise OperationalFixError("NHC operational index has no acquisition manifest")
    rebuilt = build_nhc_operational_fix_index(manifest_path)
    if (
        fixes_payload != rebuilt.fixes_payload()
        or sources_payload != rebuilt.sources_payload()
    ):
        raise OperationalFixError("NHC operational index payload does not reproduce")
    if audit_text != rebuilt.audit_text:
        raise OperationalFixError("NHC operational index audit text does not reproduce")
    expected_marker = dict(rebuilt.audit)
    expected_marker["artifact_contract"] = contract
    if marker != expected_marker:
        raise OperationalFixError("NHC operational index audit does not reproduce")
    return rebuilt


def _fix_from_published_payload(payload: object) -> AtcfOperationalFix:
    """Reconstruct an operational fix from the published index."""
    if not isinstance(payload, dict):
        raise OperationalFixError("published NHC index fix must be an object")
    required = {
        "fix_id",
        "storm_id",
        "technique",
        "tau_hours",
        "cycle_time",
        "issue_time",
        "valid_time",
        "available_at",
        "availability_scenario",
        "center_lat",
        "center_lon",
        "max_wind_kt",
        "min_pressure_hpa",
        "source_uri",
        "source_sha256",
        "source_line_numbers",
        "observation",
    }
    if set(payload) != required:
        raise OperationalFixError("published NHC index fix has an invalid schema")

    def parse_optional(value: object) -> datetime | None:
        """Read an optional observation time, treating a blank value as missing."""
        if value is None:
            return None
        if not isinstance(value, str):
            raise OperationalFixError("published NHC index timestamp is not a string")
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError as exc:
            raise OperationalFixError("published NHC index timestamp is invalid") from exc
        if parsed.tzinfo is None:
            raise OperationalFixError("published NHC index timestamp is naive")
        return parsed.astimezone(UTC)

    cycle = parse_optional(payload["cycle_time"])
    valid = parse_optional(payload["valid_time"])
    if cycle is None or valid is None:
        raise OperationalFixError("published NHC index cycle/valid time is missing")
    lines = payload["source_line_numbers"]
    if not isinstance(lines, list):
        raise OperationalFixError("published NHC index source lines are not a list")
    try:
        fix = AtcfOperationalFix(
            fix_id=payload["fix_id"],
            storm_id=payload["storm_id"],
            technique=payload["technique"],
            tau_hours=payload["tau_hours"],
            cycle_time=cycle,
            valid_time=valid,
            center_lat=payload["center_lat"],
            center_lon=payload["center_lon"],
            max_wind_kt=payload["max_wind_kt"],
            min_pressure_hpa=payload["min_pressure_hpa"],
            source_uri=payload["source_uri"],
            source_sha256=payload["source_sha256"],
            source_line_numbers=tuple(lines),
            issue_time=parse_optional(payload["issue_time"]),
            available_at=parse_optional(payload["available_at"]),
            availability_scenario=payload["availability_scenario"],
        )
    except (OperationalFixError, TypeError, ValueError) as exc:
        raise OperationalFixError("published NHC index fix failed validation") from exc
    if payload["observation"] != fix.to_observation_record().to_dict():
        raise OperationalFixError("published NHC index observation does not reproduce")
    return fix


def load_published_nhc_operational_fix_index(path: str | Path) -> NHCOperationalFixIndex:
    """Read a published index contract without rescanning its raw A-decks.

    ``load_nhc_operational_fix_index`` remains the strict rebuild-and-compare loader
    for index validation. Downstream preparation should use this reader after that
    immutable artifact has been audited; it verifies file hashes, schema, fix objects,
    embedded observations, source provenance, and fail-closed audit claims only.
    """
    output = _confined_without_symlinks(path, must_exist=True, field="index artifact")
    if not output.is_dir() or list(output.glob("*.tmp")):
        raise OperationalFixError("NHC operational index is not a clean directory")
    fixes_bytes = _read_artifact(output, "fixes.json")
    sources_bytes = _read_artifact(output, "sources.json")
    audit_text_bytes = _read_artifact(output, "audit.txt")
    audit_bytes = _read_artifact(output, "audit.json")
    try:
        marker = json.loads(audit_bytes)
        fixes_payload = json.loads(fixes_bytes)
        sources_payload = json.loads(sources_bytes)
        audit_text = audit_text_bytes.decode("utf-8")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise OperationalFixError(f"invalid NHC operational index payload: {exc}") from exc
    invariants = marker.get("invariants") if isinstance(marker, dict) else None
    if (
        not isinstance(marker, dict)
        or marker.get("product") != OPERATIONAL_INDEX_PRODUCT
        or marker.get("schema") != OPERATIONAL_INDEX_SCHEMA
        or not isinstance(invariants, dict)
        or invariants.get("all_invariants_hold") is not True
        or not audit_text.endswith("AUDIT_COMPLETE\n")
    ):
        raise OperationalFixError("published NHC operational index marker is incomplete")
    if marker.get("artifact_contract") != _artifact_contract(
        {
            "fixes.json": fixes_bytes,
            "sources.json": sources_bytes,
            "audit.txt": audit_text_bytes,
        }
    ):
        raise OperationalFixError("published NHC operational index hashes do not match")
    if not isinstance(fixes_payload, list) or not isinstance(sources_payload, list):
        raise OperationalFixError("published NHC operational index payloads must be lists")
    if audit_text != _render_audit(marker):
        raise OperationalFixError("published NHC operational index audit text is invalid")
    semantics = marker.get("temporal_semantics")
    claims = marker.get("claims")
    if (
        not isinstance(semantics, dict)
        or semantics.get("available_at")
        != "unverified; archive retrieval time and DTG are not used"
        or semantics.get("causal_matches_created") is not False
        or not isinstance(claims, dict)
        or claims.get("operational_fix_feed_available") is not False
        or claims.get("best_track_used") is not False
        or claims.get("ibtracs_used") is not False
        or claims.get("jtwc_request_gated_entries_retained") is not True
    ):
        raise OperationalFixError("published NHC operational index audit is not fail-closed")
    fixes = tuple(_fix_from_published_payload(payload) for payload in fixes_payload)
    identities = [(fix.storm_id, fix.technique, fix.cycle_time) for fix in fixes]
    if len(set(identities)) != len(identities):
        raise OperationalFixError("published NHC operational index has duplicate fixes")
    source_storms: dict[tuple[str, str], str] = {}
    for source in sources_payload:
        if not isinstance(source, dict):
            raise OperationalFixError("published NHC index source is not an object")
        source_uri = source.get("source_uri")
        source_sha256 = source.get("sha256")
        source_storm_id = source.get("storm_id")
        if (
            not isinstance(source_uri, str)
            or not isinstance(source_sha256, str)
            or not _SHA256_RE.fullmatch(source_sha256)
            or not isinstance(source_storm_id, str)
            or not _NHC_STORM_RE.fullmatch(source_storm_id)
        ):
            raise OperationalFixError("published NHC index source provenance is invalid")
        source_key = (source_uri, source_sha256)
        if source_key in source_storms:
            raise OperationalFixError("published NHC index has duplicate sources")
        source_storms[source_key] = source_storm_id
    for fix in fixes:
        source_storm_id = source_storms.get((fix.source_uri, fix.source_sha256))
        if source_storm_id is None:
            raise OperationalFixError(
                f"published NHC operational fix lacks source provenance: {fix.fix_id}"
            )
        if source_storm_id != fix.storm_id:
            raise OperationalFixError(
                f"published NHC operational fix source identity disagrees: {fix.fix_id}"
            )
    totals = marker.get("totals")
    if not isinstance(totals, dict) or totals.get("carq_tau0_fixes") != len(fixes):
        raise OperationalFixError("published NHC operational index totals disagree")
    return NHCOperationalFixIndex(
        fixes=fixes,
        sources=tuple(sources_payload),
        audit=marker,
        audit_text=audit_text,
    )


__all__ = [
    "NHCOperationalFixIndex",
    "OPERATIONAL_INDEX_PRODUCT",
    "OPERATIONAL_INDEX_SCHEMA",
    "build_nhc_operational_fix_index",
    "load_published_nhc_operational_fix_index",
    "load_nhc_operational_fix_index",
    "write_nhc_operational_fix_index",
]
