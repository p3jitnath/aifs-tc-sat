"""Tests for strict ATCF operational-center ingestion and causal matching."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import aifs_tcint.fixes.operational_fixes as operational_fixes
from aifs_tcint.evaluation.temporal_audit import load_verified_observations
from aifs_tcint.fixes.operational_fixes import (
    OperationalFixError,
    build_operational_fix_evidence,
    load_acquisition_manifest,
    load_operational_fix_evidence,
    parse_atcf_a_deck,
    write_operational_fix_evidence,
)
from aifs_tcint.observations.centering import candidate_from_observation_record, select_center
from aifs_tcint.paths import workspace_root

RAW_DECK = workspace_root() / "data/operational-fixes/raw/nhc/2023/aep082023.dat.gz"
ACQUISITION_MANIFEST = workspace_root() / "data/operational-fixes/acquisition_manifest.json"
TEMPORAL_AUDIT = workspace_root() / "outputs/temporal-audits/20260808T234956412513Z"


def _atcf_line(
    dtg: str,
    *,
    technique: str = "CARQ",
    tau: int = 0,
    lat: str = "120N",
    lon: str = "1500W",
    vmax: str = "40",
    mslp: str = "1000",
    radius: str = "34",
) -> str:
    """Prepare the ATCF line fixture."""
    fields = [
        "EP",
        "08",
        dtg,
        "01",
        technique,
        str(tau),
        lat,
        lon,
        vmax,
        mslp,
        "TS",
        radius,
        "AAA",
        "0",
        "0",
        "0",
        "0",
    ]
    return ", ".join(fields) + "\n"


def _write_deck(path: Path, *lines: str) -> tuple[str, str]:
    """Write deck for the test case."""
    path.write_text("".join(lines), encoding="ascii")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path.relative_to(workspace_root()).as_posix(), digest


def test_parse_deduplicates_radius_rows_and_keeps_atcf_core(confined_tmp):
    """Check parse deduplicates radius rows and keeps ATCF core."""
    path = confined_tmp / "aep082023.dat"
    source_uri, digest = _write_deck(
        path,
        _atcf_line("2023081712", radius="34"),
        _atcf_line("2023081712", radius="50"),
        _atcf_line("2023081712", radius="64"),
        _atcf_line("2023081712", technique="OFCL", mslp="0"),
        _atcf_line("2023081712", tau=6),
    )

    parsed = parse_atcf_a_deck(
        path,
        expected_storm_id="EP082023",
        source_uri=source_uri,
        source_sha256=digest,
    )

    assert parsed.total_rows == 5
    assert parsed.candidate_counts == {"CARQ": 3, "OFCL": 1}
    assert len(parsed.fixes) == 2
    carq = next(fix for fix in parsed.fixes if fix.technique == "CARQ")
    assert carq.center_lat == 12.0
    assert carq.center_lon == -150.0
    assert carq.source_line_numbers == (1, 2, 3)
    assert carq.to_observation_record().center_source == "operational_fix"


def test_parser_rejects_filename_identifier_mismatch(confined_tmp):
    """Check parser rejects filename identifier mismatch."""
    path = confined_tmp / "aep082023.dat"
    source_uri, digest = _write_deck(path, _atcf_line("2023081712"))
    with pytest.raises(OperationalFixError, match="does not match"):
        parse_atcf_a_deck(
            path,
            expected_storm_id="AL012023",
            source_uri=source_uri,
            source_sha256=digest,
        )


def test_parser_rejects_bdeck_and_conflicting_duplicate_core(confined_tmp):
    """Check parser rejects bdeck and conflicting duplicate core."""
    bdeck = confined_tmp / "bep082023.dat"
    source_uri, digest = _write_deck(bdeck, _atcf_line("2023081712"))
    with pytest.raises(OperationalFixError, match="filename"):
        parse_atcf_a_deck(
            bdeck,
            expected_storm_id="EP082023",
            source_uri=source_uri,
            source_sha256=digest,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    [("vmax", "9999"), ("mslp", "1101")],
)
def test_parser_rejects_out_of_range_selected_intensity(field, value, confined_tmp):
    """Check parser rejects out of range selected intensity."""
    path = confined_tmp / "aep082023.dat"
    kwargs = {field: value}
    source_uri, digest = _write_deck(path, _atcf_line("2023081712", **kwargs))
    with pytest.raises(OperationalFixError, match="out of range"):
        parse_atcf_a_deck(
            path,
            expected_storm_id="EP082023",
            source_uri=source_uri,
            source_sha256=digest,
            selected_techniques=("CARQ",),
        )


def test_parser_rejects_dtg_season_mismatch(confined_tmp):
    """Check parser rejects dtg season mismatch."""
    path = confined_tmp / "aep082023.dat"
    source_uri, digest = _write_deck(path, _atcf_line("2022081712"))
    with pytest.raises(OperationalFixError, match="season mismatch"):
        parse_atcf_a_deck(
            path,
            expected_storm_id="EP082023",
            source_uri=source_uri,
            source_sha256=digest,
            selected_techniques=("CARQ",),
        )

    conflicting = confined_tmp / "aep082023.dat"
    source_uri, digest = _write_deck(
        conflicting,
        _atcf_line("2023081712", lat="120N"),
        _atcf_line("2023081712", lat="130N"),
    )
    with pytest.raises(OperationalFixError, match="conflicting"):
        parse_atcf_a_deck(
            conflicting,
            expected_storm_id="EP082023",
            source_uri=source_uri,
            source_sha256=digest,
        )


requires_decks = pytest.mark.skipif(
    not ACQUISITION_MANIFEST.is_file(),
    reason="requires archived A-decks and their acquisition manifest",
)


@requires_decks
def test_acquisition_manifest_requires_immutable_sidecar(confined_tmp):
    """Check acquisition manifest requires immutable sidecar."""
    manifest = confined_tmp / "acquisition_manifest.json"
    manifest.write_text(ACQUISITION_MANIFEST.read_text(encoding="utf-8"), encoding="utf-8")
    with pytest.raises(OperationalFixError, match="sidecar"):
        load_acquisition_manifest(manifest)


@requires_decks
def test_acquisition_manifest_rejects_symlinked_manifest_and_raw_source(confined_tmp):
    """Check acquisition manifest rejects symlinked manifest and raw source."""
    manifest_link = confined_tmp / "acquisition_manifest.json"
    sidecar_link = confined_tmp / "acquisition_manifest.sha256"
    os.symlink(ACQUISITION_MANIFEST, manifest_link)
    os.symlink(ACQUISITION_MANIFEST.with_suffix(".sha256"), sidecar_link)
    with pytest.raises(OperationalFixError, match="symlinks"):
        load_acquisition_manifest(manifest_link)

    deck_link = confined_tmp / "aep082023.dat.gz"
    os.symlink(RAW_DECK, deck_link)
    with pytest.raises(OperationalFixError, match="symlinks"):
        parse_atcf_a_deck(
            deck_link,
            expected_storm_id="EP082023",
            source_uri="operational-fixes/raw/nhc/2023/aep082023.dat.gz",
            source_sha256=hashlib.sha256(RAW_DECK.read_bytes()).hexdigest(),
            selected_techniques=("CARQ",),
        )


@requires_decks
def test_acquisition_manifest_rejects_duplicate_raw_source(confined_tmp):
    """Check acquisition manifest rejects duplicate raw source."""
    payload = json.loads(ACQUISITION_MANIFEST.read_text(encoding="utf-8"))
    duplicate = dict(payload["sources"][0])
    duplicate["source_id"] = "nhc-aep082023-duplicate"
    payload["sources"].append(duplicate)
    manifest = confined_tmp / "acquisition_manifest.json"
    manifest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sidecar = manifest.with_suffix(".sha256")
    sidecar.write_text(
        f"{hashlib.sha256(manifest.read_bytes()).hexdigest()} {manifest.name}\n",
        encoding="ascii",
    )
    with pytest.raises(OperationalFixError, match="repeats local source"):
        load_acquisition_manifest(manifest)


@requires_decks
def test_real_nhc_a_deck_reconciles_four_causal_satellite_observations():
    """Check real NHC a deck reconciles four causal satellite observations."""
    result = build_operational_fix_evidence(ACQUISITION_MANIFEST, TEMPORAL_AUDIT)
    assert len(result.fixes) == 24
    assert result.audit["source_coverage"]["parsed_rows"] == 74367
    assert result.audit["source_coverage"]["candidate_row_counts"] == {
        "CARQ": 72,
        "OFCL": 17,
    }
    assert len(result.matches) == 0
    assert result.audit["excluded_satellite_observations"] == {
        "no_matching_operational_deck": 2,
        "operational_fix_availability_unverified": 4,
    }
    assert result.audit["invariants"]["all_invariants_hold"] is True
    assert result.audit["claims"]["causal_centers_available"] is False
    assert result.audit["claims"]["realtime_dissemination_proven"] is False
    assert all(fix.cycle_time == fix.valid_time for fix in result.fixes)
    assert all(fix.issue_time is None and fix.available_at is None for fix in result.fixes)


@requires_decks
def test_real_fix_adapts_to_causal_center_selection():
    """Check real fix adapts to causal center selection."""
    result = build_operational_fix_evidence(ACQUISITION_MANIFEST, TEMPORAL_AUDIT)
    fix = next(
        fix
        for fix in result.fixes
        if fix.cycle_time.isoformat() == "2023-08-17T06:00:00+00:00"
    )
    assert candidate_from_observation_record(fix.to_observation_record()) is None
    assert select_center([], storm_id="EP082023", as_of=fix.cycle_time) is None


@requires_decks
def test_matching_uses_explicit_observation_availability_not_acquisition_end():
    """Check matching uses explicit observation availability not acquisition end."""
    result = build_operational_fix_evidence(ACQUISITION_MANIFEST, TEMPORAL_AUDIT)
    fix = next(
        fix for fix in result.fixes if fix.cycle_time == datetime(2023, 8, 17, 12, tzinfo=UTC)
    )
    fix = replace(
        fix,
        available_at=fix.cycle_time + timedelta(minutes=1),
        availability_scenario="declared_test_delay",
    )
    observation = next(
        record
        for record in load_verified_observations(TEMPORAL_AUDIT / "verified_observations.json")
        if record.observation_id.startswith("geo-EP082023")
    )
    observation = replace(
        observation,
        available_at=observation.acquisition_end + timedelta(hours=12),
    )
    from aifs_tcint.fixes.operational_fixes import _match_row

    row = _match_row(observation, fix)
    assert row["satellite_available_at"] == observation.available_at.isoformat()
    assert row["fix_available_at"] == fix.available_at.isoformat()


@requires_decks
def test_real_evidence_loader_rebuilds_and_detects_payload_tampering(confined_tmp):
    """Check real evidence loader rebuilds and detects payload tampering."""
    result = build_operational_fix_evidence(
        ACQUISITION_MANIFEST, TEMPORAL_AUDIT, run_id="loader-test"
    )
    evidence_dir = confined_tmp / "evidence"
    write_operational_fix_evidence(result, evidence_dir)
    loaded = load_operational_fix_evidence(evidence_dir)
    assert len(loaded.fixes) == 24
    assert len(loaded.matches) == 0

    copied = confined_tmp / "tampered-evidence"
    shutil.copytree(evidence_dir, copied)
    fixes_path = copied / "fixes.json"
    fixes = json.loads(fixes_path.read_text(encoding="utf-8"))
    fixes[0]["center_lat"] = 99.0
    fixes_path.write_text(json.dumps(fixes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(OperationalFixError, match="hash mismatch"):
        load_operational_fix_evidence(copied)


@requires_decks
def test_loader_rejects_leftover_temporary_file(confined_tmp):
    """Check loader rejects leftover temporary file."""
    result = build_operational_fix_evidence(
        ACQUISITION_MANIFEST, TEMPORAL_AUDIT, run_id="temporary-file-test"
    )
    evidence_dir = confined_tmp / "evidence"
    write_operational_fix_evidence(result, evidence_dir)
    (evidence_dir / "partial.tmp").write_text("partial", encoding="ascii")
    with pytest.raises(OperationalFixError, match="temporary files"):
        load_operational_fix_evidence(evidence_dir)


@requires_decks
def test_loader_rejects_symlinked_evidence_directory(confined_tmp):
    """Check loader rejects symlinked evidence directory."""
    result = build_operational_fix_evidence(
        ACQUISITION_MANIFEST, TEMPORAL_AUDIT, run_id="symlink-evidence-test"
    )
    evidence_dir = confined_tmp / "evidence"
    write_operational_fix_evidence(result, evidence_dir)
    link = confined_tmp / "evidence-link"
    os.symlink(evidence_dir, link)
    with pytest.raises(OperationalFixError, match="symlinks"):
        load_operational_fix_evidence(link)


@requires_decks
def test_writer_cleans_partial_files_when_marker_write_fails(monkeypatch, confined_tmp):
    """Check writer cleans partial files when marker write fails."""
    result = build_operational_fix_evidence(
        ACQUISITION_MANIFEST, TEMPORAL_AUDIT, run_id="atomic-failure-test"
    )
    evidence_dir = confined_tmp / "evidence"
    original_atomic_bytes = operational_fixes._atomic_bytes

    def fail_on_marker(path, payload):
        """Prepare the fail on marker fixture."""
        if path.name == "audit.json":
            raise OSError("injected marker write failure")
        original_atomic_bytes(path, payload)

    monkeypatch.setattr(operational_fixes, "_atomic_bytes", fail_on_marker)
    with pytest.raises(OSError, match="marker write failure"):
        write_operational_fix_evidence(result, evidence_dir)
    assert not any(
        (evidence_dir / name).exists()
        for name in ("fixes.json", "matches.json", "audit.txt", "audit.json")
    )
    assert not list(evidence_dir.glob("*.tmp"))


@requires_decks
def test_loader_rejects_self_consistent_human_audit_tampering(confined_tmp):
    """Check loader rejects self consistent human audit tampering."""
    result = build_operational_fix_evidence(
        ACQUISITION_MANIFEST, TEMPORAL_AUDIT, run_id="audit-tamper-test"
    )
    evidence_dir = confined_tmp / "evidence"
    write_operational_fix_evidence(result, evidence_dir)
    audit_path = evidence_dir / "audit.txt"
    audit = audit_path.read_text(encoding="utf-8").replace(
        "causal matches:           0", "causal matches:           4"
    )
    audit_path.write_text(audit, encoding="utf-8")
    marker_path = evidence_dir / "audit.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    payload = audit.encode("utf-8")
    marker["artifact_contract"]["files"]["audit.txt"] = {
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    marker_path.write_text(
        json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    with pytest.raises(OperationalFixError, match="human audit does not reproduce"):
        load_operational_fix_evidence(evidence_dir)


@requires_decks
def test_operational_evidence_regeneration_is_deterministic():
    """Check operational evidence regeneration is deterministic."""
    first = build_operational_fix_evidence(
        ACQUISITION_MANIFEST, TEMPORAL_AUDIT, run_id="deterministic"
    )
    second = build_operational_fix_evidence(
        ACQUISITION_MANIFEST, TEMPORAL_AUDIT, run_id="deterministic"
    )
    assert first.fixes_payload() == second.fixes_payload()
    assert list(first.matches) == list(second.matches)
    assert first.audit == second.audit
    assert first.audit_text == second.audit_text


@requires_decks
def test_audit_text_describes_selected_techniques():
    """Check audit text describes selected techniques."""
    result = build_operational_fix_evidence(
        ACQUISITION_MANIFEST,
        TEMPORAL_AUDIT,
        selected_techniques=("OFCL",),
        run_id="ofcl-audit",
    )
    assert "selected tau-0 center techniques: OFCL;" in result.audit_text
    assert "OFCL tau-0 is counted but not selected." not in result.audit_text
