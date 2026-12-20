"""Adversarial tests for the fail-closed NHC replay-preparation bridge."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pytest

from aifs_tcint.data.preprocessing_bridge import load_completed_splits
from aifs_tcint.fixes.operational_fixes import AtcfOperationalFix, OperationalFixError
from aifs_tcint.fixes.operational_index import (
    NHCOperationalFixIndex,
    load_published_nhc_operational_fix_index,
)
from aifs_tcint.fixes.operational_replay import (
    OperationalReplayError,
    build_operational_fix_replay_preparation,
    load_operational_fix_replay_preparation,
    write_operational_fix_replay_preparation,
)

INDEX_DIR = Path("outputs/operational-fixes/nhc-index-v2")
REPLAY_DIR = Path("outputs/operational-fixes/20260809T032527907382Z/replay-preparation")
SPLITS_DIR = Path("outputs/splits/20260808T165232Z")
HASH = "a" * 64
pytestmark = pytest.mark.skipif(
    not INDEX_DIR.is_dir(),
    reason="requires the archived NHC index and storm splits",
)


def _fix(
    *,
    storm_id: str = "AL172017",
    cycle_hour: int = 0,
    available_at: datetime | None = None,
    availability_scenario: str = "unverified",
) -> AtcfOperationalFix:
    """Prepare the fix fixture."""
    cycle = datetime(2017, 10, 14, cycle_hour, tzinfo=UTC)
    return AtcfOperationalFix(
        fix_id=f"nhc-atcf-{storm_id}-{cycle:%Y%m%d%H}-CARQ-tau+00",
        storm_id=storm_id,
        technique="CARQ",
        tau_hours=0,
        cycle_time=cycle,
        valid_time=cycle,
        center_lat=51.0,
        center_lon=-8.0,
        max_wind_kt=75,
        min_pressure_hpa=970,
        source_uri=f"operational-fixes/raw/nhc/{cycle.year}/a{storm_id.lower()}.dat.gz",
        source_sha256=HASH,
        source_line_numbers=(12,),
        available_at=available_at,
        availability_scenario=availability_scenario,
    )


def _index(fixes: tuple[AtcfOperationalFix, ...]) -> NHCOperationalFixIndex:
    """Prepare the index fixture."""
    return NHCOperationalFixIndex(
        fixes=fixes,
        sources=(),
        audit={
            "upstream": {"acquisition_manifest_sha256": HASH},
            "source_coverage": {
                "jtwc_request_gated_sources": 590,
                "target_only_exclusions": 80,
            },
            "temporal_semantics": {
                "causal_matches_created": False,
                "available_at": "unverified; archive retrieval time and DTG are not used",
            },
            "claims": {
                "best_track_used": False,
                "ibtracs_used": False,
                "jtwc_request_gated_entries_retained": True,
            },
            "invariants": {
                "no_dtg_availability_inference": True,
                "no_causal_matches_created": True,
                "all_invariants_hold": True,
            },
        },
        audit_text="",
    )


def _build(fixes: tuple[AtcfOperationalFix, ...]):
    """Prepare the build fixture."""
    return build_operational_fix_replay_preparation(
        _index(fixes),
        load_completed_splits(SPLITS_DIR),
        index_artifact=INDEX_DIR,
    )


def _reseal_index_contract(directory: Path) -> None:
    """Reseal index contract for the test case."""
    marker_path = directory / "audit.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    for name in ("fixes.json", "sources.json", "audit.txt"):
        content = (directory / name).read_bytes()
        marker["artifact_contract"]["files"][name] = {
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    marker_path.write_text(
        json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _reseal_replay_contract(directory: Path) -> None:
    """Reseal replay contract for the test case."""
    marker_path = directory / "audit.json"
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    for name in ("events.json", "audit.txt"):
        content = (directory / name).read_bytes()
        marker["artifact_contract"]["files"][name] = {
            "bytes": len(content),
            "sha256": hashlib.sha256(content).hexdigest(),
        }
    marker_path.write_text(
        json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def test_published_index_reader_uses_artifact_contract_without_raw_rescan():
    """Check published index reader uses artifact contract without raw rescan."""
    index = load_published_nhc_operational_fix_index(INDEX_DIR)
    assert len(index.fixes) == 11645
    assert index.audit["invariants"]["all_invariants_hold"] is True
    assert index.audit["temporal_semantics"]["causal_matches_created"] is False
    assert all(fix.available_at is None for fix in index.fixes)


def test_published_index_rejects_resealed_source_identity_tampering(confined_tmp):
    """Check published index rejects resealed source identity tampering."""
    directory = confined_tmp / "index"
    shutil.copytree(INDEX_DIR, directory)
    fixes = json.loads((directory / "fixes.json").read_text(encoding="utf-8"))
    sources = json.loads((directory / "sources.json").read_text(encoding="utf-8"))
    first_fix = fixes[0]
    source = next(
        item
        for item in sources
        if item["source_uri"] == first_fix["source_uri"]
        and item["sha256"] == first_fix["source_sha256"]
    )
    source["storm_id"] = "AL012017" if first_fix["storm_id"] != "AL012017" else "EP012017"
    (directory / "sources.json").write_text(
        json.dumps(sources, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _reseal_index_contract(directory)
    with pytest.raises(OperationalFixError, match="source identity"):
        load_published_nhc_operational_fix_index(directory)


def test_published_index_rejects_resealed_audit_text_tampering(confined_tmp):
    """Check published index rejects resealed audit text tampering."""
    directory = confined_tmp / "index"
    shutil.copytree(INDEX_DIR, directory)
    audit_path = directory / "audit.txt"
    audit_path.write_text(
        audit_path.read_text(encoding="utf-8").replace(
            "No causal matches or availability times are emitted by this artifact.",
            "Tampered audit claim.",
        ),
        encoding="utf-8",
    )
    _reseal_index_contract(directory)
    with pytest.raises(OperationalFixError, match="audit text"):
        load_published_nhc_operational_fix_index(directory)


def test_published_replay_reconciles_with_index_and_splits():
    """Check published replay reconciles with index and splits."""
    loaded = load_operational_fix_replay_preparation(REPLAY_DIR)
    assert len(loaded["events"]) == 11645
    assert loaded["audit"]["all_invariants_hold"] is True


def test_real_split_membership_and_unverified_boundary_are_retained(confined_tmp):
    """Check real split membership and unverified boundary are retained."""
    result = _build((_fix(),))
    event = result.events[0]
    assert event["split_memberships"]
    assert event["available_at"] is None
    assert event["issue_time"] is None
    assert event["causal_eligible"] is False
    assert event["episode_center_eligible"] is False
    assert event["crop_input_eligible"] is False
    assert event["model_input_eligible"] is False
    assert event["causal_boundary"]["atcf_dtg_is_cycle_or_valid_only"] is True
    assert result.audit["totals"]["causal_events_emitted"] == 0
    assert (
        result.audit["exclusions"]["by_reason"]["no_independent_issue_or_receipt_evidence"]
        == 1
    )

    paths = write_operational_fix_replay_preparation(result, confined_tmp / "feed")
    assert paths["events"].read_text(encoding="utf-8").endswith("\n")
    assert paths["audit_txt"].read_text(encoding="utf-8").endswith("AUDIT_COMPLETE\n")
    assert not list(paths["audit"].parent.glob("*.tmp"))


def test_duplicate_index_identity_is_rejected():
    """Check duplicate index identity is rejected."""
    fix = _fix()
    with pytest.raises(OperationalReplayError, match="duplicate fix IDs"):
        _build((fix, fix))


def test_index_with_availability_evidence_cannot_be_promoted_here():
    """Check index with availability evidence cannot be promoted here."""
    fix = _fix(
        available_at=datetime(2017, 10, 14, 1, tzinfo=UTC),
        availability_scenario="independent_receipt",
    )
    with pytest.raises(OperationalReplayError, match="issue/availability evidence"):
        _build((fix,))


def test_existing_destination_is_never_overwritten(confined_tmp):
    """Check existing destination is never overwritten."""
    result = _build((_fix(),))
    destination = confined_tmp / "feed"
    write_operational_fix_replay_preparation(result, destination)
    with pytest.raises(OperationalReplayError, match="overwrite"):
        write_operational_fix_replay_preparation(result, destination)


def test_tampered_event_fails_contract_even_without_rebuilding_index(confined_tmp):
    """Check tampered event fails contract even without rebuilding index."""
    result = _build((_fix(),))
    paths = write_operational_fix_replay_preparation(result, confined_tmp / "feed")
    payload = (
        paths["events"]
        .read_text(encoding="utf-8")
        .replace('"model_input_eligible": false', '"model_input_eligible": true')
    )
    paths["events"].write_text(payload, encoding="utf-8")
    with pytest.raises(OperationalReplayError, match="integrity check"):
        load_operational_fix_replay_preparation(paths["audit"].parent)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("episode_center_eligible", True),
        ("crop_input_eligible", True),
        ("availability_status", "verified"),
    ],
)
def test_resealed_event_tampering_cannot_bypass_replay_boundary(confined_tmp, field, value):
    """Check resealed event tampering cannot bypass replay boundary."""
    result = _build((_fix(),))
    paths = write_operational_fix_replay_preparation(result, confined_tmp / "feed")
    events = json.loads(paths["events"].read_text(encoding="utf-8"))
    events[0][field] = value
    paths["events"].write_text(
        json.dumps(events, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _reseal_replay_contract(paths["audit"].parent)
    with pytest.raises(OperationalReplayError, match="boundary|schema"):
        load_operational_fix_replay_preparation(paths["audit"].parent)
