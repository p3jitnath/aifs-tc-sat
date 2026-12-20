"""Adversarial tests for independent operational-fix evidence promotion."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from aifs_tcint.fixes.operational_availability import (
    AVAILABILITY_EVIDENCE_PRODUCT,
    AVAILABILITY_EVIDENCE_SCHEMA,
    OperationalAvailabilityError,
    load_operational_fix_availability_evidence,
    load_operational_fix_promotion,
    promote_operational_fixes,
    write_operational_fix_promotion,
)
from aifs_tcint.fixes.operational_replay import load_operational_fix_replay_preparation
from aifs_tcint.paths import workspace_root

REPLAY_DIR = Path("outputs/operational-fixes/20260809T032527907382Z/replay-preparation")


def _claims(present: bool) -> dict[str, bool]:
    """Prepare the claims fixture."""
    return {
        "independent_evidence_contract": True,
        "independent_evidence_present": present,
        "archive_retrieval_time_used_as_availability": False,
        "atcf_dtg_used_as_availability": False,
        "best_track_used": False,
        "ibtracs_used": False,
        "b_deck_used": False,
        "satellite_derived_center_used": False,
        "synthetic_evidence": False,
    }


def _evidence_contract(event: dict, source_path: Path, *, uri: str) -> dict:
    """Prepare the evidence contract fixture."""
    source_bytes = source_path.read_bytes()
    relative = source_path.relative_to(workspace_root()).as_posix()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    return {
        "product": AVAILABILITY_EVIDENCE_PRODUCT,
        "schema": AVAILABILITY_EVIDENCE_SCHEMA,
        "sources": [
            {
                "source_id": "session31-receipt-log",
                "authority": "test-independent-receipt-authority",
                "role": "independent_operational_fix_availability_evidence",
                "uri": uri,
                "local_path": relative,
                "bytes": len(source_bytes),
                "sha256": source_hash,
                "format": "text",
            }
        ],
        "records": [
            {
                "evidence_id": "session31-receipt-0001",
                "source_id": "session31-receipt-log",
                "record_locator": "line:1",
                "evidence_type": "receipt",
                "evidence_time": event["cycle_time"],
                "fix_id": event["fix_id"],
                "storm_id": event["storm_id"],
                "technique": event["technique"],
                "tau_hours": event["tau_hours"],
                "cycle_time": event["cycle_time"],
                "valid_time": event["valid_time"],
                "source_uri": event["source_uri"],
                "source_sha256": event["source_sha256"],
                "source_line_numbers": event["source_line_numbers"],
            }
        ],
        "claims": _claims(True),
    }


def _write_source(confined_tmp: Path) -> Path:
    """Write source for the test case."""
    path = (
        workspace_root() / "data/operational-fixes/availability-evidence" / confined_tmp.name
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("independent receipt record\n", encoding="utf-8")
    return path


requires_replay = pytest.mark.skipif(
    not REPLAY_DIR.is_dir(),
    reason="requires the archived operational replay",
)


@requires_replay
def test_no_evidence_is_a_real_zero_promotion_join():
    """Check no evidence is a real zero promotion join."""
    result = promote_operational_fixes(REPLAY_DIR)
    assert len(result.events) == 11645
    assert result.promoted_events == ()
    assert result.audit["totals"]["evidence_records"] == 0
    assert result.audit["claims"]["causal_operational_fix_feed_available"] is False
    assert result.audit["all_invariants_hold"] is True


@requires_replay
def test_valid_receipt_binds_exact_fix_identity_and_promotes_one(confined_tmp):
    """Check valid receipt binds exact fix identity and promotes one."""
    replay = load_operational_fix_replay_preparation(REPLAY_DIR)
    event = replay["events"][0]
    source = _write_source(confined_tmp)
    try:
        evidence_path = confined_tmp / "evidence.json"
        evidence_path.write_text(
            json.dumps(
                _evidence_contract(event, source, uri="https://evidence.example/receipt.log"),
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        result = promote_operational_fixes(REPLAY_DIR, evidence_path)
        assert len(result.promoted_events) == 1
        promoted = result.promoted_events[0]
        assert promoted["fix_id"] == event["fix_id"]
        assert promoted["availability_scenario"] == "independent_receipt"
        assert promoted["model_input_eligible"] is True
        destination = confined_tmp / "promotion"
        paths = write_operational_fix_promotion(result, destination)
        assert load_operational_fix_promotion(destination)["promoted_events"]
        assert paths["audit"].exists()
    finally:
        source.unlink(missing_ok=True)


def test_archive_retrieval_claim_is_rejected(confined_tmp):
    """Check archive retrieval claim is rejected."""
    path = confined_tmp / "evidence.json"
    payload = {
        "product": AVAILABILITY_EVIDENCE_PRODUCT,
        "schema": AVAILABILITY_EVIDENCE_SCHEMA,
        "sources": [],
        "records": [],
        "claims": _claims(False),
    }
    payload["claims"]["archive_retrieval_time_used_as_availability"] = True
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(OperationalAvailabilityError, match="retrieval|DTG"):
        load_operational_fix_availability_evidence(path)


@requires_replay
def test_mismatched_storm_identity_cannot_promote(confined_tmp):
    """Check mismatched storm identity cannot promote."""
    replay = load_operational_fix_replay_preparation(REPLAY_DIR)
    event = replay["events"][0]
    source = _write_source(confined_tmp)
    try:
        payload = _evidence_contract(event, source, uri="https://evidence.example/receipt.log")
        payload["records"][0]["storm_id"] = "EP012017"
        evidence_path = confined_tmp / "evidence.json"
        evidence_path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(OperationalAvailabilityError, match="identity"):
            promote_operational_fixes(REPLAY_DIR, evidence_path)
    finally:
        source.unlink(missing_ok=True)


@requires_replay
def test_resealed_promotion_payload_reconciles_to_upstream(confined_tmp):
    """Check resealed promotion payload reconciles to upstream."""
    result = promote_operational_fixes(REPLAY_DIR)
    destination = confined_tmp / "promotion"
    paths = write_operational_fix_promotion(result, destination)
    events = json.loads(paths["events"].read_text(encoding="utf-8"))
    events[0]["model_input_eligible"] = True
    paths["events"].write_text(json.dumps(events, sort_keys=True) + "\n", encoding="utf-8")
    marker = json.loads(paths["audit"].read_text(encoding="utf-8"))
    payload = paths["events"].read_bytes()
    marker["artifact_contract"]["files"]["events.json"] = {
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    paths["audit"].write_text(json.dumps(marker, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(
        OperationalAvailabilityError, match="changed|does not reproduce|eligibility"
    ):
        load_operational_fix_promotion(destination)
