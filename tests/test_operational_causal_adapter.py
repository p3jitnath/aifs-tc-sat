"""Adversarial tests for the validated-promotion causal episode adapter."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from aifs_tcint.cli import build_parser
from aifs_tcint.data.anchors import (
    AIFSAnchorContext,
    AIFSTrackPoint,
    write_aifs_anchor_context,
)
from aifs_tcint.fixes.operational_availability import (
    AVAILABILITY_EVIDENCE_PRODUCT,
    AVAILABILITY_EVIDENCE_SCHEMA,
    promote_operational_fixes,
    write_operational_fix_promotion,
)
from aifs_tcint.fixes.operational_causal_adapter import (
    OperationalCausalAdapterError,
    build_operational_fix_causal_adapter,
    load_operational_fix_causal_adapter,
    write_operational_fix_causal_adapter,
)
from aifs_tcint.fixes.operational_replay import load_operational_fix_replay_preparation
from aifs_tcint.paths import workspace_root

PROMOTION_DIR = Path("outputs/operational-fixes/20260809T034951063130Z/promotion")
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


def _evidence(event: dict, source: Path, evidence_time: datetime) -> dict:
    """Prepare the evidence fixture."""
    payload = source.read_bytes()
    return {
        "product": AVAILABILITY_EVIDENCE_PRODUCT,
        "schema": AVAILABILITY_EVIDENCE_SCHEMA,
        "sources": [
            {
                "source_id": "adapter-test-independent-source",
                "authority": "test-independent-authority",
                "role": "independent_operational_fix_availability_evidence",
                "uri": "https://evidence.example/adapter-receipt.txt",
                "local_path": source.relative_to(workspace_root()).as_posix(),
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "format": "text",
            }
        ],
        "records": [
            {
                "evidence_id": "adapter-test-evidence-0001",
                "source_id": "adapter-test-independent-source",
                "record_locator": "line:1",
                "evidence_type": "receipt",
                "evidence_time": evidence_time.isoformat(),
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


def _promoted_artifact(confined_tmp: Path):
    """Prepare the promoted artifact fixture."""
    replay = load_operational_fix_replay_preparation(REPLAY_DIR)
    event = replay["events"][0]
    receipts = workspace_root() / "data/operational-fixes/availability-evidence"
    source = receipts / f"adapter-test-{confined_tmp.name}.txt"
    source.write_text("independent receipt\n", encoding="utf-8")
    try:
        cycle = datetime.fromisoformat(event["cycle_time"])
        evidence_path = confined_tmp / "evidence.json"
        evidence_path.write_text(
            json.dumps(_evidence(event, source, cycle + timedelta(hours=2)), indent=2),
            encoding="utf-8",
        )
        result = promote_operational_fixes(REPLAY_DIR, evidence_path)
        promotion_dir = confined_tmp / "promotion"
        write_operational_fix_promotion(result, promotion_dir)
        anchor_source = confined_tmp / "aifs-anchor-source.bin"
        anchor_source.write_bytes(b"source-verified AIFS anchor fixture\n")
        anchor_context = AIFSAnchorContext(
            anchor_id="aifs-test-anchor",
            storm_id=event["storm_id"],
            initialization_time=cycle,
            issue_time=cycle,
            model_version="AIFS-Single v1-test",
            source_uri=anchor_source.relative_to(workspace_root()).as_posix(),
            source_sha256=hashlib.sha256(anchor_source.read_bytes()).hexdigest(),
            track_points=(
                AIFSTrackPoint("aifs-track-0", cycle, cycle, 25.0, -70.0),
                AIFSTrackPoint("aifs-track-3", cycle + timedelta(hours=3), cycle, 25.5, -69.5),
            ),
            provenance={
                "data_boundary": "retrospective_era5_hindcast",
                "operational_availability_claim": False,
                "operational_availability_verified": False,
                "best_track_used": False,
                "ibtracs_used": False,
                "target_fields_used": False,
            },
        )
        anchor_artifact = write_aifs_anchor_context(
            anchor_context, confined_tmp / "anchor-artifact"
        )
        return promotion_dir, event, source, anchor_artifact
    except Exception:
        source.unlink(missing_ok=True)
        raise


requires_promotion = pytest.mark.skipif(
    not PROMOTION_DIR.is_dir(),
    reason="requires the archived CARQ promotion and replay",
)


@requires_promotion
def test_real_zero_promotion_emits_zero_observations_and_snapshots(confined_tmp):
    """Check real zero promotion emits zero observations and snapshots."""
    result = build_operational_fix_causal_adapter(PROMOTION_DIR)
    assert result.observations == ()
    assert result.snapshots == ()
    assert result.audit["totals"] == {
        "promoted_events": 0,
        "selected_promoted_events": 0,
        "causal_observations": 0,
        "causal_snapshots": 0,
    }
    paths = write_operational_fix_causal_adapter(result, confined_tmp / "causal-feed")
    assert json.loads(paths["observations"].read_text(encoding="utf-8")) == []
    assert json.loads(paths["snapshots"].read_text(encoding="utf-8")) == []
    assert paths["audit_txt"].read_text(encoding="utf-8").endswith("AUDIT_COMPLETE\n")
    assert not list(paths["audit"].parent.glob("*.tmp"))


@requires_promotion
def test_adapter_preserves_evidence_identity_and_waits_for_verified_availability(
    confined_tmp,
):
    """Check adapter preserves evidence identity and waits for verified availability."""
    promotion_dir, event, source, anchor_artifact = _promoted_artifact(confined_tmp)
    try:
        cycle = datetime.fromisoformat(event["cycle_time"])
        result = build_operational_fix_causal_adapter(
            promotion_dir,
            anchor_artifact=anchor_artifact,
            storm_id=event["storm_id"],
            anchor_id="aifs-test-anchor",
            issue_time=cycle,
            checkpoint_hours=(0, 3),
        )
        assert len(result.observations) == 1
        observation = result.observations[0]
        assert observation.observation_id == event["event_id"]
        assert observation.available_at == cycle + timedelta(hours=2)
        promoted_event = json.loads(
            (promotion_dir / "promoted_events.json").read_text(encoding="utf-8")
        )[0]
        assert observation.provenance["evidence_ids"] == promoted_event["evidence_ids"]
        assert observation.provenance["source_identity"] == {
            field: event[field]
            for field in (
                "event_id",
                "fix_id",
                "storm_id",
                "technique",
                "tau_hours",
                "cycle_time",
                "valid_time",
                "source_uri",
                "source_sha256",
                "source_line_numbers",
            )
        }
        assert len(result.snapshots) == 2
        assert result.snapshots[0].as_of_time == cycle
        assert result.snapshots[0].center.source == "aifs_track"
        assert result.snapshots[0].episode.available_observation_ids == ()
        assert result.snapshots[1].as_of_time == cycle + timedelta(hours=3)
        assert result.snapshots[1].center.source == "operational_fix"
        assert result.snapshots[1].episode.available_observation_ids == (event["event_id"],)
        assert result.audit["claims"]["aifs_anchor_source_verified"] is True
        assert result.audit["episode_context"]["anchor_artifact"] == (
            anchor_artifact.relative_to(workspace_root()).as_posix()
        )
        assert result.audit["claims"]["atcf_dtg_used_as_availability"] is False
        assert result.audit["claims"]["archive_retrieval_time_used_as_availability"] is False
    finally:
        source.unlink(missing_ok=True)


@requires_promotion
def test_loaded_anchor_builds_aifs_only_snapshots_without_promoted_fixes(confined_tmp):
    """Check loaded anchor builds AIFS only snapshots without promoted fixes."""
    _promotion_dir, _event, source, anchor_artifact = _promoted_artifact(confined_tmp)
    try:
        result = build_operational_fix_causal_adapter(
            PROMOTION_DIR,
            anchor_artifact=anchor_artifact,
            checkpoint_hours=(0, 3),
        )
        assert result.observations == ()
        assert [snapshot.center.source for snapshot in result.snapshots] == [
            "aifs_track",
            "aifs_track",
        ]
        assert result.audit["all_invariants_hold"] is True
        paths = write_operational_fix_causal_adapter(result, confined_tmp / "anchor-feed")
        reloaded = load_operational_fix_causal_adapter(paths["audit"].parent)
        assert reloaded.audit == result.audit
        assert [snapshot.to_dict() for snapshot in reloaded.snapshots] == [
            snapshot.to_dict() for snapshot in result.snapshots
        ]

        payload = json.loads(anchor_artifact.read_text(encoding="utf-8"))
        payload["context"]["track_points"][1]["lat"] = 77.0
        anchor_artifact.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(OperationalCausalAdapterError, match="does not reproduce"):
            load_operational_fix_causal_adapter(paths["audit"].parent)
    finally:
        source.unlink(missing_ok=True)


@requires_promotion
def test_promoted_event_cannot_use_only_a_free_form_anchor_id(confined_tmp):
    """Check promoted event cannot use only a free form anchor ID."""
    promotion_dir, event, source, _anchor_artifact = _promoted_artifact(confined_tmp)
    try:
        with pytest.raises(OperationalCausalAdapterError, match="anchor_artifact"):
            build_operational_fix_causal_adapter(
                promotion_dir,
                storm_id=event["storm_id"],
                anchor_id="aifs-test-anchor",
                issue_time=datetime.fromisoformat(event["cycle_time"]),
            )
    finally:
        source.unlink(missing_ok=True)


@requires_promotion
def test_unvalidated_replay_feed_is_not_an_adapter_input():
    """Check unvalidated replay feed is not an adapter input."""
    with pytest.raises(OperationalCausalAdapterError, match="validated promotion"):
        build_operational_fix_causal_adapter(REPLAY_DIR)


@requires_promotion
def test_promoted_event_requires_explicit_episode_context(confined_tmp):
    """Check promoted event requires explicit episode context."""
    promotion_dir, _event, source, _anchor_artifact = _promoted_artifact(confined_tmp)
    try:
        with pytest.raises(
            OperationalCausalAdapterError, match="required for promoted events"
        ):
            build_operational_fix_causal_adapter(promotion_dir)
    finally:
        source.unlink(missing_ok=True)


@requires_promotion
def test_unknown_storm_id_is_not_a_silent_zero_result(confined_tmp):
    """Check unknown storm ID is not a silent zero result."""
    promotion_dir, _event, source, _anchor_artifact = _promoted_artifact(confined_tmp)
    try:
        with pytest.raises(OperationalCausalAdapterError, match="no promoted events"):
            build_operational_fix_causal_adapter(
                promotion_dir,
                storm_id="EP999999",
                anchor_id="aifs-test-anchor",
                issue_time=datetime.fromisoformat(_event_cycle(promotion_dir)),
            )
    finally:
        source.unlink(missing_ok=True)


def _event_cycle(promotion_dir: Path) -> str:
    """Prepare the event cycle fixture."""
    promoted = json.loads((promotion_dir / "promoted_events.json").read_text(encoding="utf-8"))
    return promoted[0]["cycle_time"]


@requires_promotion
def test_empty_checkpoint_context_is_rejected(confined_tmp):
    """Check empty checkpoint context is rejected."""
    promotion_dir, event, source, _anchor_artifact = _promoted_artifact(confined_tmp)
    try:
        with pytest.raises(OperationalCausalAdapterError, match="must not be empty"):
            build_operational_fix_causal_adapter(
                promotion_dir,
                storm_id=event["storm_id"],
                anchor_id="aifs-test-anchor",
                issue_time=datetime.fromisoformat(event["cycle_time"]),
                checkpoint_hours=(),
            )
    finally:
        source.unlink(missing_ok=True)


@requires_promotion
def test_published_adapter_reloads_and_rejects_resealed_payload(confined_tmp):
    """Check published adapter reloads and rejects resealed payload."""
    promotion_dir, event, source, anchor_artifact = _promoted_artifact(confined_tmp)
    try:
        result = build_operational_fix_causal_adapter(
            promotion_dir,
            anchor_artifact=anchor_artifact,
            storm_id=event["storm_id"],
            anchor_id="aifs-test-anchor",
            issue_time=datetime.fromisoformat(event["cycle_time"]),
            checkpoint_hours=(0, 3),
        )
        paths = write_operational_fix_causal_adapter(result, confined_tmp / "causal-feed")
        reloaded = load_operational_fix_causal_adapter(paths["audit"].parent)
        assert reloaded.observations == result.observations
        assert [snapshot.to_dict() for snapshot in reloaded.snapshots] == [
            snapshot.to_dict() for snapshot in result.snapshots
        ]

        anchor_source = anchor_artifact.parent.parent / "aifs-anchor-source.bin"
        anchor_source.write_bytes(b"tampered AIFS anchor source\n")
        with pytest.raises(OperationalCausalAdapterError, match="source hash"):
            load_operational_fix_causal_adapter(paths["audit"].parent)
        anchor_source.write_bytes(b"source-verified AIFS anchor fixture\n")

        observations = json.loads(paths["observations"].read_text(encoding="utf-8"))
        observations[0]["center_lat"] = "0.0"
        paths["observations"].write_text(json.dumps(observations) + "\n", encoding="utf-8")
        marker = json.loads(paths["audit"].read_text(encoding="utf-8"))
        payload = paths["observations"].read_bytes()
        marker["artifact_contract"]["files"]["observations.json"] = {
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        paths["audit"].write_text(json.dumps(marker, sort_keys=True) + "\n", encoding="utf-8")
        with pytest.raises(OperationalCausalAdapterError, match="does not reproduce"):
            load_operational_fix_causal_adapter(paths["audit"].parent)
    finally:
        source.unlink(missing_ok=True)


def test_cli_exposes_the_source_verified_anchor_artifact():
    """Check CLI exposes the source verified anchor artifact."""
    args = build_parser().parse_args(
        [
            "build-operational-fix-causal-feed",
            "--anchor-artifact",
            "outputs/anchors/example/anchor_context.json",
        ]
    )
    assert args.anchor_artifact == "outputs/anchors/example/anchor_context.json"
