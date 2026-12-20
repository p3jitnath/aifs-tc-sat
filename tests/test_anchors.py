"""Adversarial tests for the retrospective AIFS anchor/episode boundary."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from aifs_tcint.data.anchors import (
    AIFSAnchorContext,
    AIFSAnchorError,
    AIFSTrackPoint,
    load_aifs_anchor_context,
    write_aifs_anchor_context,
)
from aifs_tcint.data.episodes import build_causal_snapshots, resolve_availability
from aifs_tcint.paths import workspace_root
from aifs_tcint.schema import (
    AvailabilityScenario,
    CausalityError,
    Modality,
    ObservationRecord,
)

BASE = datetime(2024, 9, 1, 12, 0, tzinfo=UTC)


def _source(confined_tmp: Path) -> tuple[str, str]:
    """Prepare the source fixture."""
    source = confined_tmp / "aifs-anchor.bin"
    source.write_bytes(b"immutable AIFS source fixture\n")
    return (
        source.relative_to(workspace_root()).as_posix(),
        hashlib.sha256(source.read_bytes()).hexdigest(),
    )


def _context(confined_tmp: Path, **overrides) -> AIFSAnchorContext:
    """Prepare the context fixture."""
    source_uri, source_sha256 = _source(confined_tmp)
    values = dict(
        anchor_id="aifs-2024090112",
        storm_id="AL092024",
        initialization_time=BASE,
        issue_time=BASE,
        model_version="AIFS-Single v1-test",
        source_uri=source_uri,
        source_sha256=source_sha256,
        track_points=(
            AIFSTrackPoint("track-0", BASE, BASE, 25.0, -70.0),
            AIFSTrackPoint("track-3", BASE + timedelta(hours=3), BASE, 25.5, -69.5),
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
    values.update(overrides)
    return AIFSAnchorContext(**values)


def _verified_geo() -> ObservationRecord:
    """Prepare the verified GEO fixture."""
    end = BASE + timedelta(hours=1)
    return ObservationRecord(
        observation_id="geo-1",
        storm_id="AL092024",
        modality=Modality.GEO,
        source="GOES-16_ABI",
        sensor="ABI",
        product="CMI",
        processing_level="L1b",
        acquisition_start=end - timedelta(minutes=1),
        acquisition_end=end,
        uri="goes-east/AL092024/20240901T130000.nc",
        center_lat=25.0,
        center_lon=-70.0,
        center_source="filename_unknown",
        provenance={
            "acquisition_time_verified": True,
            "acquisition_time_status": "exact",
        },
    )


def test_anchor_context_drives_causal_episode_centering_and_preserves_scope(confined_tmp):
    """Check anchor context drives causal episode centering and preserves scope."""
    context = _context(confined_tmp)
    result = build_causal_snapshots(
        [_verified_geo()],
        AvailabilityScenario(name="acquisition_time", rule="acquisition_time"),
        storm_id="AL092024",
        anchor_id=context.anchor_id,
        issue_time=BASE,
        anchor_context=context,
        checkpoint_hours=(0, 3, 6),
    )

    assert len(result.snapshots) == 3
    assert [snapshot.center.candidate_id for snapshot in result.snapshots] == [
        "track-0",
        "track-3",
        "track-3",
    ]
    assert result.snapshots[0].observations == ()
    assert result.snapshots[1].observations[0].observation_id == "geo-1"
    assert (
        result.snapshots[0].to_dict()["anchor_context"]["source_sha256"]
        == context.source_sha256
    )
    assert result.audit["availability_evidence_scope"] == (
        "acquisition_time_upper_bound_sensitivity"
    )
    assert result.audit["claims"]["operational_availability_verified"] is False
    assert result.audit["invariants"]["sensitivity_not_marked_operational"] is True


def test_anchor_context_requires_exact_episode_identity(confined_tmp):
    """Check anchor context requires exact episode identity."""
    context = _context(confined_tmp)
    with pytest.raises(CausalityError, match="issue_time does not match"):
        build_causal_snapshots(
            [],
            AvailabilityScenario(name="acquisition_time", rule="acquisition_time"),
            storm_id=context.storm_id,
            anchor_id=context.anchor_id,
            issue_time=BASE + timedelta(hours=1),
            anchor_context=context,
            checkpoint_hours=(0,),
        )


def test_future_valid_track_is_available_but_cannot_center_an_earlier_snapshot(confined_tmp):
    """Check future valid track is available but cannot center an earlier snapshot."""
    context = _context(confined_tmp)
    result = build_causal_snapshots(
        [],
        AvailabilityScenario(name="acquisition_time", rule="acquisition_time"),
        storm_id=context.storm_id,
        anchor_id=context.anchor_id,
        issue_time=BASE,
        anchor_context=context,
        checkpoint_hours=(0,),
    )
    assert result.snapshots[0].center.candidate_id == "track-0"


def test_anchor_rejects_late_track_point_and_operational_claim(confined_tmp):
    """Check anchor rejects late track point and operational claim."""
    with pytest.raises(AIFSAnchorError, match="not available at issue_time"):
        _context(
            confined_tmp,
            track_points=(
                AIFSTrackPoint("track-0", BASE, BASE + timedelta(hours=1), 25, -70),
            ),
        )
    with pytest.raises(AIFSAnchorError, match="operational_availability_claim=false"):
        _context(
            confined_tmp,
            provenance={
                "data_boundary": "retrospective_era5_hindcast",
                "operational_availability_claim": True,
                "operational_availability_verified": False,
                "best_track_used": False,
                "ibtracs_used": False,
                "target_fields_used": False,
            },
        )


def test_anchor_artifact_round_trip_revalidates_source_hash(confined_tmp):
    """Check anchor artifact round trip revalidates source hash."""
    context = _context(confined_tmp)
    artifact = write_aifs_anchor_context(context, confined_tmp / "anchor-artifact")
    assert load_aifs_anchor_context(artifact) == context

    source = workspace_root() / context.source_uri
    source.write_bytes(b"tampered AIFS source\n")
    with pytest.raises(AIFSAnchorError, match="source hash"):
        load_aifs_anchor_context(artifact)


def test_anchor_rejects_target_fields_and_symlinked_artifact(confined_tmp):
    """Check anchor rejects target fields and symlinked artifact."""
    with pytest.raises(AIFSAnchorError, match="forbidden target/best-track field"):
        _context(
            confined_tmp,
            provenance={
                "data_boundary": "retrospective_era5_hindcast",
                "operational_availability_claim": False,
                "operational_availability_verified": False,
                "best_track_used": False,
                "ibtracs_used": False,
                "target_fields_used": False,
                "usa_wind_source": "forbidden",
            },
        )

    context = _context(confined_tmp)
    artifact = write_aifs_anchor_context(context, confined_tmp / "anchor.json")
    link = confined_tmp / "anchor-link.json"
    link.symlink_to(artifact)
    with pytest.raises(AIFSAnchorError, match="must not be a symlink"):
        load_aifs_anchor_context(link)


def test_anchor_artifact_rejects_unknown_context_and_track_fields(confined_tmp):
    """Check anchor artifact rejects unknown context and track fields."""
    context = _context(confined_tmp)
    artifact = write_aifs_anchor_context(context, confined_tmp / "unknown-context")
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    payload["context"]["target_wind_kt"] = 60
    artifact.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(AIFSAnchorError, match="unexpected fields"):
        load_aifs_anchor_context(artifact)

    artifact = write_aifs_anchor_context(context, confined_tmp / "unknown-track")
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    payload["context"]["track_points"][0]["best_track_lat"] = 25.0
    artifact.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(AIFSAnchorError, match="unexpected fields"):
        load_aifs_anchor_context(artifact)


def test_anchor_boundary_is_rechecked_after_provenance_mutation(confined_tmp):
    """Check anchor boundary is rechecked after provenance mutation."""
    context = _context(confined_tmp)
    context.provenance["operational_availability_claim"] = True
    with pytest.raises(AIFSAnchorError, match="operational_availability_claim=false"):
        context.center_candidates()


def test_sensitivity_resolution_sets_explicit_non_operational_provenance():
    """Check sensitivity resolution sets explicit non operational provenance."""
    record = _verified_geo()
    resolved = resolve_availability(
        [record], AvailabilityScenario(name="acquisition_time", rule="acquisition_time")
    )
    assert resolved.records[0].provenance["availability_evidence_scope"] == (
        "acquisition_time_upper_bound_sensitivity"
    )
    assert resolved.records[0].provenance["operational_availability_verified"] is False
