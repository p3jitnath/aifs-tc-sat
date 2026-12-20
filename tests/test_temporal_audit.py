"""Tests for the bounded raw-product temporal provenance audit."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from aifs_tcint.data.episodes import build_causal_snapshots, resolve_availability
from aifs_tcint.evaluation.temporal_audit import (
    TemporalAuditError,
    audit_temporal_samples,
    evaluate_temporal_evidence,
    load_sample_selection,
    load_verified_observations,
    write_temporal_audit,
)
from aifs_tcint.paths import PathConfinementError
from aifs_tcint.schema import AvailabilityScenario, Modality, ObservationRecord

BASE = datetime(2024, 9, 1, 12, 0, tzinfo=UTC)


def _record(
    modality: Modality,
    start: datetime,
    end: datetime | None = None,
) -> ObservationRecord:
    """Prepare the record fixture."""
    return ObservationRecord(
        observation_id=f"{modality.value}-sample",
        storm_id="AL092024",
        modality=modality,
        source="sample",
        sensor="sample",
        product="sample",
        processing_level="L2",
        acquisition_start=start,
        acquisition_end=end or start,
        uri=f"sample/{modality.value}.nc",
        center_lat=0.0,
        center_lon=0.0,
        center_source="filename_unknown",
        provenance={"parse_source": "filename"},
    )


def _geo_inspection(
    start: datetime = datetime(2024, 9, 1, 12, 0, 0, 700000, tzinfo=UTC),
    end: datetime = datetime(2024, 9, 1, 12, 9, 52, 900000, tzinfo=UTC),
    created: datetime | None = datetime(2024, 9, 1, 12, 10, 0, 900000, tzinfo=UTC),
) -> dict:
    """Prepare the GEO inspection fixture."""
    def token(value: datetime) -> str:
        """Prepare the token fixture."""
        return value.strftime("%Y%j%H%M%S") + str(value.microsecond // 100000)

    dataset = f"OR_ABI-L2-MCMIPF-M6_G18_s{token(start)}_e{token(end)}_c.nc"
    time_metadata = {
        "dataset_name": dataset,
        "time_coverage_start": start.isoformat().replace("+00:00", "Z"),
        "time_coverage_end": end.isoformat().replace("+00:00", "Z"),
    }
    global_attrs = {"dataset_name": dataset}
    if created is not None:
        time_metadata["date_created"] = created.isoformat().replace("+00:00", "Z")
        global_attrs["date_created"] = time_metadata["date_created"]
    return {
        "product": "ABI_CMI",
        "time_metadata": time_metadata,
        "global_attrs": global_attrs,
    }


def test_geo_content_and_dataset_interval_are_exact_and_filename_is_only_a_check():
    """Check GEO content and dataset interval are exact and filename is only a check."""
    record = _record(Modality.GEO, BASE, BASE)
    decision = evaluate_temporal_evidence(record, _geo_inspection())
    assert decision.acquisition_status == "exact"
    assert decision.creation_status == "exact"
    assert decision.acquisition_start == datetime(2024, 9, 1, 12, 0, 0, 700000, tzinfo=UTC)
    assert decision.evidence["filename_time_promoted"] is False


def test_himawari_does_not_inherit_the_goes_dataset_interval_rule():
    """Check himawari does not inherit the goes dataset interval rule."""
    record = replace(_record(Modality.GEO, BASE, BASE), source="Himawari_AHI", sensor="AHI")
    decision = evaluate_temporal_evidence(record, _geo_inspection())
    assert decision.acquisition_status == "unverifiable"
    assert decision.acquisition_start is None
    assert "geo_product_family_acquisition_rule_not_documented" in decision.reasons
    assert decision.evidence["geo_product_family"] == "himawari_ahi"


def test_pmw_source_interval_is_bounded_and_matches_content_event():
    """Check PMW source interval is bounded and matches content event."""
    record = _record(Modality.PMW, datetime(2023, 8, 15, 11, 39, 3, tzinfo=UTC))
    inspection = {
        "product": "TC-PRIMED",
        "time_metadata": {
            "time_var_raw_value": [1692099543],
            "time_var_units": "seconds since 1970-01-01T00:00:00Z",
            "overpass_source": "1C.AMSR2.20230815-S102909-E120801.059807.HDF5",
            "date_created": "2025-02-25T22:35:06.973Z",
        },
        "global_attrs": {},
    }
    decision = evaluate_temporal_evidence(record, inspection)
    assert decision.acquisition_status == "bounded"
    assert decision.acquisition_start == datetime(2023, 8, 15, 10, 29, 9, tzinfo=UTC)
    assert decision.acquisition_end == datetime(2023, 8, 15, 12, 8, 1, tzinfo=UTC)


def test_sar_content_correlates_the_filename_interval_as_bounded():
    """Check SAR content correlates the filename interval as bounded."""
    record = _record(
        Modality.SAR,
        datetime(2022, 4, 14, 9, 2, tzinfo=UTC),
        datetime(2022, 4, 14, 9, 4, 23, tzinfo=UTC),
    )
    inspection = {
        "product": "owi-cm",
        "time_metadata": {
            "measurementDate": "2022-04-14T09:03:11Z",
            "sourceProduct": ("RS2_20220414_090200_VV RS2_20220414_090307_VV"),
            "l2ProcessingUtcTime": "2026-05-20T01:53:42Z",
        },
        "global_attrs": {},
    }
    decision = evaluate_temporal_evidence(record, inspection)
    assert decision.acquisition_status == "bounded"
    assert decision.creation_status == "exact"


@pytest.mark.parametrize(
    ("inspection", "expected_status"),
    [
        ({"product": "AHI_CMI", "time_metadata": {}, "global_attrs": {}}, "missing"),
        (
            {
                "product": "AHI_CMI",
                "time_metadata": {"time_var_raw_value": 0},
                "global_attrs": {},
            },
            "unverifiable",
        ),
    ],
)
def test_missing_and_unverifiable_content_are_not_promoted(inspection, expected_status):
    """Check missing and unverifiable content are not promoted."""
    decision = evaluate_temporal_evidence(_record(Modality.GEO, BASE), inspection)
    assert decision.acquisition_status == expected_status
    assert decision.acquisition_start is None
    assert decision.product_created is None


def test_inconsistent_content_is_explicitly_rejected():
    """Check inconsistent content is explicitly rejected."""
    record = _record(Modality.GEO, BASE, BASE)
    inspection = _geo_inspection(
        start=BASE + timedelta(minutes=1),
        end=BASE + timedelta(minutes=10),
    )
    decision = evaluate_temporal_evidence(record, inspection)
    assert decision.acquisition_status == "inconsistent"
    assert "filename_start_disagrees_with_content_start" in decision.reasons


def test_creation_before_acquisition_is_inconsistent_but_not_used():
    """Check creation before acquisition is inconsistent but not used."""
    record = _record(Modality.GEO, BASE, BASE)
    inspection = _geo_inspection(created=BASE - timedelta(seconds=1))
    decision = evaluate_temporal_evidence(record, inspection)
    assert decision.acquisition_status == "exact"
    assert decision.creation_status == "inconsistent"
    assert decision.product_created is None


def test_pseudo_operational_geo_requires_verified_creation_timestamp():
    """Check pseudo operational GEO requires verified creation timestamp."""
    record = _record(Modality.GEO, BASE, BASE)
    record = replace(
        record,
        product_created=BASE + timedelta(minutes=1),
        provenance={"acquisition_time_verified": True},
    )
    result = resolve_availability(
        [record],
        AvailabilityScenario(name="geo", rule="pseudo_operational_geo"),
    )
    assert result.records == ()
    assert result.excluded_by_reason == {"unverified_product_created_time": 1}


requires_samples = pytest.mark.skipif(
    not Path("data/goes-east").is_dir(),
    reason="requires the archived satellite audit samples",
)


@requires_samples
def test_real_sample_audit_emits_only_verified_records_and_zero_snapshots():
    """Check real sample audit emits only verified records and zero snapshots."""
    samples = load_sample_selection("configs/temporal_audit_samples.json", "data")
    result = audit_temporal_samples(samples, "data", run_id="test-run")
    assert result.audit["all_invariants_hold"] is True
    assert result.audit["totals"] == {
        "samples": 8,
        "verified_observations": 6,
        "excluded_samples": 2,
    }
    assert result.audit["acquisition_status_counts"] == {
        "bounded": 4,
        "exact": 2,
        "inconsistent": 0,
        "missing": 0,
        "unverifiable": 2,
    }
    assert result.audit["creation_status_counts"] == {
        "bounded": 0,
        "exact": 6,
        "inconsistent": 0,
        "missing": 2,
        "unverifiable": 0,
    }
    assert all(
        rec.provenance["acquisition_time_verified"] is True
        for rec in result.verified_observations
    )
    acquisition = resolve_availability(
        result.verified_observations,
        AvailabilityScenario(name="acquisition", rule="acquisition_time"),
    )
    assert len(acquisition.records) == 6
    geo_records = [rec for rec in result.verified_observations if rec.modality is Modality.GEO]
    pseudo_geo = resolve_availability(
        geo_records,
        AvailabilityScenario(name="pseudo-geo", rule="pseudo_operational_geo"),
    )
    assert len(pseudo_geo.records) == 2
    snapshot_result = build_causal_snapshots(
        result.verified_observations,
        AvailabilityScenario(name="acquisition", rule="acquisition_time"),
        storm_id="AL172017",
        anchor_id="anchor",
        issue_time=datetime(2017, 10, 8, 21, 0, tzinfo=UTC),
        checkpoint_hours=(0, 3),
    )
    assert snapshot_result.snapshots == ()
    assert snapshot_result.audit["claims"]["operational_fix_feed_available"] is False
    assert snapshot_result.audit["excluded_snapshots_by_reason"] == {"no_causal_center": 2}


@requires_samples
def test_temporal_artifact_is_confined_human_readable_and_leakage_free(confined_tmp, tmp_path):
    """Check temporal artifact is confined human readable and leakage free."""
    result = audit_temporal_samples(
        load_sample_selection("configs/temporal_audit_samples.json", "data"),
        "data",
        run_id="test-run",
    )
    paths = write_temporal_audit(result, confined_tmp / "temporal")
    assert paths["audit"].is_file()
    assert paths["audit_txt"].read_text(encoding="utf-8").endswith("AUDIT_COMPLETE\n")
    assert not list(paths["audit"].parent.glob("*.tmp"))
    assert load_verified_observations(paths["verified_observations"]) == (
        result.verified_observations
    )
    serialized = json.dumps(json.loads(paths["records"].read_text(encoding="utf-8")))
    assert "ibtracs" not in serialized.lower()
    assert "best_track" not in serialized.lower()
    with pytest.raises(PathConfinementError):
        write_temporal_audit(result, tmp_path / "outside")


@requires_samples
def test_temporal_artifact_loader_rejects_tampered_verified_payload(confined_tmp):
    """Check temporal artifact loader rejects tampered verified payload."""
    result = audit_temporal_samples(
        load_sample_selection("configs/temporal_audit_samples.json", "data"),
        "data",
        run_id="tamper-test",
    )
    paths = write_temporal_audit(result, confined_tmp / "tamper")
    payload = json.loads(paths["verified_observations"].read_text(encoding="utf-8"))
    payload[0]["center_lat"] = "999.0"
    paths["verified_observations"].write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(TemporalAuditError, match="integrity check failed"):
        load_verified_observations(paths["verified_observations"])


@requires_samples
def test_temporal_artifact_loader_requires_the_complete_file_contract(confined_tmp):
    """Check temporal artifact loader requires the complete file contract."""
    result = audit_temporal_samples(
        load_sample_selection("configs/temporal_audit_samples.json", "data"),
        "data",
        run_id="contract-test",
    )
    paths = write_temporal_audit(result, confined_tmp / "contract")
    marker = json.loads(paths["audit"].read_text(encoding="utf-8"))
    del marker["artifact_contract"]
    paths["audit"].write_text(json.dumps(marker), encoding="utf-8")
    with pytest.raises(TemporalAuditError, match="artifact contract"):
        load_verified_observations(paths["verified_observations"])


def test_sample_selection_rejects_duplicate_uris(confined_tmp):
    """Check sample selection rejects duplicate uris."""
    selection = confined_tmp / "samples.json"
    existing_uri = (
        "goes-east/AL172017/20171008210040_AL172017_[+30.402deg_-40.099deg]_512_patch.nc"
    )
    selection.write_text(
        json.dumps(
            {
                "samples": [
                    {"label": "a", "modality": "geo", "uri": existing_uri},
                    {"label": "b", "modality": "geo", "uri": existing_uri},
                ]
            }
        ),
        encoding="utf-8",
    )
    source = confined_tmp / existing_uri
    source.parent.mkdir(parents=True)
    source.touch()
    with pytest.raises(TemporalAuditError, match="duplicate sample uri"):
        load_sample_selection(selection, confined_tmp)


def test_sample_selection_rejects_uri_outside_configured_data_root(confined_tmp):
    """Check sample selection rejects URI outside configured data root."""
    data = confined_tmp / "goes-east"
    data.mkdir()
    (confined_tmp / "unrelated.nc").touch()
    selection = confined_tmp / "outside-data-root.json"
    sample = {"label": "escaped-pmw", "modality": "pmw", "uri": "../unrelated.nc"}
    selection.write_text(json.dumps({"samples": [sample]}), encoding="utf-8")
    with pytest.raises(PathConfinementError, match="outside data root"):
        load_sample_selection(selection, data)
