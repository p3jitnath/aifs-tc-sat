"""Tests for the optional deterministic inspection->manifest enrichment join
(aifs_tcint.observations.enrich) and its wiring into the manifest indexer.

Synthetic contract tests build provisional ``ObservationRecord`` rows and inspection dicts
that mimic the ``inspect_nc.write_inspections`` artifact, pinning the preserve/populate
contract hermetically. A bounded real-join test joins the existing four-file inspection
artifact onto the toy-dataset manifest and is skipped if either is absent.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from aifs_tcint.observations.enrich import (
    EnrichmentError,
    _iter_json_array,
    enrich_observations,
    load_compact_inspections,
    load_inspections,
)
from aifs_tcint.observations.manifest import IndexerConfig, build_manifest
from aifs_tcint.paths import PathConfinementError, data_root, workspace_root
from aifs_tcint.schema import Modality, ObservationRecord

TOY_ROOT = data_root() / "toy-dataset"
INSPECTIONS = (
    workspace_root()
    / "outputs"
    / "inspections"
    / "20260808T180547018839Z"
    / "inspections.json"
)

# --------------------------------------------------------------------------- #
# Synthetic builders
# --------------------------------------------------------------------------- #


def _geo_rec(uri: str = "goes-east/AL012024/x_patch.nc", **kw) -> ObservationRecord:
    """Prepare the GEO rec fixture."""
    base: dict = dict(
        observation_id="geo-x",
        storm_id="AL012024",
        modality=Modality.GEO,
        source="GOES-East_ABI",
        sensor="ABI",
        product="CMI",
        processing_level="L2",
        acquisition_start=datetime(2024, 6, 17, 18, 0, 21, tzinfo=UTC),
        acquisition_end=datetime(2024, 6, 17, 18, 0, 21, tzinfo=UTC),
        uri=uri,
        center_lat=19.911,
        center_lon=-92.700,
        center_source="filename_unknown",
        height=512,
        width=512,
        channels=[f"C{i:02d}" for i in range(1, 17)],
        provenance={"indexer": "aifs_tcint.manifest", "netcdf_inspected": False},
    )
    base.update(kw)
    return ObservationRecord(**base)


def _sar_rec(uri: str = "cyclobs/l2-sar-ovw/AL012024/x_ll_gd.nc", **kw) -> ObservationRecord:
    """Prepare the SAR rec fixture."""
    base: dict = dict(
        observation_id="sar-x",
        storm_id="AL012024",
        modality=Modality.SAR,
        source="RCM1_SAR",
        sensor="RCM1",
        product="owi-cm",
        processing_level="L2",
        acquisition_start=datetime(2024, 6, 20, 0, 46, 3, tzinfo=UTC),
        acquisition_end=datetime(2024, 6, 20, 0, 47, 19, tzinfo=UTC),
        uri=uri,
        center_lat=0.0,
        center_lon=0.0,
        center_source="filename_unknown",
        height=0,
        width=0,
        channels=[],
        provenance={"indexer": "aifs_tcint.manifest", "netcdf_inspected": False},
    )
    base.update(kw)
    return ObservationRecord(**base)


def _pmw_rec(uri: str = "tc-primed/AL012024/x.nc", **kw) -> ObservationRecord:
    """Prepare the PMW rec fixture."""
    base: dict = dict(
        observation_id="pmw-x",
        storm_id="AL012024",
        modality=Modality.PMW,
        source="AMSR2_GCOMW1",
        sensor="AMSR2",
        product="TC-PRIMED",
        processing_level="final",
        acquisition_start=datetime(2024, 6, 17, 19, 44, 28, tzinfo=UTC),
        acquisition_end=datetime(2024, 6, 17, 19, 44, 28, tzinfo=UTC),
        uri=uri,
        center_lat=0.0,
        center_lon=0.0,
        center_source="filename_unknown",
        height=0,
        width=0,
        channels=[],
        provenance={"indexer": "aifs_tcint.manifest", "netcdf_inspected": False},
    )
    base.update(kw)
    return ObservationRecord(**base)


def _insp(
    uri: str,
    modality: str,
    product: str,
    *,
    safe: list[str] | None = None,
    quality: list[str] | None = None,
    excluded: dict[str, str] | None = None,
    time_metadata: dict | None = None,
    dimensions: list[dict] | None = None,
    variables: list[dict] | None = None,
    global_attrs: dict | None = None,
) -> dict:
    """Build an inspection dict shaped like FileInspection.to_dict()."""
    return {
        "uri": uri,
        "modality": modality,
        "product": product,
        "format": "NetCDF4",
        "global_attrs": global_attrs or {},
        "dimensions": dimensions or [],
        "variables": variables or [],
        "coordinates": [],
        "time_metadata": time_metadata or {},
        "coverage_metadata": {},
        "quality_mask_fields": quality or [],
        "spatial_coordinate_fields": [],
        "safe_channel_candidates": safe or [],
        "excluded_fields": excluded or {},
        "center_source": "filename_unknown",
        "is_center_causal": False,
        "provenance": {
            "inspector": "aifs_tcint.inspect_nc",
            "inspector_version": "0.0.1-inspect",
        },
    }


def _geo_insp(uri: str = "goes-east/AL012024/x_patch.nc", **kw) -> dict:
    """Prepare the GEO insp fixture."""
    defaults = dict(
        modality="geo",
        product="ABI_CMI",
        safe=["CMI_C01", "CMI_C02"],
        quality=["mask_binary", "height_DQF"],
        time_metadata={"date_created": "2024-06-17T18:10:00.6Z"},
        dimensions=[
            {"group": "", "name": "y", "size": 512},
            {"group": "", "name": "x", "size": 512},
            {"group": "", "name": "channel", "size": 16},
        ],
    )
    defaults.update(kw)
    return _insp(uri, **defaults)


def _write_audit(
    d: Path,
    *,
    files: int = 1,
    product: str | None = None,
    inspector_version: str | None = None,
) -> Path:
    """Write a sibling ``audit.json`` completion marker shaped like the real inspector
    audit (``inspect_nc._build_audit``). Defaults to a valid completed-inspection audit;
    callers override ``product``/``inspector_version`` to exercise rejection paths."""
    from aifs_tcint.observations.inspect_nc import INSPECTION_AUDIT_PRODUCT, INSPECTOR_VERSION

    audit = {
        "product": product if product is not None else INSPECTION_AUDIT_PRODUCT,
        "inspector_version": inspector_version
        if inspector_version is not None
        else INSPECTOR_VERSION,
        "run_id": "test",
        "totals": {"files": files, "excluded_fields": 0, "errors": 0},
    }
    path = d / "audit.json"
    path.write_text(json.dumps(audit), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Enrichment contract (synthetic)
# --------------------------------------------------------------------------- #


class TestEnrichMatched:
    """Exercise enrich matched behavior."""

    def test_geo_enriched_fields(self):
        """Check GEO enriched fields."""
        res = enrich_observations([_geo_rec()], [_geo_insp()])
        assert res.summary["matched_count"] == 1
        r = res.observations[0]
        assert r.channels == ["CMI_C01", "CMI_C02"]
        assert r.channel_mask == {"CMI_C01": True, "CMI_C02": True}
        assert r.product == "ABI_CMI"
        assert r.product_created == datetime(2024, 6, 17, 18, 10, 0, 600000, tzinfo=UTC)
        assert r.height == 512 and r.width == 512
        # quality_flags preserved empty; sorted field names recorded in provenance only.
        assert r.quality_flags == {}
        assert r.provenance["quality_field_names"] == ["height_DQF", "mask_binary"]
        assert r.provenance["enriched"] is True
        assert r.provenance["inspector_version"] == "0.0.1-inspect"
        assert r.provenance["product_created_source"] == "date_created"
        assert r.provenance["product_created_set"] is True

    def test_identity_and_acquisition_preserved(self):
        """Check identity and acquisition preserved."""
        rec = _geo_rec()
        r = enrich_observations([rec], [_geo_insp()]).observations[0]
        for attr in (
            "observation_id",
            "storm_id",
            "modality",
            "source",
            "sensor",
            "processing_level",
            "uri",
            "center_lat",
            "center_lon",
            "center_source",
            "acquisition_start",
            "acquisition_end",
        ):
            assert getattr(r, attr) == getattr(rec, attr), attr

    def test_available_at_never_created_and_no_causal_center(self):
        """Check available at never created and no causal center."""
        r = enrich_observations([_geo_rec()], [_geo_insp()]).observations[0]
        assert r.available_at is None
        assert r.center_source == "filename_unknown"
        assert r.is_center_causal is False

    def test_coverage_fraction_not_inferred(self):
        # Even if the inspection carried a scaled coverage value, coverage_fraction is
        # never touched by enrichment (scale factor unverified).
        """Check coverage fraction not inferred."""
        r = enrich_observations([_geo_rec()], [_geo_insp()]).observations[0]
        assert r.coverage_fraction == 0.0

    def test_no_variables_inventory_in_provenance(self):
        """Check no variables inventory in provenance."""
        insp = _geo_insp(
            variables=[
                {
                    "group": "",
                    "name": "data",
                    "dtype": "u2",
                    "dims": [],
                    "shape": [],
                    "attrs": {},
                }
            ],
            global_attrs={"huge": "x" * 5000},
            dimensions=[{"group": "", "name": "y", "size": 512}] * 40,
        )
        prov = enrich_observations([_geo_rec()], [insp]).observations[0].provenance
        for big in ("variables", "dimensions", "global_attrs"):
            assert big not in prov
        # Compact summary fields are present instead.
        assert "exclusion_reasons" in prov
        assert "quality_field_names" in prov
        assert "quality_flags_meaning" not in prov  # contradictory claim removed

    def test_quality_flags_preserved_empty_names_in_provenance(self):
        """Check quality flags preserved empty names in provenance."""
        r = enrich_observations([_geo_rec()], [_geo_insp()]).observations[0]
        # Inspection metadata proves only NAMES of quality/mask fields, never values:
        # quality_flags is preserved empty and sorted field names go to provenance only.
        assert r.quality_flags == {}
        assert "quality_flags_meaning" not in r.provenance
        assert r.provenance["quality_field_names"] == ["height_DQF", "mask_binary"]

    def test_excluded_fields_recorded_compact_and_not_exposed(self):
        """Check excluded fields recorded compact and not exposed."""
        insp = _insp(
            _sar_rec().uri,
            "sar",
            "owi-cm",
            safe=["wind_speed"],
            excluded={
                "ancillary_wind_speed": "nwp_ancillary",
                "msw_ibt": "ibtracs_target",
            },
            quality=["quality_level"],
        )
        r = enrich_observations([_sar_rec()], [insp]).observations[0]
        prov = r.provenance
        assert prov["excluded_field_count"] == 2
        assert prov["exclusion_reasons"] == {"ibtracs_target": 1, "nwp_ancillary": 1}
        assert prov["excluded_field_names"] == ["ancillary_wind_speed", "msw_ibt"]
        # Excluded names never leak into channels/quality.
        assert "msw_ibt" not in r.channels
        assert "ancillary_wind_speed" not in r.channels
        assert r.quality_flags == {}  # no field-to-True mapping; names in provenance only

    def test_base_provenance_preserved(self):
        """Check base provenance preserved."""
        rec = _geo_rec(provenance={"indexer": "aifs_tcint.manifest", "custom_note": "keep-me"})
        prov = enrich_observations([rec], [_geo_insp()]).observations[0].provenance
        assert prov["indexer"] == "aifs_tcint.manifest"
        assert prov["custom_note"] == "keep-me"
        assert prov["enriched"] is True

    def test_deterministic(self):
        """Check deterministic."""
        recs = [_geo_rec(), _sar_rec()]
        sar_insp = _insp(
            _sar_rec().uri,
            "sar",
            "owi-cm",
            safe=["wind_speed"],
            time_metadata={"l2ProcessingUtcTime": "2026-05-19T19:17:31Z"},
            dimensions=[
                {"group": "", "name": "lat", "size": 555},
                {"group": "", "name": "lon", "size": 474},
            ],
        )
        insps = [_geo_insp(), sar_insp]
        a = enrich_observations(recs, insps)
        b = enrich_observations(recs, list(reversed(insps)))
        assert [r.to_dict() for r in a.observations] == [r.to_dict() for r in b.observations]

    def test_audit_section_says_provenance_only_field_names(self):
        # Defect 1: audit wording must say provenance-only field names and never claim
        # quality_flags are populated or that quality values are recorded.
        """Check audit section says provenance only field names."""
        sec = enrich_observations([_geo_rec()], [_geo_insp()]).audit_section(None)
        joined = " ".join(sec["enriched_fields"])
        assert "quality_flags" not in joined  # not listed as an enriched field
        assert "quality_field_names" in joined
        not_inferred = " ".join(sec["not_inferred"])
        assert "quality_flags" in not_inferred  # preserved, not inferred
        assert "field names" in not_inferred
        assert "values" in not_inferred


class TestUnenrichedAndExtra:
    """Exercise unenriched and extra behavior."""

    def test_unenriched_marked_and_unchanged(self):
        """Check unenriched marked and unchanged."""
        rec = _geo_rec()
        r = enrich_observations([rec], []).observations[0]
        assert r.provenance["enriched"] is False
        # Fields unchanged from the provisional record.
        assert r.channels == rec.channels
        assert r.product == rec.product
        assert r.product_created is None
        assert r.height == rec.height and r.width == rec.width
        assert r.quality_flags == {}

    def test_extra_inspections_audited_not_dropped(self):
        """Check extra inspections audited not dropped."""
        extra = _geo_insp(uri="goes-east/AL9999999/ghost.nc")
        res = enrich_observations([_geo_rec()], [extra, _geo_insp()])
        assert res.summary["extra_inspections_count"] == 1
        assert len(res.extra_inspections) == 1
        assert res.extra_inspections[0]["uri"] == "goes-east/AL9999999/ghost.nc"
        assert res.extra_inspections[0]["modality"] == "geo"
        assert res.extra_inspections[0]["product"] == "ABI_CMI"


class TestValidation:
    """Exercise validation behavior."""

    def test_duplicate_inspection_uri_rejected(self):
        """Check duplicate inspection URI rejected."""
        with pytest.raises(EnrichmentError, match="duplicate inspection uri"):
            enrich_observations([_geo_rec()], [_geo_insp(), _geo_insp()])

    def test_modality_mismatch_rejected(self):
        """Check modality mismatch rejected."""
        sar_insp = _geo_insp()
        sar_insp["modality"] = "sar"  # same uri, wrong modality
        with pytest.raises(EnrichmentError, match="modality mismatch"):
            enrich_observations([_geo_rec()], [sar_insp])

    def test_load_inspections_rejects_non_list(self, confined_tmp):
        """Check load inspections rejects non list."""
        _write_audit(confined_tmp)
        p = confined_tmp / "insp.json"
        p.write_text(json.dumps({"uri": "x"}), encoding="utf-8")
        with pytest.raises(EnrichmentError, match="must be a JSON list"):
            load_inspections(p)

    def test_load_inspections_rejects_missing_uri(self, confined_tmp):
        """Check load inspections rejects missing URI."""
        _write_audit(confined_tmp)
        p = confined_tmp / "insp.json"
        p.write_text(json.dumps([{"modality": "geo"}]), encoding="utf-8")
        with pytest.raises(EnrichmentError, match="must be dicts with a 'uri' key"):
            load_inspections(p)

    def test_load_inspections_rejects_duplicate_uri(self, confined_tmp):
        """Check load inspections rejects duplicate URI."""
        _write_audit(confined_tmp, files=2)
        p = confined_tmp / "insp.json"
        p.write_text(json.dumps([_geo_insp(), _geo_insp()]), encoding="utf-8")
        with pytest.raises(EnrichmentError, match="duplicate inspection uri"):
            load_inspections(p)

    def test_load_inspections_confined(self, tmp_path):
        """Check load inspections confined."""
        with pytest.raises(PathConfinementError):
            load_inspections(tmp_path / "escape.json")


class TestLoadInspectionsCompletionMarker:
    """Defect 2: load_inspections must require the sibling audit.json completion marker
    and validate it identifies a completed inspection run using the actual inspector
    audit schema (product + inspector_version + reconciling files count)."""

    def test_rejects_missing_audit(self, confined_tmp):
        """Check rejects missing audit."""
        p = confined_tmp / "insp.json"
        p.write_text(json.dumps([_geo_insp()]), encoding="utf-8")
        with pytest.raises(EnrichmentError, match="completion marker audit.json"):
            load_inspections(p)

    def test_rejects_unreadable_audit(self, confined_tmp):
        """Check rejects unreadable audit."""
        (confined_tmp / "audit.json").write_text("not json{", encoding="utf-8")
        p = confined_tmp / "insp.json"
        p.write_text(json.dumps([_geo_insp()]), encoding="utf-8")
        with pytest.raises(EnrichmentError, match="completion marker audit.json"):
            load_inspections(p)

    def test_rejects_wrong_product(self, confined_tmp):
        """Check rejects wrong product."""
        _write_audit(confined_tmp, product="not_an_inspection_audit")
        p = confined_tmp / "insp.json"
        p.write_text(json.dumps([_geo_insp()]), encoding="utf-8")
        with pytest.raises(EnrichmentError, match="not a completed inspection audit"):
            load_inspections(p)

    def test_rejects_wrong_inspector_version(self, confined_tmp):
        """Check rejects wrong inspector version."""
        _write_audit(confined_tmp, inspector_version="9.9.9-other")
        p = confined_tmp / "insp.json"
        p.write_text(json.dumps([_geo_insp()]), encoding="utf-8")
        with pytest.raises(EnrichmentError, match="inspector_version"):
            load_inspections(p)

    def test_rejects_inconsistent_files_count(self, confined_tmp):
        # audit says 1 file but inspections.json has 2 -> inconsistent evidence.
        """Check rejects inconsistent files count."""
        _write_audit(confined_tmp, files=1)
        p = confined_tmp / "insp.json"
        sar_insp = _insp(_sar_rec().uri, "sar", "owi-cm", safe=["wind_speed"])
        p.write_text(json.dumps([_geo_insp(), sar_insp]), encoding="utf-8")
        with pytest.raises(EnrichmentError, match="does not match inspections count"):
            load_inspections(p)

    def test_accepts_completed_artifact(self, confined_tmp):
        """Check accepts completed artifact."""
        _write_audit(confined_tmp, files=1)
        p = confined_tmp / "insp.json"
        p.write_text(json.dumps([_geo_insp()]), encoding="utf-8")
        data = load_inspections(p)
        assert len(data) == 1
        assert data[0]["uri"] == _geo_rec().uri

    def test_chunked_loader_and_compact_projection(self, confined_tmp):
        """Check chunked loader and compact projection."""
        _write_audit(confined_tmp, files=1)
        p = confined_tmp / "insp.json"
        entry = _geo_insp()
        entry["variables"] = [
            {"group": "", "name": f"field-{index}", "shape": [512, 512]}
            for index in range(100)
        ]
        p.write_text(json.dumps([entry]), encoding="utf-8")

        streamed = list(_iter_json_array(p, chunk_size=17))
        compact = load_compact_inspections(p)
        assert streamed[0]["variables"] == entry["variables"]
        assert compact[0]["uri"] == entry["uri"]
        assert "variables" not in compact[0]
        assert {d["name"] for d in compact[0]["dimensions"]} == {"x", "y"}

    @pytest.mark.skipif(
        not INSPECTIONS.is_file(),
        reason="four-file inspection artifact not available",
    )
    def test_accepts_real_four_file_artifact(self):
        """Check accepts real four file artifact."""
        data = load_inspections(INSPECTIONS)
        assert len(data) == 4
        assert {d["modality"] for d in data} == {"geo", "pmw", "sar"}


class TestProductCreated:
    """Exercise product created behavior."""

    def test_geo_from_date_created(self):
        """Check GEO from date created."""
        r = enrich_observations([_geo_rec()], [_geo_insp()]).observations[0]
        assert r.product_created == datetime(2024, 6, 17, 18, 10, 0, 600000, tzinfo=UTC)

    def test_sar_from_l2processing(self):
        """Check SAR from l2processing."""
        insp = _insp(
            _sar_rec().uri,
            "sar",
            "owi-cm",
            safe=["wind_speed"],
            time_metadata={"l2ProcessingUtcTime": "2026-05-19T19:17:31Z"},
            dimensions=[
                {"group": "", "name": "lat", "size": 555},
                {"group": "", "name": "lon", "size": 474},
            ],
        )
        r = enrich_observations([_sar_rec()], [insp]).observations[0]
        assert r.product_created == datetime(2026, 5, 19, 19, 17, 31, tzinfo=UTC)
        assert r.provenance["product_created_source"] == "l2ProcessingUtcTime"

    def test_sar_owi_ca_no_product_created(self):
        # owi-ca exposes neither l2ProcessingUtcTime nor measurementDate.
        """Check SAR owi ca no product created."""
        insp = _insp(
            _sar_rec().uri,
            "sar",
            "owi-ca",
            safe=["wind_speed"],
            dimensions=[
                {"group": "", "name": "y", "size": 1000},
                {"group": "", "name": "x", "size": 1000},
            ],
        )
        r = enrich_observations([_sar_rec()], [insp]).observations[0]
        assert r.product_created is None
        assert r.provenance["product_created_set"] is False

    def test_unparseable_timestamp_yields_none(self):
        """Check unparseable timestamp yields none."""
        insp = _geo_insp(time_metadata={"date_created": "not-a-date"})
        r = enrich_observations([_geo_rec()], [insp]).observations[0]
        assert r.product_created is None

    def test_missing_timestamp_yields_none(self):
        """Check missing timestamp yields none."""
        insp = _geo_insp(time_metadata={})
        r = enrich_observations([_geo_rec()], [insp]).observations[0]
        assert r.product_created is None


class TestProductAndGrid:
    """Exercise product and grid behavior."""

    def test_pmw_canonical_selection_and_missing_mask_are_preserved(self):
        """Check PMW canonical selection and missing mask are preserved."""
        insp = _insp(
            _pmw_rec().uri,
            "pmw",
            "TC-PRIMED",
            safe=[
                "passive_microwave/S1/TB_36.5H",
                "passive_microwave/S1/TB_36.5V",
            ],
        )
        insp["selected_channel_candidates"] = [
            "passive_microwave/S1/TB_36.5H",
            "passive_microwave/S1/TB_36.5V",
        ]
        insp["channel_mask"] = {"37H": True, "37V": True, "89H": False, "89V": False}
        insp["channel_selection"] = {
            "89H": {"selected_field": "", "available": False},
            "89V": {"selected_field": "", "available": False},
        }
        result = enrich_observations([_pmw_rec()], [insp])
        record = result.observations[0]
        assert record.channels == insp["selected_channel_candidates"]
        assert record.channel_mask == insp["channel_mask"]
        assert record.provenance["channels_source"] == "content:pmw_canonical_selection"

    def test_product_overridden_when_confident(self):
        """Check product overridden when confident."""
        r = enrich_observations([_geo_rec()], [_geo_insp()]).observations[0]
        assert r.product == "ABI_CMI"  # was "CMI"

    def test_product_preserved_when_uncertain(self):
        # PMW 'TC-PRIMED?' is an uncertain content product -> keep manifest 'TC-PRIMED'.
        """Check product preserved when uncertain."""
        insp = _insp(
            _pmw_rec().uri,
            "pmw",
            "TC-PRIMED?",
            safe=["TB_36.5H"],
            time_metadata={"date_created": "2025-05-12T16:58:37.504Z"},
        )
        r = enrich_observations([_pmw_rec()], [insp]).observations[0]
        assert r.product == "TC-PRIMED"

    def test_sar_owi_cm_grid_dims_from_lat_lon(self):
        """Check SAR owi cm grid dims from lat lon."""
        insp = _insp(
            _sar_rec().uri,
            "sar",
            "owi-cm",
            safe=["wind_speed"],
            dimensions=[
                {"group": "", "name": "lat", "size": 555},
                {"group": "", "name": "lon", "size": 474},
                {"group": "", "name": "time", "size": 1},
            ],
        )
        r = enrich_observations([_sar_rec()], [insp]).observations[0]
        assert r.height == 555 and r.width == 474

    def test_sar_owi_ca_grid_dims_from_y_x(self):
        """Check SAR owi ca grid dims from y x."""
        insp = _insp(
            _sar_rec().uri,
            "sar",
            "owi-ca",
            safe=["wind_speed"],
            dimensions=[
                {"group": "", "name": "y", "size": 1000},
                {"group": "", "name": "x", "size": 1000},
                {"group": "", "name": "time", "size": "UNLIMITED"},
                {"group": "", "name": "quad", "size": 4},
            ],
        )
        r = enrich_observations([_sar_rec()], [insp]).observations[0]
        assert r.height == 1000 and r.width == 1000

    def test_pmw_no_single_grid_dims_unchanged(self):
        # PMW dims are per-swath (scan/pixel in groups), no root grid -> unchanged (0).
        """Check PMW no single grid dims unchanged."""
        insp = _insp(
            _pmw_rec().uri,
            "pmw",
            "TC-PRIMED",
            safe=["TB_36.5H"],
            dimensions=[
                {"group": "passive_microwave/S1", "name": "scan", "size": 3},
                {"group": "passive_microwave/S1", "name": "pixel", "size": 4},
            ],
            time_metadata={"date_created": "2025-05-12T16:58:37.504Z"},
        )
        r = enrich_observations([_pmw_rec()], [insp]).observations[0]
        assert r.height == 0 and r.width == 0

    def test_unlimited_dim_not_used_as_grid(self):
        """Check unlimited dim not used as grid."""
        insp = _insp(
            _sar_rec().uri,
            "sar",
            "owi-cm",
            safe=["wind_speed"],
            dimensions=[{"group": "", "name": "time", "size": "UNLIMITED"}],
        )
        r = enrich_observations([_sar_rec()], [insp]).observations[0]
        assert r.height == 0 and r.width == 0


# --------------------------------------------------------------------------- #
# Manifest wiring (default unchanged + enrichment path)
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(
    not (TOY_ROOT.is_dir() and INSPECTIONS.is_file()),
    reason="requires the toy satellite data and inspections",
)
class TestManifestWiring:
    """Exercise manifest wiring behavior."""

    def _cfg(self, tmp_path, *, inspections_path=None) -> IndexerConfig:
        """Prepare the cfg fixture."""
        return IndexerConfig(
            data_root=TOY_ROOT,
            modalities=("geo", "pmw", "sar"),
            output_dir=tmp_path / "out",
            inspections_path=inspections_path,
        )

    def test_default_build_unchanged_no_enrichment_key(self, tmp_path):
        # Without inspections_path the audit has no 'enrichment' section and no record
        # carries an 'enriched' provenance key (behavior identical to pre-enrichment).
        """Check default build unchanged no enrichment key."""
        result = build_manifest(self._cfg(tmp_path), run_id="t")
        assert "enrichment" not in result.audit
        assert "enriched" not in result.audit["totals"]
        assert all("enriched" not in r.provenance for r in result.observations)

    def test_enrichment_audit_section_present(self, tmp_path):
        """Check enrichment audit section present."""
        result = build_manifest(self._cfg(tmp_path, inspections_path=INSPECTIONS), run_id="t")
        assert "enrichment" in result.audit
        en = result.audit["enrichment"]
        assert en["enabled"] is True
        assert en["inspections_count"] == 4
        assert en["matched_count"] == 3
        assert en["extra_inspections_count"] == 1
        assert result.audit["totals"]["enriched"] == 3

    def test_extra_inspection_is_l2_sar_fix_owi_ca(self, tmp_path):
        """Check extra inspection is l2 SAR fix owi ca."""
        result = build_manifest(self._cfg(tmp_path, inspections_path=INSPECTIONS), run_id="t")
        extras = result.audit["enrichment"]["extra_inspections"]
        assert len(extras) == 1
        assert extras[0]["uri"].startswith("cyclobs/l2-sar-fix/")
        assert extras[0]["product"] == "owi-ca"  # NOT an operational-fix source

    def test_reconciliation_unchanged(self, tmp_path):
        """Check reconciliation unchanged."""
        plain = build_manifest(self._cfg(tmp_path), run_id="p")
        enr = build_manifest(self._cfg(tmp_path, inspections_path=INSPECTIONS), run_id="e")
        # Enrichment mutates fields only; counts are identical.
        assert len(enr.observations) == len(plain.observations)
        assert len(enr.exclusions) == len(plain.exclusions)
        assert len(enr.observations) + len(enr.exclusions) == 9181 + 20

    def test_all_records_marked_enriched_flag(self, tmp_path):
        """Check all records marked enriched flag."""
        result = build_manifest(self._cfg(tmp_path, inspections_path=INSPECTIONS), run_id="t")
        flags = [r.provenance.get("enriched") for r in result.observations]
        assert flags.count(True) == 3
        assert flags.count(False) == len(result.observations) - 3
        assert all(f in (True, False) for f in flags)

    def test_enriched_records_preserve_invariants(self, tmp_path):
        """Check enriched records preserve invariants."""
        result = build_manifest(self._cfg(tmp_path, inspections_path=INSPECTIONS), run_id="t")
        for r in result.observations:
            # Availability/center/coverage invariants hold for every record.
            assert r.available_at is None
            assert r.center_source == "filename_unknown"
            assert r.is_center_causal is False
            assert r.coverage_fraction == 0.0

    def test_geo_record_enriched_from_content(self, tmp_path):
        """Check GEO record enriched from content."""
        result = build_manifest(self._cfg(tmp_path, inspections_path=INSPECTIONS), run_id="t")
        geo_uri = (
            "goes-east/AL012024/20240617180021_AL012024_[+19.911deg_-92.700deg]_512_patch.nc"
        )
        r = next(r for r in result.observations if r.uri == geo_uri)
        assert r.provenance["enriched"] is True
        assert r.product == "ABI_CMI"
        assert r.channels == [f"CMI_C{i:02d}" for i in range(1, 17)]
        assert r.channel_mask == {c: True for c in r.channels}
        assert r.product_created == datetime(2024, 6, 17, 18, 10, 0, 600000, tzinfo=UTC)
        assert r.height == 512 and r.width == 512
        # quality_flags preserved empty; names in provenance only, never values.
        assert r.quality_flags == {}
        assert "mask_binary" in r.provenance["quality_field_names"]
        # Identity/acquisition preserved.
        assert r.observation_id.startswith("geo-AL012024-")
        assert r.sensor == "ABI" and r.source == "GOES-East_ABI"
        assert r.acquisition_end == datetime(2024, 6, 17, 18, 0, 21, tzinfo=UTC)

    def test_sar_owi_cm_record_enriched_from_content(self, tmp_path):
        """Check SAR owi cm record enriched from content."""
        result = build_manifest(self._cfg(tmp_path, inspections_path=INSPECTIONS), run_id="t")
        sar_uri = (
            "cyclobs/l2-sar-ovw/AL012024/"
            "rcm1-sclnd-owi-cm-20240620t004603-20240620t004719-00003-xxxxx_ll_gd.nc"
        )
        r = next(r for r in result.observations if r.uri == sar_uri)
        assert r.provenance["enriched"] is True
        assert r.product == "owi-cm"
        assert r.channels == ["wind_speed"]
        assert r.product_created == datetime(2026, 5, 19, 19, 17, 31, tzinfo=UTC)
        assert r.height == 555 and r.width == 474
        # NWP ancillary excluded, not exposed.
        assert "ancillary_wind_speed" not in r.channels
        assert r.provenance["exclusion_reasons"].get("nwp_ancillary") == 2

    def test_pmw_record_enriched_from_content(self, tmp_path):
        """Check PMW record enriched from content."""
        result = build_manifest(self._cfg(tmp_path, inspections_path=INSPECTIONS), run_id="t")
        pmw_uri = (
            "tc-primed/AL012024/"
            "TCPRIMED_v01r01-final_AL012024_AMSR2_GCOMW1_064283_20240617194428.nc"
        )
        r = next(r for r in result.observations if r.uri == pmw_uri)
        assert r.provenance["enriched"] is True
        assert r.product == "TC-PRIMED"
        assert all(c.startswith("passive_microwave/S") for c in r.channels)
        assert r.product_created == datetime(2025, 5, 12, 16, 58, 37, 504000, tzinfo=UTC)
        # PMW has no single root grid -> height/width unchanged (0).
        assert r.height == 0 and r.width == 0
        # Best-track target/position excluded, not exposed.
        assert r.provenance["excluded_field_count"] > 0
        assert "best_track_target" in r.provenance["exclusion_reasons"]
        assert "best_track_position" in r.provenance["exclusion_reasons"]
        assert not (set(r.channels) & set(r.provenance["excluded_field_names"]))

    def test_unenriched_record_keeps_spec_channels(self, tmp_path):
        # A GEO record with no matching inspection keeps its spec-default channels and
        # is explicitly marked unenriched.
        """Check unenriched record keeps spec channels."""
        result = build_manifest(self._cfg(tmp_path, inspections_path=INSPECTIONS), run_id="t")
        unenriched = [r for r in result.observations if r.provenance.get("enriched") is False]
        assert unenriched
        geo_un = next(r for r in unenriched if r.modality is Modality.GEO)
        assert geo_un.channels == [f"C{i:02d}" for i in range(1, 17)]
        assert geo_un.product == "CMI"
        assert geo_un.product_created is None


# Skip the whole wiring block when the bounded artifacts are unavailable (e.g. a fresh
# checkout without the toy dataset or the session-6 inspection artifact).


@pytest.mark.skipif(
    not (TOY_ROOT.is_dir() and INSPECTIONS.is_file()),
    reason="toy dataset or four-file inspection artifact not available",
)
class TestBoundedRealJoin:
    """Bounded real join of the existing four-file inspection artifact onto the toy
    manifest: 3 matched (GEO, PMW, SAR owi-cm), 1 extra (owi-ca under l2-sar-fix, which
    the manifest does not scan), reconciliation unchanged."""

    def test_join_counts_and_extras(self, tmp_path):
        """Check join counts and extras."""
        result = build_manifest(
            IndexerConfig(
                data_root=TOY_ROOT,
                modalities=("geo", "pmw", "sar"),
                output_dir=tmp_path / "out",
                inspections_path=INSPECTIONS,
            ),
            run_id="real",
        )
        en = result.audit["enrichment"]
        assert en["matched_count"] == 3
        assert en["extra_inspections_count"] == 1
        assert [e["product"] for e in en["extra_inspections"]] == ["owi-ca"]
        # Reconciliation: 9181 obs + 20 exclusions = 9201 source files.
        assert len(result.observations) + len(result.exclusions) == 9201


# --------------------------------------------------------------------------- #
# CLI wiring
# --------------------------------------------------------------------------- #


@pytest.mark.skipif(
    not (TOY_ROOT.is_dir() and INSPECTIONS.is_file()),
    reason="requires the toy satellite data and inspections",
)
class TestEnrichCli:
    """Exercise enrich CLI behavior."""

    def test_cli_enrichment_flag_runs_and_reports(self, capsys):
        """Check CLI enrichment flag runs and reports."""
        from aifs_tcint.cli import main

        rc = main(
            [
                "build-manifest",
                "--seed",
                "424242",
                "--modalities",
                "sar",
                "--inspections",
                str(INSPECTIONS),
            ]
        )
        assert rc == 0
        out = capsys.readouterr().out
        assert "enrichment:" in out
        run_dir = Path(out.splitlines()[0].split("manifest:")[1].strip())
        audit = json.loads((run_dir / "audit.json").read_text(encoding="utf-8"))
        assert audit["enrichment"]["enabled"] is True
        # sar-only manifest: only owi-cm under l2-sar-ovw matches; the rest are extra.
        assert audit["enrichment"]["matched_count"] == 1
        assert audit["enrichment"]["extra_inspections_count"] == 3

    def test_cli_default_has_no_enrichment_line(self, capsys):
        """Check CLI default has no enrichment line."""
        from aifs_tcint.cli import main

        rc = main(["build-manifest", "--seed", "424242", "--modalities", "sar"])
        assert rc == 0
        assert "enrichment:" not in capsys.readouterr().out
