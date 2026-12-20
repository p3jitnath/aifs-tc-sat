"""Tests for the metadata-only NetCDF content inspector (aifs_tcint.observations.inspect_nc).

Synthetic contract tests build tiny NetCDF files that mimic each modality's schema so
the contract (channels, exclusions, coordinates, time/coverage, no causal center, no
leakage in safe channels) is pinned hermetically and deterministically. A separate
bounded smoke test inspects a few real toy-dataset files and is skipped if those files
are absent.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from aifs_tcint.observations.inspect_nc import (
    INSPECTOR_VERSION,
    InspectionError,
    _check_no_exposed_exclusions,
    _pmw_channel_selection,
    discover_netcdf_files,
    finalize_inspection_batches,
    infer_modality,
    inspect_file,
    inspect_files,
    write_inspection_batch,
    write_inspections,
)
from aifs_tcint.paths import PathConfinementError, data_root

TOY_ROOT = data_root() / "toy-dataset"

# --------------------------------------------------------------------------- #
# Synthetic NetCDF builders (tiny, hermetic). Write under confined_tmp.
# --------------------------------------------------------------------------- #


def _make_geo(root: Path) -> Path:
    """Make GEO for the test case."""
    from netCDF4 import Dataset

    p = root / "geo_patch.nc"
    p.parent.mkdir(parents=True, exist_ok=True)
    ds = Dataset(p, "w")
    ds.createDimension("y", 4)
    ds.createDimension("x", 4)
    ds.createDimension("channel", 2)
    ds.createDimension("angle", 2)
    t = ds.createVariable("t", "i8", ())
    t.units = "days since 2024-06-17 18:00:21.4"
    t[...] = 0
    ds.createVariable("y", "f4", ("y",))
    ds.createVariable("x", "f4", ("x",))
    ch = ds.createVariable("channel", str, ("channel",))
    ch[:] = np.array(["CMI_C01", "CMI_C02"])
    ds.createVariable("data", "u2", ("channel", "y", "x"))
    ds.createVariable("latitude", "u2", ("y", "x"))
    ds.createVariable("longitude", "u2", ("y", "x"))
    ds.createVariable("sat_angle", "u2", ("angle", "y", "x"))
    mb = ds.createVariable("mask_binary", "u1", ("y", "x"))
    mb.flag_values = np.array([0, 1], dtype="u1")
    mb.flag_meanings = "clear_or_probably_clear cloudy_or_probably_cloudy"
    dqf = ds.createVariable("height_DQF", "u1", ("y", "x"))
    dqf.flag_values = np.array([0, 1, 2, 3], dtype="u1")
    ds.title = "ABI L2 Cloud and Moisture Imagery"
    ds.platform_ID = "G16"
    ds.orbital_slot = "GOES-East"
    ds.instrument_type = "GOES-R Series Advanced Baseline Imager (ABI)"
    ds.spatial_resolution = "2km at nadir"
    ds.time_coverage_start = "2024-06-17T18:00:21.4Z"
    ds.time_coverage_end = "2024-06-17T18:09:53.3Z"
    ds.date_created = "2024-06-17T18:10:00.6Z"
    ds.dataset_name = "OR_ABI-L2-MCMIPF-M6_G16_s20241691800214.nc"
    ds.Conventions = "CF-1.7"
    ds.close()
    return p


def _make_pmw(root: Path) -> Path:
    """Make PMW for the test case."""
    from netCDF4 import Dataset

    p = root / "tcprimed_overpass.nc"
    p.parent.mkdir(parents=True, exist_ok=True)
    ds = Dataset(p, "w")
    ds.title = "TC PRIMED"
    ds.date_created = "2025-05-12T16:58:37.504Z"
    ds.date_issued = "2024-07-01T18:00:00.000Z"
    ds.product_version = "v01r01-final"
    ds.Conventions = "CF-1.11, ACDD-1.3"
    ds.data_groups = "overpass_metadata overpass_storm_metadata passive_microwave infrared"

    om = ds.createGroup("overpass_metadata")
    om.createDimension("time", 1)
    ot = om.createVariable("time", "i8", ("time",))
    ot.units = "seconds since 1970-01-01T00:00:00Z"
    ot[:] = np.array([1718653468])
    om.createVariable("coverage_fraction", "i2", ("time",))
    om.variables["coverage_fraction"].units = "%"
    om.variables["coverage_fraction"][:] = np.array([8500])
    om.createVariable("instrument_name", str, ("time",))
    om.variables["instrument_name"][:] = np.array(["AMSR2"])
    om.source = "1C.GCOMW1.AMSR2.XCAL2016-V.20240617-S191516-E205408.064283.V07A.HDF5"

    osm = ds.createGroup("overpass_storm_metadata")
    osm.createDimension("time", 1)
    osm.createDimension("intensity_change_periods", 9)
    osm.createVariable("time", "i8", ("time",)).units = "seconds since 1970-01-01T00:00:00Z"
    osm.createVariable("storm_latitude", "f4", ("time",))
    osm.createVariable("storm_longitude", "f4", ("time",))
    osm.createVariable("intensity", "i2", ("time",))
    osm.createVariable("central_min_pressure", "i2", ("time",))
    osm.createVariable("intensity_change", "i2", ("intensity_change_periods",))
    osm.createVariable("intensity_change_times", "i8", ("intensity_change_periods",))
    osm.createVariable("intensity_change_periods", "i1", ("intensity_change_periods",))
    osm.createVariable("development_level", str, ("time",))
    osm.createVariable("distance_to_land", "f4", ("time",))
    osm.createVariable("storm_speed", "i2", ("time",))
    osm.createVariable("storm_heading", "i2", ("time",))

    pm = ds.createGroup("passive_microwave")
    s1 = pm.createGroup("S1")
    s1.createDimension("scan", 3)
    s1.createDimension("pixel", 4)
    s1.createVariable("latitude", "f4", ("scan", "pixel"))
    s1.createVariable("longitude", "f4", ("scan", "pixel"))
    s1.createVariable("x", "f8", ("scan", "pixel"))
    s1.createVariable("y", "f8", ("scan", "pixel"))
    s1.createVariable("TB_36.5H", "f4", ("scan", "pixel"))
    s1.createVariable("TB_36.5V", "f4", ("scan", "pixel"))
    s1.createVariable("TB_89.0H", "f4", ("scan", "pixel"))
    s1.createVariable("TB_89.0V", "f4", ("scan", "pixel"))
    st = s1.createVariable("surface_type", "i2", ("scan", "pixel"))
    st.coordinates = "latitude longitude"
    ds.close()
    return p


def _make_sar_ovw(root: Path) -> Path:
    """Make SAR ovw for the test case."""
    from netCDF4 import Dataset

    p = root / "sar_owv.nc"
    p.parent.mkdir(parents=True, exist_ok=True)
    ds = Dataset(p, "w")
    ds.createDimension("time", 1)
    ds.createDimension("lon", 4)
    ds.createDimension("lat", 4)
    t = ds.createVariable("time", "i8", ("time",))
    t.units = "days since 2024-06-20 00:46:41"
    t[:] = np.array([0])
    ds.createVariable("lon", "f8", ("lon",))
    ds.createVariable("lat", "f8", ("lat",))
    ds.createVariable("wind_speed", "f4", ("time", "lat", "lon"))
    ds.createVariable("wind_from_direction", "f4", ("time", "lat", "lon"))
    ql = ds.createVariable("quality_level", "i1", ("time", "lat", "lon"))
    ql.flag_values = np.array([0, 1, 2, 3, 4], dtype="i1")
    ql.flag_meanings = "no_data bad suspect acceptable best"
    ds.createVariable("rejection_flag", "i1", ("time", "lat", "lon"))
    ds.createVariable("heterogeneity_mask", "f4", ("time", "lat", "lon"))
    ds.createVariable("mask_nrcs_co", "i4", ("time", "lat", "lon"))
    ds.createVariable("mask_nrcs_cross", "i4", ("time", "lat", "lon"))
    ds.createVariable("ancillary_wind_speed", "f4", ("time", "lat", "lon"))
    ds.createVariable("ancillary_wind_from_direction", "f4", ("time", "lat", "lon"))
    ds.title = "SAR ocean surface wind field"
    ds.measurementDate = "2024-06-20T00:46:41Z"
    ds.l2ProcessingUtcTime = "2026-05-19T19:17:31Z"
    ds.sourceProduct = "RCM1_OK3122910_PK3127940_1_SCLND_20240620_004605_VV_VH_GRD"
    ds.missionName = "RADARSAT Constellation 1"
    ds.polarization = "VH VV"
    ds.footprint = "POLYGON((-99.97 20.51, -96.58 21.06, -97.36 25.63, -99.97 20.51))"
    ds.coverage = "515km * 358km (line * sample )"
    ds.Conventions = "CF-1.6"
    ds.close()
    return p


def _make_sar_fix(root: Path) -> Path:
    """Make SAR fix for the test case."""
    from netCDF4 import Dataset

    p = root / "sar_fix_crop.nc"
    p.parent.mkdir(parents=True, exist_ok=True)
    ds = Dataset(p, "w")
    ds.createDimension("time", None)  # UNLIMITED
    ds.createDimension("x", 4)
    ds.createDimension("y", 4)
    ds.createDimension("quad", 4)
    t = ds.createVariable("time", "i8", ("time",))
    t.units = "days since 2023-01-16 22:09:45"
    t[:] = np.array([0])
    ds.createVariable("x", "i8", ("x",))
    ds.createVariable("y", "i8", ("y",))
    ds.createVariable("quad", "i1", ("quad",))
    ds.createVariable("lon", "f4", ("time", "y", "x"))
    ds.createVariable("lat", "f4", ("time", "y", "x"))
    ds.createVariable("wind_speed", "f4", ("time", "y", "x"))
    ds.createVariable("quality_level", "f4", ("time", "y", "x"))
    ds.createVariable("heterogeneity_mask", "f4", ("time", "y", "x"))
    ds.createVariable("mask_nrcs_co", "f4", ("time", "y", "x"))
    ds.createVariable("ancillary_wind_speed", "f4", ("time", "y", "x"))
    ds.createVariable("ancillary_wind_from_direction", "f4", ("time", "y", "x"))
    ds.createVariable("msw_ibt", "i8", ())
    ds.createVariable("mslp_ibt", "f4", ())
    ds.createVariable("lon_storm_center_ibt", "f4", ())
    ds.createVariable("lat_storm_center_ibt", "f4", ())
    ds.createVariable("rmw_ibt", "f4", ())
    ds.createVariable("r64_geo_quadrant_ibt", "f4", ("quad",))
    ds.createVariable("storm_cat_ibt", str, ())
    ds.createVariable("storm_id_ibt", str, ())
    # `+`-suffixed IBTrACS-derived name (synthetic uses _plus; real files use `+`).
    ds.createVariable("rmx_ck22_ibt_plus", "f4", ())
    ds.createVariable("lon_storm_center", "f4", ())
    ds.createVariable("lat_storm_center", "f4", ())
    ds.createVariable("center_quality_flag", "f4", ())
    ds.title = "SAR ocean surface wind field"
    ds.setncattr("Storm ID", "al012023")
    ds.setncattr("Track source file", "bal012023.dat")
    ds.setncattr("Source satellite file", "s1a-iw-owi-cm-20230116t220908-059CF8_sw.nc")
    ds.setncattr("Satellite mission", "SENTINEL-1 A")
    ds.close()
    return p


# --------------------------------------------------------------------------- #
# Per-modality synthetic contract tests
# --------------------------------------------------------------------------- #


class TestGeoSynthetic:
    """Exercise GEO synthetic behavior."""

    def test_product_and_channels(self, confined_tmp):
        """Check product and channels."""
        p = _make_geo(confined_tmp)
        insp = inspect_file(p, "geo", confined_tmp)
        assert insp.modality == "geo"
        assert insp.product == "ABI_CMI"
        assert insp.format == "NetCDF4"
        assert insp.safe_channel_candidates == ["CMI_C01", "CMI_C02"]
        assert insp.uri == "geo_patch.nc"

    def test_no_causal_center_and_no_exclusions(self, confined_tmp):
        """Check no causal center and no exclusions."""
        insp = inspect_file(_make_geo(confined_tmp), "geo", confined_tmp)
        assert insp.center_source == "filename_unknown"
        assert insp.is_center_causal is False
        assert insp.excluded_fields == {}

    def test_quality_spatial_time_coverage(self, confined_tmp):
        """Check quality spatial time coverage."""
        insp = inspect_file(_make_geo(confined_tmp), "geo", confined_tmp)
        assert "mask_binary" in insp.quality_mask_fields
        assert "height_DQF" in insp.quality_mask_fields
        for f in ("latitude", "longitude", "x", "y"):
            assert f in insp.spatial_coordinate_fields
        assert insp.time_metadata["time_coverage_start"] == "2024-06-17T18:00:21.4Z"
        assert insp.time_metadata["date_created"] == "2024-06-17T18:10:00.6Z"
        assert insp.coverage_metadata["spatial_resolution"] == "2km at nadir"
        assert insp.coverage_metadata["grid_dims"]["channel"] == 2


class TestPmwSynthetic:
    """Exercise PMW synthetic behavior."""

    def test_product_and_tb_channels(self, confined_tmp):
        """Check product and tb channels."""
        insp = inspect_file(_make_pmw(confined_tmp), "pmw", confined_tmp)
        assert insp.product == "TC-PRIMED"
        assert "passive_microwave/S1/TB_36.5H" in insp.safe_channel_candidates
        assert "passive_microwave/S1/TB_89.0V" in insp.safe_channel_candidates
        assert all(c.startswith("passive_microwave/S") for c in insp.safe_channel_candidates)

    def test_common_channels_are_selected_with_presence_mask(self, confined_tmp):
        """Check common channels are selected with presence mask."""
        insp = inspect_file(_make_pmw(confined_tmp), "pmw", confined_tmp)
        assert insp.selected_channel_candidates == [
            "passive_microwave/S1/TB_36.5H",
            "passive_microwave/S1/TB_36.5V",
            "passive_microwave/S1/TB_89.0H",
            "passive_microwave/S1/TB_89.0V",
        ]
        assert insp.channel_mask == {channel: True for channel in ("37H", "37V", "89H", "89V")}
        assert insp.channel_selection["37H"]["source_channel"] == "TB_36.5H"
        assert insp.provenance["pmw_sensor"] == "AMSR2"

    def test_best_track_fields_excluded_not_in_safe(self, confined_tmp):
        """Check best track fields excluded not in safe."""
        insp = inspect_file(_make_pmw(confined_tmp), "pmw", confined_tmp)
        ex = insp.excluded_fields
        assert ex["overpass_storm_metadata/storm_latitude"] == "best_track_position"
        assert ex["overpass_storm_metadata/storm_longitude"] == "best_track_position"
        assert ex["overpass_storm_metadata/intensity"] == "best_track_target"
        assert ex["overpass_storm_metadata/central_min_pressure"] == "best_track_target"
        assert ex["overpass_storm_metadata/intensity_change"] == "future_intensity_leakage"
        assert (
            ex["overpass_storm_metadata/intensity_change_times"] == "future_intensity_leakage"
        )
        assert ex["overpass_storm_metadata/storm_speed"] == "best_track_motion"
        assert ex["overpass_storm_metadata/development_level"] == "best_track_metadata"
        # intensity_change_periods is just hour labels -> NOT excluded
        assert "overpass_storm_metadata/intensity_change_periods" not in ex
        # Swath geolocation is safe and NOT excluded.
        assert "passive_microwave/S1/latitude" in insp.spatial_coordinate_fields
        assert "passive_microwave/S1/latitude" not in ex

    def test_coverage_and_time(self, confined_tmp):
        """Check coverage and time."""
        insp = inspect_file(_make_pmw(confined_tmp), "pmw", confined_tmp)
        assert insp.coverage_metadata["coverage_fraction_raw"] == [8500]
        assert insp.coverage_metadata["swath_groups"] == ["S1"]
        assert insp.time_metadata["date_created"] == "2025-05-12T16:58:37.504Z"
        assert insp.time_metadata["overpass_source"].startswith("1C.GCOMW1.AMSR2")
        assert insp.is_center_causal is False

    def test_ssmis_aliases_its_declared_source_frequency(self):
        """Check ssmis aliases its declared source frequency."""
        safe = [
            "passive_microwave/S2/TB_37.0H",
            "passive_microwave/S2/TB_37.0V",
            "passive_microwave/S4/TB_91.665H",
            "passive_microwave/S4/TB_91.665V",
        ]
        selected, mask, selection = _pmw_channel_selection(safe, "SSMIS")
        assert selected == safe
        assert mask == {channel: True for channel in ("37H", "37V", "89H", "89V")}
        assert selection["89H"]["source_channel"] == "TB_91.665H"

    def test_noncompatible_sensor_is_not_silently_substituted(self):
        """Check noncompatible sensor is not silently substituted."""
        safe = [
            "passive_microwave/S2/TB_37.0H",
            "passive_microwave/S2/TB_37.0V",
            "passive_microwave/S3/TB_85.5H",
            "passive_microwave/S3/TB_85.5V",
        ]
        selected, mask, _ = _pmw_channel_selection(safe, "TMI")
        assert selected == []
        assert mask == {channel: False for channel in ("37H", "37V", "89H", "89V")}


class TestSarOvwSynthetic:
    """Exercise SAR ovw synthetic behavior."""

    def test_product_and_wind_field(self, confined_tmp):
        """Check product and wind field."""
        insp = inspect_file(_make_sar_ovw(confined_tmp), "sar", confined_tmp)
        assert insp.product == "owi-cm"
        assert insp.safe_channel_candidates == ["wind_speed"]

    def test_nwp_ancillary_excluded(self, confined_tmp):
        """Check nwp ancillary excluded."""
        insp = inspect_file(_make_sar_ovw(confined_tmp), "sar", confined_tmp)
        assert insp.excluded_fields["ancillary_wind_speed"] == "nwp_ancillary"
        assert insp.excluded_fields["ancillary_wind_from_direction"] == "nwp_ancillary"
        assert len(insp.excluded_fields) == 2  # owi-cm has no IBTrACS fields

    def test_time_coverage_quality(self, confined_tmp):
        """Check time coverage quality."""
        insp = inspect_file(_make_sar_ovw(confined_tmp), "sar", confined_tmp)
        assert insp.time_metadata["measurementDate"] == "2024-06-20T00:46:41Z"
        assert insp.time_metadata["l2ProcessingUtcTime"] == "2026-05-19T19:17:31Z"
        assert "footprint" in insp.coverage_metadata
        for f in ("quality_level", "rejection_flag", "mask_nrcs_co", "mask_nrcs_cross"):
            assert f in insp.quality_mask_fields
        assert insp.is_center_causal is False


class TestSarFixSynthetic:
    """Exercise SAR fix synthetic behavior."""

    def test_product_is_owi_ca(self, confined_tmp):
        """Check product is owi ca."""
        insp = inspect_file(_make_sar_fix(confined_tmp), "sar", confined_tmp)
        assert insp.product == "owi-ca"  # detected via quad dim / _ibt fields

    def test_ibtracs_and_nwp_excluded(self, confined_tmp):
        """Check IBTrACS and nwp excluded."""
        insp = inspect_file(_make_sar_fix(confined_tmp), "sar", confined_tmp)
        ex = insp.excluded_fields
        assert ex["ancillary_wind_speed"] == "nwp_ancillary"
        assert ex["msw_ibt"] == "ibtracs_target"
        assert ex["mslp_ibt"] == "ibtracs_target"
        assert ex["lon_storm_center_ibt"] == "ibtracs_position"
        assert ex["lat_storm_center_ibt"] == "ibtracs_position"
        assert ex["rmw_ibt"] == "ibtracs_structure"
        assert ex["r64_geo_quadrant_ibt"] == "ibtracs_structure"
        assert ex["storm_cat_ibt"] == "ibtracs_metadata"
        assert ex["storm_id_ibt"] == "ibtracs_metadata"
        assert ex["rmx_ck22_ibt_plus"] == "ibtracs_derived"
        assert ex["lon_storm_center"] == "sar_derived_position"
        assert ex["lat_storm_center"] == "sar_derived_position"

    def test_no_product_created_for_owi_ca(self, confined_tmp):
        """Check no product created for owi ca."""
        insp = inspect_file(_make_sar_fix(confined_tmp), "sar", confined_tmp)
        # owi-ca does not expose measurementDate / l2ProcessingUtcTime.
        assert "measurementDate" not in insp.time_metadata
        assert "l2ProcessingUtcTime" not in insp.time_metadata
        assert insp.time_metadata["track_source_file"] == "bal012023.dat"

    def test_wind_speed_safe_and_not_excluded(self, confined_tmp):
        """Check wind speed safe and not excluded."""
        insp = inspect_file(_make_sar_fix(confined_tmp), "sar", confined_tmp)
        assert insp.safe_channel_candidates == ["wind_speed"]
        assert "wind_speed" not in insp.excluded_fields


# --------------------------------------------------------------------------- #
# Cross-cutting contract tests
# --------------------------------------------------------------------------- #


class TestInspectionContract:
    """Exercise inspection contract behavior."""

    def _all(self, confined_tmp):
        """Prepare the all fixture."""
        return [
            inspect_file(_make_geo(confined_tmp), "geo", confined_tmp),
            inspect_file(_make_pmw(confined_tmp), "pmw", confined_tmp),
            inspect_file(_make_sar_ovw(confined_tmp), "sar", confined_tmp),
            inspect_file(_make_sar_fix(confined_tmp), "sar", confined_tmp),
        ]

    def test_safe_disjoint_from_excluded(self, confined_tmp):
        """Check safe disjoint from excluded."""
        for insp in self._all(confined_tmp):
            assert not (set(insp.safe_channel_candidates) & set(insp.excluded_fields))

    def test_no_unsafe_marker_in_safe_channels(self, confined_tmp):
        """Check no unsafe marker in safe channels."""
        markers = (
            "_ibt",
            "ancillary_wind",
            "storm_latitude",
            "storm_longitude",
            "central_min_pressure",
            "intensity_change",
        )
        for insp in self._all(confined_tmp):
            for c in insp.safe_channel_candidates:
                lc = c.rsplit("/", 1)[-1].lower()
                for m in markers:
                    assert m not in lc, f"{m!r} in safe channel {c!r}"

    def test_never_claims_causal_center(self, confined_tmp):
        """Check never claims causal center."""
        for insp in self._all(confined_tmp):
            assert insp.is_center_causal is False
            assert insp.center_source == "filename_unknown"

    def test_metadata_only_no_field_values_in_variables(self, confined_tmp):
        # Variable entries carry dtype/dims/shape/attrs but never a loaded value.
        """Check metadata only no field values in variables."""
        for insp in self._all(confined_tmp):
            for v in insp.variables:
                assert set(v.keys()) == {"group", "name", "dtype", "dims", "shape", "attrs"}
                assert "value" not in v and "data" not in v

    def test_deterministic(self, confined_tmp):
        """Check deterministic."""
        for make, mod in [
            (_make_geo, "geo"),
            (_make_pmw, "pmw"),
            (_make_sar_ovw, "sar"),
            (_make_sar_fix, "sar"),
        ]:
            a = inspect_file(make(confined_tmp), mod, confined_tmp)
            b = inspect_file(make(confined_tmp), mod, confined_tmp)
            assert a.to_dict() == b.to_dict()

    def test_json_serializable(self, confined_tmp):
        """Check JSON serializable."""
        insp = inspect_file(_make_pmw(confined_tmp), "pmw", confined_tmp)
        s = json.dumps(insp.to_dict(), sort_keys=True)
        back = json.loads(s)
        assert back["product"] == "TC-PRIMED"
        assert back["modality"] == "pmw"

    def test_uri_is_relative_to_data_root(self, confined_tmp):
        """Check URI is relative to data root."""
        insp = inspect_file(_make_geo(confined_tmp), "geo", confined_tmp)
        assert insp.uri == "geo_patch.nc"
        assert "/" not in insp.uri

    def test_provenance_records_inspector_version(self, confined_tmp):
        """Check provenance records inspector version."""
        insp = inspect_file(_make_geo(confined_tmp), "geo", confined_tmp)
        assert insp.provenance["inspector"] == "aifs_tcint.inspect_nc"
        assert insp.provenance["inspector_version"] == INSPECTOR_VERSION

    def test_unsupported_modality_rejected(self, confined_tmp):
        """Check unsupported modality rejected."""
        p = _make_geo(confined_tmp)
        with pytest.raises(InspectionError):
            inspect_file(p, "era5", confined_tmp)

    def test_missing_file_rejected(self, confined_tmp):
        """Check missing file rejected."""
        with pytest.raises((InspectionError, FileNotFoundError)):
            inspect_file(confined_tmp / "does_not_exist.nc", "geo", confined_tmp)


class TestInferModality:
    """Exercise infer modality behavior."""

    def test_infers_from_path(self, confined_tmp):
        # Build a fake tree under confined_tmp to exercise the path-component mapping.
        """Check infers from path."""
        geo = confined_tmp / "goes-east" / "AL012024" / "f.nc"
        geo.parent.mkdir(parents=True)
        geo.touch()
        pmw = confined_tmp / "tc-primed" / "AL012024" / "f.nc"
        pmw.parent.mkdir(parents=True)
        pmw.touch()
        sar = confined_tmp / "cyclobs" / "l2-sar-ovw" / "AL012024" / "f.nc"
        sar.parent.mkdir(parents=True)
        sar.touch()
        assert infer_modality(geo, confined_tmp) == "geo"
        assert infer_modality(pmw, confined_tmp) == "pmw"
        assert infer_modality(sar, confined_tmp) == "sar"

    def test_unknown_path_rejected(self, confined_tmp):
        """Check unknown path rejected."""
        p = confined_tmp / "unknown_dir" / "f.nc"
        p.parent.mkdir(parents=True)
        p.touch()
        with pytest.raises(InspectionError):
            infer_modality(p, confined_tmp)


class TestFullTreeDiscovery:
    """Exercise full tree discovery behavior."""

    def test_discovers_all_declared_product_trees_deterministically(self, confined_tmp):
        """Check discovers all declared product trees deterministically."""
        relative_files = [
            "goes-east/AL012024/a.nc",
            "goes-west/AL012024/b.nc",
            "himawari/AL012024/c.nc",
            "tc-primed/AL012024/d.nc",
            "cyclobs/l2-sar-ovw/AL012024/e.nc",
            "cyclobs/l2-sar-fix/AL012024/f.nc",
            "paired-dataset-preprocessed/AL012024/g.nc",
        ]
        for relative in relative_files:
            path = confined_tmp / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        discovered = discover_netcdf_files(confined_tmp)
        assert [path.relative_to(confined_tmp).as_posix() for path in discovered] == sorted(
            relative_files[:-1]
        )


class TestInspectFilesAndWrite:
    """Exercise inspect files and write behavior."""

    def test_inspect_files_batch(self, confined_tmp):
        # Place files under modality-named subdirs so inference can locate them.
        """Check inspect files batch."""
        geo = _make_geo(confined_tmp / "goes-east" / "AL012024")
        sar = _make_sar_ovw(confined_tmp / "cyclobs" / "l2-sar-ovw" / "AL012024")
        results = inspect_files([geo, sar], confined_tmp)  # modality inferred
        assert [r.modality for r in results] == ["geo", "sar"]

    def test_write_inspections_atomic_and_confined(self, confined_tmp):
        """Check write inspections atomic and confined."""
        insp = inspect_file(_make_geo(confined_tmp), "geo", confined_tmp)
        out = confined_tmp / "out"
        paths = write_inspections([insp], out, run_id="t1")
        assert paths["inspections"].is_file()
        assert paths["audit_txt"].is_file()
        assert paths["audit"].is_file()
        assert paths["audit_txt"].read_text(encoding="utf-8").endswith("AUDIT_COMPLETE\n")
        # audit.json written last (completion marker); no .tmp leftovers.
        assert not list(out.glob("*.tmp"))
        data = json.loads(paths["inspections"].read_text(encoding="utf-8"))
        assert len(data) == 1 and data[0]["product"] == "ABI_CMI"
        audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
        assert audit["totals"]["files"] == 1
        assert audit["causal_centering_claim"] == "none"

    def test_resumable_batches_finalize_with_discovery_reconciliation(self, confined_tmp):
        """Check resumable batches finalize with discovery reconciliation."""
        insp = inspect_file(_make_geo(confined_tmp), "geo", confined_tmp)
        out = confined_tmp / "resumable"
        write_inspection_batch([insp], [], out, batch_index=0)
        paths = finalize_inspection_batches(
            out,
            run_id="resumable-run",
            discovery={
                "mode": "declared_full_tree",
                "data_root": str(confined_tmp),
                "discovered_files": 1,
            },
        )
        audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
        assert audit["totals"]["files"] == 1
        assert audit["totals"]["errors"] == 0
        assert audit["discovery"]["reconciles"] is True
        assert paths["audit_txt"].read_text(encoding="utf-8").endswith("AUDIT_COMPLETE\n")

    def test_finalize_rejects_noncontiguous_batch_indices(self, confined_tmp):
        """Check finalize rejects noncontiguous batch indices."""
        insp = inspect_file(_make_geo(confined_tmp), "geo", confined_tmp)
        out = confined_tmp / "noncontiguous"
        write_inspection_batch([insp], [], out, batch_index=0)
        write_inspection_batch([], [], out, batch_index=2)
        with pytest.raises(InspectionError, match="not contiguous"):
            finalize_inspection_batches(
                out,
                run_id="noncontiguous-run",
                discovery={"discovered_files": 1},
            )

    def test_finalize_rejects_batch_payload_index_mismatch(self, confined_tmp):
        """Check finalize rejects batch payload index mismatch."""
        insp = inspect_file(_make_geo(confined_tmp), "geo", confined_tmp)
        out = confined_tmp / "index-mismatch"
        batch_path = write_inspection_batch([insp], [], out, batch_index=0)
        payload = json.loads(batch_path.read_text(encoding="utf-8"))
        payload["batch_index"] = 9
        batch_path.write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(InspectionError, match="index mismatch"):
            finalize_inspection_batches(
                out,
                run_id="index-mismatch-run",
                discovery={"discovered_files": 1},
            )

    def test_finalize_rejects_unreconciled_batch_rows(self, confined_tmp):
        """Check finalize rejects unreconciled batch rows."""
        insp = inspect_file(_make_geo(confined_tmp), "geo", confined_tmp)
        out = confined_tmp / "unreconciled"
        write_inspection_batch([insp], [], out, batch_index=0)
        with pytest.raises(InspectionError, match="do not reconcile"):
            finalize_inspection_batches(
                out,
                run_id="unreconciled-run",
                discovery={"discovered_files": 2},
            )
        assert not (out / "audit.json").exists()

    def test_resume_rejects_changed_batch_size_before_writing(self, confined_tmp):
        """Check resume rejects changed batch size before writing."""
        from aifs_tcint.cli import main

        first = _make_geo(confined_tmp / "goes-east" / "A")
        _make_geo(confined_tmp / "goes-east" / "B")
        files = discover_netcdf_files(confined_tmp)
        root = confined_tmp.resolve()
        uris = [path.relative_to(root).as_posix() for path in files]
        discovery = {
            "mode": "declared_full_tree",
            "data_root": str(root),
            "directories": {"goes-east": 2},
            "by_modality": {"geo": 2},
            "discovered_files": 2,
            "file_list_sha256": hashlib.sha256("\n".join(uris).encode()).hexdigest(),
        }
        run = confined_tmp / "resume-run"
        run.mkdir()
        (run / "metadata.json").write_text(
            json.dumps(
                {
                    "command": "inspect-netcdf",
                    "run_id": "resume-run",
                    "extra": {"data_root": str(root)},
                }
            ),
            encoding="utf-8",
        )
        (run / "discovery.json").write_text(json.dumps(discovery), encoding="utf-8")
        insp = inspect_file(first, "geo", root)
        batch_path = write_inspection_batch([insp], [], run, batch_index=0)
        original_batch = batch_path.read_bytes()

        with pytest.raises(SystemExit, match="row count"):
            main(
                [
                    "inspect-netcdf",
                    "--all",
                    "--data-root",
                    str(root),
                    "--batch-size",
                    "2",
                    "--resume",
                    str(run),
                ]
            )

        assert batch_path.read_bytes() == original_batch
        assert not (run / "inspections.json").exists()
        assert not (run / "audit.json").exists()

    def test_write_rejects_outside_workspace(self, tmp_path, confined_tmp):
        """Check write rejects outside workspace."""
        insp = inspect_file(_make_geo(confined_tmp), "geo", confined_tmp)
        with pytest.raises(PathConfinementError):
            write_inspections([insp], tmp_path / "escape", run_id="t2")


# --------------------------------------------------------------------------- #
# Leakage guard + corrupt-file handling (supervisor regression tests)
# --------------------------------------------------------------------------- #


class TestLeakageGuard:
    """The guard that keeps excluded fields out of safe channels must raise
    InspectionError (not assert), so it survives ``python -O``."""

    def test_raises_on_disjoint_leak(self):
        """Check raises on disjoint leak."""
        with pytest.raises(InspectionError):
            _check_no_exposed_exclusions(["wind_speed"], {"wind_speed": "nwp_ancillary"})

    def test_raises_on_unsafe_marker(self):
        # An _ibt field must never be a safe channel, even if not in excluded.
        """Check raises on unsafe marker."""
        with pytest.raises(InspectionError):
            _check_no_exposed_exclusions(["msw_ibt"], {})

    def test_clean_passes(self):
        """Check clean passes."""
        _check_no_exposed_exclusions(["wind_speed"], {"ancillary_wind_speed": "x"})
        _check_no_exposed_exclusions([], {})

    def test_guard_survives_python_optimized(self):
        """assert statements are stripped under ``python -O``; the guard must still
        raise. Run in a subprocess with -O to prove it."""
        code = (
            "from aifs_tcint.observations.inspect_nc import "
            "_check_no_exposed_exclusions, InspectionError\n"
            "try:\n"
            "    _check_no_exposed_exclusions(['msw_ibt'], {})\n"
            "except InspectionError:\n"
            "    raise SystemExit(0)\n"
            "raise SystemExit(1)\n"
        )
        result = subprocess.run(
            [sys.executable, "-O", "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, result.stderr


class TestCorruptFileAndBatchContinuation:
    """Exercise corrupt file and batch continuation behavior."""

    def test_corrupt_file_raises_inspection_error(self, confined_tmp):
        # A non-NetCDF file must surface as InspectionError (netCDF4 raises OSError),
        # not an unhandled OSError that aborts a caller's batch.
        """Check corrupt file raises inspection error."""
        junk = confined_tmp / "junk.nc"
        junk.write_text("not a netcdf file")
        with pytest.raises(InspectionError):
            inspect_file(junk, "sar", confined_tmp)

    def test_cli_records_corrupt_file_and_continues_batch(self, capsys, confined_tmp):
        """Check CLI records corrupt file and continues batch."""
        from aifs_tcint.cli import main

        good = _make_sar_ovw(confined_tmp)
        junk = confined_tmp / "junk.nc"
        junk.write_text("not a netcdf file")
        rc = main(
            [
                "inspect-netcdf",
                "--seed",
                "7",
                "--data-root",
                str(confined_tmp),
                "--modality",
                "sar",
                str(good),
                str(junk),
            ]
        )
        assert rc == 1  # non-zero because one file failed
        out = capsys.readouterr().out
        assert "files:     1" in out
        assert "errors:    1" in out
        run_dir = Path(out.splitlines()[0].split("inspections:")[1].strip())
        audit = json.loads((run_dir / "audit.json").read_text(encoding="utf-8"))
        assert audit["totals"]["files"] == 1
        assert audit["totals"]["errors"] == 1
        assert len(audit["errors"]) == 1
        assert "InspectionError" in audit["errors"][0]["error"]
        # The good file's inspection was still written.
        insp = json.loads((run_dir / "inspections.json").read_text(encoding="utf-8"))
        assert len(insp) == 1
        assert insp[0]["product"] == "owi-cm"


# --------------------------------------------------------------------------- #
# Bounded real-file smoke test (skipped if representative files are absent)
# --------------------------------------------------------------------------- #


def _find_representative_real_files() -> dict[str, Path]:
    """Locate one representative file per modality/product under the toy dataset."""
    import glob

    geo = glob.glob(str(TOY_ROOT / "goes-east" / "*" / "*.nc"))
    pmw = [
        f
        for f in glob.glob(str(TOY_ROOT / "tc-primed" / "*" / "*.nc"))
        if "_env_" not in Path(f).name
    ]
    sar_ovw = glob.glob(str(TOY_ROOT / "cyclobs" / "l2-sar-ovw" / "*" / "*.nc"))
    sar_fix = glob.glob(str(TOY_ROOT / "cyclobs" / "l2-sar-fix" / "*" / "*_cyclone_gd.nc"))
    return {
        "geo": Path(geo[0]) if geo else None,
        "pmw": Path(pmw[0]) if pmw else None,
        "sar_ovw": Path(sar_ovw[0]) if sar_ovw else None,
        "sar_fix": Path(sar_fix[0]) if sar_fix else None,
    }


_REAL = _find_representative_real_files()


@pytest.mark.skipif(
    not all(_REAL.values()),
    reason="representative toy-dataset files not available",
)
class TestRealFileSmoke:
    """Bounded real-file smoke evidence: metadata-only, no leakage, no causal center.

    Inspects exactly four representative files (one per modality/product). Reads only
    variable metadata and tiny label/coordinate/scalar variables; never loads field
    arrays. Pins the same contract as the synthetic tests on real schemas.
    """

    def test_geo_real(self):
        """Check GEO real."""
        insp = inspect_file(_REAL["geo"], "geo", TOY_ROOT)
        assert insp.product == "ABI_CMI"
        assert len(insp.safe_channel_candidates) == 16
        assert insp.safe_channel_candidates[0] == "CMI_C01"
        assert insp.is_center_causal is False
        assert insp.excluded_fields == {}
        assert "date_created" in insp.time_metadata  # product_created source
        assert "time_coverage_start" in insp.time_metadata

    def test_pmw_real(self):
        """Check PMW real."""
        insp = inspect_file(_REAL["pmw"], "pmw", TOY_ROOT)
        assert insp.product == "TC-PRIMED"
        assert insp.safe_channel_candidates  # TB vars present
        assert all("TB_" in c for c in insp.safe_channel_candidates)
        # Best-track target/position must be excluded, never safe.
        assert "overpass_storm_metadata/intensity" in insp.excluded_fields
        assert "overpass_storm_metadata/central_min_pressure" in insp.excluded_fields
        assert "overpass_storm_metadata/storm_latitude" in insp.excluded_fields
        assert not (set(insp.safe_channel_candidates) & set(insp.excluded_fields))
        assert insp.is_center_causal is False

    def test_sar_ovw_real(self):
        """Check SAR ovw real."""
        insp = inspect_file(_REAL["sar_ovw"], "sar", TOY_ROOT)
        assert insp.product == "owi-cm"
        assert insp.safe_channel_candidates == ["wind_speed"]
        assert insp.excluded_fields["ancillary_wind_speed"] == "nwp_ancillary"
        assert insp.excluded_fields["ancillary_wind_from_direction"] == "nwp_ancillary"
        assert "footprint" in insp.coverage_metadata
        assert "l2ProcessingUtcTime" in insp.time_metadata
        assert insp.is_center_causal is False

    def test_sar_fix_real(self):
        """Check SAR fix real."""
        insp = inspect_file(_REAL["sar_fix"], "sar", TOY_ROOT)
        assert insp.product == "owi-ca"
        assert insp.safe_channel_candidates == ["wind_speed"]
        # IBTrACS target/position must be excluded.
        assert "msw_ibt" in insp.excluded_fields
        assert "mslp_ibt" in insp.excluded_fields
        assert "lon_storm_center_ibt" in insp.excluded_fields
        assert "lat_storm_center_ibt" in insp.excluded_fields
        # NWP ancillary excluded.
        assert insp.excluded_fields["ancillary_wind_speed"] == "nwp_ancillary"
        # `+`-suffixed IBTrACS-derived names are caught by the `_ibt` rule.
        plus_excluded = [k for k in insp.excluded_fields if k.endswith("+")]
        assert plus_excluded, "expected _ibt+ fields to be excluded"
        assert all(insp.excluded_fields[k] == "ibtracs_derived" for k in plus_excluded)
        assert "wind_speed" not in insp.excluded_fields
        assert insp.is_center_causal is False

    def test_real_no_unsafe_in_safe(self):
        """Check real no unsafe in safe."""
        markers = ("_ibt", "ancillary_wind", "storm_latitude", "central_min_pressure")
        for key in ("geo", "pmw", "sar_ovw", "sar_fix"):
            insp = inspect_file(_REAL[key], infer_modality(_REAL[key], TOY_ROOT), TOY_ROOT)
            for c in insp.safe_channel_candidates:
                lc = c.rsplit("/", 1)[-1].lower()
                for m in markers:
                    assert m not in lc, f"{key}: {m!r} in safe channel {c!r}"
