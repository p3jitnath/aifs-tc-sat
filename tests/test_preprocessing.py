"""Tests for train-only statistics and metadata-only causal crop requests."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from netCDF4 import Dataset

from aifs_tcint.data.episodes import build_causal_snapshots
from aifs_tcint.data.preprocessing import (
    AIFS_TC_PATCH_VARIABLES,
    ForecastPatchSamplingContract,
    PreprocessingError,
    build_crop_request,
    build_forecast_patch_coordinates,
    extract_aifs_tc_forecast_patch,
    fit_train_only_standardizer,
    sample_reduced_gaussian_field,
    sample_reduced_gaussian_vectors,
    write_aifs_tc_forecast_patch,
    write_preprocessor,
)
from aifs_tcint.paths import PathConfinementError
from aifs_tcint.schema import (
    AvailabilityScenario,
    CausalityError,
    Modality,
    ObservationRecord,
)

BASE = datetime(2024, 9, 1, 12, 0, tzinfo=UTC)

FORECAST_PATCH_CONTRACT = {
    "version": "aifs-clean-room-v1",
    "height": 32,
    "width": 32,
    "source_grid": "aifs_reduced_gaussian",
    "target_grid": "regular_latitude_longitude",
    "spacing_degrees": 0.25,
    "interpolation": "bilinear",
    "even_grid_center": "between_four_cells",
    "longitude_handling": "cyclic",
    "polar_handling": "reject_outside_domain",
    "missing_value_handling": "propagate_mask",
    "vector_orientation": "eastward_northward",
}


def _fix(uri: str = "products/fix.nc") -> ObservationRecord:
    """Prepare the fix fixture."""
    return ObservationRecord(
        observation_id="fix",
        storm_id="AL092024",
        modality=Modality.FIX,
        source="NHC_FIX",
        sensor="FIX",
        product="storm_fix",
        processing_level="L2",
        acquisition_start=BASE - timedelta(minutes=2),
        acquisition_end=BASE,
        uri=uri,
        center_lat=25.0,
        center_lon=-70.0,
        center_source="operational_fix",
        provenance={"acquisition_time_verified": True},
    )


def _snapshot(uri: str = "products/geo.nc"):
    """Prepare the snapshot fixture."""
    geo = ObservationRecord(
        observation_id="geo",
        storm_id="AL092024",
        modality=Modality.GEO,
        source="GOES-East_ABI",
        sensor="ABI",
        product="CMI",
        processing_level="L2",
        acquisition_start=BASE,
        acquisition_end=BASE + timedelta(hours=1),
        uri=uri,
        center_lat=0.0,
        center_lon=0.0,
        center_source="filename_unknown",
        provenance={"acquisition_time_verified": True},
    )
    return build_causal_snapshots(
        [_fix(), geo],
        AvailabilityScenario(name="acquisition_time", rule="acquisition_time"),
        storm_id="AL092024",
        anchor_id="anchor",
        issue_time=BASE,
        checkpoint_hours=(1,),
    ).snapshots[0]


class TestTrainOnlyStandardizer:
    """Exercise train only standardizer behavior."""

    def test_fit_uses_only_declared_fit_rows_and_records_storms(self):
        """Check fit uses only declared fit rows and records storms."""
        stats = fit_train_only_standardizer(
            [
                {"role": "fit", "storm_id": "AL012023", "wind": 10.0, "pressure": 1000.0},
                {"role": "fit", "storm_id": "AL022023", "wind": 20.0, "pressure": 980.0},
            ],
            feature_names=("wind", "pressure"),
        )
        assert stats.fit_storm_ids == ("AL012023", "AL022023")
        assert stats.means == (15.0, 990.0)
        assert stats.scales == (5.0, 10.0)
        assert stats.transform({"wind": 25.0, "pressure": 1000.0}) == {
            "wind": 2.0,
            "pressure": 1.0,
        }

    def test_mixed_or_test_role_is_rejected_not_filtered(self):
        """Check mixed or test role is rejected not filtered."""
        with pytest.raises(PreprocessingError, match="non-fit role"):
            fit_train_only_standardizer(
                [{"role": "test", "storm_id": "AL012023", "wind": 10.0}],
                feature_names=("wind",),
            )

    @pytest.mark.parametrize(
        "name",
        [
            "target_wind_kt",
            "ibtracs_wind",
            "best_track_lat",
            "usa_lat",
            "lat",
            "storm_latitude",
        ],
    )
    def test_target_or_best_track_feature_is_rejected(self, name):
        """Check target or best track feature is rejected."""
        with pytest.raises(PreprocessingError, match="target/best-track"):
            fit_train_only_standardizer(
                [{"role": "fit", "storm_id": "AL012023", name: 10.0}],
                feature_names=(name,),
            )

    def test_statistics_persist_inside_workspace_only(self, confined_tmp, tmp_path):
        """Check statistics persist inside workspace only."""
        stats = fit_train_only_standardizer(
            [{"role": "fit", "storm_id": "AL012023", "wind": 10.0}],
            feature_names=("wind",),
        )
        path = write_preprocessor(stats, confined_tmp / "preprocess.json")
        assert path.is_file()
        with pytest.raises(PathConfinementError):
            write_preprocessor(stats, tmp_path / "outside.json")


class TestForecastPatchSamplingContract:
    """Exercise forecast patch sampling contract behavior."""

    def test_complete_contract_round_trips_with_stable_fingerprint(self):
        """Check complete contract round trips with stable fingerprint."""
        contract = ForecastPatchSamplingContract.from_dict(FORECAST_PATCH_CONTRACT)
        reordered = ForecastPatchSamplingContract.from_dict(
            dict(reversed(FORECAST_PATCH_CONTRACT.items()))
        )

        assert contract.to_dict() == FORECAST_PATCH_CONTRACT
        assert contract.sha256 == reordered.sha256
        assert len(contract.sha256) == 64

    @pytest.mark.parametrize("field", sorted(FORECAST_PATCH_CONTRACT))
    def test_every_contract_choice_is_required(self, field):
        """Check every contract choice is required."""
        incomplete = dict(FORECAST_PATCH_CONTRACT)
        incomplete.pop(field)

        with pytest.raises(PreprocessingError, match="missing="):
            ForecastPatchSamplingContract.from_dict(incomplete)

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            ("version", 1, "non-empty"),
            ("height", 31, "32 by 32"),
            ("width", True, "integers"),
            ("spacing_degrees", "0.25", "numeric"),
            ("spacing_degrees", 0.0, "finite and positive"),
            ("spacing_degrees", float("nan"), "finite and positive"),
            ("interpolation", "implicit_default", "unsupported"),
            ("longitude_handling", "clip", "unsupported"),
            ("vector_orientation", "unknown", "unsupported"),
        ],
    )
    def test_invalid_or_implicit_choices_fail_closed(self, field, value, message):
        """Check invalid or implicit choices fail closed."""
        invalid = dict(FORECAST_PATCH_CONTRACT)
        invalid[field] = value

        with pytest.raises(PreprocessingError, match=message):
            ForecastPatchSamplingContract.from_dict(invalid)

    def test_unknown_contract_field_is_rejected(self):
        """Check unknown contract field is rejected."""
        payload = {**FORECAST_PATCH_CONTRACT, "paper_interpolation": "bilinear"}

        with pytest.raises(PreprocessingError, match="extra="):
            ForecastPatchSamplingContract.from_dict(payload)

    def test_even_grid_coordinates_are_centered_and_cyclic(self):
        """Check even grid coordinates are centered and cyclic."""
        contract = ForecastPatchSamplingContract.from_dict(FORECAST_PATCH_CONTRACT)
        coordinates = build_forecast_patch_coordinates(0.0, 0.0, contract)

        assert coordinates.latitude.shape == (32,)
        assert coordinates.longitude.shape == (32,)
        assert coordinates.latitude[[15, 16]].tolist() == [-0.125, 0.125]
        assert coordinates.longitude[[15, 16]].tolist() == [359.875, 0.125]

    def test_patch_crossing_a_pole_fails_closed(self):
        """Check patch crossing a pole fails closed."""
        contract = ForecastPatchSamplingContract.from_dict(FORECAST_PATCH_CONTRACT)

        with pytest.raises(PreprocessingError, match="crosses a geographic pole"):
            build_forecast_patch_coordinates(89.0, 0.0, contract)

    def test_ringwise_bilinear_sampling_preserves_linear_latitude_field(self):
        """Check ringwise bilinear sampling preserves linear latitude field."""
        contract = ForecastPatchSamplingContract.from_dict(FORECAST_PATCH_CONTRACT)
        coordinates = build_forecast_patch_coordinates(0.0, 45.0, contract)
        source_latitude = np.repeat([-5.0, 5.0], 4)
        source_longitude = np.tile([0.0, 90.0, 180.0, 270.0], 2)
        source_values = source_latitude.copy()

        sampled = sample_reduced_gaussian_field(
            source_latitude,
            source_longitude,
            source_values,
            coordinates,
            contract,
        )

        assert sampled.shape == (32, 32)
        expected = np.broadcast_to(coordinates.latitude[:, None], sampled.shape)
        np.testing.assert_allclose(sampled, expected)

    def test_bilinear_sampling_propagates_missing_contributors(self):
        """Check bilinear sampling propagates missing contributors."""
        contract = ForecastPatchSamplingContract.from_dict(FORECAST_PATCH_CONTRACT)
        coordinates = build_forecast_patch_coordinates(0.0, 45.0, contract)
        source_latitude = np.repeat([-5.0, 5.0], 4)
        source_longitude = np.tile([0.0, 90.0, 180.0, 270.0], 2)
        source_values = np.ones(8)
        source_values[[0, 4]] = np.nan

        sampled = sample_reduced_gaussian_field(
            source_latitude,
            source_longitude,
            source_values,
            coordinates,
            contract,
        )

        assert np.isnan(sampled).all()

    def test_storm_relative_vector_rotation_is_explicit(self):
        """Check storm relative vector rotation is explicit."""
        payload = {**FORECAST_PATCH_CONTRACT, "vector_orientation": "storm_relative"}
        contract = ForecastPatchSamplingContract.from_dict(payload)
        coordinates = build_forecast_patch_coordinates(0.0, 45.0, contract)
        source_latitude = np.repeat([-5.0, 5.0], 4)
        source_longitude = np.tile([0.0, 90.0, 180.0, 270.0], 2)

        along, right = sample_reduced_gaussian_vectors(
            source_latitude,
            source_longitude,
            np.full(8, 3.0),
            np.full(8, 4.0),
            coordinates,
            contract,
            storm_heading_degrees=0.0,
        )

        np.testing.assert_allclose(along, 4.0)
        np.testing.assert_allclose(right, 3.0)

    def test_storm_relative_vectors_require_heading(self):
        """Check storm relative vectors require heading."""
        payload = {**FORECAST_PATCH_CONTRACT, "vector_orientation": "storm_relative"}
        contract = ForecastPatchSamplingContract.from_dict(payload)
        coordinates = build_forecast_patch_coordinates(0.0, 45.0, contract)
        source_latitude = np.repeat([-5.0, 5.0], 4)
        source_longitude = np.tile([0.0, 90.0, 180.0, 270.0], 2)

        with pytest.raises(PreprocessingError, match="require a storm heading"):
            sample_reduced_gaussian_vectors(
                source_latitude,
                source_longitude,
                np.ones(8),
                np.ones(8),
                coordinates,
                contract,
            )

    def test_extracts_canonical_channels_for_each_causal_track_center(self, confined_tmp):
        """Check extracts canonical channels for each causal track center."""
        source_path = confined_tmp / "forecast.nc"
        with Dataset(source_path, "w") as dataset:
            dataset.createDimension("time", 2)
            dataset.createDimension("values", 8)
            dataset.createVariable("time", "i8", ("time",))[:] = [0, 21600]
            dataset.createVariable("latitude", "f8", ("values",))[:] = np.repeat(
                [-5.0, 5.0], 4
            )
            dataset.createVariable("longitude", "f8", ("values",))[:] = np.tile(
                [0.0, 90.0, 180.0, 270.0], 2
            )
            for channel_index, name in enumerate(AIFS_TC_PATCH_VARIABLES):
                variable = dataset.createVariable(name, "f8", ("time", "values"))
                variable[:] = channel_index + np.arange(2)[:, None]
        contract = ForecastPatchSamplingContract.from_dict(FORECAST_PATCH_CONTRACT)

        patch = extract_aifs_tc_forecast_patch(
            source_path,
            [(0.0, 45.0), (1.0, 46.0)],
            contract,
        )

        assert patch.values.shape == (2, 20, 32, 32)
        assert patch.variable_names == AIFS_TC_PATCH_VARIABLES
        np.testing.assert_allclose(patch.values[0, :, 0, 0], np.arange(20))
        np.testing.assert_allclose(patch.values[1, :, 0, 0], np.arange(20) + 1)
        assert patch.contract_sha256 == contract.sha256

        output_path = write_aifs_tc_forecast_patch(patch, confined_tmp / "patch.nc")
        with Dataset(output_path) as dataset:
            assert dataset.schema == "aifs_tcint.aifs_tc_forecast_patch.v1"
            assert dataset.contract_sha256 == contract.sha256
            assert tuple(json.loads(dataset.channel_names)) == AIFS_TC_PATCH_VARIABLES
            np.testing.assert_array_equal(dataset.variables["forecast_patch"][:], patch.values)
            np.testing.assert_array_equal(dataset.variables["latitude"][:], patch.latitude)
            np.testing.assert_array_equal(dataset.variables["longitude"][:], patch.longitude)
        with pytest.raises(PreprocessingError, match="refusing to overwrite"):
            write_aifs_tc_forecast_patch(patch, output_path)


class TestCausalCropRequest:
    """Exercise causal crop request behavior."""

    def test_crop_request_uses_snapshot_center_and_confined_source_path(self, confined_tmp):
        """Check crop request uses snapshot center and confined source path."""
        snapshot = _snapshot()
        request = build_crop_request(snapshot, "geo", data_root=confined_tmp)
        assert request.center_source == "operational_fix"
        assert request.modality is Modality.GEO
        assert request.source_path.startswith(str(confined_tmp))
        assert request.height == request.width == 32

    def test_crop_request_rejects_path_escape(self, confined_tmp):
        """Check crop request rejects path escape."""
        snapshot = _snapshot(uri="../outside.nc")
        with pytest.raises(PathConfinementError):
            build_crop_request(snapshot, "geo", data_root=confined_tmp)

    def test_crop_request_rejects_event_not_in_snapshot(self, confined_tmp):
        """Check crop request rejects event not in snapshot."""
        with pytest.raises(CausalityError, match="not in the snapshot event set"):
            build_crop_request(_snapshot(), "future", data_root=confined_tmp)
