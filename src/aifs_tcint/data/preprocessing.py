"""Train-only preprocessing and causal crop request interfaces.

The normalizer accepts feature-only rows explicitly assigned to the ``fit`` role. It
does not infer a split from a year and refuses target/best-track fields. Crop requests
carry a selected causal center and a confined source path, but do not load arrays; the
actual modality-specific extraction remains a later phase.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset

from ..paths import PathConfinementError, confine
from ..schema import CausalityError, Modality
from .episodes import CausalSnapshot


class PreprocessingError(ValueError):
    """Raised when feature fitting or causal crop construction violates the contract."""


_LEAKAGE_TOKENS = (
    "ibtrac",
    "best_track",
    "usa_wind",
    "usa_pres",
    "usa_lat",
    "usa_lon",
    "wmo_wind",
    "wmo_pres",
    "wmo_lat",
    "wmo_lon",
    "storm_latitude",
    "storm_longitude",
    "central_min_pressure",
    "ri_label",
    "target_",
)
_LEAKAGE_EXACT_NAMES = frozenset({"lat", "lon", "latitude", "longitude", "intensity"})

_FORECAST_PATCH_CONTRACT_FIELDS = frozenset(
    {
        "version",
        "height",
        "width",
        "source_grid",
        "target_grid",
        "spacing_degrees",
        "interpolation",
        "even_grid_center",
        "longitude_handling",
        "polar_handling",
        "missing_value_handling",
        "vector_orientation",
    }
)
_AIFS_TC_LEVELS = (850, 700, 500, 200)
_AIFS_TC_FIELDS = ("u", "v", "t", "z", "q")
AIFS_TC_PATCH_VARIABLES = tuple(
    f"{field}_{level}" for level in _AIFS_TC_LEVELS for field in _AIFS_TC_FIELDS
)


@dataclass(frozen=True)
class ForecastPatchSamplingContract:
    """Explicit clean-room choices for mapping AIFS fields to forecast patches.

    Allen et al. disclose the patch dimensions, but not these spatial mapping choices.
    Construction therefore has no defaults and rejects unknown values. This class does
    not perform extraction; it makes the scientific deviation serializable and stable.
    """

    version: str
    height: int
    width: int
    source_grid: str
    target_grid: str
    spacing_degrees: float
    interpolation: str
    even_grid_center: str
    longitude_handling: str
    polar_handling: str
    missing_value_handling: str
    vector_orientation: str

    def __post_init__(self) -> None:
        """Validate the forecast patch sampling contract."""
        if not isinstance(self.version, str) or not self.version.strip():
            raise PreprocessingError("forecast-patch contract version must be non-empty")
        if type(self.height) is not int or type(self.width) is not int:
            raise PreprocessingError("forecast-patch dimensions must be integers")
        if (self.height, self.width) != (32, 32):
            raise PreprocessingError("clean-room AIFS forecast patches must be 32 by 32")
        if type(self.spacing_degrees) not in {int, float}:
            raise PreprocessingError("forecast-patch spacing must be numeric")
        spacing = float(self.spacing_degrees)
        if not math.isfinite(spacing) or spacing <= 0.0:
            raise PreprocessingError("forecast-patch spacing must be finite and positive")
        object.__setattr__(self, "spacing_degrees", spacing)
        allowed = {
            "source_grid": {"aifs_reduced_gaussian"},
            "target_grid": {"regular_latitude_longitude"},
            "interpolation": {"bilinear", "nearest"},
            "even_grid_center": {"between_four_cells", "cell_intersection"},
            "longitude_handling": {"cyclic"},
            "polar_handling": {"reject_outside_domain"},
            "missing_value_handling": {"propagate_mask"},
            "vector_orientation": {"eastward_northward", "storm_relative"},
        }
        for field_name, choices in allowed.items():
            if getattr(self, field_name) not in choices:
                raise PreprocessingError(
                    f"unsupported forecast-patch {field_name}: {getattr(self, field_name)!r}"
                )

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ForecastPatchSamplingContract:
        """Load a contract only when every choice is present and no extras exist."""
        supplied = set(payload)
        missing = sorted(_FORECAST_PATCH_CONTRACT_FIELDS - supplied)
        extra = sorted(supplied - _FORECAST_PATCH_CONTRACT_FIELDS)
        if missing or extra:
            raise PreprocessingError(
                f"forecast-patch contract fields differ: missing={missing}, extra={extra}"
            )
        return cls(**dict(payload))  # type: ignore[arg-type]

    def to_dict(self) -> dict[str, object]:
        """Return the canonical, attribution-neutral clean-room contract."""
        return {
            "version": self.version,
            "height": self.height,
            "width": self.width,
            "source_grid": self.source_grid,
            "target_grid": self.target_grid,
            "spacing_degrees": self.spacing_degrees,
            "interpolation": self.interpolation,
            "even_grid_center": self.even_grid_center,
            "longitude_handling": self.longitude_handling,
            "polar_handling": self.polar_handling,
            "missing_value_handling": self.missing_value_handling,
            "vector_orientation": self.vector_orientation,
        }

    @property
    def sha256(self) -> str:
        """Return a deterministic fingerprint of all scientific mapping choices."""
        encoded = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class ForecastPatchCoordinates:
    """Deterministic regular-grid coordinates for one forecast patch."""

    latitude: np.ndarray
    longitude: np.ndarray

    def __post_init__(self) -> None:
        """Validate the constructed record before use."""
        if self.latitude.ndim != 1 or self.longitude.ndim != 1:
            raise PreprocessingError("forecast-patch coordinates must be one-dimensional")
        if not np.isfinite(self.latitude).all() or not np.isfinite(self.longitude).all():
            raise PreprocessingError("forecast-patch coordinates must be finite")


@dataclass(frozen=True)
class AIFSTCForecastPatch:
    """A causal-centred AIFS-TC patch sequence with fixed channel order."""

    values: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray
    variable_names: tuple[str, ...]
    contract_sha256: str

    def __post_init__(self) -> None:
        """Validate patch dimensions and canonical variable order."""
        if self.variable_names != AIFS_TC_PATCH_VARIABLES:
            raise PreprocessingError("AIFS-TC patch variables are not in canonical order")
        if self.latitude.ndim != 2 or self.longitude.ndim != 2:
            raise PreprocessingError("AIFS-TC patch coordinates must be time by grid axis")
        expected = (
            self.latitude.shape[0],
            len(self.variable_names),
            self.latitude.shape[1],
            self.longitude.shape[1],
        )
        if self.values.shape != expected:
            raise PreprocessingError("AIFS-TC patch values have inconsistent dimensions")
        if not re.fullmatch(r"[0-9a-f]{64}", self.contract_sha256):
            raise PreprocessingError("AIFS-TC patch contract fingerprint is invalid")


def build_forecast_patch_coordinates(
    center_latitude: float,
    center_longitude: float,
    contract: ForecastPatchSamplingContract,
) -> ForecastPatchCoordinates:
    """Build the versioned regular target grid without reading forecast values."""
    center_latitude = _finite_coordinate(center_latitude, "center latitude")
    center_longitude = _finite_coordinate(center_longitude, "center longitude")
    if not -90.0 <= center_latitude <= 90.0:
        raise PreprocessingError("forecast-patch center latitude is outside [-90, 90]")
    if contract.even_grid_center == "between_four_cells":
        row_offsets = (
            np.arange(contract.height, dtype=np.float64) - (contract.height - 1) / 2.0
        )
        column_offsets = (
            np.arange(contract.width, dtype=np.float64) - (contract.width - 1) / 2.0
        )
    else:
        row_offsets = np.arange(contract.height, dtype=np.float64) - contract.height // 2
        column_offsets = np.arange(contract.width, dtype=np.float64) - contract.width // 2
    latitude = center_latitude + row_offsets * contract.spacing_degrees
    if contract.polar_handling == "reject_outside_domain" and (
        latitude.min() < -90.0 or latitude.max() > 90.0
    ):
        raise PreprocessingError("forecast patch crosses a geographic pole")
    longitude = np.mod(
        center_longitude + column_offsets * contract.spacing_degrees,
        360.0,
    )
    return ForecastPatchCoordinates(latitude=latitude, longitude=longitude)


def _finite_coordinate(value: object, label: str) -> float:
    """Validate a position before interpolating a forecast patch."""
    if isinstance(value, bool):
        raise PreprocessingError(f"{label} must be numeric")
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise PreprocessingError(f"{label} must be numeric") from exc
    if not math.isfinite(converted):
        raise PreprocessingError(f"{label} must be finite")
    return converted


def _reduced_gaussian_rings(
    source_latitude: np.ndarray,
    source_longitude: np.ndarray,
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Identify latitude rings of the reduced Gaussian grid."""
    latitude = np.asarray(source_latitude, dtype=np.float64)
    longitude = np.asarray(source_longitude, dtype=np.float64)
    if latitude.ndim != 1 or longitude.ndim != 1 or latitude.shape != longitude.shape:
        raise PreprocessingError("source latitude and longitude must be equal 1-D arrays")
    if (
        latitude.size < 4
        or not np.isfinite(latitude).all()
        or not np.isfinite(longitude).all()
    ):
        raise PreprocessingError("source coordinates are incomplete or non-finite")
    rings: list[tuple[float, np.ndarray, np.ndarray]] = []
    for ring_latitude in np.unique(latitude):
        indices = np.flatnonzero(latitude == ring_latitude)
        ring_longitude = np.mod(longitude[indices], 360.0)
        order = np.argsort(ring_longitude, kind="stable")
        sorted_longitude = ring_longitude[order]
        if indices.size < 2 or np.any(np.diff(sorted_longitude) <= 0.0):
            raise PreprocessingError("each reduced-Gaussian ring needs unique longitudes")
        rings.append((float(ring_latitude), sorted_longitude, indices[order]))
    if len(rings) < 2:
        raise PreprocessingError("source grid needs at least two latitude rings")
    return rings


def _sample_cyclic_ring(
    longitude: np.ndarray,
    source_indices: np.ndarray,
    values: np.ndarray,
    targets: np.ndarray,
    *,
    interpolation: str,
) -> np.ndarray:
    """Interpolate across longitudes with periodic boundary conditions."""
    insertion = np.searchsorted(longitude, targets, side="right")
    right = insertion % longitude.size
    left = (right - 1) % longitude.size
    if interpolation == "nearest":
        left_distance = np.mod(targets - longitude[left], 360.0)
        right_distance = np.mod(longitude[right] - targets, 360.0)
        selected = np.where(left_distance <= right_distance, left, right)
        return values[..., source_indices[selected]]
    left_longitude = longitude[left]
    right_longitude = longitude[right]
    span = np.mod(right_longitude - left_longitude, 360.0)
    if np.any(span <= 0.0):
        raise PreprocessingError("source longitude ring cannot be interpolated cyclically")
    weight = np.mod(targets - left_longitude, 360.0) / span
    left_values = values[..., source_indices[left]]
    right_values = values[..., source_indices[right]]
    sampled = left_values * (1.0 - weight) + right_values * weight
    invalid = ~np.isfinite(left_values) | ~np.isfinite(right_values)
    return np.where(invalid, np.nan, sampled)


def sample_reduced_gaussian_field(
    source_latitude: np.ndarray,
    source_longitude: np.ndarray,
    source_values: np.ndarray,
    coordinates: ForecastPatchCoordinates,
    contract: ForecastPatchSamplingContract,
) -> np.ndarray:
    """Sample fields whose last axis is the reduced-Gaussian point dimension.

    The clean-room bilinear rule first interpolates cyclically within each source
    latitude ring and then between the two bracketing rings. Leading field dimensions
    are preserved and the returned axes end in ``(latitude, longitude)``.
    """
    values = np.asarray(source_values, dtype=np.float64)
    rings = _reduced_gaussian_rings(source_latitude, source_longitude)
    point_count = np.asarray(source_latitude).size
    if values.ndim < 1 or values.shape[-1] != point_count:
        raise PreprocessingError("source field last dimension must match source points")
    ring_latitudes = np.asarray([ring[0] for ring in rings], dtype=np.float64)
    target_latitudes = coordinates.latitude
    if (
        target_latitudes.min() < ring_latitudes[0]
        or target_latitudes.max() > ring_latitudes[-1]
    ):
        raise PreprocessingError("forecast patch lies outside the source latitude domain")
    output = np.empty(
        (*values.shape[:-1], target_latitudes.size, coordinates.longitude.size),
        dtype=np.float64,
    )
    for row, target_latitude in enumerate(target_latitudes):
        upper_index = int(np.searchsorted(ring_latitudes, target_latitude, side="left"))
        if (
            upper_index < ring_latitudes.size
            and ring_latitudes[upper_index] == target_latitude
        ):
            lower_index = upper_index
        else:
            lower_index = upper_index - 1
        lower_ring = rings[lower_index]
        lower_values = _sample_cyclic_ring(
            lower_ring[1],
            lower_ring[2],
            values,
            coordinates.longitude,
            interpolation=contract.interpolation,
        )
        if contract.interpolation == "nearest" or lower_index == upper_index:
            if contract.interpolation == "nearest" and lower_index != upper_index:
                if (
                    target_latitude - ring_latitudes[lower_index]
                    > ring_latitudes[upper_index] - target_latitude
                ):
                    upper_ring = rings[upper_index]
                    lower_values = _sample_cyclic_ring(
                        upper_ring[1],
                        upper_ring[2],
                        values,
                        coordinates.longitude,
                        interpolation="nearest",
                    )
            output[..., row, :] = lower_values
            continue
        upper_ring = rings[upper_index]
        upper_values = _sample_cyclic_ring(
            upper_ring[1],
            upper_ring[2],
            values,
            coordinates.longitude,
            interpolation="bilinear",
        )
        latitude_weight = (target_latitude - lower_ring[0]) / (upper_ring[0] - lower_ring[0])
        interpolated = lower_values * (1.0 - latitude_weight) + upper_values * latitude_weight
        invalid = ~np.isfinite(lower_values) | ~np.isfinite(upper_values)
        output[..., row, :] = np.where(invalid, np.nan, interpolated)
    return output


def sample_reduced_gaussian_vectors(
    source_latitude: np.ndarray,
    source_longitude: np.ndarray,
    eastward: np.ndarray,
    northward: np.ndarray,
    coordinates: ForecastPatchCoordinates,
    contract: ForecastPatchSamplingContract,
    *,
    storm_heading_degrees: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample vector components and apply the contract's declared orientation."""
    sampled_eastward = sample_reduced_gaussian_field(
        source_latitude, source_longitude, eastward, coordinates, contract
    )
    sampled_northward = sample_reduced_gaussian_field(
        source_latitude, source_longitude, northward, coordinates, contract
    )
    if contract.vector_orientation == "eastward_northward":
        if storm_heading_degrees is not None:
            raise PreprocessingError("storm heading is invalid for eastward/northward output")
        return sampled_eastward, sampled_northward
    if storm_heading_degrees is None:
        raise PreprocessingError("storm-relative vectors require a storm heading")
    heading = math.radians(_finite_coordinate(storm_heading_degrees, "storm heading"))
    along_track = sampled_eastward * math.sin(heading) + sampled_northward * math.cos(heading)
    cross_track_right = sampled_eastward * math.cos(heading) - sampled_northward * math.sin(
        heading
    )
    return along_track, cross_track_right


def extract_aifs_tc_forecast_patch(
    source_path: str | Path,
    track_centers: Iterable[tuple[float, float]],
    contract: ForecastPatchSamplingContract,
    *,
    storm_headings_degrees: Iterable[float] | None = None,
) -> AIFSTCForecastPatch:
    """Extract the disclosed 20 AIFS channels around causal forecast-track centres.

    ``track_centers`` must contain one ``(latitude, longitude)`` pair for every
    forecast time. The routine never derives centres from best-track or target data.
    """
    confined_source = confine(source_path)
    if not confined_source.is_file() or confined_source.is_symlink():
        raise PreprocessingError("AIFS forecast source must be a regular workspace file")
    centers = tuple(track_centers)
    headings = tuple(storm_headings_degrees) if storm_headings_degrees is not None else None
    if headings is not None and len(headings) != len(centers):
        raise PreprocessingError("storm heading count must match forecast-track centres")
    with Dataset(confined_source) as dataset:
        required = {"time", "latitude", "longitude", *AIFS_TC_PATCH_VARIABLES}
        missing = sorted(required - set(dataset.variables))
        if missing:
            raise PreprocessingError(f"AIFS forecast is missing patch variables: {missing}")
        source_latitude = np.asarray(dataset.variables["latitude"][:], dtype=np.float64)
        source_longitude = np.asarray(dataset.variables["longitude"][:], dtype=np.float64)
        time_count = dataset.variables["time"].shape[0]
        if len(centers) != time_count:
            raise PreprocessingError("forecast-track centre count must match forecast times")
        patch_values = np.empty(
            (time_count, len(AIFS_TC_PATCH_VARIABLES), contract.height, contract.width),
            dtype=np.float32,
        )
        patch_latitude = np.empty((time_count, contract.height), dtype=np.float64)
        patch_longitude = np.empty((time_count, contract.width), dtype=np.float64)
        for time_index, (center_latitude, center_longitude) in enumerate(centers):
            coordinates = build_forecast_patch_coordinates(
                center_latitude, center_longitude, contract
            )
            source_fields = np.stack(
                [
                    np.asarray(dataset.variables[name][time_index, :], dtype=np.float64)
                    for name in AIFS_TC_PATCH_VARIABLES
                ]
            )
            sampled = sample_reduced_gaussian_field(
                source_latitude,
                source_longitude,
                source_fields,
                coordinates,
                contract,
            )
            if contract.vector_orientation == "storm_relative":
                if headings is None:
                    raise PreprocessingError("storm-relative patches require storm headings")
                heading = math.radians(
                    _finite_coordinate(headings[time_index], "storm heading")
                )
                for level_index in range(len(_AIFS_TC_LEVELS)):
                    eastward_index = level_index * len(_AIFS_TC_FIELDS)
                    northward_index = eastward_index + 1
                    eastward = sampled[eastward_index].copy()
                    northward = sampled[northward_index].copy()
                    sampled[eastward_index] = eastward * math.sin(
                        heading
                    ) + northward * math.cos(heading)
                    sampled[northward_index] = eastward * math.cos(
                        heading
                    ) - northward * math.sin(heading)
            elif headings is not None:
                raise PreprocessingError(
                    "storm headings are invalid for eastward/northward patches"
                )
            patch_values[time_index] = sampled
            patch_latitude[time_index] = coordinates.latitude
            patch_longitude[time_index] = coordinates.longitude
    return AIFSTCForecastPatch(
        values=patch_values,
        latitude=patch_latitude,
        longitude=patch_longitude,
        variable_names=AIFS_TC_PATCH_VARIABLES,
        contract_sha256=contract.sha256,
    )


def write_aifs_tc_forecast_patch(
    patch: AIFSTCForecastPatch,
    dest_path: str | Path,
) -> Path:
    """Atomically persist a deterministic forecast-patch tensor and its coordinates."""
    path = confine(dest_path)
    if path.exists() or path.is_symlink():
        raise PreprocessingError(f"refusing to overwrite forecast-patch artifact {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        with Dataset(temporary, "w", format="NETCDF4") as dataset:
            time_count, channel_count, height, width = patch.values.shape
            dataset.createDimension("forecast_time_index", time_count)
            dataset.createDimension("channel", channel_count)
            dataset.createDimension("y", height)
            dataset.createDimension("x", width)
            dataset.schema = "aifs_tcint.aifs_tc_forecast_patch.v1"
            dataset.contract_sha256 = patch.contract_sha256
            dataset.setncattr("channel_names", json.dumps(patch.variable_names))
            dataset.createVariable("latitude", "f8", ("forecast_time_index", "y"))[:] = (
                patch.latitude
            )
            dataset.createVariable("longitude", "f8", ("forecast_time_index", "x"))[:] = (
                patch.longitude
            )
            dataset.createVariable(
                "forecast_patch",
                "f4",
                ("forecast_time_index", "channel", "y", "x"),
                zlib=True,
                complevel=1,
            )[:] = patch.values
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return path


def _is_leakage_name(name: str) -> bool:
    """Check for leakage name."""
    lowered = name.lower()
    normalized = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower()
    normalized = re.sub(r"[^a-z0-9]+", "_", normalized).strip("_")
    compact = normalized.replace("_", "")
    parts = set(normalized.split("_"))
    if lowered in _LEAKAGE_EXACT_NAMES:
        return True
    if any(token.replace("_", "") in compact for token in _LEAKAGE_TOKENS):
        return True
    if parts & {"lat", "lon", "latitude", "longitude", "intensity"}:
        return True
    if "label" in parts and "ri" in parts:
        return True
    if ("usa" in parts or "wmo" in parts) and parts & {
        "wind",
        "pres",
        "pressure",
        "lat",
        "lon",
        "latitude",
        "longitude",
    }:
        return True
    return False


def _finite_feature(value: object, name: str) -> float:
    """Reject missing or infinite predictor values."""
    if isinstance(value, bool):
        raise PreprocessingError(f"feature {name!r} is boolean, not numeric")
    try:
        converted = float(value)
    except (TypeError, ValueError) as exc:
        raise PreprocessingError(f"feature {name!r} is not numeric") from exc
    if not math.isfinite(converted):
        raise PreprocessingError(f"feature {name!r} is not finite")
    return converted


@dataclass(frozen=True)
class TrainOnlyStandardizer:
    """Frozen feature statistics fitted from one declared training role."""

    feature_names: tuple[str, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]
    fit_storm_ids: tuple[str, ...]
    fit_rows: int

    def __post_init__(self) -> None:
        """Validate frozen fit-only feature statistics."""
        if not self.feature_names or len(set(self.feature_names)) != len(self.feature_names):
            raise PreprocessingError("feature_names must be non-empty and unique")
        if len(self.feature_names) != len(self.means) or len(self.means) != len(self.scales):
            raise PreprocessingError("feature statistics have inconsistent lengths")
        if self.fit_rows < 1 or not self.fit_storm_ids:
            raise PreprocessingError("fit statistics require at least one training storm")
        if any(_is_leakage_name(name) for name in self.feature_names):
            raise PreprocessingError("target/best-track field in feature_names")
        if any(not math.isfinite(value) for value in (*self.means, *self.scales)):
            raise PreprocessingError("feature statistics must be finite")
        if any(scale <= 0.0 for scale in self.scales):
            raise PreprocessingError("feature scales must be positive")

    def transform(self, row: Mapping[str, object]) -> dict[str, float]:
        """Standardize one feature-only row using frozen fit-period statistics."""
        transformed: dict[str, float] = {}
        for name, mean, scale in zip(self.feature_names, self.means, self.scales, strict=True):
            if name not in row:
                raise PreprocessingError(f"missing feature {name!r}")
            transformed[name] = (_finite_feature(row[name], name) - mean) / scale
        return transformed

    def to_dict(self) -> dict[str, Any]:
        """Serialize the frozen standardizer."""
        return {
            "feature_names": list(self.feature_names),
            "means": list(self.means),
            "scales": list(self.scales),
            "fit_storm_ids": list(self.fit_storm_ids),
            "fit_rows": self.fit_rows,
            "fit_role": "fit",
            "target_fields_used": False,
        }


def fit_train_only_standardizer(
    rows: Iterable[Mapping[str, object]],
    *,
    feature_names: Iterable[str],
    role_key: str = "role",
) -> TrainOnlyStandardizer:
    """Fit statistics only from rows whose declared role is exactly ``fit``.

    The function rejects calibration/test rows rather than silently filtering them, so
    accidental mixed-role input cannot produce apparently valid statistics.
    """
    names = tuple(feature_names)
    if not names or len(set(names)) != len(names):
        raise PreprocessingError("feature_names must be non-empty and unique")
    if any(_is_leakage_name(name) for name in names):
        raise PreprocessingError("target/best-track field in feature_names")
    materialized = tuple(rows)
    if not materialized:
        raise PreprocessingError("cannot fit preprocessing statistics on no rows")
    values: list[list[float]] = []
    storm_ids: set[str] = set()
    for row in materialized:
        if row.get(role_key) != "fit":
            raise PreprocessingError(
                f"preprocessing fit received non-fit role {row.get(role_key)!r}"
            )
        storm_id = row.get("storm_id")
        if not isinstance(storm_id, str) or not storm_id:
            raise PreprocessingError("each fit row requires a non-empty storm_id")
        if any(_is_leakage_name(str(key)) for key in row):
            raise PreprocessingError("target/best-track field present in fit row")
        storm_ids.add(storm_id)
        values.append([_finite_feature(row[name], name) for name in names])

    means = tuple(sum(column) / len(values) for column in zip(*values, strict=True))
    scales: list[float] = []
    for index, mean in enumerate(means):
        variance = sum((row[index] - mean) ** 2 for row in values) / len(values)
        scales.append(math.sqrt(variance) if variance > 0.0 else 1.0)
    return TrainOnlyStandardizer(
        feature_names=names,
        means=means,
        scales=tuple(scales),
        fit_storm_ids=tuple(sorted(storm_ids)),
        fit_rows=len(values),
    )


@dataclass(frozen=True)
class CausalCropRequest:
    """Metadata-only request for a crop around a causal snapshot center."""

    observation_id: str
    storm_id: str
    modality: Modality
    source_path: str
    as_of_time: datetime
    center_source: str
    center_lat: float
    center_lon: float
    height: int
    width: int

    def __post_init__(self) -> None:
        """Normalize time and validate the causal crop request."""
        if not isinstance(self.modality, Modality):
            object.__setattr__(self, "modality", Modality(self.modality))
        if self.height < 1 or self.width < 1:
            raise PreprocessingError("crop height and width must be positive")
        if self.center_source not in {"operational_fix", "aifs_track", "causal_extrapolation"}:
            raise CausalityError("crop request requires a causal center source")
        if self.as_of_time.tzinfo is None:
            raise ValueError("naive datetime not allowed: crop as_of_time")
        object.__setattr__(self, "as_of_time", self.as_of_time.astimezone(UTC))

    def to_dict(self) -> dict[str, Any]:
        """Serialize the causal crop request."""
        return {
            "observation_id": self.observation_id,
            "storm_id": self.storm_id,
            "modality": self.modality.value,
            "source_path": self.source_path,
            "as_of_time": self.as_of_time.isoformat(),
            "center_source": self.center_source,
            "center_lat": self.center_lat,
            "center_lon": self.center_lon,
            "height": self.height,
            "width": self.width,
        }


def build_crop_request(
    snapshot: CausalSnapshot,
    observation_id: str,
    *,
    data_root: str | Path,
    height: int = 32,
    width: int = 32,
) -> CausalCropRequest:
    """Create a confined, causal crop request without loading or filling arrays."""
    observation = next(
        (rec for rec in snapshot.observations if rec.observation_id == observation_id),
        None,
    )
    if observation is None:
        raise CausalityError(
            f"observation {observation_id!r} is not in the snapshot event set"
        )
    if observation.available_at is None or observation.available_at > snapshot.as_of_time:
        raise CausalityError("crop observation is not available at the snapshot as_of_time")
    confined_data_root = confine(data_root)
    source_path = confine(confined_data_root / observation.uri)
    try:
        source_path.relative_to(confined_data_root)
    except ValueError as exc:
        raise PathConfinementError(
            f"observation uri {observation.uri!r} escapes data root {confined_data_root}"
        ) from exc
    return CausalCropRequest(
        observation_id=observation.observation_id,
        storm_id=observation.storm_id,
        modality=observation.modality,
        source_path=str(source_path),
        as_of_time=snapshot.as_of_time,
        center_source=snapshot.center.source,
        center_lat=snapshot.center.lat,
        center_lon=snapshot.center.lon,
        height=height,
        width=width,
    )


def write_preprocessor(stats: TrainOnlyStandardizer, dest_path: str | Path) -> Path:
    """Persist frozen train-only statistics to a confined JSON path atomically."""
    path = confine(dest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(stats.to_dict(), indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(temporary, path)
    return path


__all__ = [
    "AIFS_TC_PATCH_VARIABLES",
    "AIFSTCForecastPatch",
    "CausalCropRequest",
    "ForecastPatchSamplingContract",
    "PreprocessingError",
    "TrainOnlyStandardizer",
    "build_crop_request",
    "fit_train_only_standardizer",
    "extract_aifs_tc_forecast_patch",
    "write_aifs_tc_forecast_patch",
    "write_preprocessor",
]
