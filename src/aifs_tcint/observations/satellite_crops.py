"""Modality-specific protocol-bound causal satellite crops."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset

from ..data.preprocessing import PreprocessingError
from ..paths import confine, workspace_root
from .event_centers import EVENT_CENTER_SCHEMA, MULTIYEAR_EVENT_CENTER_SCHEMA
from .satellite_events import MULTIYEAR_SATELLITE_EVENT_SCHEMA, SATELLITE_EVENT_SCHEMA

SATELLITE_CROP_SCHEMA = "aifs_tcint.causal_satellite_crop.v1"
CROP_WORKLIST_SCHEMA = "aifs_tcint.causal_satellite_crop_worklist_2023.v1"
MULTIYEAR_CROP_WORKLIST_SCHEMA = "aifs_tcint.causal_satellite_crop_worklist_multiyear.v1"


@dataclass(frozen=True)
class SatelliteCropContract:
    """Frozen native-grid crop dimensions and quality policy for one modality."""

    modality: str
    height: int
    width: int
    spatial_sampling: str
    quality_policy: str

    def __post_init__(self) -> None:
        """Validate the satellite crop contract after initialization."""
        if self.modality not in {"geo", "pmw", "sar"}:
            raise ValueError("satellite crop modality is invalid")
        if self.height < 1 or self.width < 1:
            raise ValueError("satellite crop dimensions must be positive")

    @property
    def fingerprint(self) -> str:
        """Return the deterministic contract fingerprint."""
        payload = {
            "modality": self.modality,
            "height": self.height,
            "width": self.width,
            "spatial_sampling": self.spatial_sampling,
            "quality_policy": self.quality_policy,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


CROP_CONTRACTS = {
    "geo": SatelliteCropContract(
        "geo",
        128,
        128,
        "content-coordinate normalization, nearest geolocated source pixel, "
        "native-index window",
        "netCDF validity mask; quality fields retained in provenance",
    ),
    "pmw": SatelliteCropContract(
        "pmw",
        64,
        64,
        "per-channel nearest geolocated source pixel then native-index window",
        "netCDF validity mask; missing canonical channels fail closed",
    ),
    "sar": SatelliteCropContract(
        "sar",
        128,
        128,
        "nearest geolocated source pixel then native-index window",
        "finite wind, quality_level>=2, rejection_flag==0; NWP ancillary excluded",
    ),
}


def _source_path(uri: object) -> Path:
    """Resolve the original satellite product location."""
    if not isinstance(uri, str) or not uri:
        raise PreprocessingError("satellite event source URI is missing")
    source = confine(workspace_root() / "data" / uri, must_exist=True)
    if source.is_symlink() or not source.is_file():
        raise PreprocessingError("satellite event source must be a regular workspace file")
    return source


def _array(variable: Any, *, apply_valid_range: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Read the selected measurement values into an array."""
    variable.set_auto_maskandscale(False)
    raw = np.asarray(variable[:])
    mask = np.ones(raw.shape, dtype=bool)
    if "_FillValue" in variable.ncattrs():
        mask &= raw != variable.getncattr("_FillValue")
    output = raw.astype(np.float32)
    if "scale_factor" in variable.ncattrs():
        output *= float(variable.getncattr("scale_factor"))
    if "add_offset" in variable.ncattrs():
        output += float(variable.getncattr("add_offset"))
    if apply_valid_range and "valid_range" in variable.ncattrs():
        lower, upper = np.asarray(variable.getncattr("valid_range"), dtype=np.float32)
        mask &= (output >= lower) & (output <= upper)
    mask &= np.isfinite(output)
    return output, mask


def _nearest_index(
    latitude: np.ndarray, longitude: np.ndarray, center_lat: float, center_lon: float
) -> tuple[int, int]:
    """Locate the grid point closest to the requested coordinate."""
    if latitude.shape != longitude.shape or latitude.ndim != 2:
        raise PreprocessingError("satellite geolocation arrays must be matching 2D fields")
    lon_delta = (longitude - center_lon + 180.0) % 360.0 - 180.0
    distance = (latitude - center_lat) ** 2 + (
        lon_delta * math.cos(math.radians(center_lat))
    ) ** 2
    distance[~np.isfinite(latitude) | ~np.isfinite(longitude)] = np.inf
    flat = int(np.argmin(distance))
    if not np.isfinite(distance.flat[flat]):
        raise PreprocessingError("satellite source has no valid geolocation")
    return tuple(int(value) for value in np.unravel_index(flat, distance.shape))


def _window(
    values: np.ndarray, valid: np.ndarray, center: tuple[int, int], shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Select the grid interval around the crop center."""
    if values.ndim != 2 or valid.shape != values.shape:
        raise PreprocessingError("satellite source channel must be a matching 2D field")
    height, width = shape
    output = np.zeros(shape, dtype=np.float32)
    mask = np.zeros(shape, dtype=bool)
    desired_y0 = center[0] - height // 2
    desired_x0 = center[1] - width // 2
    desired_y1 = desired_y0 + height
    desired_x1 = desired_x0 + width
    source_y0 = max(0, desired_y0)
    source_x0 = max(0, desired_x0)
    source_y1 = min(values.shape[0], desired_y1)
    source_x1 = min(values.shape[1], desired_x1)
    target_y0 = source_y0 - desired_y0
    target_x0 = source_x0 - desired_x0
    target_y1 = target_y0 + source_y1 - source_y0
    target_x1 = target_x0 + source_x1 - source_x0
    output[target_y0:target_y1, target_x0:target_x1] = values[
        source_y0:source_y1, source_x0:source_x1
    ]
    mask[target_y0:target_y1, target_x0:target_x1] = valid[
        source_y0:source_y1, source_x0:source_x1
    ]
    output[~mask] = 0.0
    return output, mask


def _geo_crop(
    dataset: Dataset, center_lat: float, center_lon: float, contract: SatelliteCropContract
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract a geostationary image around the causal center."""
    latitude, latitude_mask = _array(dataset.variables["latitude"], apply_valid_range=False)
    longitude, longitude_mask = _array(dataset.variables["longitude"], apply_valid_range=False)
    # The stored GEO patches encode latitude with a 180-degree positive offset despite
    # declaring a 90-degree add_offset. Normalize the content coordinates themselves;
    # the filename centre is never consulted.
    if np.nanmin(latitude) > 90.0:
        latitude -= 180.0
    longitude = (longitude + 180.0) % 360.0 - 180.0
    latitude[~latitude_mask] = np.nan
    longitude[~longitude_mask] = np.nan
    center = _nearest_index(latitude, longitude, center_lat, center_lon)
    data, valid = _array(dataset.variables["data"])
    if data.shape[0] != 16 or valid.shape != data.shape:
        raise PreprocessingError("GEO source does not contain 16 matching channels")
    values = []
    masks = []
    for channel in range(16):
        channel_values, channel_mask = _window(
            data[channel], valid[channel], center, (contract.height, contract.width)
        )
        values.append(channel_values)
        masks.append(channel_mask)
    return np.stack(values), np.stack(masks), [f"CMI_C{index:02d}" for index in range(1, 17)]


def _variable(dataset: Dataset, path: str) -> Any:
    """Look up the requested product variable."""
    parts = path.split("/")
    group: Any = dataset
    for part in parts[:-1]:
        if part not in group.groups:
            raise PreprocessingError(f"satellite source lacks group {part!r}")
        group = group.groups[part]
    if parts[-1] not in group.variables:
        raise PreprocessingError(f"satellite source lacks variable {path!r}")
    return group.variables[parts[-1]]


def _pmw_crop(
    dataset: Dataset,
    event: dict[str, Any],
    center_lat: float,
    center_lon: float,
    contract: SatelliteCropContract,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract microwave measurements around the causal center."""
    mapping = event.get("canonical_channel_mapping")
    if not isinstance(mapping, dict) or set(mapping) != {"37H", "37V", "89H", "89V"}:
        raise PreprocessingError("PMW event lacks four canonical source mappings")
    values = []
    masks = []
    for channel in ("37H", "37V", "89H", "89V"):
        path = mapping[channel]
        if not isinstance(path, str) or "/" not in path:
            raise PreprocessingError("PMW channel mapping is invalid")
        group_path = path.rsplit("/", 1)[0]
        latitude, latitude_mask = _array(_variable(dataset, f"{group_path}/latitude"))
        longitude, longitude_mask = _array(_variable(dataset, f"{group_path}/longitude"))
        latitude[~latitude_mask] = np.nan
        longitude[~longitude_mask] = np.nan
        center = _nearest_index(latitude, longitude, center_lat, center_lon)
        channel_values, channel_valid = _array(_variable(dataset, path))
        crop, mask = _window(
            channel_values, channel_valid, center, (contract.height, contract.width)
        )
        values.append(crop)
        masks.append(mask)
    return np.stack(values), np.stack(masks), ["37H", "37V", "89H", "89V"]


def _sar_crop(
    dataset: Dataset, center_lat: float, center_lon: float, contract: SatelliteCropContract
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Extract radar measurements around the causal center."""
    latitude, latitude_valid = _array(dataset.variables["lat"])
    longitude, longitude_valid = _array(dataset.variables["lon"])
    if latitude.ndim != 1 or longitude.ndim != 1:
        raise PreprocessingError("SAR coordinates must be rectilinear")
    lat_grid, lon_grid = np.meshgrid(latitude, longitude, indexing="ij")
    lat_valid_grid, lon_valid_grid = np.meshgrid(
        latitude_valid, longitude_valid, indexing="ij"
    )
    lat_grid[~lat_valid_grid] = np.nan
    lon_grid[~lon_valid_grid] = np.nan
    center = _nearest_index(lat_grid, lon_grid, center_lat, center_lon)
    wind, wind_valid = _array(dataset.variables["wind_speed"])
    quality, quality_valid = _array(dataset.variables["quality_level"])
    rejection, rejection_valid = _array(dataset.variables["rejection_flag"])
    if wind.shape[0] != 1 or quality.shape != wind.shape or rejection.shape != wind.shape:
        raise PreprocessingError("SAR wind and quality fields disagree")
    valid = (
        wind_valid[0]
        & quality_valid[0]
        & rejection_valid[0]
        & (quality[0] >= 2)
        & (rejection[0] == 0)
    )
    crop, mask = _window(wind[0], valid, center, (contract.height, contract.width))
    return crop[None, ...], mask[None, ...], ["wind_speed"]


def extract_satellite_crop(
    event: dict[str, Any], center: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Extract one finite native-grid crop centred only by causal position evidence."""
    if event.get("event_id") != center.get("event_id") or event.get("storm_id") != center.get(
        "storm_id"
    ):
        raise PreprocessingError("satellite event and causal centre identity disagree")
    if center.get("source_product_center_used") is not False:
        raise PreprocessingError("satellite crop cannot use the source-product centre")
    if event.get("temporal_role") != center.get("temporal_role"):
        if "temporal_role" in event or "temporal_role" in center:
            raise PreprocessingError("satellite event and centre temporal roles disagree")
    modality = event.get("modality")
    if modality not in CROP_CONTRACTS or event.get("model_eligible") is not True:
        raise PreprocessingError("satellite event is not model eligible")
    contract = CROP_CONTRACTS[modality]
    center_lat = float(center["center_lat"])
    center_lon = float(center["center_lon"])
    source = _source_path(event.get("uri"))
    with Dataset(source) as dataset:
        if modality == "geo":
            values, mask, channels = _geo_crop(dataset, center_lat, center_lon, contract)
        elif modality == "pmw":
            values, mask, channels = _pmw_crop(
                dataset, event, center_lat, center_lon, contract
            )
        else:
            values, mask, channels = _sar_crop(dataset, center_lat, center_lon, contract)
    if values.shape != mask.shape or values.shape[1:] != (contract.height, contract.width):
        raise PreprocessingError("satellite crop dimensions disagree with contract")
    if not np.isfinite(values).all():
        raise PreprocessingError("satellite crop contains non-finite values")
    metadata = {
        "schema": SATELLITE_CROP_SCHEMA,
        "event_id": event["event_id"],
        "storm_id": event["storm_id"],
        "modality": modality,
        "channels": channels,
        "shape": list(values.shape),
        "valid_fraction": float(mask.mean()),
        "contract_sha256": contract.fingerprint,
        "contract": {
            "height": contract.height,
            "width": contract.width,
            "spatial_sampling": contract.spatial_sampling,
            "quality_policy": contract.quality_policy,
        },
        "center": {
            "lat": center_lat,
            "lon": center_lon,
            "source": center["center_source"],
            "valid_time": center["center_valid_time"],
            "available_at": center["center_available_at"],
            "age_hours": center["center_age_hours"],
        },
        "source": {
            "uri": source.relative_to(workspace_root()).as_posix(),
            "bytes": source.stat().st_size,
        },
        "causal_boundary": {
            "source_product_center_used": False,
            "best_track_fields_used": False,
            "nwp_ancillary_fields_used": False,
        },
        **(
            {"temporal_role": event["temporal_role"]}
            if "temporal_role" in event
            else {}
        ),
    }
    return values.astype(np.float32), mask.astype(bool), metadata


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_file(path: str | Path, label: str) -> tuple[Path, Any]:
    """Read the crop metadata from disk."""
    source = confine(path, must_exist=True)
    if source.is_symlink() or not source.is_file():
        raise PreprocessingError(f"{label} must be a regular workspace file")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreprocessingError(f"{label} is not valid JSON") from exc
    return source, payload


def build_satellite_crop_worklist(
    *, event_catalog_path: str | Path, event_centers_path: str | Path
) -> dict[str, Any]:
    """Bind every causally centred selected event to one deterministic crop task."""
    event_source, events = _json_file(event_catalog_path, "satellite event catalog")
    center_source, centers = _json_file(event_centers_path, "satellite event centres")
    if not isinstance(events, list) or not isinstance(centers, list):
        raise PreprocessingError("satellite crop worklist sources must be lists")
    event_audit_source, event_audit = _json_file(
        event_source.parent / "audit.json", "satellite event audit"
    )
    center_audit_source, center_audit = _json_file(
        center_source.parent / "audit.json", "satellite event-centre audit"
    )
    event_schema = event_audit.get("schema") if isinstance(event_audit, dict) else None
    multiyear = event_schema == MULTIYEAR_SATELLITE_EVENT_SCHEMA
    expected_center_schema = (
        MULTIYEAR_EVENT_CENTER_SCHEMA if multiyear else EVENT_CENTER_SCHEMA
    )
    if (
        not isinstance(event_audit, dict)
        or event_schema
        not in {SATELLITE_EVENT_SCHEMA, MULTIYEAR_SATELLITE_EVENT_SCHEMA}
        or event_audit.get("events_sha256") != _sha256(event_source)
        or not isinstance(center_audit, dict)
        or center_audit.get("schema") != expected_center_schema
        or center_audit.get("centers_sha256") != _sha256(center_source)
    ):
        raise PreprocessingError("satellite crop sources are incomplete or incompatible")
    event_by_id = {
        event["event_id"]: event
        for event in events
        if isinstance(event, dict) and isinstance(event.get("event_id"), str)
    }
    tasks = []
    for center in centers:
        if not isinstance(center, dict) or center.get("event_id") not in event_by_id:
            raise PreprocessingError("event centre is absent from the satellite catalog")
        event = event_by_id[center["event_id"]]
        if event.get("model_eligible") is not True:
            raise PreprocessingError("event centre selects a non-model-eligible event")
        if multiyear and (
            event.get("temporal_role") not in {"fit", "calibration", "test"}
            or center.get("temporal_role") != event.get("temporal_role")
        ):
            raise PreprocessingError("satellite crop task has an inadmissible temporal role")
        tasks.append(
            {
                "event_id": event["event_id"],
                "storm_id": event["storm_id"],
                "modality": event["modality"],
                "acquisition_end": event["acquisition_end"],
                "contract_sha256": CROP_CONTRACTS[event["modality"]].fingerprint,
                **(
                    {"temporal_role": event["temporal_role"]} if multiyear else {}
                ),
            }
        )
    tasks.sort(key=lambda task: (task["modality"], task["acquisition_end"], task["event_id"]))
    if len({task["event_id"] for task in tasks}) != len(tasks):
        raise PreprocessingError("satellite crop worklist has duplicate events")
    freeze_record = center_audit.get("model_selection_freeze")
    if multiyear:
        from ..corrections.model_selection import verify_temporal_roles

        verify_temporal_roles(
            {task["storm_id"]: task["temporal_role"] for task in tasks}, freeze_record
        )
    return {
        "schema": (
            MULTIYEAR_CROP_WORKLIST_SCHEMA if multiyear else CROP_WORKLIST_SCHEMA
        ),
        "tasks": tasks,
        "counts": {
            "tasks": len(tasks),
            "storms": len({task["storm_id"] for task in tasks}),
            "by_modality": dict(
                sorted(
                    {
                        modality: sum(task["modality"] == modality for task in tasks)
                        for modality in CROP_CONTRACTS
                    }.items()
                )
            ),
        },
        "sources": {
            "event_catalog_uri": event_source.relative_to(workspace_root()).as_posix(),
            "event_catalog_sha256": _sha256(event_source),
            "event_catalog_audit_sha256": _sha256(event_audit_source),
            "event_centers_uri": center_source.relative_to(workspace_root()).as_posix(),
            "event_centers_sha256": _sha256(center_source),
            "event_centers_audit_sha256": _sha256(center_audit_source),
        },
        **({"model_selection_freeze": freeze_record} if freeze_record is not None else {}),
    }


def write_satellite_crop_worklist(payload: dict[str, Any], output_path: str | Path) -> Path:
    """Write one immutable crop worklist JSON."""
    if payload.get("schema") not in {
        CROP_WORKLIST_SCHEMA,
        MULTIYEAR_CROP_WORKLIST_SCHEMA,
    }:
        raise PreprocessingError("satellite crop worklist schema is unsupported")
    destination = confine(output_path)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite crop worklist {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, destination)
    return destination


def _artifact_paths(output_root: Path, modality: str, event_id: str) -> tuple[Path, Path]:
    """Locate the crop files associated with the observation."""
    directory = output_root / modality / event_id
    return directory / "crop.npz", directory / "manifest.json"


def _valid_artifact(
    output_root: Path,
    task: dict[str, Any],
    *,
    strict: bool = False,
    allow_role_neutral: bool = False,
) -> bool:
    """Check for valid artifact."""
    crop_path, manifest_path = _artifact_paths(output_root, task["modality"], task["event_id"])
    if not manifest_path.exists():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_role = manifest.get("temporal_role")
        task_role = task.get("temporal_role")
        role_matches = manifest_role == task_role or (
            allow_role_neutral
            and manifest_role is None
            and task_role in {"fit", "calibration", "test"}
        )
        valid = (
            manifest.get("schema") == SATELLITE_CROP_SCHEMA
            and manifest.get("event_id") == task["event_id"]
            and manifest.get("contract_sha256") == task["contract_sha256"]
            and role_matches
            and crop_path.is_file()
            and manifest.get("artifact_sha256") == _sha256(crop_path)
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        valid = False
    if strict and not valid:
        raise PreprocessingError(f"existing satellite crop is invalid for {task['event_id']}")
    return valid


def _write_crop_artifact(
    values: np.ndarray,
    mask: np.ndarray,
    metadata: dict[str, Any],
    output_root: Path,
) -> dict[str, Path]:
    """Write crop artifact."""
    crop_path, manifest_path = _artifact_paths(
        output_root, metadata["modality"], metadata["event_id"]
    )
    if manifest_path.exists():
        raise PreprocessingError(f"refusing to overwrite crop {metadata['event_id']}")
    crop_path.parent.mkdir(parents=True, exist_ok=True)
    stream = io.BytesIO()
    np.savez_compressed(stream, values=values, mask=mask)
    temporary_crop = crop_path.with_name(crop_path.name + ".tmp")
    temporary_crop.write_bytes(stream.getvalue())
    os.replace(temporary_crop, crop_path)
    manifest = dict(metadata)
    manifest["artifact_uri"] = crop_path.relative_to(workspace_root()).as_posix()
    manifest["artifact_sha256"] = _sha256(crop_path)
    manifest["values_sha256"] = hashlib.sha256(values.tobytes()).hexdigest()
    manifest["mask_sha256"] = hashlib.sha256(mask.tobytes()).hexdigest()
    temporary_manifest = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary_manifest, manifest_path)
    return {"crop": crop_path, "manifest": manifest_path}


def run_satellite_crop_worklist(
    *,
    worklist_path: str | Path,
    event_catalog_path: str | Path,
    event_centers_path: str | Path,
    output_dir: str | Path,
    existing_output_dirs: tuple[str | Path, ...] = (),
    max_tasks: int = 0,
    shard_count: int = 1,
    shard_index: int = 0,
    modality: str | None = None,
) -> dict[str, Any]:
    """Resume a deterministic crop shard without overwriting valid artifacts.

    Parameters
    ----------
    existing_output_dirs
        Read-only crop roots whose valid artifacts may satisfy worklist tasks. If
        duplicate roots contain different artifact hashes, processing fails closed.
    """
    if (
        max_tasks < 0
        or shard_count < 1
        or not 0 <= shard_index < shard_count
        or modality not in {None, *CROP_CONTRACTS}
    ):
        raise PreprocessingError("satellite crop runner limits or shard are invalid")
    worklist_source, worklist = _json_file(worklist_path, "satellite crop worklist")
    event_source, events = _json_file(event_catalog_path, "satellite event catalog")
    center_source, centers = _json_file(event_centers_path, "satellite event centres")
    if not isinstance(worklist, dict) or worklist.get("schema") not in {
        CROP_WORKLIST_SCHEMA,
        MULTIYEAR_CROP_WORKLIST_SCHEMA,
    }:
        raise PreprocessingError("satellite crop worklist schema is unsupported")
    if worklist["schema"] == MULTIYEAR_CROP_WORKLIST_SCHEMA:
        from ..corrections.model_selection import verify_temporal_roles

        verify_temporal_roles(
            {task["storm_id"]: task["temporal_role"] for task in worklist["tasks"]},
            worklist.get("model_selection_freeze"),
        )
    if worklist.get("sources", {}).get("event_catalog_sha256") != _sha256(
        event_source
    ) or worklist.get("sources", {}).get("event_centers_sha256") != _sha256(center_source):
        raise PreprocessingError("satellite crop worklist source hash mismatch")
    event_by_id = {event["event_id"]: event for event in events}
    center_by_id = {center["event_id"]: center for center in centers}
    output_root = confine(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    existing_roots = tuple(confine(path, must_exist=True) for path in existing_output_dirs)
    if any(root.is_symlink() or not root.is_dir() for root in existing_roots):
        raise PreprocessingError("existing satellite crop roots must be regular directories")
    tasks = [
        task
        for task in worklist["tasks"]
        if (modality is None or task["modality"] == modality)
        and int(hashlib.sha256(task["event_id"].encode()).hexdigest(), 16) % shard_count
        == shard_index
    ]
    processed = successes = skipped = reused = failures = 0
    errors: list[dict[str, str]] = []
    for task in tasks:
        if _valid_artifact(output_root, task):
            skipped += 1
            continue
        reusable = [
            root
            for root in existing_roots
            if _valid_artifact(root, task, allow_role_neutral=True)
        ]
        if reusable:
            hashes = {
                _sha256(_artifact_paths(root, task["modality"], task["event_id"])[0])
                for root in reusable
            }
            if len(hashes) != 1:
                raise PreprocessingError(
                    f"existing satellite crops conflict for {task['event_id']}"
                )
            reused += 1
            continue
        if max_tasks and processed >= max_tasks:
            break
        processed += 1
        try:
            values, mask, metadata = extract_satellite_crop(
                event_by_id[task["event_id"]], center_by_id[task["event_id"]]
            )
            _write_crop_artifact(values, mask, metadata, output_root)
            successes += 1
        except Exception as exc:
            failures += 1
            errors.append({"event_id": task["event_id"], "error": str(exc)})
    state = {
        "schema": worklist["schema"],
        "worklist_sha256": _sha256(worklist_source),
        "shard_count": shard_count,
        "shard_index": shard_index,
        "modality": modality,
        "assigned_tasks": len(tasks),
        "processed_this_invocation": processed,
        "successes_this_invocation": successes,
        "failures_this_invocation": failures,
        "skipped_valid_artifacts": skipped,
        "reused_existing_artifacts": reused,
        "existing_output_dirs": [
            root.relative_to(workspace_root()).as_posix() for root in existing_roots
        ],
        "errors": errors,
    }
    scope = modality or "all"
    state_path = output_root / (
        f"state-{scope}-shard-{shard_index:04d}-of-{shard_count:04d}.json"
    )
    temporary_state = state_path.with_name(state_path.name + ".tmp")
    temporary_state.write_text(
        json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary_state, state_path)
    return state


__all__ = [
    "CROP_CONTRACTS",
    "CROP_WORKLIST_SCHEMA",
    "MULTIYEAR_CROP_WORKLIST_SCHEMA",
    "SATELLITE_CROP_SCHEMA",
    "SatelliteCropContract",
    "build_satellite_crop_worklist",
    "extract_satellite_crop",
    "run_satellite_crop_worklist",
    "write_satellite_crop_worklist",
]
