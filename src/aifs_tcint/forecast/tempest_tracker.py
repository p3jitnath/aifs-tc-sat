"""Run the pinned TempestExtremes tracker on a real AIFS forecast.

The AIFS NetCDF pilot uses an ECMWF octahedral reduced Gaussian grid represented
as one-dimensional latitude and longitude vectors.  TempestExtremes needs the
neighbour connectivity for that unstructured representation, so this module
creates the confined connectivity file and then invokes the official
``DetectNodes`` and ``StitchNodes`` executables.  It never implements tracking
itself.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import subprocess
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset, num2date

from ..paths import PathConfinementError, confine, workspace_root
from .causal_track_association import CausalIssuePosition, causal_issue_position_dict

TEMPEST_RELEASE = "v2.4.2"
TEMPEST_SOURCE_URI = (
    "https://github.com/ClimateGlobalChange/tempestextremes/archive/refs/tags/v2.4.2.tar.gz"
)
TEMPEST_SOURCE_REVISION = "02aabcaf375dc48b13b95fdc66af105435a32229"
REQUIRED_FORECAST_FIELDS = (
    "msl",
    "u_850",
    "v_850",
    "z_850",
    "z_300",
    "z_500",
)
DEFAULT_ISSUE_DISTANCE_KM = 600.0


class TempestTrackerError(ValueError):
    """Raised when a real TempestExtremes tracking gate fails."""


@dataclass(frozen=True)
class ForecastGrid:
    """Coordinates and contiguous reduced-Gaussian latitude rows."""

    latitude: np.ndarray
    longitude: np.ndarray
    row_starts: tuple[int, ...]
    row_counts: tuple[int, ...]

    @property
    def size(self) -> int:
        """Return the number of grid points."""
        return int(self.latitude.size)


@dataclass(frozen=True)
class StitchedTrackPoint:
    """One point parsed from TempestExtremes' CSV trajectory output."""

    track_id: str
    valid_time: datetime
    lon: float
    lat: float
    msl: float
    wind: float
    z_850: float


def sha256_file(path: str | Path) -> str:
    """Hash a confined regular file in streaming blocks."""
    file_path = _regular_file(path, label="file")
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _regular_file(path: str | Path, *, label: str) -> Path:
    """Resolve a file and reject inputs that violate the workspace contract."""
    raw = Path(path)
    if raw.is_symlink():
        raise TempestTrackerError(f"{label} must not be a symlink")
    try:
        resolved = confine(raw, must_exist=True)
    except (FileNotFoundError, OSError, PathConfinementError, ValueError) as exc:
        raise TempestTrackerError(f"{label} is not confined or unavailable") from exc
    if resolved.is_symlink() or not resolved.is_file():
        raise TempestTrackerError(f"{label} must be a regular file")
    return resolved


def _output_path(path: str | Path, *, label: str) -> Path:
    """Resolve the destination for the extracted track."""
    raw = Path(path)
    if raw.is_symlink():
        raise TempestTrackerError(f"{label} must not be a symlink")
    try:
        resolved = confine(raw, must_exist=False)
    except (OSError, PathConfinementError, ValueError) as exc:
        raise TempestTrackerError(f"{label} is not confined") from exc
    if resolved.exists() or resolved.is_symlink():
        raise TempestTrackerError(f"refusing to overwrite {label}: {resolved}")
    return resolved


def _atomic_write(path: Path, payload: str) -> None:
    """Write a generated text artifact without leaving a partial destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(temporary_fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def write_json_artifact(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write one immutable JSON artifact inside the workspace."""
    destination = _output_path(path, label="JSON artifact")
    _atomic_write(destination, json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return destination


def load_forecast_grid(
    forecast_path: str | Path,
    *,
    latitude_name: str = "latitude",
    longitude_name: str = "longitude",
) -> ForecastGrid:
    """Load and validate the AIFS reduced-Gaussian coordinate layout."""
    path = _regular_file(forecast_path, label="AIFS forecast")
    try:
        with Dataset(path, "r") as dataset:
            if (
                latitude_name not in dataset.variables
                or longitude_name not in dataset.variables
            ):
                raise TempestTrackerError("forecast is missing latitude/longitude variables")
            latitude = np.asarray(dataset.variables[latitude_name][:], dtype=np.float64)
            longitude = np.asarray(dataset.variables[longitude_name][:], dtype=np.float64)
    except TempestTrackerError:
        raise
    except (OSError, RuntimeError, ValueError) as exc:
        raise TempestTrackerError("could not read AIFS grid coordinates") from exc

    if latitude.ndim != 1 or longitude.ndim != 1 or latitude.size != longitude.size:
        raise TempestTrackerError(
            "AIFS coordinates must be equal-length one-dimensional arrays"
        )
    if (
        latitude.size < 4
        or not np.isfinite(latitude).all()
        or not np.isfinite(longitude).all()
    ):
        raise TempestTrackerError("AIFS coordinates must be finite and nontrivial")

    row_starts = np.r_[0, np.flatnonzero(np.abs(np.diff(latitude)) > 1.0e-5) + 1]
    row_ends = np.r_[row_starts[1:], latitude.size]
    row_counts = row_ends - row_starts
    if len(row_starts) < 2 or np.any(row_counts < 2):
        raise TempestTrackerError("AIFS coordinates do not contain usable latitude rows")

    for start, end in zip(row_starts, row_ends, strict=True):
        row_longitude = np.mod(longitude[start:end], 360.0)
        expected = np.arange(end - start, dtype=np.float64) * 360.0 / (end - start)
        if not np.allclose(row_longitude, expected, atol=2.0e-3, rtol=0.0):
            raise TempestTrackerError(
                "AIFS longitude rows are not uniform reduced-Gaussian rows"
            )

    return ForecastGrid(
        latitude=latitude,
        longitude=np.mod(longitude, 360.0),
        row_starts=tuple(int(value) for value in row_starts),
        row_counts=tuple(int(value) for value in row_counts),
    )


def _row_fraction_candidates(longitude: float, row_count: int) -> tuple[int, int]:
    """Return the two circularly adjacent indices at a longitude."""
    position = (longitude % 360.0) * row_count / 360.0
    lower = int(math.floor(position)) % row_count
    return lower, (lower + 1) % row_count


def build_connectivity(
    forecast_path: str | Path,
    destination: str | Path,
    *,
    latitude_name: str = "latitude",
    longitude_name: str = "longitude",
) -> tuple[Path, ForecastGrid]:
    """Create a TempestGridConnectivityFileV2.0 for the AIFS grid.

    Each point is connected to its two periodic neighbours in the same latitude
    row and to the two longitude-bracketing points in each adjacent row.  The
    resulting graph is the reduced-Gaussian cell adjacency used by the official
    TempestExtremes kernels; it is not a replacement tracker.
    """
    grid = load_forecast_grid(
        forecast_path, latitude_name=latitude_name, longitude_name=longitude_name
    )
    path = _output_path(destination, label="TempestExtremes connectivity")
    neighbors = [set() for _ in range(grid.size)]
    row_ids = [
        np.arange(start, start + count, dtype=np.int64)
        for start, count in zip(grid.row_starts, grid.row_counts, strict=True)
    ]

    for ids in row_ids:
        for local, point in enumerate(ids):
            neighbors[int(point)].add(int(ids[(local - 1) % len(ids)]))
            neighbors[int(point)].add(int(ids[(local + 1) % len(ids)]))

    for row_index in range(len(row_ids) - 1):
        upper_ids = row_ids[row_index]
        lower_ids = row_ids[row_index + 1]
        for point in upper_ids:
            for candidate in _row_fraction_candidates(
                float(grid.longitude[point]), len(lower_ids)
            ):
                neighbors[int(point)].add(int(lower_ids[candidate]))
                neighbors[int(lower_ids[candidate])].add(int(point))
        for point in lower_ids:
            for candidate in _row_fraction_candidates(
                float(grid.longitude[point]), len(upper_ids)
            ):
                neighbors[int(point)].add(int(upper_ids[candidate]))
                neighbors[int(upper_ids[candidate])].add(int(point))

    lines = ["#TempestGridConnectivityFileV2.0", f"1,{grid.size}"]
    for point in range(grid.size):
        point_neighbors = sorted(neighbors[point])
        line = (
            f"{grid.longitude[point]:.14e},{grid.latitude[point]:.14e},"
            f"1.00000000000000e+00,{len(point_neighbors)}"
        )
        if point_neighbors:
            line += "," + ",".join(str(neighbor + 1) for neighbor in point_neighbors)
        lines.append(line)
    _atomic_write(path, "\n".join(lines) + "\n")
    return path, grid


def forecast_times(forecast_path: str | Path) -> tuple[datetime, ...]:
    """Read the forecast's UTC time coordinate without reading field arrays."""
    path = _regular_file(forecast_path, label="AIFS forecast")
    try:
        with Dataset(path, "r") as dataset:
            if "time" not in dataset.variables:
                raise TempestTrackerError("forecast is missing its time coordinate")
            time_var = dataset.variables["time"]
            values = time_var[:]
            converted = num2date(
                values,
                units=time_var.units,
                calendar=getattr(time_var, "calendar", "standard"),
                only_use_cftime_datetimes=False,
                only_use_python_datetimes=True,
            )
    except TempestTrackerError:
        raise
    except (AttributeError, OSError, RuntimeError, ValueError) as exc:
        raise TempestTrackerError("could not decode forecast times") from exc
    result = []
    for value in converted:
        if value.tzinfo is None:
            value = value.replace(tzinfo=UTC)
        result.append(value.astimezone(UTC))
    if not result or len(set(result)) != len(result):
        raise TempestTrackerError("forecast time coordinate must be nonempty and unique")
    return tuple(result)


def _safe_environment() -> dict[str, str]:
    """Keep loader/compiler variables while excluding credential-like variables."""
    blocked = ("CDSAPI", "KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
    return {
        key: value
        for key, value in os.environ.items()
        if not any(token in key.upper() for token in blocked)
    }


def _executable(path: str | Path, name: str) -> Path:
    """Resolve the configured tracker executable."""
    executable = _regular_file(path, label=f"{name} executable")
    if executable.name != name:
        raise TempestTrackerError(f"{name} executable has unexpected filename")
    return executable


def _option_args(options: Mapping[str, object]) -> list[str]:
    """Convert the configured tracker options to command arguments."""
    args: list[str] = []
    for name, value in options.items():
        if value is None or value is False:
            continue
        args.append(f"--{name}")
        if value is not True:
            args.append(str(value))
    return args


def _run_command(command: Sequence[str], log_path: Path) -> subprocess.CompletedProcess[str]:
    """Run command."""
    completed = subprocess.run(
        list(command),
        cwd=workspace_root(),
        env=_safe_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    _atomic_write(log_path, completed.stdout + completed.stderr)
    if completed.returncode != 0:
        summary = (completed.stdout + completed.stderr).strip().splitlines()[-1:]
        raise TempestTrackerError(
            f"{Path(command[0]).name} failed with exit code {completed.returncode}: "
            f"{' '.join(summary)}"
        )
    return completed


def _normalise_column(name: str) -> str:
    """Normalise column."""
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lstrip("#").lower()).strip("_")


def _column(columns: Mapping[str, str], *names: str) -> str:
    """Locate the requested field in the tracker output."""
    for name in names:
        if name in columns:
            return columns[name]
    raise TempestTrackerError(f"TempestExtremes CSV is missing column {names[0]!r}")


def _number(row: Mapping[str, str], column: str) -> float:
    """Read a numeric tracker field."""
    try:
        value = float(row[column])
    except (KeyError, TypeError, ValueError) as exc:
        raise TempestTrackerError(
            f"invalid numeric TempestExtremes value in {column!r}"
        ) from exc
    if not math.isfinite(value):
        raise TempestTrackerError(f"non-finite TempestExtremes value in {column!r}")
    return value


def _track_datetime(row: Mapping[str, str], columns: Mapping[str, str]) -> datetime:
    """Convert tracker time fields to a single timestamp."""
    if "valid_time" in columns or "time" in columns:
        column = columns.get("valid_time", columns.get("time"))
        assert column is not None
        try:
            value = datetime.fromisoformat(row[column].replace("Z", "+00:00"))
        except (KeyError, TypeError, ValueError) as exc:
            raise TempestTrackerError("invalid TempestExtremes ISO time") from exc
        return (value if value.tzinfo else value.replace(tzinfo=UTC)).astimezone(UTC)

    year = _column(columns, "year")
    month = _column(columns, "month")
    day = _column(columns, "day")
    hour = _column(columns, "hour")
    minute = columns.get("minute")
    second = columns.get("second")
    try:
        return datetime(
            int(row[year]),
            int(row[month]),
            int(row[day]),
            int(row[hour]),
            int(row[minute]) if minute else 0,
            int(float(row[second])) if second else 0,
            tzinfo=UTC,
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise TempestTrackerError("invalid TempestExtremes calendar columns") from exc


def read_stitched_csv(path: str | Path) -> tuple[StitchedTrackPoint, ...]:
    """Parse the CSV emitted by the official StitchNodes executable."""
    source = _regular_file(path, label="StitchNodes output")
    lines = [
        line
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(lines) < 2:
        raise TempestTrackerError("StitchNodes produced no trajectory rows")
    reader = csv.DictReader(lines)
    if reader.fieldnames is None:
        raise TempestTrackerError("StitchNodes CSV has no header")
    columns = {_normalise_column(name): name for name in reader.fieldnames if name is not None}
    track_column = _column(columns, "track_id", "track", "trajectory", "id")
    lon_column = _column(columns, "lon", "longitude")
    lat_column = _column(columns, "lat", "latitude")
    msl_column = _column(columns, "msl", "psl", "slp", "pressure")
    wind_column = _column(columns, "wind", "vmax", "wind_speed")
    z850_column = _column(columns, "z_850", "z850", "height", "z")
    points: list[StitchedTrackPoint] = []
    for row in reader:
        if None in row:
            raise TempestTrackerError("StitchNodes CSV contains an over-wide row")
        points.append(
            StitchedTrackPoint(
                track_id=str(row[track_column]),
                valid_time=_track_datetime(row, columns),
                lon=_number(row, lon_column),
                lat=_number(row, lat_column),
                msl=_number(row, msl_column),
                wind=_number(row, wind_column),
                z_850=_number(row, z850_column),
            )
        )
    if not points:
        raise TempestTrackerError("StitchNodes produced no trajectory rows")
    if any(point.lat < -90.0 or point.lat > 90.0 for point in points):
        raise TempestTrackerError("StitchNodes produced an invalid latitude")
    return tuple(sorted(points, key=lambda point: (point.track_id, point.valid_time)))


def run_tempest_tracker(
    *,
    forecast_path: str | Path,
    output_dir: str | Path,
    connectivity_path: str | Path,
    detect_executable: str | Path,
    stitch_executable: str | Path,
    detect_options: Mapping[str, object],
    stitch_options: Mapping[str, object],
) -> dict[str, Any]:
    """Run DetectNodes then StitchNodes on the supplied real AIFS forecast."""
    forecast = _regular_file(forecast_path, label="AIFS forecast")
    connectivity = _regular_file(connectivity_path, label="TempestExtremes connectivity")
    detect = _executable(detect_executable, "DetectNodes")
    stitch = _executable(stitch_executable, "StitchNodes")
    destination = _output_path(output_dir, label="TempestExtremes output directory")
    destination.mkdir(parents=True, exist_ok=False)
    detect_output = destination / "detect_nodes.txt"
    stitch_output = destination / "stitch_nodes.csv"

    detect_command = [
        str(detect),
        "--in_data",
        str(forecast),
        "--in_connect",
        str(connectivity),
        "--out",
        str(detect_output),
    ] + _option_args(detect_options)
    stitch_command = [
        str(stitch),
        "--in",
        str(detect_output),
        "--in_connect",
        str(connectivity),
        "--out",
        str(stitch_output),
    ] + _option_args(stitch_options)
    detect_result = _run_command(detect_command, destination / "detect_nodes.log")
    stitch_result = _run_command(stitch_command, destination / "stitch_nodes.log")
    points = read_stitched_csv(stitch_output)
    return {
        "output_dir": destination,
        "detect_output": detect_output,
        "stitch_output": stitch_output,
        "detect_command": tuple(detect_command),
        "stitch_command": tuple(stitch_command),
        "detect_returncode": detect_result.returncode,
        "stitch_returncode": stitch_result.returncode,
        "points": points,
    }


def group_tracks(
    points: Sequence[StitchedTrackPoint],
) -> dict[str, tuple[StitchedTrackPoint, ...]]:
    """Group and time-sort parsed TempestExtremes points by trajectory id."""
    grouped: defaultdict[str, list[StitchedTrackPoint]] = defaultdict(list)
    for point in points:
        grouped[point.track_id].append(point)
    result = {}
    for track_id, track_points in grouped.items():
        ordered = tuple(sorted(track_points, key=lambda point: point.valid_time))
        if len({point.valid_time for point in ordered}) != len(ordered):
            raise TempestTrackerError(
                f"TempestExtremes track {track_id!r} repeats a valid time"
            )
        result[track_id] = ordered
    return result


def candidate_aifs_tracks(
    points: Sequence[StitchedTrackPoint],
    *,
    issue_time: datetime,
    minimum_duration: timedelta = timedelta(hours=12),
) -> dict[str, tuple[StitchedTrackPoint, ...]]:
    """Return every eligible AIFS track that starts at the issue time.

    This is deliberately a candidate generator.  It does not rank candidates
    globally, because a global forecast may contain several simultaneous
    cyclones and no one track is storm-specific without a causal issue-time fix.
    """
    if issue_time.tzinfo is None:
        raise TempestTrackerError("issue time must be timezone-aware")
    normalized_issue = issue_time.astimezone(UTC)
    candidates = {}
    for track_id, track_points in group_tracks(points).items():
        valid, _reasons = _forecast_validity(
            track_points,
            issue_time=normalized_issue,
            minimum_duration=minimum_duration,
        )
        if not valid:
            continue
        candidates[track_id] = track_points
    return dict(sorted(candidates.items()))


def _forecast_validity(
    track_points: tuple[StitchedTrackPoint, ...],
    *,
    issue_time: datetime,
    minimum_duration: timedelta,
) -> tuple[bool, tuple[str, ...]]:
    """Evaluate forecast-track quality independently of storm association."""
    reasons: list[str] = []
    if not track_points or track_points[0].valid_time != issue_time:
        reasons.append("does_not_start_at_issue_time")
    if (
        track_points
        and track_points[-1].valid_time - track_points[0].valid_time < minimum_duration
    ):
        reasons.append("shorter_than_minimum_duration")
    if any(
        not math.isfinite(point.lat)
        or not math.isfinite(point.lon)
        or not math.isfinite(point.wind)
        for point in track_points
    ):
        reasons.append("non_finite_forecast_point")
    if any(abs(point.lat) > 50.0 for point in track_points):
        reasons.append("latitude_out_of_bounds")
    if any(point.wind < 10.0 for point in track_points):
        reasons.append("wind_below_tracking_threshold")
    return not reasons, tuple(reasons)


def _issue_time_tracks(
    points: Sequence[StitchedTrackPoint], *, issue_time: datetime
) -> dict[str, tuple[StitchedTrackPoint, ...]]:
    """Return tracks whose first point is at ``issue_time`` for association only."""
    normalized_issue = issue_time.astimezone(UTC)
    return {
        track_id: track_points
        for track_id, track_points in group_tracks(points).items()
        if track_points and track_points[0].valid_time == normalized_issue
    }


def _great_circle_distance_km(
    first_lat: float, first_lon: float, second_lat: float, second_lon: float
) -> float:
    """Return the spherical distance between two points in kilometres."""
    first_latitude = math.radians(first_lat)
    second_latitude = math.radians(second_lat)
    delta_latitude = second_latitude - first_latitude
    delta_longitude = math.radians((second_lon - first_lon + 180.0) % 360.0 - 180.0)
    haversine = (
        math.sin(delta_latitude / 2.0) ** 2
        + math.cos(first_latitude)
        * math.cos(second_latitude)
        * math.sin(delta_longitude / 2.0) ** 2
    )
    return 6371.0088 * 2.0 * math.asin(math.sqrt(min(1.0, haversine)))


def _track_point_dict(point: StitchedTrackPoint) -> dict[str, object]:
    """Serialize the position and time of a track point."""
    return {
        "valid_time": point.valid_time.isoformat(),
        "lat": point.lat,
        "lon": ((point.lon + 180.0) % 360.0) - 180.0,
        "msl": point.msl,
        "wind": point.wind,
        "z_850": point.z_850,
    }


def _valid_track_position(point: StitchedTrackPoint) -> bool:
    """Check for valid track position."""
    return (
        math.isfinite(point.lat)
        and math.isfinite(point.lon)
        and -90.0 <= point.lat <= 90.0
        and -180.0 <= ((point.lon + 180.0) % 360.0) - 180.0 <= 180.0
    )


def _valid_issue_position(position: CausalIssuePosition, issue_time: datetime) -> bool:
    """Check for valid issue position."""
    if not isinstance(position.valid_time, datetime) or position.valid_time.tzinfo is None:
        return False
    if not isinstance(position.available_at, datetime) or position.available_at.tzinfo is None:
        return False
    if position.valid_time.astimezone(UTC) != issue_time:
        return False
    if position.available_at.astimezone(UTC) > issue_time:
        return False
    return (
        math.isfinite(position.lat)
        and math.isfinite(position.lon)
        and -90.0 <= position.lat <= 90.0
        and -180.0 <= position.lon <= 180.0
    )


def associate_tracks_to_storms(
    points: Sequence[StitchedTrackPoint],
    *,
    issue_time: datetime,
    storm_positions: Mapping[str, Sequence[CausalIssuePosition]],
    max_distance_km: float = DEFAULT_ISSUE_DISTANCE_KM,
    minimum_duration: timedelta = timedelta(hours=12),
) -> dict[str, object]:
    """Associate global AIFS tracks with storms using issue-time CARQ positions.

    Association validity uses only the issue-time position and the first point of
    each global track.  Forecast validity (duration, latitude, wind, and finite
    future points) is reported separately and never resolves an association.
    Multiple nearby tracks, multiple CARQ positions, and shared candidates across
    simultaneous storms fail closed.
    """
    if not isinstance(issue_time, datetime) or issue_time.tzinfo is None:
        raise TempestTrackerError("issue time must be timezone-aware")
    if not math.isfinite(max_distance_km) or max_distance_km <= 0.0:
        raise TempestTrackerError("maximum issue-time distance must be positive and finite")
    normalized_issue = issue_time.astimezone(UTC)
    all_tracks = group_tracks(points)
    association_tracks = _issue_time_tracks(points, issue_time=normalized_issue)
    forecast_status = {
        track_id: _forecast_validity(
            track_points,
            issue_time=normalized_issue,
            minimum_duration=minimum_duration,
        )
        for track_id, track_points in association_tracks.items()
    }
    candidate_summaries = [
        {
            "track_id": track_id,
            "issue_time": track_points[0].valid_time.isoformat(),
            "issue_lat": track_points[0].lat,
            "issue_lon": ((track_points[0].lon + 180.0) % 360.0) - 180.0,
            "duration_hours": (
                track_points[-1].valid_time - track_points[0].valid_time
            ).total_seconds()
            / 3600.0,
            "point_count": len(track_points),
            "forecast_valid": forecast_status[track_id][0],
            "forecast_invalid_reasons": list(forecast_status[track_id][1]),
        }
        for track_id, track_points in association_tracks.items()
    ]

    associations: list[dict[str, object]] = []
    for storm_id in sorted(storm_positions):
        positions = tuple(storm_positions[storm_id])
        association: dict[str, object] = {
            "storm_id": storm_id,
            "status": "not_associated",
            "issue_positions": [
                causal_issue_position_dict(position) for position in positions
            ],
            "candidate_tracks": [],
            "selected_track_id": None,
            "association_valid": False,
            "forecast_valid": None,
            "forecast_invalid_reasons": [],
        }
        if not positions:
            association["status"] = "no_causal_issue_position"
            associations.append(association)
            continue
        if len(positions) != 1:
            association["status"] = "ambiguous_causal_issue_position"
            associations.append(association)
            continue
        position = positions[0]
        if position.storm_id != storm_id:
            association["status"] = "issue_position_storm_mismatch"
            associations.append(association)
            continue
        if not _valid_issue_position(position, normalized_issue):
            association["status"] = "non_causal_issue_position"
            associations.append(association)
            continue

        nearby = []
        for track_id, track_points in association_tracks.items():
            issue_point = track_points[0]
            if not _valid_track_position(issue_point):
                continue
            distance = _great_circle_distance_km(
                position.lat,
                position.lon,
                issue_point.lat,
                issue_point.lon,
            )
            if distance <= max_distance_km:
                nearby.append(
                    {
                        "track_id": track_id,
                        "distance_km": round(distance, 6),
                    }
                )
        nearby.sort(key=lambda item: (float(item["distance_km"]), str(item["track_id"])))
        association["candidate_tracks"] = nearby
        if not nearby:
            association["status"] = "no_nearby_candidate"
        elif len(nearby) > 1:
            association["status"] = "ambiguous_candidates"
        else:
            track_id = str(nearby[0]["track_id"])
            association["status"] = "associated"
            association["selected_track_id"] = track_id
            association["association_valid"] = True
            association["forecast_valid"] = forecast_status[track_id][0]
            association["forecast_invalid_reasons"] = list(forecast_status[track_id][1])
            association["aifs_track_points"] = [
                _track_point_dict(point) for point in association_tracks[track_id]
            ]
        associations.append(association)

    candidate_users: defaultdict[str, list[dict[str, object]]] = defaultdict(list)
    for association in associations:
        for candidate in association["candidate_tracks"]:
            candidate_users[str(candidate["track_id"])].append(association)
    shared_candidates = {
        track_id: users for track_id, users in candidate_users.items() if len(users) > 1
    }
    for users in shared_candidates.values():
        reuse_conflict = all(len(user["candidate_tracks"]) == 1 for user in users)
        for association in users:
            association["status"] = (
                "track_reuse_conflict" if reuse_conflict else "simultaneous_storm_ambiguity"
            )
            association["association_valid"] = False
            association["selected_track_id"] = None
            association["forecast_valid"] = None
            association["forecast_invalid_reasons"] = []
            association.pop("aifs_track_points", None)

    statuses = [str(association["status"]) for association in associations]
    valid_associations = [
        association for association in associations if association["association_valid"] is True
    ]
    if statuses and len(valid_associations) == len(statuses):
        aggregate_status = "associated"
    elif valid_associations:
        aggregate_status = "partial"
    else:
        aggregate_status = "failed_closed"
    return {
        "method": "unique_causal_issue_time_proximity_v2",
        "issue_time": normalized_issue.isoformat(),
        "max_distance_km": max_distance_km,
        "minimum_duration_hours": minimum_duration.total_seconds() / 3600.0,
        "global_track_count": len(all_tracks),
        "eligible_candidate_track_count": len(association_tracks),
        "forecast_valid_candidate_track_count": sum(
            valid for valid, _reasons in forecast_status.values()
        ),
        "candidate_tracks": candidate_summaries,
        "aggregate_status": aggregate_status,
        "storm_associations": associations,
        "association_validity": "exactly_one_issue_time_position_and_unique_nearby_track",
        "forecast_validity": "reported_separately_from_association",
        "simultaneous_storm_ambiguity": bool(shared_candidates),
        "future_positions_used_for_association": False,
        "verification_data_used": False,
    }


def select_aifs_track(
    points: Sequence[StitchedTrackPoint],
    *,
    issue_time: datetime,
    minimum_duration: timedelta = timedelta(hours=12),
) -> tuple[str, tuple[StitchedTrackPoint, ...]]:
    """Select a deterministic AIFS-only diagnostic track.

    This legacy helper is retained for the pilot anchor.  It is not a
    storm-association method and must not be used for bulk storm results.
    """
    candidates = list(
        candidate_aifs_tracks(
            points,
            issue_time=issue_time,
            minimum_duration=minimum_duration,
        ).items()
    )
    if not candidates:
        raise TempestTrackerError(
            "no AIFS-only TempestExtremes track starts at issue time and passes the "
            "12-hour/10-metre-per-second/latitude gates"
        )
    candidates.sort(
        key=lambda item: (
            -len(item[1]),
            -(item[1][-1].valid_time - item[1][0].valid_time).total_seconds(),
            -max(point.wind for point in item[1]),
            item[0],
        )
    )
    return candidates[0]


def executable_probe(path: str | Path) -> dict[str, Any]:
    """Record the release probe for a TempestExtremes executable."""
    executable = _regular_file(path, label="TempestExtremes executable")
    completed = subprocess.run(
        [str(executable), "--version"],
        cwd=workspace_root(),
        env=_safe_environment(),
        capture_output=True,
        text=True,
        check=False,
    )
    transcript = completed.stdout + completed.stderr
    return {
        "path": executable.relative_to(workspace_root()).as_posix(),
        "sha256": sha256_file(executable),
        "release": TEMPEST_RELEASE,
        "source_revision": TEMPEST_SOURCE_REVISION,
        "version_flag": "--version",
        "version_flag_exit_code": completed.returncode,
        "version_flag_reported_version": None,
        "version_flag_transcript_sha256": hashlib.sha256(
            transcript.encode("utf-8")
        ).hexdigest(),
    }


__all__ = [
    "ForecastGrid",
    "CausalIssuePosition",
    "DEFAULT_ISSUE_DISTANCE_KM",
    "REQUIRED_FORECAST_FIELDS",
    "StitchedTrackPoint",
    "TEMPEST_RELEASE",
    "TEMPEST_SOURCE_REVISION",
    "TEMPEST_SOURCE_URI",
    "TempestTrackerError",
    "build_connectivity",
    "associate_tracks_to_storms",
    "candidate_aifs_tracks",
    "executable_probe",
    "forecast_times",
    "group_tracks",
    "load_forecast_grid",
    "read_stitched_csv",
    "run_tempest_tracker",
    "select_aifs_track",
    "sha256_file",
    "write_json_artifact",
]
