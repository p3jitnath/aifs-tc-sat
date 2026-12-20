"""Reuse the two verified ERA5 initial states that seeded each AIFS forecast."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ..paths import confine
from .field_archive import digest, inventory, stencil

LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)
ATMOSPHERE = ("z", "u", "v", "t", "q")
SURFACE = ("2t", "10u", "10v", "msl")
VARIABLES = (*SURFACE, *(f"{var}_{level}" for var in ATMOSPHERE for level in LEVELS))


@dataclass(frozen=True)
class Cycle:
    """Metadata for one initialization, shared across active storms.

    Parameters
    ----------
    time : datetime.datetime
        AIFS initialization time.
    source : pathlib.Path
        Global AIFS file for the input grid and ERA5 provenance.
    tracks : dict
        Original patch digest mapped to five forecast centers, longitude first.
    """

    time: dt.datetime
    source: Path
    tracks: dict[str, np.ndarray]


def cycles(role: str) -> list[Cycle]:
    """Group simultaneous forecast tracks and validate each source manifest.

    Parameters
    ----------
    role : str
        Fit, calibration or test split.

    Returns
    -------
    list of Cycle
        One initial state per UTC stamp, ordered chronologically.
    """
    samples, hashes = inventory("test" if role == "test" else "development")
    tasks = samples.loc[samples.temporal_role.eq(role)].drop_duplicates("task_id")
    jobs = []
    for stamp, group in tasks.groupby("initialization_time", sort=True):
        tracks = {}
        sources = set()
        for uri in group.patch_uri:
            manifest = Path(uri).with_name("manifest.json")
            path = confine(manifest, must_exist=True)
            if digest(path) != hashes[str(manifest)]:
                raise ValueError("Track manifest changed")
            meta = json.loads(path.read_text())
            track = meta["track_centers"]
            when = pd.Timestamp(stamp)
            for k, row in enumerate(track):
                if pd.Timestamp(row["valid_time"]) != when + pd.Timedelta(hours=6 * k):
                    raise ValueError("Trajectory validity time mismatch")
            if len(track) != 5:
                raise ValueError("Expected a 24-hour trajectory")
            tracks[hashes[uri]] = np.array([[p["lon"] % 360, p["lat"]] for p in track])
            sources.add(meta["source_forecast"]["uri"])
        if len(sources) != 1:
            raise ValueError("Multiple global forecasts at one initialization")
        source = confine(sources.pop(), must_exist=True)
        jobs.append(Cycle(pd.Timestamp(stamp).to_pydatetime(), source, tracks))
    if not jobs:
        raise ValueError(f"No {role} forecasts")
    return jobs


def _grids(job: Cycle) -> Iterator[Path]:
    """Validate each ERA5 response against the original cycle audit."""
    path = job.source.with_name("era5_request_response.json")
    record = json.loads(path.with_name("result.json").read_text())
    if digest(path) != record["era5_request_response"]["sha256"]:
        raise ValueError("Changed ERA5 response manifest")
    for entry in json.loads(path.read_text())["responses"]:
        if "lsm" in entry["request"][1]["param"]:
            continue
        grid = confine(entry["response_uri"], must_exist=True)
        if digest(grid) != entry["response_sha256"]:
            raise ValueError("ERA5 input digest mismatch")
        yield grid


def history(job: Cycle) -> np.ndarray:
    """Decode only the previous and present states that initialized AIFS.

    Parameters
    ----------
    job : Cycle
        Verified forecast origin and timestamp.

    Returns
    -------
    numpy.ndarray
        Previous and current grids shaped (2, 69, 542080), in physical units.
    """
    import eccodes as ec

    dates = [int((job.time + dt.timedelta(hours=k)).strftime("%Y%m%d%H%M")) for k in (-6, 0)]
    fields = np.empty((2, len(VARIABLES), 542080), np.float32)
    seen = set()
    for grid in _grids(job):
        with grid.open("rb") as stream:
            while (handle := ec.codes_grib_new_from_file(stream)) is not None:
                try:
                    level = ec.codes_get(handle, "level")
                    name = ec.codes_get(handle, "shortName")
                    if level:
                        name = f"{name}_{level}"
                    if name not in VARIABLES:
                        continue
                    date = ec.codes_get(handle, "validityDate") * 10000 + ec.codes_get(
                        handle, "validityTime"
                    )
                    key = (dates.index(date), VARIABLES.index(name))
                    if (
                        key in seen
                        or ec.codes_get(handle, "numberOfPoints") != fields.shape[2]
                    ):
                        raise ValueError("Duplicate input or unknown ERA5 geometry")
                    fields[key] = ec.codes_get_values(handle)
                    seen.add(key)
                finally:
                    ec.codes_release(handle)
    if len(seen) != 2 * len(VARIABLES) or not np.isfinite(fields).all():
        raise ValueError("Incomplete weather history")
    return fields


def states(jobs: list[Cycle]) -> Iterator[tuple[Cycle, np.ndarray]]:
    """Prefetch one forecast's raw weather history during GPU inference.

    Parameters
    ----------
    jobs : list of Cycle
        Missing forecast cycles in requested order.

    Yields
    ------
    tuple
        Cycle metadata and matching initial conditions, in order.
    """
    if not jobs:
        return
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(history, jobs[0])
        for index, job in enumerate(jobs):
            fields = pending.result()
            if index + 1 < len(jobs):
                pending = pool.submit(history, jobs[index + 1])
            yield job, fields


class RegularGrid:
    """Convert native inputs to a regular globe and sample outputs on AIFS tracks.

    Parameters
    ----------
    source : pathlib.Path
        Archived global AIFS grid.
    device : str
        Torch inference device.
    height : int, optional
        Number of quarter-degree rows beginning at the North Pole.
    """

    def __init__(self, source: Path, device: str, height: int = 720):
        """Cache the interpolation weights, repeating the closest polar ring."""
        with nc.Dataset(source) as dataset:
            lat = np.asarray(dataset["latitude"][:])
            lon = np.asarray(dataset["longitude"][:])
        y = 90 - 0.25 * np.arange(height)
        x = 0.25 * np.arange(1440)
        idx, weight = stencil(lat, lon, y.clip(lat.min(), lat.max())[None], x[None])
        self.index = torch.as_tensor(idx[0], device=device)
        self.weight = torch.as_tensor(weight[0], device=device, dtype=torch.float32)
        self.lat = torch.as_tensor(y, device=device, dtype=torch.float32)
        self.lon = torch.as_tensor(x, device=device, dtype=torch.float32)

    def regrid(self, native: np.ndarray) -> torch.Tensor:
        """Resample native time and variable planes at quarter-degree spacing.

        Parameters
        ----------
        native : numpy.ndarray
            Initial state with native grid point as its last axis.

        Returns
        -------
        torch.Tensor
            State on the regular descending-latitude grid.
        """
        fields = torch.as_tensor(native, device=self.lat.device)
        return sum(fields[..., self.index[..., k]] * self.weight[..., k] for k in range(4))

    def crop(self, fields: torch.Tensor, centers: np.ndarray) -> torch.Tensor:
        """Extract all storm crops at a shared valid time.

        Parameters
        ----------
        fields : torch.Tensor
            Channel, latitude, longitude forecast from a global model.
        centers : numpy.ndarray
            Original AIFS forecast centers in degrees, longitude first.

        Returns
        -------
        torch.Tensor
            Storm, channel, latitude, longitude fields on the verification grid.
        """
        if fields.shape[-2:] != (len(self.lat), len(self.lon)):
            raise ValueError("Unexpected output resolution")
        xy = torch.as_tensor(centers, device=self.lat.device)
        delta = torch.arange(32, device=xy.device) - 15.5
        lon = (4 * xy[:, :1] + delta) % len(self.lon)
        lat = 4 * (90 - xy[:, 1:]) - delta
        if (lat < 0).any() or (lat > len(self.lat) - 1).any():
            raise ValueError("Storm outside regular grid")
        xx = (2 * lon / len(self.lon) - 1)[:, None, :].expand(-1, 32, -1)
        yy = (2 * lat / (len(self.lat) - 1) - 1)[:, :, None].expand(-1, -1, 32)
        location = torch.stack((xx, yy), dim=-1).float()
        globe = torch.cat((fields, fields[:, :, :1]), dim=-1)
        return F.grid_sample(
            globe[None].expand(len(xy), -1, -1, -1).float(), location, align_corners=True
        )


@torch.inference_mode()
def cache_forecasts(role, directory, model_digest, height, device, build):
    """Crop global forecasts from a fixed model without loading any verification files.

    Parameters
    ----------
    role : str
        Fit, calibration or test split.
    directory : pathlib.Path
        Local cache, with one file per storm and cycle.
    model_digest : str
        Pinned checkpoint identifier written into each tile.
    height : int
        Number of rows on the global model's regular grid.
    device : str
        Torch inference device.
    build : callable
        Construct the model once and return an iterator factory that yields
        forecasts at six-hour intervals for a given state and initialization.
    """
    import time

    directory = confine(directory)
    directory.mkdir(exist_ok=True, parents=True)
    jobs = [
        job
        for job in cycles(role)
        if any(not (directory / f"{k}.npz").exists() for k in job.tracks)
    ]
    print(role, len(jobs), "initializations pending", flush=True)
    if not jobs:
        return
    grid = RegularGrid(jobs[0].source, device, height)
    predict = build(grid, device)
    start = time.monotonic()
    for number, (job, native) in enumerate(states(jobs), 1):
        centers = np.stack(list(job.tracks.values()))
        crops = []
        for k, planes in zip(range(1, 5), predict(native, job.time), strict=True):
            crops.append(grid.crop(planes, centers[:, k]))
        values = torch.stack(crops, dim=1).cpu().numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"Invalid forecast at {job.time}")
        for key, fields in zip(job.tracks, values, strict=True):
            pending = directory / f"{key}.partial.npz"
            np.savez(
                pending,
                checkpoint=model_digest,
                time=job.time.isoformat(),
                centers=job.tracks[key],
                fields=fields,
                variables=VARIABLES,
            )
            pending.replace(directory / f"{key}.npz")
        if number in (1, len(jobs)) or number % 10 == 0:
            elapsed = time.monotonic() - start
            print(
                role, number, "/", len(jobs), job.time, round(elapsed / number, 2), flush=True
            )
