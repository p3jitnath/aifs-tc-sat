"""Construct Earth-fixed histories from the current and preceding AIFS forecasts."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..paths import confine
from .field_archive import PERIODS, ROOT, inventory
from .field_data import OUTPUTS, _verify_queries
from .spatial_archive import NATIVE, SIDE, SPATIAL


def previous_cycle(tasks: pd.DataFrame, hours: int = 6) -> np.ndarray:
    """Locate earlier forecasts for the same storm without substituting later cycles.

    Parameters
    ----------
    tasks : pandas.DataFrame
        Unique forecast initializations in storage order.
    hours : int, optional
        Positive lag in hours.

    Returns
    -------
    numpy.ndarray
        Exact preceding task index or -1 for an unavailable cycle.
    """
    if hours <= 0:
        raise ValueError("A strictly positive lag is required")
    stamp = pd.to_datetime(tasks.initialization_time, utc=True)
    cycles = pd.MultiIndex.from_arrays([tasks.storm_id, stamp])
    earlier = pd.MultiIndex.from_arrays([tasks.storm_id, stamp - pd.Timedelta(hours=hours)])
    return cycles.get_indexer(earlier)


def _read_native(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Check the native channel order and pack the channels contiguously."""
    with np.load(path) as values:
        if tuple(values["channels"]) != NATIVE:
            raise ValueError("Native forecast schema mismatch")
        return values["fields"].transpose(0, 2, 3, 1), values["rings"]


def interpolate(
    fields: torch.Tensor,
    rings: torch.Tensor,
    cycles: torch.Tensor,
    steps: torch.Tensor,
    centers: torch.Tensor,
    size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interpolate a batch of native tiles to the same quarter-degree Earth grid.

    Parameters
    ----------
    fields : torch.Tensor
        Native tiles in cycle, step, latitude, longitude, channel order.
    rings : torch.Tensor
        Latitude, western longitude and grid spacing per cycle and latitude.
    cycles, steps : torch.Tensor
        Forecast cycle and time indices. Missing indices are negative.
    centers : torch.Tensor
        Longitude and latitude of each destination tile in degrees.
    size : int, optional
        Number of pixels on each axis.

    Returns
    -------
    torch.Tensor
        Resampled fields in batch, channel, latitude, longitude order.
    torch.Tensor
        Boolean coverage per pixel. Missing values are zero-filled.
    """
    _, nsteps, side, width, count = fields.shape
    valid = (cycles >= 0) & (steps >= 0) & (steps < nsteps)
    cycle = cycles.clamp_min(0)
    index = cycle * nsteps + steps.clamp(0, nsteps - 1)
    ring = rings[cycle]
    offsets = (torch.arange(size, device=fields.device) - (size - 1) / 2) * 0.25
    lat = centers[:, 1:2] + offsets[None]
    y = torch.searchsorted(ring[:, :, 0].contiguous(), lat).clamp(1, side - 1)
    south = ring[:, :, 0].gather(1, y - 1)
    dy = (lat - south) / (ring[:, :, 0].gather(1, y) - south)
    covered = valid[:, None, None] & ((dy >= 0) & (dy <= 1))[:, :, None]
    flat = fields.view(-1, count)
    values = 0.0
    for row, weight in ((y - 1, 1 - dy), (y, dy)):
        west = ring[:, :, 1].gather(1, row)
        dx = ring[:, :, 2].gather(1, row)
        delta = (centers[:, :1] - west + 180) % 360 - 180
        x = (delta[:, :, None] + offsets[None, None]) / dx[:, :, None]
        covered = covered & (x >= 0) & (x <= width - 1)
        left = x.floor().long().clamp(0, width - 2)
        start = (index[:, None] * side + row) * width
        location = start[:, :, None] + left
        line = torch.lerp(flat[location], flat[location + 1], (x - left).float()[..., None])
        values = values + line * weight.float()[:, :, None, None]
    return values.permute(0, 3, 1, 2).masked_fill_(~covered[:, None], 0), covered[:, None]


def _native_tiles(tasks: pd.DataFrame, hashes: dict, device: str):
    """Copy verified native tiles in task order without retaining a second full bank."""
    fields = torch.empty((len(tasks), 5, SIDE, SIDE, len(NATIVE)), device=device)
    rings = torch.empty((len(tasks), SIDE, 3), device=device, dtype=torch.float64)
    paths = [confine(SPATIAL / "native" / f"{hashes[uri]}.npz") for uri in tasks.patch_uri]
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(paths), 128):
            tile, geo = zip(*pool.map(_read_native, paths[start : start + 128]), strict=True)
            fields[start : start + len(tile)].copy_(torch.from_numpy(np.stack(tile)))
            rings[start : start + len(tile)].copy_(torch.from_numpy(np.stack(geo)))
    return fields, rings


def aligned_history(period: str, device: str) -> None:
    """Cache the local trajectories and retain explicit masks for unavailable forecasts.

    Parameters
    ----------
    period : str
        Development or test archive.
    device : str
        Torch device with capacity for the native tiles.

    Notes
    -----
    All valid-time forecasts come from initializations at or before the anchor.
    The preceding forecast valid at initialization is the background. Its
    difference from the initialization measures the most recent forecast error.
    The previous cycle never supplies a forecast beyond its own 24-hour horizon.
    """
    samples, hashes = inventory(period)
    source = confine(ROOT / period, must_exist=True)
    queries = pd.read_csv(source / "queries.csv")
    _verify_queries(samples, queries)
    tasks = samples.drop_duplicates("task_id").reset_index(drop=True)
    ids = np.unique(queries.sample_index)
    subset = samples.iloc[ids]
    with np.load(source / "predictors.npz") as values:
        cycles = torch.as_tensor(values["initial_index"][ids], device=device)
        centers = torch.as_tensor(values["centers"][ids], device=device)
    steps = torch.as_tensor(subset.patch_time_index.to_numpy(copy=True), device=device)
    if steps.min() < 1 or steps.max() > 4:
        raise ValueError("Only positive-lead forecasts up to 24 hours are supported")
    prev = torch.as_tensor(previous_cycle(tasks), device=device)[cycles]
    fields, rings = _native_tiles(tasks, hashes, device)
    out = confine(SPATIAL / period)
    out.mkdir(exist_ok=True, parents=True)
    np.save(out / "samples.npy", ids)
    raw = np.load(source / "forecast.npy", mmap_mode="r")
    start, last = torch.zeros_like(steps), torch.full_like(steps, 4)
    frames = {
        "current": (cycles, steps, len(NATIVE)),
        "start": (cycles, start, len(OUTPUTS)),
        "earlier": (cycles, steps - 1, len(OUTPUTS)),
        "previous": (prev, start, len(OUTPUTS)),
        "background": (prev, start + 1, len(OUTPUTS)),
        "lagged": (prev, steps + 1, len(OUTPUTS)),
        "end": (cycles, last, len(OUTPUTS)),
    }
    with np.load(ROOT / "replay/development/maps/field_errors.npz") as baseline:
        scales = baseline["scales"][None, :, None, None]
    for key, (cycle, step, count) in frames.items():
        organized = np.lib.format.open_memmap(
            out / f"{key}.npy", mode="w+", dtype=np.float32, shape=(len(ids), count, 32, 32)
        )
        support = np.empty((len(ids), 1, 32, 32), bool)
        for start in range(0, len(ids), 256):
            rows = slice(start, start + 256)
            values, covered = interpolate(
                fields, rings, cycle[rows], step[rows], centers[rows]
            )
            array = values[:, :count].cpu().numpy()
            support[rows] = covered.cpu().numpy()
            if key == "current":
                original = raw[ids[rows]]
                # Allow coordinate rounding in the original upper-air extractor.
                delta = (array[:, : len(OUTPUTS)] - original[:, : len(OUTPUTS)]) / scales
                if np.max(np.abs(delta) * support[rows]) > 0.003:
                    raise ValueError("Resampled values disagree with the archived crop")
                array[:, : original.shape[1]] = original
            organized[rows] = array
        organized.flush()
        np.save(out / f"{key}_mask.npy", support)
        print(period, key, organized.shape, float(support.mean()), flush=True)


def forecast_path(period: str, device: str) -> None:
    """Align each own-cycle forecast lead with its predicted vortex position.

    Parameters
    ----------
    period : str
        Development or test inventory.
    device : str
        Torch device used for geographic interpolation.
    """
    samples, hashes = inventory(period)
    tasks = samples.drop_duplicates("task_id").reset_index(drop=True)
    positions = []
    for uri in tasks.patch_uri:
        source = confine(SPATIAL / "native" / (hashes[uri] + ".npz"), must_exist=True)
        with np.load(source) as archive:
            positions.append(archive["centers"])
    centers = torch.as_tensor(np.stack(positions), device=device).flatten(0, 1)
    output = confine(SPATIAL / period / "path.npy")
    cube = np.lib.format.open_memmap(
        output, mode="w+", dtype=np.float32, shape=(len(tasks), 5, len(NATIVE), 32, 32)
    )
    flat = cube.reshape(-1, len(NATIVE), 32, 32)
    missing = 0
    for batch in range(0, len(tasks), 256):
        subset = tasks.iloc[batch : batch + 256]
        fields, rings = _native_tiles(subset, hashes, device)
        for start in range(0, len(subset) * 5, 256):
            stop = min(start + 256, len(subset) * 5)
            rows = slice(batch * 5 + start, batch * 5 + stop)
            idx = torch.arange(start, stop, device=device)
            values, mask = interpolate(fields, rings, idx // 5, idx % 5, centers[rows])
            missing += int((~mask).sum())
            flat[rows] = values.masked_fill(~mask, torch.nan).cpu().numpy()
    cube.flush()
    print(
        "Prepared forecast path", period, cube.shape, "uncovered pixels", missing, flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=PERIODS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--path", action="store_true")
    args = parser.parse_args()
    if args.path:
        forecast_path(args.period, args.device)
    else:
        aligned_history(args.period, args.device)
