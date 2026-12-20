"""Cache native AIFS grid cells surrounding the complete forecast trajectory."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

from ...paths import confine
from ..field_archive import CHANNELS, PERIODS, digest, inventory

SPATIAL = Path("outputs/field-v2")
SURFACE = ("sp", "stl1", "swvl2")
AIR = tuple(f"{var}_{level}" for level in (925, 600, 300) for var in "uvtzq")
DIAGNOSTICS = ("tp", "cp", "100u", "100v", "hcc", "lcc", "mcc", "tcc", "ssrd", "strd")
NATIVE = (*CHANNELS, *SURFACE, *AIR, *DIAGNOSTICS)
SIDE = 80


def neighborhood(
    lat: np.ndarray, lon: np.ndarray, centers: np.ndarray, side: int = SIDE
) -> tuple[np.ndarray, np.ndarray]:
    """Select a square of native cells with its own longitude origin in each ring.

    Parameters
    ----------
    lat, lon : numpy.ndarray
        Descending latitude and eastward longitude vectors on the reduced grid.
    centers : numpy.ndarray
        Forecast longitudes and latitudes, in degrees, including lead zero.
    side : int, optional
        Number of cells along each dimension.

    Returns
    -------
    numpy.ndarray
        Two-dimensional index into the original flattened AIFS grid.
    numpy.ndarray
        Latitude, westernmost longitude and longitude step of each selected row.
        Latitudes increase from south to north.
    """
    starts = np.r_[0, np.flatnonzero(np.diff(lat)) + 1]
    rings = lat[starts].astype(float)
    counts = np.diff(np.r_[starts, lat.size])
    x = np.rad2deg(np.unwrap(np.deg2rad(centers[:, 0])))
    y = centers[:, 1]
    xc, yc = ((values.max() + values.min()) * 0.5 for values in (x, y))
    mid = np.searchsorted(-rings, -yc)
    rows = mid + (side - 1) // 2 - np.arange(side)
    if rows.min() < 0 or rows.max() >= len(rings) or counts[rows].min() < side:
        raise ValueError("Insufficient AIFS coverage near the pole")
    step = 360.0 / counts[rows]
    if np.any(lon[starts[rows]]) or not np.allclose(lon[starts[rows] + 1], step, rtol=1e-5):
        raise ValueError("Expected uniformly spaced longitudes beginning at zero")
    west = np.floor(xc / step - (side - 2) * 0.5).astype(int)
    columns = (west[:, None] + np.arange(side)) % counts[rows, None]
    return starts[rows, None] + columns, np.column_stack([rings[rows], west * step, step])


def _extract(job: tuple[str, str, str]) -> None:
    """Recheck the source digest and retain unrounded native grid values."""
    uri, patch_hash, manifest_hash = job
    path = confine(uri, must_exist=True)
    manifest = path.with_name("manifest.json")
    if digest(manifest) != manifest_hash or digest(path) != patch_hash:
        raise ValueError(f"Unverified track {path}")
    meta = json.loads(manifest.read_text())
    source = meta["source_forecast"]
    destination = confine(SPATIAL / "native" / f"{patch_hash}.npz")
    if destination.exists():
        with np.load(destination) as values:
            if (
                values["source"].item() == source["sha256"]
                and tuple(values["channels"]) == NATIVE
                and len(values["rings"]) == SIDE
            ):
                return
    original = confine(source["uri"], must_exist=True)
    if digest(original) != source["sha256"]:
        raise ValueError(f"Forecast digest mismatch {original}")
    track = meta["track_centers"]
    centers = np.array([[row["lon"], row["lat"]] for row in track])
    with nc.Dataset(original) as forecast:
        forecast.set_auto_mask(False)
        stamps = forecast["time"]
        for stamp, row in zip(nc.num2date(stamps[:], stamps.units), track, strict=True):
            if (
                stamp.isoformat()
                != pd.Timestamp(row["valid_time"]).tz_convert(None).isoformat()
            ):
                raise ValueError(f"Forecast time mismatch {original}")
        indices, rings = neighborhood(
            forecast["latitude"][:], forecast["longitude"][:], centers
        )
        fields = np.zeros((5, len(NATIVE), SIDE, SIDE), np.float32)
        for channel, name in enumerate(NATIVE):
            # Accumulations and diagnostic-only variables have no t0 analysis.
            start = int(name in DIAGNOSTICS)
            fields[start:, channel] = forecast[name][start:][:, indices]
    if not np.isfinite(fields).all() or np.max(np.abs(fields)) >= 1e30:
        raise ValueError(f"Missing native values {original}")
    pending = destination.with_suffix(".partial.npz")
    np.savez(
        pending,
        source=source["sha256"],
        channels=NATIVE,
        fields=fields,
        rings=rings,
        centers=centers,
    )
    pending.replace(destination)


def extract(period: str, workers: int) -> None:
    """Build one read-only input tile per storm and forecast initialization.

    Parameters
    ----------
    period : str
        Development or held-out test inventory.
    workers : int
        Number of independent NetCDF readers.
    """
    samples, hashes = inventory(period)
    confine(SPATIAL / "native").mkdir(parents=True, exist_ok=True)
    jobs = [
        (uri, hashes[uri], hashes[str(Path(uri).with_name("manifest.json"))])
        for uri in samples.patch_uri.unique()
    ]
    with ProcessPoolExecutor(workers) as pool:
        for count, _ in enumerate(pool.map(_extract, jobs), 1):
            if count in (1, len(jobs)) or count % 100 == 0:
                print(period, count, "/", len(jobs), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=PERIODS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    extract(args.period, args.workers)
