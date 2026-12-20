"""Extract storm-local upper-air and surface fields on the original AIFS grid."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd

from ..data.preprocessing import AIFS_TC_PATCH_VARIABLES
from ..paths import confine

SURFACE = ("10u", "10v", "msl", "skt", "2t", "2d", "tcw", "w_500", "swvl1")
CHANNELS = (*AIFS_TC_PATCH_VARIABLES, *SURFACE)
PERIODS = {
    "development": ("2016-2023-fit-calibration-v1", "2016-2023-causal-v1"),
    "test": ("2024-2025-frozen-test-v1", "2024-2025-causal-v1"),
}
ROOT = Path("outputs/field-v1")


def digest(path: Path) -> str:
    """Compute SHA-256 over the original bytes, including NetCDF metadata.

    Parameters
    ----------
    path : pathlib.Path
        Source file inside the research workspace.

    Returns
    -------
    str
        Hexadecimal content digest.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(period: str) -> tuple[pd.DataFrame, dict]:
    """Read the frozen inventory and its input digests.

    Parameters
    ----------
    period : str
        Development (fit and calibration) or test partition.

    Returns
    -------
    pandas.DataFrame
        Baseline samples in the order indexed by the causal query archive.
    dict
        Content digests of the original patch files and manifests.
    """
    root = confine(Path("outputs/baseline-datasets") / PERIODS[period][0], must_exist=True)
    audit = json.loads((root / "audit.json").read_text())
    if digest(root / "samples.csv") != audit["artifacts"]["samples_sha256"]:
        raise ValueError("Sample inventory differs from the frozen audit")
    samples = pd.read_csv(root / "samples.csv")
    if samples.sample_id.duplicated().any():
        raise ValueError("Ambiguous sample identifier")
    return samples, audit["input_artifacts"]


def stencil(lat: np.ndarray, lon: np.ndarray, y: np.ndarray, x: np.ndarray) -> tuple:
    """Locate the four interpolation neighbors on a reduced Gaussian grid.

    Parameters
    ----------
    lat, lon : numpy.ndarray
        One-dimensional native coordinates ordered by descending latitude,
        with equispaced longitudes starting at zero within each ring.
    y, x : numpy.ndarray
        Patch latitude and longitude vectors in degrees, shape (time, points).

    Returns
    -------
    tuple
        Source indices and bilinear weights, both shaped (time, y, x, 4).
        Each ring wraps independently across the longitude seam.
    """
    starts = np.r_[0, np.flatnonzero(np.diff(lat)) + 1]
    rings = lat[starts].astype(float)
    counts = np.diff(np.r_[starts, lat.size])
    if np.any(np.diff(rings) >= 0) or np.any(lon[starts] != 0):
        raise ValueError("Unexpected Gaussian ring order")
    if not np.allclose(lon[starts + 1], 360 / counts, rtol=1e-5):
        raise ValueError("Inconsistent longitudinal spacing")
    south = np.searchsorted(-rings, -y).clip(1, len(rings) - 1)
    fraction = (rings[south - 1] - y) / (rings[south - 1] - rings[south])
    if np.any((fraction < 0) | (fraction > 1)):
        raise ValueError("Patch latitude outside source grid")
    indices, weights = [], []
    for ring, mass in ((south - 1, 1 - fraction), (south, fraction)):
        count = counts[ring, None]
        column = (x[:, None, :] % 360) * count / 360
        west = np.floor(column).astype(int)
        for offset, weight in ((0, 1 - (column - west)), (1, column - west)):
            indices.append(starts[ring, None] + (west + offset) % count)
            weights.append(mass[..., None] * weight)
    return np.stack(indices, axis=-1), np.stack(weights, axis=-1)


def _extract(job: tuple) -> str:
    """Verify a patch and sample all nine extra fields for its five forecast times."""
    uri, expected, manifest_hash, destination, verify_global = job
    path = confine(uri, must_exist=True)
    manifest = path.with_name("manifest.json")
    if digest(manifest) != manifest_hash or digest(path) != expected:
        raise ValueError(f"Unverified forecast input {path}")
    record = json.loads(manifest.read_text())
    source = record["source_forecast"]
    global_path = confine(source["uri"], must_exist=True)
    out = destination / (expected + ".npz")
    if out.exists():
        with np.load(out) as existing:
            if (
                existing["origin"].item() == source["sha256"]
                and tuple(existing["channels"]) == CHANNELS
                and (not verify_global or existing["verified"].item())
            ):
                return "cached"
    if verify_global and digest(global_path) != source["sha256"]:
        raise ValueError(f"Forecast digest mismatch for {global_path}")
    with nc.Dataset(path) as patch:
        if tuple(json.loads(patch.channel_names)) != AIFS_TC_PATCH_VARIABLES:
            raise ValueError("Patch variable order changed")
        lat, lon = np.array(patch["latitude"][:]), np.array(patch["longitude"][:])
        air = np.ma.filled(patch["forecast_patch"][:], np.nan)
    with nc.Dataset(global_path) as grid:
        t = grid["time"]
        times = nc.num2date(t[:], t.units)
        for stamp, center in zip(times, record["track_centers"], strict=True):
            if (
                stamp.isoformat()
                != pd.Timestamp(center["valid_time"]).tz_convert(None).isoformat()
            ):
                raise ValueError(f"Mismatched valid time in {path}")
        idx, weights = stencil(
            np.asarray(grid["latitude"][:]), np.asarray(grid["longitude"][:]), lat, lon
        )
        steps = np.arange(len(times))[:, None, None, None]
        extra = []
        for name in SURFACE:
            values = np.ma.filled(grid[name][:], np.nan)
            extra.append((values[steps, idx] * weights).sum(axis=-1))
    fields = np.concatenate((air, np.stack(extra, axis=1)), axis=1).astype(np.float32)
    if not np.isfinite(fields).all():
        raise ValueError(f"Missing atmospheric field in {path}")
    temporary = out.with_suffix(".partial.npz")
    np.savez(
        temporary,
        fields=fields,
        lat=lat,
        lon=lon,
        channels=CHANNELS,
        origin=source["sha256"],
        verified=verify_global,
    )
    temporary.replace(out)
    return "extracted"


def extract(period: str, workers: int, verify_global: bool = True) -> None:
    """Cache each unique five-step forecast once in the workspace.

    Parameters
    ----------
    period : str
        Development or test inventory.
    workers : int
        Number of independent NetCDF readers.
    verify_global : bool, optional
        Rehash the global source as well as the manifest and local patch.
        Disable only when using a separately verified global archive.
    """
    samples, hashes = inventory(period)
    destination = confine(ROOT / "patches")
    destination.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            uri,
            hashes[uri],
            hashes[str(Path(uri).with_name("manifest.json"))],
            destination,
            verify_global,
        )
        for uri in samples.patch_uri.unique()
    ]
    with ProcessPoolExecutor(workers) as pool:
        for count, status in enumerate(pool.map(_extract, jobs), 1):
            if count in (1, len(jobs)) or count % 200 == 0:
                print(period, count, "/", len(jobs), status, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=PERIODS)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--trust-global-audit", action="store_true")
    args = parser.parse_args()
    extract(args.period, args.workers, not args.trust_global_audit)
