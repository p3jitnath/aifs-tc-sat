"""Map GOES cloud-motion winds minus AIFS winds onto the forecast grid."""

import argparse
from datetime import datetime

import numpy as np

from ...paths import confine
from ..field_archive import ROOT
from ..spatial.archive import SPATIAL
from .reference import OUT
from .scenes import eligible, platform, scenes

LEVELS = np.array([200, 300, 500, 600, 700, 850, 925, 1000])
CHANNELS = np.array([15, 42, 10, 37, 5, 0, 32, 20])


def _profile(x, y, pressure, forecast):
    """Trilinearly interpolate zonal and meridional winds in log pressure."""
    layers = [0, 2, 4, 5, 7] if forecast.shape[0] < 47 else np.arange(8)
    levels = LEVELS[layers]
    channels = CHANNELS[layers]
    upper = np.searchsorted(levels, pressure).clip(1, len(levels) - 1)
    lo = levels[upper - 1]
    frac_p = (np.log(pressure / lo) / np.log(levels[upper] / lo)).clip(0, 1)

    def evaluate(level):
        """Bilinear interpolation at the continuous satellite position."""
        i, j = x.astype(int), y.astype(int)
        dx, dy = x - i, y - j
        u = channels[level]
        channels_uv = np.stack([u, u + 1])
        a = forecast[channels_uv, j, i] * (1 - dx) + forecast[channels_uv, j, i + 1] * dx
        b = (
            forecast[channels_uv, j + 1, i] * (1 - dx)
            + forecast[channels_uv, j + 1, i + 1] * dx
        )
        return a * (1 - dy) + b * dy

    return evaluate(upper - 1) * (1 - frac_p) + evaluate(upper) * frac_p


def wind_grid(vectors, xy, forecast):
    """Deposit innovations at fractional grid positions in eight pressure layers.

    Parameters
    ----------
    vectors : numpy.ndarray
        Longitude, latitude, pressure in hPa, eastward and northward wind
        in metres per second and ABI band for each high-quality retrieval.
    xy : numpy.ndarray
        Coordinates measured in cells relative to the crop centre, positive
        eastward and northward.
    forecast : numpy.ndarray
        Forecast wind profiles on the original 32 by 32 grid.

    Returns
    -------
    numpy.ndarray
        Eight blocks of four channels. Each block contains eastward and
        northward wind departures, relative pressure and measurement support.
    """
    x, y = (xy + 15.5).T
    p = vectors[:, 2]
    valid = (x >= 0) & (x < 31) & (y >= 0) & (y < 31) & (p >= 100) & (p <= 1050)
    x, y, p = x[valid], y[valid], p[valid]
    u, v = (vectors[valid, 3:5].T - _profile(x, y, p, forecast)) / 4
    layer = np.searchsorted((LEVELS[:-1] + LEVELS[1:]) * 0.5, p)
    from_center = (p - LEVELS[layer]) / 75
    i, j = x.astype(int), y.astype(int)
    dx, dy = x - i, y - j
    base = layer * 1024 + j * 32 + i
    locations = np.concatenate([base, base + 1, base + 32, base + 33])
    weights = np.concatenate([(1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy])

    def deposit(quantity):
        """Accumulate above and below each noninteger retrieval."""
        return np.bincount(locations, weights * np.tile(quantity, 4), minlength=8192)

    mass = deposit(np.ones_like(u))
    values = np.stack([deposit(a) / mass.clip(min=0.001) for a in (u, v, from_center)])
    support = mass / (0.2 + mass)
    planes = np.vstack([values.clip(-5, 5) * support, support])
    return (
        planes.reshape(4, 8, 32, 32)
        .transpose(1, 0, 2, 3)
        .reshape(32, 32, 32)
        .astype(np.float32)
    )


def _winds(row, fresh, forecast):
    """Align motion vectors to the forecast centre at acquisition time."""
    if fresh:
        hour, cutoff, initial = row.cycle, row.issued, row.initial
        lon, lat = row.update_x, row.update_y
        drift = np.array([row.drift_x, row.drift_y])
    else:
        hour, cutoff, initial = row.initial, row.initial, None
        lon, lat = row.origin_x, row.origin_y
        drift = np.zeros(2)
    sat = platform(hour, lon)
    if sat is None:
        return None, 0
    path = confine(OUT / "winds" / f"g{sat}-{hour:%Y%m%d%H}.npz")
    if not path.is_file():
        return None, 0
    with np.load(path) as group:
        # Every query must be covered independently of other forecast crops.
        if not (np.abs(group["loc"] - [lon, lat]) <= 1.0).all(1).any():
            raise ValueError("Missing forecast-centred satellite wind region")
        vectors = group["vectors"]
        ends = group["endpoints"]
        allow = [
            eligible(initial, cutoff, a, c)
            for a, c in zip(group["acquired"], group["created"], strict=True)
        ]
        if not any(allow):
            return None, 0
        delay = [
            (hour - datetime.fromisoformat(str(a))).total_seconds() / 21600
            for a in group["acquired"]
        ]
        lengths = np.diff(np.r_[0, ends])
        selected = np.repeat(allow, lengths)
        vectors = vectors[selected]
        gaps = np.repeat(delay, lengths)[selected]
    delta = vectors[:, :2].astype(float) - [lon, lat]
    delta[:, 0] = (delta[:, 0] + 180) % 360 - 180
    # The archive is a union of overlapping crops. Limit this query to its
    # own region before translating to the estimated centre at acquisition.
    keep = (np.abs(delta) <= 7).all(1)
    xy = delta[keep] * 4 + gaps[keep, None] * drift
    grid = wind_grid(vectors[keep], xy, forecast)
    return grid, int((np.abs(xy) < 15.5).all(1).sum())


def prepare(period, scheduled=False):
    """Save motion-wind departures per initial and updated issue.

    Parameters
    ----------
    period : str
        Development or test.
    scheduled : bool, optional
        Prepare the independent six-hour remaining-lead experiment.
    """
    _, _, issues = scenes(period, scheduled)
    current = np.load(confine(SPATIAL / period / "current.npy"), mmap_mode="r")
    initial = np.load(confine(ROOT / period / "initial.npy"), mmap_mode="r")
    folder = confine(OUT / period / "scheduled" if scheduled else OUT / period)
    folder.mkdir(exist_ok=True, parents=True)
    for fresh, key in [(False, "initial"), (True, "update")]:
        if scheduled and not fresh:
            continue
        fields = np.zeros((len(issues), 32, 32, 32), dtype=np.float16)
        counts = np.zeros(len(issues), dtype=int)
        for i, row in enumerate(issues.itertuples()):
            if fresh and row.middle < 0:
                continue
            forecast = current[row.middle] if fresh else initial[row.origin]
            grid, counts[i] = _winds(row, fresh, forecast)
            if grid is not None:
                fields[i] = grid
        if not np.isfinite(fields).all():
            raise ValueError("Invalid wind grid")
        np.save(folder / f"dmw-{key}.npy", fields)
        np.save(folder / f"vectors-{key}.npy", counts)
        print(period, key, "available", sum(counts > 0), "vectors", counts.sum(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=["development", "test"])
    parser.add_argument("--scheduled", action="store_true")
    args = parser.parse_args()
    prepare(args.period, args.scheduled)
