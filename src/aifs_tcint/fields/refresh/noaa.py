"""Read forecast-centred NOAA GOES wind and infrared products from the public S3 archive.

Use the optional ABI dependencies documented in the repository README. NOAA
provides retrieval documentation and spacecraft history on these pages.

https://www.star.nesdis.noaa.gov/jpss/documents/ATBD/ATBD_EPS_Winds_DMW_v4.0.pdf
https://www.ncei.noaa.gov/products/satellite/goes-r
"""

import argparse
import hashlib
import io
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import datetime, timedelta
from xml.etree import ElementTree

import h5py
import numpy as np
import pandas as pd

from ...paths import confine
from ..field_archive import ROOT
from ..spatial.abi import HTTP, _attr, _indices, _timestamp, _Window
from ..spatial.archive import SPATIAL
from .reference import OUT
from .scenes import platform

SIDE = 52
SUB = 6
BANDS = (8, 9, 10, 13, 15, 16)


def _targets():
    """Group candidate locations by satellite and cycle using original forecast tracks."""
    groups = defaultdict(set)
    for period in ("development", "test"):
        q = pd.read_csv(
            confine(ROOT / period / "queries.csv"),
            usecols=[
                "task_id",
                "snapshot_id",
                "as_of_time",
                "anchor_lead_hours",
                "lead_from_as_of_hours",
            ],
        )
        base = q[q.anchor_lead_hours == q.lead_from_as_of_hours].drop_duplicates("task_id")
        max_age = (q.anchor_lead_hours - q.lead_from_as_of_hours).groupby(q.task_id).max()
        with np.load(confine(SPATIAL / period / "observed/fixes.npz")) as f:
            ids = pd.Index(f["snapshot"]).get_indexer(base.snapshot_id)
            if (ids < 0).any():
                raise ValueError("Unknown initial snapshot")
            tracks = f["track"][ids]
        for row, track in zip(base.itertuples(), tracks, strict=True):
            initial = datetime.fromisoformat(row.as_of_time)
            for n in range(1 + max(1, round(max_age[row.task_id] / 6))):
                hour = initial + timedelta(hours=6 * n)
                lon, lat = track[n, :2]
                sat = platform(hour, lon)
                if sat is not None:
                    groups[(sat, hour)].add((float(lon), float(lat)))
    return [(n, t, sorted(locations)) for (n, t), locations in sorted(groups.items())]


def _product_list(sat, hour, name):
    """Find scenes with both acquisition and file creation before a cycle."""
    bucket = f"https://noaa-goes{sat}.s3.amazonaws.com/"
    prefix = (hour - timedelta(hours=1)).strftime(name + "/%Y/%j/%H/")
    response = HTTP.request("GET", bucket, fields={"list-type": 2, "prefix": prefix})
    if response.status != 200:
        raise OSError(("listing", response.status))
    out = []
    for item in ElementTree.fromstring(response.data).findall("{*}Contents"):
        key = item.findtext("{*}Key")
        if not key.endswith(".nc"):
            continue
        start, end, created = [_timestamp(s) for s in key[:-3].split("_")[-3:]]
        if start <= end <= created <= hour:
            out.append((start, end, created, bucket + key, int(item.findtext("{*}Size"))))
    return sorted(out)


def _read_vectors(product, locations):
    """Keep quality-controlled wind vectors inside the forecast neighbourhood."""
    start, end, created, url, size = product
    band = int(url.split("_")[-5][-2:])
    response = HTTP.request("GET", url)
    if response.status != 200 or len(response.data) != size:
        raise OSError(("wind download", response.status, len(response.data), size))
    with h5py.File(io.BytesIO(response.data), "r") as f:
        times = [
            pd.Timestamp(f.attrs[k].decode())
            for k in ("time_coverage_start", "time_coverage_end", "date_created")
        ]
        if times[:2] != [start, end]:
            raise ValueError(("product times", times, product))
        used = max(times[2].to_pydatetime(), created)
        lat, lon, quality = [f[k][:] for k in ("lat", "lon", "DQF")]
        selected = np.zeros(len(lat), bool)
        for x, y in locations:
            selected |= (abs(lat - y) <= 8.0) & (abs((lon - x + 180) % 360 - 180) <= 8.0)
        keep = selected & (quality == 0)
        speed, angle, pressure = [
            f[k][:][keep] for k in ("wind_speed", "wind_direction", "pressure")
        ]
        rad = np.deg2rad(angle)
        u, v = -speed * np.sin(rad), -speed * np.cos(rad)
        good = (
            (speed > 0)
            & (speed < 160)
            & (angle >= 0)
            & (angle <= 360)
            & (pressure > 0)
            & (pressure < 1100)
        )
        data = np.column_stack(
            [lon[keep], lat[keep], pressure, u, v, np.full(len(u), band)]
        ).astype(np.float32)[good]
    return data, hashlib.sha256(response.data).hexdigest(), used


def _winds(job):
    """Store only local AMVs and their original NOAA timestamps and provenance."""
    sat, hour, locations = job
    path = confine(OUT / "winds" / f"g{sat}-{hour:%Y%m%d%H}.npz")
    if path.exists():
        return "cached", 0
    products = _product_list(sat, hour, "ABI-L2-DMWF")
    vectors = []
    checks = []
    # Rare objects have later NetCDF creation times than the S3 key indicates.
    kept = []
    for prod in products:
        a, sha, used = _read_vectors(prod, locations)
        if used > hour:
            continue
        kept.append((*prod[:2], used, *prod[3:]))
        checks.append(sha)
        vectors.append(a)
    products = kept
    values = np.concatenate(vectors) if vectors else np.empty((0, 6), np.float32)
    tmp = path.with_suffix(".pending.npz")
    np.savez_compressed(
        tmp,
        loc=locations,
        vectors=values,
        endpoints=np.cumsum([len(v) for v in vectors], dtype=np.int64),
        source=[p[3] for p in products],
        created=[p[2].isoformat() for p in products],
        acquired=[p[1].isoformat() for p in products],
        sha256=checks,
    )
    tmp.replace(path)
    return ("complete" if products else "empty"), len(values)


def _crop(file, center):
    """Aggregate infrared brightness temperatures and cloud fractions by location."""
    i, j, valid = _indices(file, *center, side=SIDE, samples=SUB)
    if not valid.any():
        return np.zeros((10, SIDE, SIDE), np.float16)
    y, x = i[valid].min(), j[valid].min()
    region = np.s_[y : i[valid].max() + 1, x : j[valid].max() + 1]
    channels = []
    for b in BANDS:
        band = file[f"CMI_C{b:02d}"]
        patch = band[region]
        counts = patch[(i - y).clip(0, len(patch) - 1), (j - x).clip(0, patch.shape[1] - 1)]
        bt = counts.astype(float) * _attr(band, "scale_factor") + _attr(band, "add_offset")
        valid &= (counts != _attr(band, "_FillValue")) & (bt > 125) & (bt < 380)
        channels.append(bt)
    ir = channels[3]
    values = np.stack([*channels, ir**2, ir < 220, ir < 250])
    shape = (SIDE, SUB, SIDE, SUB)
    count = valid.reshape(shape).sum((1, 3))
    means = (values * valid).reshape(-1, *shape).sum((2, 4)) / count.clip(1)
    means[6] = np.sqrt(np.maximum(means[6] - means[3] ** 2, 0))
    means[:6] = (means[:6] - np.array([230, 235, 245, 260, 260, 245])[:, None, None]) * 2
    means[:6] *= count > 0
    return np.concatenate([means, count[None] / SUB**2]).astype(np.float16)


def _infrared(job):
    """Keep scenes issued at least 90 seconds before the synoptic boundary."""
    sat, hour, locations = job
    path = confine(OUT / "infrared" / f"g{sat}-{hour:%Y%m%d%H}.npz")
    if path.exists():
        return "cached", 0
    centers = np.unique(np.round(np.asarray(locations) / 2) * 2, axis=0)
    choices = [
        p
        for p in _product_list(sat, hour, "ABI-L2-MCMIPF")
        if p[2] <= hour - timedelta(seconds=90)
    ]
    if not choices:
        return "missing", 0
    start, end, created, url, size = choices[-1]
    buffer = _Window(url, size)
    with h5py.File(buffer, "r") as f:
        times = [
            pd.Timestamp(f.attrs[k].decode())
            for k in ("time_coverage_start", "time_coverage_end", "date_created")
        ]
        if times[:2] != [start, end]:
            raise ValueError("Inconsistent infrared acquisition interval")
        created = max(created, times[2].to_pydatetime())
        if created > hour - timedelta(seconds=90):
            return "missing", 0
        fields = np.stack([_crop(f, center) for center in centers])
    tmp = path.with_suffix(".pending.npz")
    np.savez_compressed(
        tmp,
        centers=centers,
        source=url,
        acquired=end.isoformat(),
        created=created.isoformat(),
        images=fields,
    )
    tmp.replace(path)
    return "saved", sum(len(d) for _, d in buffer.regions)


def prepare(product: str, workers: int = 8):
    """Cache the requested satellite products on the original storm tracks.

    Parameters
    ----------
    product : str
        Either winds for ABI-L2-DMWF or infrared for ABI-L2-MCMIPF.
    workers : int, optional
        Concurrent reader count. Infrared uses separate processes to avoid
        contention for the h5py lock while making range requests.

    Returns
    -------
    dict
        Counts of pre-existing, retrieved and unavailable satellite hours.
    """
    reader, executor = {
        "winds": (_winds, ThreadPoolExecutor),
        "infrared": (_infrared, ProcessPoolExecutor),
    }[product]
    confine(OUT / product).mkdir(exist_ok=True, parents=True)
    jobs = _targets()
    counts = Counter()
    with executor(max_workers=workers) as pool:
        for i, (state, _) in enumerate(pool.map(reader, jobs), 1):
            counts[state] += 1
            if i % 100 == 0 or i == len(jobs):
                print(i, len(jobs), dict(counts), flush=True)
    return dict(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("product", choices=["winds", "infrared"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare(args.product, args.workers)
