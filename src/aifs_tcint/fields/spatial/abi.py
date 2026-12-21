"""Extract 2018–22 training storm crops from the NOAA GOES full disk archive.

The optional reader needs h5py and urllib3. NOAA ABI fixed-grid geometry
follows https://www.star.nesdis.noaa.gov/atmospheric-composition-training/python_abi_lat_lon.php
and the GOES-R product projection metadata. Only small storm crops are saved.
"""

from __future__ import annotations

import argparse
import io
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from xml.etree import ElementTree

import h5py
import numpy as np
import pandas as pd
import urllib3

from ...paths import confine
from ..field_archive import ROOT
from .archive import SPATIAL

HTTP = urllib3.PoolManager(timeout=urllib3.Timeout(connect=6, read=15), retries=2)
FOLDER = SPATIAL / "development" / "observed"
PATCHES = SPATIAL / "abi-crops"


class _Window(io.RawIOBase):
    """Expose only the HDF5 metadata and compressed chunks requested by h5py."""

    def __init__(self, url, size):
        """Keep a small read cache for this single product."""
        self.url = url
        self.size = size
        self.pos = 0
        self.regions = []

    def tell(self):
        """Return the byte offset of the next read."""
        return self.pos

    def seek(self, offset, whence=0):
        """Adjust the read cursor relative to the start, cursor or file end."""
        self.pos = (0, self.pos, self.size)[whence] + offset
        return self.pos

    def readinto(self, b):
        """Fill one buffer, refusing downloads that ignore HTTP range headers."""
        for loc, v in self.regions:
            if loc <= self.pos and loc + len(v) >= self.pos + len(b):
                break
        else:
            last = self.size - 300000
            loc = last if self.pos >= last else self.pos
            end = min(
                self.size,
                max(self.pos + len(b), loc + (300000 if loc in (0, last) else 16384)),
            )
            r = HTTP.request(
                "GET",
                self.url,
                headers={"Range": f"bytes={loc}-{end - 1}"},
                preload_content=False,
            )
            if (
                r.status != 206
                or r.headers.get("Content-Range") != f"bytes {loc}-{end - 1}/{self.size}"
            ):
                r.close()
                raise ValueError(f"Range request failed with status {r.status}")
            v = r.data
            if len(v) != end - loc:
                raise ValueError("Incomplete range response")
            self.regions.append((loc, v))
        b[:] = v[self.pos - loc : self.pos - loc + len(b)]
        self.pos += len(b)
        return len(b)


def _timestamp(field):
    """Decode tenth-second NOAA ABI product times in UTC."""
    return datetime.strptime(field[1:], "%Y%j%H%M%S%f").replace(tzinfo=UTC)


def _product(number, issue):
    """Find the latest scene acquired and created before the original issue."""
    bucket = f"https://noaa-goes{number}.s3.amazonaws.com/"
    prefix = (issue - timedelta(hours=1)).strftime("ABI-L2-MCMIPF/%Y/%j/%H/")
    response = HTTP.request("GET", bucket, fields={"list-type": "2", "prefix": prefix})
    if response.status != 200:
        raise ValueError(f"Archive list failed with status {response.status}")
    choices = []
    for row in ElementTree.fromstring(response.data).findall("{*}Contents"):
        key = row.findtext("{*}Key")
        if not key.endswith(".nc"):
            continue
        end, created = map(_timestamp, key[:-3].split("_")[-2:])
        if end <= created <= issue:
            choices.append((end, created, bucket + key, int(row.findtext("{*}Size"))))
    return max(choices, default=None)


def _attr(var, key):
    """Return a scalar HDF5 attribute across product versions."""
    return np.asarray(var.attrs[key]).item()


def _indices(source, lon, lat, side=24, samples=7):
    """Project regularly spaced subpixels into the fixed GOES scanning grid."""
    info = source["goes_imager_projection"]
    a = _attr(info, "semi_major_axis")
    b = _attr(info, "semi_minor_axis")
    h = a + _attr(info, "perspective_point_height")
    central = _attr(info, "longitude_of_projection_origin")
    axis = (np.arange(side * samples) + 0.5) / (samples * 4) - side / 8
    phi = np.deg2rad(lat + axis[:, None])
    delta = np.deg2rad(lon + axis[None, :] - central)
    ratio = (b / a) ** 2
    radius = a / np.sqrt(1 - (1 - ratio) * np.sin(phi) ** 2)
    x = radius * np.cos(phi) * np.cos(delta)
    y = radius * np.cos(phi) * np.sin(delta)
    z = radius * ratio * np.sin(phi)
    horizontal = np.arcsin(y / np.sqrt((h - x) ** 2 + y * y + z * z))
    vertical = np.arctan2(z, h - x)
    rows, cols = [
        np.rint(
            (angle - _attr(source[key], "add_offset")) / _attr(source[key], "scale_factor")
        ).astype(int)
        for key, angle in (("y", vertical), ("x", horizontal))
    ]
    ok = (
        (h * x > a**2)
        & (rows >= 0)
        & (cols >= 0)
        & (rows < len(source["y"]))
        & (cols < len(source["x"]))
    )
    return rows, cols, ok


def _crop(source, lon, lat):
    """Aggregate brightness temperatures with a common valid-pixel mask."""
    i, j, valid = _indices(source, lon, lat)
    if not valid.any():
        return None
    y, x = i[valid].min(), j[valid].min()
    box = np.s_[y : i[valid].max() + 1, x : j[valid].max() + 1]
    sensor = []
    for k in (8, 10, 13, 15):
        arr = source[f"CMI_C{k:02d}"]
        block = arr[box]
        values = block[(i - y).clip(0, len(block) - 1), (j - x).clip(0, block.shape[1] - 1)]
        bt = values * _attr(arr, "scale_factor") + _attr(arr, "add_offset")
        valid &= (values != _attr(arr, "_FillValue")) & (bt > 130) & (bt < 380)
        sensor.append(bt)
    if valid.mean() < 0.5:
        return None
    c8, c10, ir, c15 = sensor
    fields = np.stack((c8, c10, ir, ir - c15, ir**2, ir < 220, ir < 250, np.ones_like(ir)))
    count = valid.reshape(24, 7, 24, 7).sum((1, 3))
    mean = (fields * valid).reshape(8, 24, 7, 24, 7).sum((2, 4)) / count.clip(1)
    mean[4] = np.sqrt(np.maximum(mean[4] - mean[2] ** 2, 0)) / 8
    mean[:4] = (mean[:4] - np.array([230, 245, 260, 0])[:, None, None]) / np.array(
        [15, 20, 30, 3]
    )[:, None, None]
    return (mean * (count > 0)).clip(-8, 8).astype(np.float16)


def _fetch(job):
    """Keep only a small geolocated training patch and the original source times."""
    snapshot, issue, lon, lat, number, prior = job
    prefix = "prior-" if prior else ""
    path = confine(PATCHES / f"{prefix}{snapshot}.npz")
    if path.exists():
        return "cached"
    info = _product(number, issue - timedelta(hours=int(prior)))
    if info is None:
        return "missing"
    end, created, url, size = info
    with h5py.File(_Window(url, size), "r") as source:
        times = [
            pd.Timestamp(source.attrs[key].decode())
            for key in ("time_coverage_end", "date_created")
        ]
        if times != [end, created] or not end <= created <= issue:
            raise ValueError("Unexpected scene time")
        image = _crop(source, lon, lat)
    if image is None:
        return "unusable"
    tmp = path.with_suffix(".part.npz")
    np.savez(
        tmp,
        snapshot=snapshot,
        url=url,
        acquired=end.isoformat(),
        created=created.isoformat(),
        center=[lon, lat],
        image=image,
    )
    tmp.replace(path)
    return "saved"


def _jobs(prior=False):
    """Restrict acquisition to missing fit images at fixed zero and three hour issues."""
    root = confine(FOLDER, must_exist=True)
    records = pd.read_csv(root / "snapshots.csv")
    queries = pd.read_csv(ROOT / "development/queries.csv").drop_duplicates("snapshot_id")
    unique = queries.set_index("snapshot_id").loc[records.snapshot_id]
    with np.load(root / "fixes.npz") as archive:
        np.testing.assert_array_equal(archive["snapshot"], records.snapshot_id)
        centers = archive["latest"][:, :2]
    jobs = []
    for i, row in enumerate(unique.itertuples()):
        if row.storm_temporal_role != "fit" or not pd.isna(records.geo.iat[i]):
            continue
        age = row.anchor_lead_hours - row.lead_from_as_of_hours
        issue = datetime.fromisoformat(row.as_of_time)
        if age not in (0, 3) or issue.year not in range(2018, 2023):
            continue
        lon, lat = centers[i]
        west = lon < -107 and issue >= datetime(2019, 2, 13, tzinfo=UTC)
        if abs(lon + (137 if west else 75)) < 62:
            jobs.append((row.Index, issue, lon, lat, 17 if west else 16, prior))
    np.random.default_rng(42).shuffle(jobs)
    return jobs


def _combine(jobs, prior=False):
    """Build one compact sensor bank after rechecking labels, time and centers."""
    records = []
    prefix = "prior-" if prior else ""
    for snapshot, issue, lon, lat, _, _ in jobs:
        path = confine(PATCHES / f"{prefix}{snapshot}.npz")
        if path.is_file():
            with np.load(path) as values:
                item = {k: values[k] for k in values.files}
            if (
                item["snapshot"].item() != snapshot
                or not pd.Timestamp(item["acquired"].item())
                <= pd.Timestamp(item["created"].item())
                <= issue
            ):
                raise ValueError("Invalid cached observation")
            np.testing.assert_array_equal(item["center"], [lon, lat])
            records.append(item)
    if records:
        target = confine(FOLDER / f"{prefix}abi.npz")
        temp = target.with_suffix(".pending.npz")
        np.savez(temp, **{key: np.stack([r[key] for r in records]) for key in records[0]})
        temp.replace(target)
        print(len(records), "verified training images")


def prepare(workers: int, prior: bool = False, combine: bool = False) -> None:
    """Acquire eligible historical GOES imagery and check it before packing.

    Parameters
    ----------
    workers : int
        Maximum concurrent NOAA readers.
    prior : bool, optional
        Select the preceding rather than the current image at each issue.
    combine : bool, optional
        Rebuild the sensor bank only from previously saved crops.
    """
    confine(PATCHES).mkdir(exist_ok=True)
    jobs = _jobs(prior)
    print("Eligible", len(jobs))
    if not combine:
        counts = {}
        with ProcessPoolExecutor(workers) as pool:
            pending = {pool.submit(_fetch, job): job for job in jobs}
            for k, future in enumerate(as_completed(pending), 1):
                try:
                    status = future.result()
                except Exception as exc:
                    status = "failed"
                    if counts.get(status, 0) < 10:
                        print(pending[future], repr(exc))
                counts[status] = counts.get(status, 0) + 1
                if k <= 10 or k % 100 == 0 or k == len(pending):
                    print(k, len(pending), counts, datetime.now(UTC))
        if counts.get("failed"):
            raise RuntimeError("Rerun to retry the failed downloads before combining")
    _combine(jobs, prior)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--combine", action="store_true")
    parser.add_argument("--prior", action="store_true")
    args = parser.parse_args()
    prepare(**vars(args))
