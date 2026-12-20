"""Locate observed satellite pixels relative to operational fixes at reissue time."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import ijson
import netCDF4 as nc
import numpy as np
import pandas as pd

from ..observations.satellite_crops import _array, _variable
from ..paths import confine
from .field_archive import PERIODS, ROOT, digest
from .spatial_archive import SPATIAL

EPISODES = {
    "development": "2016-2023-acquisition-v1",
    "test": "2024-2025-frozen-test-v1",
}
SENSORS = {"geo": 8, "pmw": 8, "sar": 2}
SIZE = 24


def eligible(snapshot: dict, events: dict) -> dict:
    """Enforce issue-time availability and select the latest eligible observations.

    Parameters
    ----------
    snapshot : dict
        Storm, issue time and the identifiers exposed by the frozen replay.
    events : dict
        Observation metadata keyed by event identifier.

    Returns
    -------
    dict
        Latest fix, geostationary, microwave and radar event identifiers. A
        previous cloud image is retained when at least 45 minutes older.
    """
    now = datetime.fromisoformat(snapshot["as_of_time"])
    records = {k: [] for k in ("fix", *SENSORS)}
    for key in snapshot["event_ids"]:
        event = events[key]
        acquired = datetime.fromisoformat(event["acquisition_end"])
        available = datetime.fromisoformat(event["available_at"])
        if (
            event["storm_id"] != snapshot["storm_id"]
            or event["temporal_role"] != snapshot["temporal_role"]
            or not acquired <= available <= now
        ):
            raise ValueError("Future or mismatched observation")
        records[event["modality"]].append((acquired, available, key))
    chosen = {mod: max(group)[2] for mod, group in records.items() if group}
    if records["geo"]:
        latest = max(records["geo"])[0]
        older = [r for r in records["geo"] if (latest - r[0]).total_seconds() >= 2700]
        if older:
            chosen["prior"] = max(older)[2]
    return chosen


def bins(
    latitude: np.ndarray,
    longitude: np.ndarray,
    center: dict,
    valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Bin valid measurements onto the same angular spacing as the AIFS field.

    Parameters
    ----------
    latitude, longitude : numpy.ndarray
        Satellite pixel coordinates from the product, in degrees.
    center : dict
        Operational center with lat and lon keys, available before acquisition.
    valid : numpy.ndarray
        Boolean pixel quality flags.

    Returns
    -------
    numpy.ndarray
        Boolean selection on the original image.
    numpy.ndarray
        Flat destination pixel indices, ordered south to north, west to east.
    """
    y = (latitude - center["lat"]) * 4 + SIZE / 2
    x = ((longitude - center["lon"] + 180) % 360 - 180) * 4 + SIZE / 2
    keep = valid & (y >= 0) & (x >= 0) & (y < SIZE) & (x < SIZE)
    return keep, y[keep].astype(int) * SIZE + x[keep].astype(int)


def _means(index, values):
    """Compute the mean in each cell, representing missing observations separately."""
    count = np.bincount(index, minlength=SIZE**2)
    sums = np.bincount(index, weights=values, minlength=SIZE**2)
    return sums / np.maximum(1, count), count > 0


def _geo(source, center):
    """Summarize the upper cloud, water vapour and infrared window channels."""
    lat, valid_y = _array(source["latitude"], apply_valid_range=False)
    lon, valid_x = _array(source["longitude"], apply_valid_range=False)
    # Match the coordinate correction in observations.satellite_crops.
    if np.nanmin(lat) > 90:
        lat -= 180
    radiance, valid = _array(source["data"])
    channels = [7, 9, 12, 14]
    valid = valid_y & valid_x & valid[channels].all(0)
    keep, idx = bins(lat, lon, center, valid)
    c8, c10, ir, c15 = [radiance[k][keep].astype(float) for k in channels]
    mean, support = _means(idx, ir)
    variance = _means(idx, ir**2)[0] - mean**2
    channels = [
        (_means(idx, c8)[0] - 230) / 15,
        (_means(idx, c10)[0] - 245) / 20,
        (mean - 260) / 30,
        _means(idx, ir - c15)[0] / 3,
        np.sqrt(np.maximum(variance, 0)) / 8,
        _means(idx, ir < 220)[0],
        _means(idx, ir < 250)[0],
        support,
    ]
    return np.stack(channels) * support


def _pmw(source, center, mapping):
    """Register each microwave channel on its own observed scan geometry."""
    grids = []
    for key in ("37H", "37V", "89H", "89V"):
        path = mapping[key]
        parent = path.rsplit("/", 1)[0]
        lat, y_ok = _array(_variable(source, parent + "/latitude"))
        lon, x_ok = _array(_variable(source, parent + "/longitude"))
        bt, ok = _array(_variable(source, path))
        keep, idx = bins(lat, lon, center, ok & x_ok & y_ok)
        mean, support = _means(idx, (bt[keep] - 235) / 45)
        grids.extend((mean, support))
    return np.stack(grids)


def _radar(source, center):
    """Keep only retrieved radar winds passing both product quality flags."""
    lat, y_ok = _array(source["lat"])
    lon, x_ok = _array(source["lon"])
    wind, ok = _array(source["wind_speed"])
    quality, q_ok = _array(source["quality_level"])
    rejection, r_ok = _array(source["rejection_flag"])
    valid = (ok & q_ok & r_ok & (quality >= 2) & (rejection == 0))[0]
    valid &= y_ok[:, None] & x_ok[None, :]
    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    keep, idx = bins(yy, xx, center, valid)
    return np.stack(_means(idx, wind[0][keep] / 15))


def _extract(job):
    """Read an identified source with a causal center and no best-track inputs."""
    event, mapping = job
    crop = confine(event["artifact_uri"], must_exist=True)
    meta = json.loads(crop.with_name("manifest.json").read_text())
    center = meta["center"]
    if (
        meta["event_id"] != event["event_id"]
        or meta["storm_id"] != event["storm_id"]
        or meta["modality"] != event["modality"]
        or meta["contract_sha256"] != event["contract_sha256"]
        or digest(crop) != event["artifact_sha256"]
        or any(meta["causal_boundary"].values())
        or pd.Timestamp(center["available_at"]) > pd.Timestamp(event["acquisition_end"])
        or pd.Timestamp(center["valid_time"]) > pd.Timestamp(event["acquisition_end"])
    ):
        raise ValueError(f"Invalid source or operational center for {event['event_id']}")
    path = confine(meta["source"]["uri"], must_exist=True)
    if path.stat().st_size != meta["source"]["bytes"]:
        raise ValueError("Satellite product size changed")
    with nc.Dataset(path) as dataset:
        if event["modality"] == "geo":
            if pd.Timestamp(dataset.time_coverage_end) != pd.Timestamp(
                event["acquisition_end"]
            ):
                raise ValueError("Geostationary acquisition time changed")
            tiles = _geo(dataset, center)
        elif event["modality"] == "pmw":
            tiles = _pmw(dataset, center, mapping)
        else:
            tiles = _radar(dataset, center)
    if not np.isfinite(tiles).all():
        raise ValueError("Nonfinite sensor values")
    return [center["lon"], center["lat"]], tiles.reshape(-1, SIZE, SIZE).clip(-8, 8)


def _mappings():
    """Read the audited per-product frequency mapping for each microwave swath."""
    root = confine("outputs/satellite-events/2016-2025-fixed-v1", must_exist=True)
    catalog = root / "events.json"
    audit = json.loads((root / "audit.json").read_text())
    if digest(catalog) != audit["events_sha256"]:
        raise ValueError("Frequency catalog changed")
    with catalog.open("rb") as stream:
        return {
            row["event_id"]: row["canonical_channel_mapping"]
            for row in ijson.items(stream, "item")
            if row["modality"] == "pmw"
        }


def episode_inputs(period: str) -> tuple[dict, list, pd.DataFrame]:
    """Verify just the pinned reissue inputs, independent of legacy model code.

    Parameters
    ----------
    period : str
        Development or test split.

    Returns
    -------
    tuple
        Observation records, immutable issue snapshots and original query rows.
    """
    folder = Path("outputs/updater-episodes") / EPISODES[period]
    root = confine(folder, must_exist=True)
    parent = confine(Path("outputs/correction-features") / PERIODS[period][1])
    pinned = json.loads((parent / "audit.json").read_text())["sources"]
    matches = [v for k, v in pinned.items() if k.endswith(str(folder / "audit.json"))]
    if matches != [digest(root / "audit.json")]:
        raise ValueError("Replay audit differs from the frozen correction archive")
    audit = json.loads((root / "audit.json").read_text())
    for name in ("events.json", "snapshots.jsonl", "queries.csv"):
        if digest(root / name) != audit["artifacts"][name]:
            raise ValueError(f"Modified reissue artifact {name}")
    events = json.loads((root / "events.json").read_text())
    snapshots = [
        json.loads(line) for line in (root / "snapshots.jsonl").read_text().splitlines()
    ]
    columns = [
        "snapshot_id",
        "sample_id",
        "sample_index",
        "task_id",
        "as_of_time",
        "valid_time",
        "storm_id",
        "storm_temporal_role",
    ]
    queries = pd.read_csv(ROOT / period / "queries.csv")
    original = pd.read_csv(root / "queries.csv")
    if not queries[columns].equals(original[columns]):
        raise ValueError("Forecasts no longer match the original issue schedule")
    lookup = pd.DataFrame(snapshots).set_index("snapshot_id").loc[queries.snapshot_id]
    for field in ("task_id", "storm_id", "as_of_time", "temporal_role"):
        query_field = "storm_temporal_role" if field == "temporal_role" else field
        if not lookup[field].reset_index(drop=True).equals(queries[query_field]):
            raise ValueError(f"Snapshot {field} mismatch")
    return events, snapshots, queries


def prepare(period: str, workers: int) -> None:
    """Cache geolocated sensor measurements once per eligible observation.

    Parameters
    ----------
    period : str
        Development or test split from the original replay.
    workers : int
        Number of independent NetCDF readers.
    """
    events, snapshots, queries = episode_inputs(period)
    directory = confine(SPATIAL / period / "observed")
    directory.mkdir(exist_ok=True, parents=True)
    referenced = set(queries.snapshot_id)
    groups = []
    for snapshot in snapshots:
        key = snapshot["snapshot_id"]
        if key in referenced:
            chosen = eligible(snapshot, events)
            groups.append(dict(snapshot_id=key, **chosen))
    records = pd.DataFrame(groups).set_index("snapshot_id")
    if set(records.index) != referenced or not records.index.is_unique:
        raise ValueError("Snapshot mismatch")
    records.to_csv(directory / "snapshots.csv")
    frequencies = _mappings()
    with ProcessPoolExecutor(workers) as pool:
        for sensor in ("sar", "pmw", "geo"):
            destination = directory / f"{sensor}.npz"
            sources = [sensor, "prior"] if sensor == "geo" and "prior" in records else [sensor]
            keys = sorted(set(records[sources].stack().dropna()))
            if destination.exists():
                with np.load(destination) as existing:
                    if np.array_equal(existing["events"], keys):
                        continue
            jobs = [(events[key], frequencies.get(key)) for key in keys]
            shape = (len(keys), SENSORS[sensor], SIZE, SIZE)
            images = np.empty(shape, dtype=np.float16)
            centers = np.empty((len(keys), 2))
            for k, (point, values) in enumerate(pool.map(_extract, jobs, chunksize=6)):
                images[k], centers[k] = values, point
                if k % 2000 == 0 or k + 1 == len(keys):
                    print(period, sensor, k + 1, "/", len(keys), flush=True)
            pending = destination.with_suffix(".partial.npz")
            np.savez(pending, events=keys, centers=centers, images=images)
            pending.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=EPISODES)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    prepare(args.period, args.workers)
