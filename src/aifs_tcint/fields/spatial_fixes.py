"""Map CARQ vortex structure and storm motion to the archived forecast cycle."""

from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ..baseline.baseline_dataset import KNOTS_PER_METRE_PER_SECOND, _association_points
from ..paths import confine
from .field_archive import PERIODS, ROOT, digest, inventory
from .spatial_archive import SPATIAL
from .spatial_observations import episode_inputs


def _verified(uri, expected):
    """Require each input digest to agree with the verified parent manifest."""
    path = confine(uri, must_exist=True)
    if digest(path) != expected:
        raise ValueError(f"Source digest mismatch for {uri}")
    return path


def _track(job):
    """Identify the AIFS trajectory and its associated operational deck."""
    storm, uri, expected = job
    manifest = json.loads(_verified(uri, expected).read_text())
    points = _association_points(manifest, storm)
    source = manifest["source_association"]
    association = json.loads(_verified(source["uri"], source["sha256"]).read_text())
    records = association.get("association", association)["storm_associations"]
    deck = next(r for r in records if r["storm_id"] == storm)["issue_positions"][0]
    trajectory = [
        [p["lon"], p["lat"], p["wind"] * KNOTS_PER_METRE_PER_SECOND, p["msl"] / 100]
        for p in points
    ]
    return trajectory, (storm, deck["source_uri"], deck["source_sha256"])


def _number(value: str) -> float:
    """Interpret a blank ATCF field as unavailable."""
    return float(value) if value.strip() else np.nan


def _coordinate(value: str) -> float:
    """Decode signed ATCF tenths of a degree."""
    return float(value[:-1]) * (0.1 if value[-1] in "NE" else -0.1)


def carq_structure(lines) -> dict:
    """Read operational, zero-hour vortex structure without using forecast advisories.

    Parameters
    ----------
    lines : iterable of str
        Lines from one verified ATCF A-deck.

    Returns
    -------
    dict
        UTC cycle to longitude, latitude, wind, pressure, outer pressure, outer
        radius, radius of maximum wind, motion and quadrant wind radii.
        Radii are in nautical miles and winds in knots.
    """
    records = {}
    for line in lines:
        if "CARQ" not in line:
            continue
        row = [v.strip() for v in line.split(",")]
        if row[4] != "CARQ" or int(row[5]) != 0:
            continue
        row.extend([""] * max(0, 27 - len(row)))
        time = datetime.strptime(row[2], "%Y%m%d%H").replace(tzinfo=UTC)
        speed, azimuth = _number(row[26]), np.deg2rad(_number(row[25]))
        if time not in records:
            records[time] = [
                _coordinate(row[7]),
                _coordinate(row[6]),
                _number(row[8]),
                _number(row[9]),
                _number(row[17]),
                _number(row[18]),
                _number(row[19]),
                speed * np.sin(azimuth),
                speed * np.cos(azimuth),
                *([np.nan] * 12),
            ]
        if row[11] in ("34", "50", "64") and row[12] == "NEQ":
            start = 9 + 4 * ("34", "50", "64").index(row[11])
            records[time][start : start + 4] = [_number(s) for s in row[13:17]]
    return records


def _deck(job):
    """Read a verified operational deck once per storm."""
    storm, uri, expected = job
    with gzip.open(_verified(uri, expected), "rt") as stream:
        records = carq_structure(stream)
    return {(storm, stamp): fields for stamp, fields in records.items()}


def prepare(period: str) -> None:
    """Index the latest eligible fix by snapshot and compare it to the raw forecast.

    Parameters
    ----------
    period : str
        Development or test archive.
    """
    root = confine(SPATIAL / period / "observed", must_exist=True)
    records = pd.read_csv(root / "snapshots.csv")
    events, _, queries = episode_inputs(period)
    queries["row"] = queries.index
    unique = (
        queries.drop_duplicates("snapshot_id")
        .set_index("snapshot_id")
        .loc[records.snapshot_id]
    )
    selected = unique.row.to_numpy()
    samples, hashes = inventory(period)
    tasks = samples.drop_duplicates("task_id").reset_index(drop=True)
    jobs = []
    for task in tasks.itertuples():
        manifest = str(Path(task.patch_uri).with_name("manifest.json"))
        jobs.append((task.storm_id, manifest, hashes[manifest]))
    with ThreadPoolExecutor(8) as pool:
        track, sources = zip(*pool.map(_track, jobs), strict=True)
        deck = {}
        for storm in pool.map(_deck, sorted(set(sources))):
            deck.update(storm)
    origin = pd.Index(tasks.task_id).get_indexer(unique.task_id)
    if np.any(origin < 0):
        raise ValueError("Missing AIFS cycle")
    anchor = pd.to_datetime(tasks.initialization_time.iloc[origin], utc=True)
    latest = []
    for t0, key in zip(anchor, records.fix, strict=True):
        valid = t0 if pd.isna(key) else pd.Timestamp(events[key]["acquisition_end"])
        latest.append(max(t0, valid))
    time = pd.DatetimeIndex(latest)
    issue = pd.DatetimeIndex(pd.to_datetime(unique.as_of_time, utc=True, format="mixed"))
    lag = (time - pd.DatetimeIndex(anchor)).total_seconds().to_numpy() / 21600
    if (time > issue).any() or not np.isin(lag, [0, 1, 2, 3]).all():
        raise ValueError("Fix falls outside the original AIFS cycle")
    latest = np.array([deck[pair] for pair in zip(unique.storm_id, time, strict=True)])
    with np.load(ROOT / period / "predictors.npz") as features:
        context = features["context"][selected]
        np.testing.assert_allclose(latest[:, 2:4], context[:, 98:100], atol=1e-3)
        np.testing.assert_allclose(context[:, 97] - context[:, 102], lag * 6, atol=1e-4)
    np.savez(
        root / "fixes.npz",
        snapshot=records.snapshot_id.to_numpy(dtype=str),
        latest=latest,
        step=lag.astype(int),
        track=np.array(track)[origin],
    )
    print(period, len(records), "verified snapshots", int((lag > 0).sum()), "with newer fixes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=PERIODS)
    prepare(parser.parse_args().period)
