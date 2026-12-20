"""Pair storm-relative forecasts with later analyses, keeping labels separate."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ..corrections.correction_features import (
    CORRECTION_FEATURE_NAMES,
    load_correction_features,
)
from ..fixes.operational_fixes import parse_atcf_a_deck
from ..paths import confine
from .field_archive import CHANNELS, PERIODS, ROOT, digest, inventory

TARGETS = Path("outputs/targets/20260808T194138506339Z/targets.csv")
LAGS = (6, 12, 24, 36)
# Soil moisture supplies land context only.
OUTPUTS = CHANNELS[:-1]


def align(analysis: torch.Tensor, offset: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Resample a later analysis onto the original forecast grid.

    Parameters
    ----------
    analysis : torch.Tensor
        Valid-time zero-lead fields, shape (batch, channels, height, width).
    offset : torch.Tensor
        Analysis center minus forecast center in grid cells, ordered east, north.

    Returns
    -------
    torch.Tensor
        Bilinearly interpolated analysis in the same physical units.
    torch.Tensor
        Boolean overlap mask of shape (batch, 1, height, width). Missing
        verification analyses are represented by nonfinite offsets.
    """
    h, w = analysis.shape[-2:]
    x, y = (torch.linspace(-1, 1, n, device=analysis.device) for n in (w, h))
    grid = torch.stack(torch.meshgrid(x, y, indexing="xy"), -1)
    shift = offset / offset.new_tensor([(w - 1) / 2, (h - 1) / 2])
    coords = grid - shift[:, None, None, :]
    valid = (coords.abs() <= 1).all(-1).unsqueeze(1)
    truth = F.grid_sample(analysis, coords.nan_to_num(), align_corners=True)
    return truth.masked_fill(~valid, 0), valid


def _history(storm: pd.DataFrame) -> np.ndarray:
    """Read earlier same-storm CARQ fixes at fixed lags from initialization."""
    first = storm.iloc[0]
    manifest = json.loads(confine(first.patch_uri).with_name("manifest.json").read_text())
    source = manifest["source_association"]
    path = confine(source["uri"], must_exist=True)
    if digest(path) != source["sha256"]:
        raise ValueError("Unverified operational association")
    record = json.loads(path.read_text())
    matches = record.get("association", record)["storm_associations"]
    fix = next(row for row in matches if row["storm_id"] == first.storm_id)["issue_positions"][
        0
    ]
    deck = confine(fix["source_uri"], must_exist=True)
    if digest(deck) != fix["source_sha256"]:
        raise ValueError("Unverified CARQ deck")
    observations = parse_atcf_a_deck(
        deck,
        expected_storm_id=first.storm_id,
        source_uri=fix["source_uri"],
        source_sha256=fix["source_sha256"],
        selected_techniques=("CARQ",),
    ).fixes
    fixes = {
        f.cycle_time: [
            f.max_wind_kt or np.nan,
            f.min_pressure_hpa or np.nan,
            f.center_lon,
            f.center_lat,
        ]
        for f in observations
    }
    values = pd.DataFrame.from_dict(fixes, orient="index")
    times = pd.to_datetime(storm.initialization_time, utc=True)
    current = values.reindex(times).to_numpy()
    previous = []
    for hours in LAGS:
        prior = values.reindex(times - pd.Timedelta(hours=hours)).to_numpy()
        change = current - prior
        change[:, 2] = (change[:, 2] + 180) % 360 - 180
        previous.append(change)
    return np.column_stack([current[:, 2:], *previous])


def _read_patch(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read physical fields and geographic centers, accounting for the longitude seam."""
    with np.load(path) as item:
        if tuple(item["channels"]) != CHANNELS:
            raise ValueError("Unexpected field channel order")
        lon = (item["lon"][:, 15] + 0.125) % 360
        return item["fields"], np.stack((lon, item["lat"].mean(axis=1)), axis=1)


def _verify_queries(samples: pd.DataFrame, queries: pd.DataFrame) -> None:
    """Reject split, storm, time or identifier mismatches before joining by index."""
    joined = samples.iloc[queries.sample_index].reset_index(drop=True)
    for key in ("task_id", "sample_id", "valid_time", "storm_id"):
        if not joined[key].equals(queries[key]):
            raise ValueError(f"Invalid query {key}")
    if not joined.temporal_role.equals(queries.storm_temporal_role):
        raise ValueError("Forecast and query roles disagree")
    issue = pd.to_datetime(queries.as_of_time, utc=True, format="mixed")
    valid = pd.to_datetime(queries.valid_time, utc=True)
    anchor = pd.to_datetime(joined.initialization_time, utc=True)
    if ((issue < anchor) | ((valid - issue) < pd.Timedelta(hours=6))).any():
        raise ValueError("Invalid reissue timing")
    if queries.duplicated(["sample_id", "snapshot_id"]).any():
        raise ValueError("Repeated query")


def prepare(period: str, device: str, targets: Path = TARGETS) -> None:
    """Join causal reissues, geophysical predictors and independent supervision.

    Parameters
    ----------
    period : str
        Development or test partition, with disjoint storm identities.
    device : str
        Torch device for the offline interpolation of analysis targets.
    targets : pathlib.Path, optional
        IBTrACS target table. Its 24-hour increments are labels only.

    Notes
    -----
    Each query points to a forecast through the sample index. The forecast,
    initialization and verifying analysis are stored separately so the model
    never receives future fields, masks or center offsets.
    """
    samples, hashes = inventory(period)
    queries, arrays, audit = load_correction_features(
        Path("outputs/correction-features") / PERIODS[period][1]
    )
    if tuple(audit["feature_names"]) != CORRECTION_FEATURE_NAMES or (
        audit["target_values_used_as_features"]
        or audit["learned_blend_used_as_feature_or_training_offset"]
    ):
        raise ValueError("Feature contract changed")
    _verify_queries(samples, queries)
    tasks = samples.drop_duplicates("task_id").reset_index(drop=True)
    if tasks.duplicated(["storm_id", "initialization_time"]).any():
        raise ValueError("Duplicate analysis cycle")
    index = pd.Index(tasks.task_id).get_indexer(samples.task_id)
    step = samples.patch_time_index.to_numpy()
    if not np.array_equal(step * 6, samples.lead_hours):
        raise ValueError("Patch step and lead disagree")
    cycles = pd.MultiIndex.from_frame(tasks[["storm_id", "initialization_time"]])
    reference = cycles.get_indexer(
        pd.MultiIndex.from_frame(samples[["storm_id", "valid_time"]])
    )
    paired = reference >= 0
    if not np.array_equal(
        tasks.temporal_role.to_numpy()[reference[paired]],
        samples.temporal_role.to_numpy()[paired],
    ):
        raise ValueError("An analysis crossed partitions")
    out = confine(ROOT / period)
    out.mkdir(parents=True, exist_ok=True)
    paths = [confine(ROOT / "patches" / (hashes[uri] + ".npz")) for uri in tasks.patch_uri]
    fields = np.empty((len(tasks), 5, len(CHANNELS), 32, 32), np.float32)
    centers = np.empty((len(tasks), 5, 2), np.float64)
    with ThreadPoolExecutor(8) as pool:
        for i, (values, center) in enumerate(pool.map(_read_patch, paths)):
            fields[i], centers[i] = values, center
    print("Forecast cycles", len(tasks), flush=True)
    center = centers[index, step]
    offset = centers[reference, 0] - center
    offset[:, 0] = (offset[:, 0] + 180) % 360 - 180
    offset[~paired] = np.nan
    offset = (offset / 0.25).astype(np.float32)
    history = np.empty((len(tasks), 2 + 4 * len(LAGS)), np.float32)
    for _, storm in tasks.groupby("storm_id"):
        history[storm.index] = _history(storm)
    history[:, 0] = ((history[:, 0] - centers[:, 0, 0] + 180) % 360 - 180) / 0.25
    history[:, 1] = (history[:, 1] - centers[:, 0, 1]) / 0.25
    predictors = np.column_stack((arrays["predictors"], history[index[queries.sample_index]]))
    np.save(out / "initial.npy", fields[:, 0])
    np.save(out / "forecast.npy", fields[index, step])
    verification = np.lib.format.open_memmap(
        out / "analysis.npy",
        mode="w+",
        dtype=np.float32,
        shape=(len(samples), len(OUTPUTS), 32, 32),
    )
    mask = np.empty((len(samples), 1, 32, 32), bool)
    for start in range(0, len(samples), 384):
        part = slice(start, start + 384)
        target = torch.as_tensor(fields[reference[part], 0, : len(OUTPUTS)], device=device)
        analysis, overlap = align(target, torch.as_tensor(offset[part], device=device))
        verification[part] = analysis.cpu().numpy()
        mask[part] = overlap.cpu().numpy()
    verification.flush()
    truth = pd.read_csv(
        confine(targets, must_exist=True),
        usecols=[
            "storm_id",
            "iso_time",
            "ri_label",
            "ri_wind_delta_kt",
            "ri_plus24_offset_hours",
        ],
    )
    truth["valid_time"] = pd.to_datetime(truth.iso_time, utc=True)
    keys = queries[["storm_id", "valid_time"]].copy()
    keys["valid_time"] = pd.to_datetime(keys.valid_time, utc=True)
    label = keys.merge(truth, how="left", validate="many_to_one")
    if not np.allclose(label.ri_label, arrays["targets"][:, 2], equal_nan=True):
        raise ValueError("RI labels do not reproduce the forecast archive")
    if label.ri_plus24_offset_hours.fillna(0).ne(0).any():
        raise ValueError("RI labels require exact 24-hour verification")
    np.savez(
        out / "predictors.npz",
        context=predictors,
        persistence=arrays["persistence"],
        initial_index=index,
        centers=center,
    )
    np.savez(
        out / "verification.npz",
        mask=mask,
        offset=offset,
        targets=arrays["targets"],
        delta=label.ri_wind_delta_kt.to_numpy(),
        blend=arrays["blend"],
    )
    queries.to_csv(out / "queries.csv", index=False)
    counts = queries.assign(verified=mask[queries.sample_index].any(axis=(1, 2, 3)))
    print(
        counts.groupby("storm_temporal_role").agg(
            {"storm_id": "nunique", "sample_id": ["nunique", "size"], "verified": "sum"}
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=PERIODS)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--targets", type=Path, default=TARGETS)
    args = parser.parse_args()
    prepare(args.period, args.device, args.targets)
