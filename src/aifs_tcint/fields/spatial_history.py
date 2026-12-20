"""Measure previous AIFS errors using only the current and earlier initializations."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from ..paths import confine
from .field_archive import PERIODS, ROOT, inventory
from .field_data import OUTPUTS
from .spatial_archive import SPATIAL
from .spatial_data import _native_tiles, interpolate, previous_cycle


def prior_pairs(tasks: pd.DataFrame, lead: int) -> np.ndarray:
    """Locate a past forecast valid exactly at the current initialization.

    Parameters
    ----------
    tasks : pandas.DataFrame
        Unique AIFS initialization times and storm identifiers.
    lead : int
        Past forecast lead in six-hour steps.

    Returns
    -------
    numpy.ndarray
        Index of a forecast for the same storm and partition or minus one.
    """
    if lead not in (1, 2, 3, 4):
        raise ValueError("Expected an earlier forecast between 6 and 24 hours old")
    earlier = previous_cycle(tasks, lead * 6)
    available = np.flatnonzero(earlier >= 0)
    roles = tasks.temporal_role.to_numpy()
    if np.any(roles[available] != roles[earlier[available]]):
        raise ValueError("Prior forecast crosses partitions")
    return earlier


def prepare(period: str, device: str) -> None:
    """Cache discrepancies relative to the available AIFS initial state.

    Parameters
    ----------
    period : str
        Original development or test inventory.
    device : str
        Torch device for geographic interpolation.

    Notes
    -----
    All inputs are in storm coordinates around the current initialization.
    No subsequent cycle or analysis enters the history.
    """
    samples, hashes = inventory(period)
    tasks = samples.drop_duplicates("task_id").reset_index(drop=True)
    directory = confine(SPATIAL / period, must_exist=True)
    source = confine(ROOT / period, must_exist=True)
    with np.load(source / "predictors.npz") as archive:
        # Some storms first entered the query inventory after lead zero.
        origin = archive["centers"][samples.drop_duplicates("task_id").index]
        for index in np.flatnonzero(tasks.patch_time_index):
            path = SPATIAL / "native" / (hashes[tasks.patch_uri.iat[index]] + ".npz")
            with np.load(confine(path, must_exist=True)) as native:
                origin[index] = native["centers"][0]
        centers = torch.as_tensor(origin, device=device)
    with np.load(ROOT / "replay/development/maps/field_errors.npz") as original:
        scales = torch.as_tensor(original["scales"], device=device).view(1, -1, 1, 1)
    fields, rings = _native_tiles(tasks, hashes, device)
    latest = np.load(source / "initial.npy", mmap_mode="r")
    reference = torch.as_tensor(latest[:, : len(OUTPUTS)].copy(), device=device)
    for lead in (1, 2, 3, 4):
        prev = torch.as_tensor(prior_pairs(tasks, lead), device=device)
        delta = torch.zeros(len(tasks), 29, 32, 32, dtype=torch.float16, device=device)
        for block in torch.arange(len(tasks), device=device).split(256):
            earlier, covered = interpolate(
                fields, rings, prev[block], torch.full_like(block, lead), centers[block]
            )
            error = (reference[block] - earlier[:, : len(OUTPUTS)]) / scales
            delta[block, :28] = error.clamp(-8, 8).masked_fill(~covered, 0).half()
            delta[block, 28:] = covered.half()
        np.save(directory / f"prior{lead}.npy", delta.cpu().numpy())
        print(period, lead, delta.shape, delta[:, 28].float().mean().item(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=PERIODS)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    prepare(args.period, args.device)
