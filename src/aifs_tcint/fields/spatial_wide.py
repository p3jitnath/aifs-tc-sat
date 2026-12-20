"""Augment fitting crops with the surrounding AIFS environment from the same cycles."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from ..paths import confine
from .field_archive import inventory
from .spatial_archive import SPATIAL
from .spatial_data import _native_tiles, interpolate, previous_cycle
from .spatial_inputs import ForecastTiles, Verification
from .spatial_model import local_operators

FAMILIES = (
    "state",
    "texture",
    "anomaly",
    "position",
    "vortex",
    "start",
    "background",
    "lagged",
    "prior1",
)
SIZE = 56
BORDER = (SIZE - 32) // 2
NEIGHBORHOOD = SPATIAL / "environment"
WIDTH = 291


def _pair_index(tasks, rows):
    """Match later cycles only for preparing supervised targets on fit storms."""
    cycles = pd.MultiIndex.from_arrays((tasks.storm_id, tasks.initialization_time))
    pairs = cycles.get_indexer(pd.MultiIndex.from_arrays((rows.storm_id, rows.valid_time)))
    if (
        (pairs < 0).any()
        or not tasks.temporal_role.iloc[pairs].eq("fit").all()
        or not rows.temporal_role.eq("fit").all()
    ):
        raise ValueError("Invalid environmental supervision")
    return pairs


def _positions(device):
    """Describe the displacement of each grid point from the AIFS forecast center."""
    axis = torch.arange(SIZE, device=device) - (SIZE - 1) / 2
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    radius = torch.hypot(x, y)
    return torch.stack(
        (x / 16, y / 16, radius / 16, x / radius, y / radius, torch.exp(-radius.square() / 32))
    )


def prepare(device: str) -> None:
    """Build a training-only cache of larger grids with independent target channels.

    Parameters
    ----------
    device : str
        Torch device large enough for the full native tiles.
    """
    dest = confine(NEIGHBORHOOD)
    dest.mkdir(exist_ok=True, parents=True)
    samples, hashes = inventory("development")
    tasks = samples.drop_duplicates("task_id").reset_index(drop=True)
    tiles = ForecastTiles("development", device)
    labels = Verification(tiles)
    train = labels.train
    rows = tiles.rows.iloc[train.cpu().numpy()]
    target = tiles._tensor(_pair_index(tasks, rows))
    cycles = tiles.cycle[train]
    steps = tiles.steps[train]
    prev = tiles._tensor(previous_cycle(tasks))[cycles]
    center = tiles._tensor(tiles.centers)[train]
    fields, rings = _native_tiles(tasks, hashes, device)
    with np.load(tiles.source / "predictors.npz") as archive:
        initial = archive["centers"][samples.drop_duplicates("task_id").index]
    for i in np.flatnonzero(tasks.patch_time_index):
        path = SPATIAL / "native" / (hashes[tasks.patch_uri.iat[i]] + ".npz")
        with np.load(confine(path, must_exist=True)) as native:
            initial[i] = native["centers"][0]
    origin = tiles._tensor(initial)
    mean, std = tiles.stats["grid"]
    scales = tiles.scales
    pos = _positions(device)
    prior = tiles._load("prior1")
    window = slice(BORDER, -BORDER)
    data = np.lib.format.open_memmap(
        dest / "tiles.npy",
        mode="w+",
        dtype=np.float16,
        shape=(len(train), SIZE, SIZE, WIDTH + 112 + 28 + 1),
    )
    np.save(dest / "indices.npy", train.cpu().numpy())
    for start in range(0, len(train), 96):
        block = slice(start, start + 96)
        index = cycles[block]
        last = prev[block]
        now = steps[block]
        zero = torch.zeros_like(now)
        centers = center[block]
        current, valid = interpolate(fields, rings, index, now, centers, SIZE)
        raw = current[:, :28]
        initial, ok = interpolate(fields, rings, index, zero, centers, SIZE)
        background, available = interpolate(fields, rings, last, zero + 1, centers, SIZE)
        lagged, supported = interpolate(fields, rings, last, now + 1, centers, SIZE)
        vortex, inside = interpolate(fields, rings, index, zero, origin[index], SIZE)
        # The forecast and target use the same geography. No future positions,
        # masks or atmospheric values enter the feature list below.
        ahead, coverage = interpolate(fields, rings, target[block], zero, centers, SIZE)
        operators = local_operators(raw, scales)
        mean_raw = raw[:, :, window, window].mean((2, 3), keepdim=True)
        earlier = torch.zeros(len(now), 29, SIZE, SIZE, device=device)
        earlier[:, :, window, window] = prior[index].float()
        history = (
            ((initial[:, :28] - raw) / (4 * scales), ok),
            ((background[:, :28] - initial[:, :28]) / scales, ok & available),
            ((lagged[:, :28] - raw) / scales, supported),
        )
        features = [
            (current - mean) / std,
            operators[:, 2] * 4,
            operators[:, 3],
            (raw - mean_raw) / (3 * scales),
            pos[None].expand(len(now), -1, -1, -1),
            ((raw - vortex[:, :28]) / (3 * scales)) * inside,
            *[torch.cat([change * flag, flag], 1) for change, flag in history],
            earlier,
        ]
        images = torch.cat(features, 1).clamp(-8, 8) * valid
        if images.size(1) != WIDTH:
            raise ValueError("Unexpected feature count")
        support = coverage & valid
        truth = ((ahead[:, :28] - raw) / scales).masked_fill(~support, 0)
        packed = torch.cat(
            [images, operators.flatten(1, 2).clamp(-12, 12) * valid, truth, support], dim=1
        )
        if not torch.isfinite(packed).all():
            raise ValueError("Nonfinite environmental crop")
        data[block] = packed.permute(0, 2, 3, 1).half().cpu().numpy()
        if start % 960 == 0:
            print(start, len(train), float(support.float().mean()), flush=True)
    data.flush()
    print("Prepared", data.shape, flush=True)


class Environment:
    """Draw uniformly shifted fit crops of the original size for pretraining.

    Parameters
    ----------
    bank : IssuedForecasts
        Causal, storm-local input bank with the prescribed channel order.
    labels : Verification
        Forecast labels, used only to check the fitting row order.
    """

    def __init__(self, bank, labels):
        """Restrict the cache to the same forecast list as the fitting split."""
        self.bank = bank
        self.device = bank.tiles.device
        path = confine(NEIGHBORHOOD, must_exist=True)
        indices = np.load(path / "indices.npy")
        np.testing.assert_array_equal(indices, labels.train.cpu().numpy())
        self.lookup = torch.full_like(bank.sample, -1)
        self.lookup[labels.train] = torch.arange(len(indices), device=self.device)
        archive = np.load(path / "tiles.npy", mmap_mode="r")
        self.rows = torch.empty(archive.shape, device=self.device, dtype=torch.float16)
        for start in range(0, len(indices), 384):
            block = slice(start, start + 384)
            self.rows[block].copy_(torch.from_numpy(archive[block].copy()))
        y, x = torch.meshgrid(
            torch.arange(32, device=self.device),
            torch.arange(32, device=self.device),
            indexing="ij",
        )
        self.grid = torch.stack((y, x), -1)

    def crop(self, ids):
        """Return aligned offset inputs, observation shifts and labels for training only.

        Parameters
        ----------
        ids : torch.Tensor
            Indices of the fitting forecasts to crop.

        Returns
        -------
        tuple
            Offset feature images, finite differences, observation sampling grid,
            target increments and label support.
        """
        batch = len(ids)
        sample = self.lookup[ids]
        if (sample < 0).any():
            raise ValueError("Environmental augmentation is restricted to fit storms")
        offset = torch.randint(0, BORDER * 2 + 1, (batch, 1, 1, 2), device=self.device)
        position = self.grid + offset
        y, x = position.unbind(-1)
        values = self.rows[sample[:, None, None], y, x].permute(0, 3, 1, 2)
        planes, operators, target, mask = values.split([WIDTH, 112, 28, 1], dim=1)
        sampling = (position.flip(-1) - (SIZE - 1) / 2) / 15.5
        return (planes, operators.unflatten(1, (4, 28)), sampling, target.float(), mask.bool())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    prepare(parser.parse_args().device)
