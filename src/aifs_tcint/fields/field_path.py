"""Describe the forecast evolution along a single AIFS run, with no future cycles."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from ..paths import confine
from .field_archive import PERIODS, ROOT, inventory
from .field_data import _read_patch


def structure(grid: torch.Tensor) -> torch.Tensor:
    """Measure core strength, asymmetry, ventilation and thermodynamic structure.

    Parameters
    ----------
    grid : torch.Tensor
        Physical fields at one or more forecast times, shape (n, 29, 32, 32).
        The crop is centered on the AIFS tracker location for each time.

    Returns
    -------
    torch.Tensor
        Per-time physical summaries. Inner and outer radii are expressed
        in grid cells. The azimuthal statistics use grid-relative directions.
    """
    axis = torch.arange(32, device=grid.device) - 15.5
    x, y = torch.meshgrid(axis, axis, indexing="xy")
    r = (x * x + y * y).sqrt()
    inner, belt, outer = r < 5, (r >= 5) & (r < 10), (r >= 10) & (r < 16)

    def mean(field, ring):
        """Take the equal-cell mean over the specified annulus."""
        return field[:, ring].mean(1)

    u, v, p = grid[:, 20], grid[:, 21], grid[:, 22] / 100
    speed = (u.square() + v.square()).sqrt()
    pressure = p[:, inner].amin(1)
    maximum = speed[:, r < 10].amax(1)
    values = [
        maximum,
        pressure,
        mean(p, outer) - pressure,
        mean(speed, inner),
        mean(speed, belt),
        mean(speed, outer),
        speed[:, inner].std(1),
    ]
    for level in (20, 0, 5, 10, 15):
        u, v = grid[:, level], grid[:, level + 1]
        radial = (u * x + v * y) / r
        tangential = (v * x - u * y) / r
        values.extend(
            [
                mean(tangential, inner),
                mean(tangential, belt),
                mean(radial, belt),
                mean(radial, outer),
                tangential[:, belt].std(1),
            ]
        )
    for upper, lower in ((15, 0), (10, 0), (15, 5)):
        du, dv = (mean(grid[:, upper + j] - grid[:, lower + j], outer) for j in (0, 1))
        values.append((du.square() + dv.square()).sqrt())
    for channel in (2, 7, 12, 17, 4, 9, 14, 26, 27):
        var = grid[:, channel]
        values.extend([mean(var, outer), mean(var, inner) - mean(var, outer)])
    land = (grid[:, 28] > 0.001).float()
    for channel in (23, 24, 25):
        var = grid[:, channel]
        values.extend([mean(var, inner), mean(var, belt)])
    values.extend(
        [
            mean(land, inner),
            mean(land, belt),
            mean(land, outer),
            mean(grid[:, 23] - grid[:, 24], inner),
            mean(grid[:, 24] - grid[:, 25], belt),
        ]
    )
    return torch.stack(values, dim=1)


def prepare_path(period: str, device: str) -> None:
    """Save summaries of all five lead times available at each initialization.

    Parameters
    ----------
    period : str
        Development or test partition.
    device : str
        Torch device used to evaluate the annular statistics.
    """
    samples, hashes = inventory(period)
    tasks = samples.drop_duplicates("task_id")
    paths = [confine(ROOT / "patches" / (hashes[uri] + ".npz")) for uri in tasks.patch_uri]
    summaries = []
    with ThreadPoolExecutor(8) as pool:
        for start in range(0, len(paths), 128):
            batch = list(pool.map(_read_patch, paths[start : start + 128]))
            grid = torch.as_tensor(np.vstack([pair[0] for pair in batch]), device=device)
            summaries.append(structure(grid).cpu().numpy().reshape(len(batch), 5, -1))
    series = np.concatenate(summaries)
    if not np.isfinite(series).all():
        raise ValueError("Nonfinite trajectory statistic")
    np.save(confine(ROOT / period / "trajectory.npy"), series)
    print(period, series.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=PERIODS)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    prepare_path(args.period, args.device)
