"""Replay frozen spatial corrections at the original observation and verification times."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..paths import confine
from .field_archive import digest
from .spatial_archive import SPATIAL
from .spatial_model import ARCHITECTURES


def core_mask(centers: np.ndarray, device: str, radius: float = 150.0) -> torch.Tensor:
    """Locate grid points within a great-circle distance of the raw AIFS center.

    Parameters
    ----------
    centers : numpy.ndarray
        Longitude and latitude of each forecast crop, in degrees.
    device : str
        Evaluation device.
    radius : float, optional
        Maximum distance in kilometres.

    Returns
    -------
    torch.Tensor
        Forecast-only disk, independent of analysis or operational location.
    """
    lat = torch.as_tensor(centers[:, 1], device=device, dtype=torch.float64).deg2rad()[
        :, None, None
    ]
    axis = ((torch.arange(32, device=device, dtype=torch.float64) - 15.5) * 0.25).deg2rad()
    dy = axis[None, :, None]
    dx = axis[None, None, :]
    a = (dy / 2).sin().square() + lat.cos() * (lat + dy).cos() * (dx / 2).sin().square()
    return (2 * 6371.0088 * a.sqrt().asin() <= radius)[:, None]


def load_member(name: str, device: str, expected: str | None = None) -> tuple:
    """Restore a spatial checkpoint and optionally enforce a frozen file digest.

    Parameters
    ----------
    name : str
        Experiment identifier.
    device : str
        Torch inference device.
    expected : str, optional
        SHA-256 digest recorded before test inference.

    Returns
    -------
    tuple
        Network, input statistics, settings and checkpoint identity.
    """
    if Path(name).name != name:
        raise ValueError("Invalid member name")
    path = confine(SPATIAL / "models" / name / "best.pt", must_exist=True)
    checksum = digest(path)
    if expected is not None and checksum != expected:
        raise ValueError("Frozen spatial checkpoint changed")
    saved = torch.load(path, map_location=device, weights_only=True)
    config = saved["config"]
    if config["name"] != name:
        raise ValueError("Checkpoint name mismatch")
    model = ARCHITECTURES[config.get("network", "multiscale")](**config["architecture"])
    model.load_state_dict(saved["state"])
    model.to(device, memory_format=torch.channels_last).eval()
    audit = dict(name=name, epoch=saved["epoch"], sha256=checksum)
    return model, saved["stats"], config, audit
