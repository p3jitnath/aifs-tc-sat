"""Align recent GOES water-vapour and thermal infrared imagery to a moving storm."""

import argparse
from datetime import datetime

import numpy as np
import torch

from ...paths import confine
from ..spatial.updates import align_image
from .reference import OUT
from .scenes import eligible, platform, scenes


def _crop(row, fresh, prior=False):
    """Look up the original forecast location without consulting another crop."""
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
        return None
    product = "infrared-prior" if prior else "infrared"
    path = confine(OUT / product / f"g{sat}-{hour:%Y%m%d%H}.npz")
    if not path.is_file():
        return None
    with np.load(path) as group:
        acquired = group["acquired"].item()
        if not eligible(initial, cutoff, acquired, group["created"].item()):
            return None
        planned = np.array([lon, lat])
        centre = np.round(planned / 2) * 2
        matches = np.flatnonzero((group["centers"] == centre).all(1))
        if len(matches) != 1:
            raise ValueError("Missing planned infrared crop")
        gap = (hour - datetime.fromisoformat(acquired)).total_seconds() / 21600
        offset = (centre - planned) * 4 + gap * drift
        return group["images"][matches[0]], offset


def brightness(image):
    """Scale brightness temperatures, channel differences and cloud fractions.

    Parameters
    ----------
    image : torch.Tensor
        Ten planes per scene. The first six store anomalies in units of
        half a kelvin. The remaining planes hold subpixel infrared variability,
        two cold-cloud fractions and valid coverage.

    Returns
    -------
    torch.Tensor
        Six standardised absolute channels, four local cloud indicators and
        six interband differences. Areas outside valid coverage remain zero.
    """
    a, b, c, d, e, f = (image[:, :6] / 2).unbind(1)
    spread, ice, cold, support = image[:, 6:].unbind(1)
    values = [
        a / 15,
        b / 15,
        c / 20,
        d / 30,
        e / 30,
        f / 20,
        spread / 8,
        ice,
        cold,
        support,
        (a - b) / 6,
        (b - c) / 8,
        (c - d) / 15,
        (d - e) / 3,
        (d - f) / 12,
        (a - d) / 20,
    ]
    return torch.stack(values, 1).clamp(-5, 5)


def prepare(period, scheduled=False, history=False):
    """Save initial and reissue cloud scenes on the co-moving AIFS grid.

    Parameters
    ----------
    period : str
        Development or test archive.
    scheduled : bool, optional
        Prepare the independent six-hour remaining-lead experiment.
    history : bool, optional
        Also align the preceding thermal scan for the history experiment.
    """
    _, _, issues = scenes(period, scheduled)
    folder = confine(OUT / period / "scheduled" if scheduled else OUT / period)
    folder.mkdir(exist_ok=True, parents=True)
    for fresh, key in ((False, "initial"), (True, "update"), (True, "prior")):
        if (scheduled and not fresh) or (key == "prior" and not history):
            continue
        values = torch.zeros(len(issues), 16, 32, 32)
        ids, images, offsets = [], [], []
        for i, row in enumerate(issues.itertuples()):
            crop = _crop(row, fresh, key == "prior")
            if crop is not None:
                ids.append(i)
                images.append(crop[0])
                offsets.append(crop[1])
        if ids:
            images = torch.tensor(np.stack(images)).float()
            offsets = torch.tensor(np.stack(offsets))
            values[ids] = brightness(align_image(images, offsets))
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite infrared input")
        np.save(folder / f"abi-{key}.npy", values.half().numpy())
        print(period, key, "available", len(ids), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=["development", "test"])
    parser.add_argument("--scheduled", action="store_true")
    parser.add_argument("--history", action="store_true")
    args = parser.parse_args()
    prepare(args.period, args.scheduled, args.history)
