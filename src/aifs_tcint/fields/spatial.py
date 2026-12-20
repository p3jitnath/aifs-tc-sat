"""Reproduce the paired AIFS field experiment.

Run the field-v1 stages first, with the original forecasts, observation products,
A-decks, episode manifests and verification data. Then use the stages below in
order. The images stage reads public NOAA files and requires h5py and urllib3.
The default workspace is outputs/field-v2. Training and evaluation need a GPU
with enough memory for the native tiles and augmented grids. Existing model and
replay directories are protected from replacement.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import confine
from . import (
    spatial_archive,
    spatial_data,
    spatial_fixes,
    spatial_history,
    spatial_observations,
    spatial_wide,
)
from .field_archive import PERIODS, ROOT, digest
from .field_verify import verify
from .spatial_archive import SPATIAL
from .spatial_replay import freeze, replay
from .spatial_risk import RISK, THRESHOLD, WEIGHT, fit_risk, replay_risk, verify_risk
from .spatial_scores import summarize
from .spatial_training import train

RECIPE = Path("configs/spatial_adapter.json")
RUN = SPATIAL / "replay" / "paired"
IMAGES = {"supplement": "abi.npz", "prior_abi": "prior-abi.npz"}


def training_options(pair: dict, arm: str) -> dict:
    """Restore the training arguments without supplying the selected epoch.

    Parameters
    ----------
    pair : dict
        Control and observed checkpoint identities and their shared settings.
    arm : str
        Control or observed member.

    Returns
    -------
    dict
        Settings to repeat model selection using only the development period.
    """
    options = dict(pair["training"])
    architecture = options.pop("architecture")
    for key in ("operators", "width", "depth", "dropout"):
        options[key] = architecture[key]
    for key in IMAGES:
        options[key] = bool(pair.get(key)) and arm == "observed"
    return dict(options, name=pair[arm]["name"], mode=arm)


def _images(pairs, workers, download):
    """Avoid re-downloading verified banks and fail on changed image sources."""
    for key, basename in IMAGES.items():
        expected = {p[key] for p in pairs if p.get(key)}
        if not expected:
            continue
        path = confine(SPATIAL / "development" / "observed" / basename)
        if download and not path.is_file():
            from .spatial_abi import prepare

            prepare(workers, prior=key == "prior_abi")
        if not path.is_file() or expected != {digest(path)}:
            raise ValueError(f"Missing or changed training images at {path}")


def _check_schedule(frozen, pairs):
    """Allow fresh weights only for the same paired training and observation plan."""
    for saved, expected in zip(frozen["pairs"], pairs, strict=True):
        for arm in ("control", "observed"):
            if training_options(saved, arm) != training_options(expected, arm):
                raise ValueError("Changed spatial training schedule")
        if any(saved.get(k) != expected.get(k) for k in IMAGES):
            raise ValueError("Changed observation archive")


def _verify_replay(directory, device):
    """Check the physical export, row identities and all reported storm statistics."""
    folder = directory / "test"
    report = json.loads((folder / "scores.json").read_text())
    if report["freeze_sha256"] != digest(directory / "freeze.json"):
        raise ValueError("Frozen recipe changed after replay")
    if report["errors_sha256"] != digest(folder / "field_errors.npz"):
        raise ValueError("Stored scores use another error archive")
    metadata = verify(device, folder)
    frame = pd.read_csv(confine(ROOT / "test" / "queries.csv", must_exist=True))
    with np.load(folder / "field_errors.npz") as errors:
        records = pd.read_csv(
            confine(SPATIAL / "test/observed/snapshots.csv"), index_col="snapshot_id"
        )
        derived = summarize(frame, errors, records)
    if any(report[k] != v for k, v in derived.items()):
        raise ValueError("Stored storm statistics differ from the exported errors")
    print(metadata)


def run(stage: str, device: str, workers: int) -> None:
    """Run a complete stage using the published settings and local archives.

    Parameters
    ----------
    stage : str
        Prepare, images, train, calibrate, test or verify.
    device : str
        PyTorch execution device.
    workers : int
        Parallel readers for local weather files and remote training images.
    """
    source = confine(RECIPE, must_exist=True)
    pairs = json.loads(source.read_text())["pairs"]
    folder = confine(RUN)
    if stage == "prepare":
        for period in PERIODS:
            spatial_archive.extract(period, workers)
            spatial_observations.prepare(period, workers)
            spatial_fixes.prepare(period)
        for period in PERIODS:
            spatial_data.aligned_history(period, device)
            spatial_history.prepare(period, device)
        spatial_wide.prepare(device)
    elif stage == "images":
        _images(pairs, workers, True)
    elif stage == "train":
        _images(pairs, workers, False)
        fit_risk(device)
        for pair in pairs:
            for arm in ("control", "observed"):
                train(device=device, **training_options(pair, arm))
    elif stage == "calibrate":
        members = [
            {arm: {"name": p[arm]["name"]} for arm in ("control", "observed")} for p in pairs
        ]
        frozen = freeze(folder, members, device)
        _check_schedule(frozen, pairs)
        replay(folder, "development", device)
        risk = json.loads(confine(RISK / "freeze.json").read_text())
        replay_risk("development", device, risk)
        verify_risk("development")
    else:
        path = folder / "freeze.json"
        _check_schedule(json.loads(path.read_text()), pairs)
        risk_path = confine(RISK / "freeze.json", must_exist=True)
        risk = json.loads(risk_path.read_text())
        published = digest(source) == digest(path) and digest(risk_path) == digest(
            confine("configs/spatial_risk.json", must_exist=True)
        )
        print("Published checkpoint set" if published else "Local refit")
        if risk["threshold"] != THRESHOLD or risk["weight"] != WEIGHT:
            raise ValueError("Changed RI probability or alert rule")
        if stage == "test":
            replay(folder, "test", device, export=True)
            replay_risk("test", device, risk)
        _verify_replay(folder, device)
        verify_risk()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("prepare", "images", "train", "calibrate", "test", "verify")
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    run(**vars(parser.parse_args()))
