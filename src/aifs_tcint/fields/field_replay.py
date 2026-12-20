"""Replay held-out revisions, export physical maps and score valid grid cells."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
import torch
from torch.nn import functional as F

from ..paths import confine
from .field_archive import ROOT, digest
from .field_data import OUTPUTS
from .field_model import FieldAdapter
from .field_training import Fields, diagnostics, normalize

UNITS = ("m s-1", "m s-1", "K", "m2 s-2", "kg kg-1") * 4 + (
    "m s-1",
    "m s-1",
    "Pa",
    "K",
    "K",
    "K",
    "kg m-2",
    "Pa s-1",
)


def load_member(path: Path, bank: Fields):
    """Recover a frozen checkpoint and apply its own training statistics.

    Parameters
    ----------
    path : pathlib.Path
        Trained checkpoint in the workspace.
    bank : Fields
        Evaluation inputs, optionally including the five-step summaries.

    Returns
    -------
    tuple
        Adaptor, normalized inputs, RI class weight and saved epoch.
    """
    saved = torch.load(
        confine(path, must_exist=True), map_location=bank.device, weights_only=True
    )
    config, stats = saved["config"], saved["stats"]
    context = normalize(bank.context, stats)
    model = FieldAdapter(
        context.shape[1],
        config["transport"],
        config.get("ordered", False),
        config.get("multiscale", False),
    )
    model.load_state_dict(saved["state"])
    model.to(bank.device, memory_format=torch.channels_last).eval()
    return model, context, config["ri_weight"], saved["epoch"]


def masked_errors(grid, truth, mask):
    """Compute cell-wise mean squared errors over the shared domain.

    Parameters
    ----------
    grid, truth : torch.Tensor
        Forecast and analysis, shape (queries, channels, y, x), in native units.
    mask : torch.Tensor
        Verification support, shape (queries, 1, y, x).

    Returns
    -------
    torch.Tensor
        Per-query and per-channel MSE. No overlap yields a missing value.
    """
    return ((grid - truth).square() * mask).sum((2, 3)) / mask.sum((2, 3))


def adjust_grid(raw, adapted, blur, coefficients):
    """Apply calibration coefficients on the original physical forecast grid.

    Parameters
    ----------
    raw, adapted, blur : torch.Tensor
        Forecast, network output and local average, shape (n, 28, 32, 32).
    coefficients : torch.Tensor
        Network and smoothing coefficients for each channel, shape (28, 2).

    Returns
    -------
    torch.Tensor
        Revised fields in native units with nonnegative moisture and dew
        point at most the contemporaneous two-meter temperature.
    """
    gain, smooth = coefficients.T[:, :, None, None]
    updated = raw + gain * (adapted - raw) + smooth * (blur - raw)
    moisture = [4, 9, 14, 19, 26]
    updated[:, moisture] = updated[:, moisture].clamp_min(0)
    updated[:, 25] = torch.minimum(updated[:, 25], updated[:, 24])
    return updated


def fit_grid(products, storm_ids):
    """Fit a regularized spatial update from 2023 overlap statistics.

    Parameters
    ----------
    products : numpy.ndarray
        Five per-query, per-channel inner products of increments and errors.
    storm_ids : array-like
        Cyclone keys for the calibration period.

    Returns
    -------
    numpy.ndarray
        Constrained gains anchored at one for the neural correction and zero
        for a three-by-three local average. Every storm has the same weight.
    """
    means = []
    for storm in np.unique(storm_ids):
        subset = products[storm_ids == storm]
        valid = np.isfinite(subset).all((1, 2))
        if valid.any():
            means.append(subset[valid].mean(0))
    aa, bb, ab, ay, by = np.mean(means, axis=0)
    penalty = 0.1 * (aa + bb) + 1e-18
    normal = np.stack([aa + penalty, ab, ab, bb + penalty], axis=1).reshape(-1, 2, 2)
    rhs = np.stack([ay + penalty, by], axis=1)
    gain = np.linalg.solve(normal, rhs[..., None])[..., 0]
    return gain.clip([0, -0.25], [1.5, 1.0])


def _netcdf(path, frame, centers):
    """Define a physical field archive with indexed revision and sample identities."""
    ds = nc.Dataset(path, "w")
    ds.title = "Storm-local AIFS forecast revisions"
    ds.createDimension("query", len(frame))
    for dim in ("y", "x"):
        ds.createDimension(dim, 32)
    for key in ("storm_id", "snapshot_id", "sample_id", "as_of_time", "valid_time"):
        ds.createVariable(key, str, ("query",))[:] = frame[key].to_numpy(dtype=object)
    for key, dim, index, units in (
        ("latitude", "y", 1, "degrees_north"),
        ("longitude", "x", 0, "degrees_east"),
    ):
        var = ds.createVariable(key, "f8", ("query", dim))
        var.units = units
        var[:] = centers[:, index, None] + 0.25 * (np.arange(32) - 15.5)
    for channel, unit in zip(OUTPUTS, UNITS, strict=True):
        var = ds.createVariable(
            channel, "f4", ("query", "y", "x"), chunksizes=(min(64, len(frame)), 32, 32)
        )
        var.units = unit
        var.coordinates = "latitude longitude"
    return ds


@torch.inference_mode()
def replay(
    period: str,
    name: str,
    members: list[str],
    device: str,
    export: bool = False,
    calibrate: bool = False,
) -> None:
    """Apply an arithmetic ensemble on all matching revisions.

    Parameters
    ----------
    period : str
        Development restricts evaluation to 2023. Test uses 2024 and 2025.
    name : str
        Run identifier for the exported scores.
    members : list of str
        Checkpoint directory names fixed before scoring.
    device : str
        Torch inference device.
    export : bool, optional
        Write all 28 corrected fields for every reissue to NetCDF.
    calibrate : bool, optional
        Estimate gains on development or apply frozen gains on test.
    """
    bank = Fields(period, device)
    bank.add_trajectory(period)
    role = "calibration" if period == "development" else "test"
    frame = bank.frame[bank.frame.storm_temporal_role == role].copy()
    rows = torch.as_tensor(frame.index.to_numpy(copy=True), device=device)
    paths = [confine(ROOT / "models" / m / "best.pt", must_exist=True) for m in members]
    hashes = [digest(path) for path in paths]
    models = [load_member(p, bank) for p in paths]
    out = confine(ROOT / "replay" / period / name)
    gains = None
    products = []
    if calibrate and period == "test":
        source = confine(ROOT / "replay" / "development" / name, must_exist=True)
        audit = json.loads((source / "audit.json").read_text())
        if dict(zip(members, hashes, strict=True)) != {
            k: v["sha256"] for k, v in audit.items()
        }:
            raise ValueError("The frozen ensemble has changed")
        gains = torch.as_tensor(
            np.load(source / "gains.npy"), device=device, dtype=torch.float32
        )
    out.mkdir(parents=True, exist_ok=False)
    coords = bank.centers[bank.sample[rows]].cpu().numpy()
    archive = _netcdf(out / "fields.nc", frame, coords) if export else None
    scores, raw_mse, blur_mse, corrected_mse, contrast = [], [], [], [], []
    try:
        for start in range(0, len(rows), 384):
            part = rows[start : start + 384]
            ids = bank.sample[part]
            fields, scalars = [], []
            for model, context, weight, _ in models:
                grid, head, _ = model(*bank.inputs(part, context))
                fields.append(grid)
                scalars.append(diagnostics(head, bank.persistence[part], weight))
            grid = torch.stack(fields).mean(0)
            raw = bank.forecast[ids, : len(OUTPUTS)]
            analysis, mask = bank.analysis[ids], bank.mask[ids]
            blur = F.avg_pool2d(
                raw, kernel_size=3, stride=1, padding=1, count_include_pad=False
            )
            if gains is not None:
                grid = adjust_grid(raw, grid, blur, gains)
            if calibrate and period == "development":
                a, b, y = grid - raw, blur - raw, analysis - raw
                products.append(
                    torch.stack(
                        [
                            ((x * z) * mask).sum((2, 3)) / mask.sum((2, 3))
                            for x, z in ((a, a), (b, b), (a, b), (a, y), (b, y))
                        ],
                        1,
                    )
                    .cpu()
                    .numpy()
                )
            if not grid.isfinite().all():
                raise ValueError("Nonfinite corrected field")
            if archive is not None:
                maps = grid.transpose(0, 1).contiguous().cpu().numpy()
                for k, channel in enumerate(OUTPUTS):
                    archive[channel][start : start + len(ids)] = maps[k]
            scores.append(torch.stack(scalars).mean(0).cpu().numpy())
            raw_mse.append(masked_errors(raw, analysis, mask).cpu().numpy())
            blur_mse.append(masked_errors(blur, analysis, mask).cpu().numpy())
            corrected_mse.append(masked_errors(grid, analysis, mask).cpu().numpy())
            contrast.append((grid - raw).std((2, 3)).cpu().numpy())
    finally:
        if archive is not None:
            archive.close()
    if products:
        gains = fit_grid(np.concatenate(products), frame.storm_id.to_numpy())
        np.save(out / "gains.npy", gains)
    frame[["wind", "pressure", "ri", "delta"]] = np.concatenate(scores)
    frame.to_csv(out / "predictions.csv", index=False)
    np.savez(
        out / "field_errors.npz",
        raw=np.concatenate(raw_mse),
        blur=np.concatenate(blur_mse),
        corrected=np.concatenate(corrected_mse),
        increment_sd=np.concatenate(contrast),
        scales=models[0][0].errors.cpu().numpy().flatten(),
        channels=OUTPUTS,
    )
    if hashes != [digest(path) for path in paths]:
        raise ValueError("Model changed during evaluation")
    audit = {
        m: {"epoch": epoch, "sha256": digest(path)}
        for m, path, (_, _, _, epoch) in zip(members, paths, models, strict=True)
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(name, len(rows), len(members), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=("development", "test"))
    parser.add_argument("name")
    parser.add_argument("members", nargs="+")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--calibrate", action="store_true")
    args = parser.parse_args()
    replay(args.period, args.name, args.members, args.device, args.export, args.calibrate)
