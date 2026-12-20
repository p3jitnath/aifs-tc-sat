"""Explore a local adjustment for peak 10 m winds after the frozen field study.

The primary maps and scores are never overwritten. This experiment addresses
smoothing discovered during retrospective evaluation. Any results on the same
2024–25 seasons are exploratory and require confirmation on new storms.
"""

import argparse
import json

import netCDF4 as nc
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from ...paths import confine
from ..field_archive import ROOT, digest
from ..field_scores import compare
from .archive import SPATIAL
from .replay import PairedEnsemble, physical_grid
from .risk import _predictors

DIRECTORY = SPATIAL / "peak-wind"
PRIMARY = SPATIAL / "replay" / "paired"
TREE = dict(
    loss="squared_error",
    learning_rate=0.08,
    max_iter=80,
    max_leaf_nodes=9,
    l2_regularization=3.0,
    early_stopping=False,
    random_state=42,
)


def restore_peak(winds: torch.Tensor, estimate: torch.Tensor) -> torch.Tensor:
    """Raise a smoothed maximum locally while keeping the wind direction fixed.

    Parameters
    ----------
    winds : torch.Tensor
        Corrected eastward and northward winds in m/s, shaped (batch, 2, y, x).
    estimate : torch.Tensor
        One estimated maximum speed in m/s per forecast.

    Returns
    -------
    torch.Tensor
        Updated vector field. A Gaussian of one grid cell standard deviation
        spreads the missing speed around the forecast maximum. Speeds already
        above the estimate are unchanged. Calm cells stay calm.
    """
    speed = winds.square().sum(1).sqrt()
    height, width = speed.shape[-2:]
    maximum, index = speed.flatten(1).max(1)
    dx = torch.arange(width, device=winds.device) - index[:, None, None] % width
    dy = torch.arange(height, device=winds.device)[:, None] - index[:, None, None] // width
    bump = torch.exp(-0.5 * (dx.square() + dy.square()))
    difference = (estimate - maximum).clamp_min(0)[:, None, None]
    return winds * (1 + bump * difference / speed.clamp_min(1.0))[:, None]


def _features(period):
    """Append the AIFS wind distribution to the same causal inputs as the RI model."""
    queries, groups = _predictors(period)
    raw = np.load(confine(ROOT / period / "forecast.npy"), mmap_mode="r")
    speed = np.hypot(raw[:, 20], raw[:, 21])
    ranked = np.sort(speed.reshape(len(speed), -1))[:, ::-1]
    chosen = ranked[:, [0, 2, 7, 15, 31, 63, 127, 255, 511]]
    return queries, _paired_features(chosen[queries.sample_index], groups)


def _paired_features(speed, groups):
    """Withhold both operational fixes and cloud profiles from the control tree."""
    dynamics, fixes, clouds = groups
    control = np.column_stack([speed, dynamics])
    return {"control": control, "observed": np.column_stack([control, fixes, clouds])}


def _fit(queries, features):
    """Fit the peak residual on 2016–22 and give each base forecast equal weight."""
    folder = confine(ROOT / "development")
    with np.load(folder / "verification.npz") as archive:
        mask = archive["mask"][:, 0]
    ids = queries.sample_index.to_numpy()
    fit = queries.storm_temporal_role.eq("fit").to_numpy() & mask[ids].any((1, 2))
    samples = ids[fit]
    if set(queries.storm_id[fit]).intersection(
        queries.storm_id[~queries.storm_temporal_role.eq("fit")]
    ):
        raise ValueError("Calibration storms leaked into fitting")
    unique, index, count = np.unique(samples, return_inverse=True, return_counts=True)
    analysis = np.load(folder / "analysis.npy", mmap_mode="r")[unique, 20:22]
    speed = np.hypot(analysis[:, 0], analysis[:, 1])
    target = np.where(mask[unique], speed, -np.inf).max((1, 2))[index] - features[fit, 0]
    weights = 1 / count[index]
    model = HistGradientBoostingRegressor(**TREE)
    model.fit(features[fit], target, sample_weight=weights / weights.mean())
    return model


def _wind_target(model, features):
    """Limit the tree correction to five metres per second in either direction."""
    return (features[:, 0] + model.predict(features).clip(-5, 5)).astype(np.float32)


@torch.inference_mode()
def _paired_winds(recipe, period, frame, directory, device):
    """Restore the static AIFS control once per sample and match each observed issue."""
    run = PairedEnsemble(period, recipe["pairs"], device)
    if run.audit != recipe["pairs"]:
        raise ValueError("Unexpected model identities")
    for key in ("snapshot_id", "sample_id"):
        np.testing.assert_array_equal(frame[key], run.frame[key])

    def reconstruct(arm, selected):
        """Preserve original inference order and precision for the archived MSE check."""
        weight = torch.tensor(recipe["calibration"][arm]["coefficients"], device=device)
        output = []
        for rows in selected.split(192):
            idx = run.bank.sample[rows]
            delta = run._mean(rows, arm)
            terms = run.terms(rows, arm, delta)
            updated = physical_grid(
                run.tiles.raw[idx],
                (terms * weight[None, :, :, None, None]).sum(2),
                run.tiles.scales,
            )
            output.append(updated[:, 20:22].cpu().numpy())
        return np.concatenate(output)

    ids, inverse = torch.unique(run.bank.sample[run.rows], return_inverse=True)
    control = reconstruct("control", run.bank.select(ids, 0.0))[inverse.cpu().numpy()]
    if period == "test":
        return control, _test_winds(frame, directory)
    return control, reconstruct("observed", run.rows)


def _test_winds(frame, directory):
    """Read both horizontal components from the verified primary forecast."""
    path = directory / "fields.nc"
    meta = json.loads((directory / "verification.json").read_text())
    if digest(path) != meta["netcdf_sha256"]:
        raise ValueError("Primary maps changed after verification")
    with nc.Dataset(path) as archive:
        for key in ("snapshot_id", "sample_id"):
            np.testing.assert_array_equal(archive[key][:], frame[key])
        return np.stack([np.asarray(archive[k][:]) for k in ("10u", "10v")], 1)


def _measure(winds, target, valid):
    """Return peak absolute error and vector MSE over the same analysis cells."""

    def peak(x):
        """Limit the maximum to common valid pixels at scoring time."""
        speed = x.square().sum(1).sqrt()
        return speed.masked_fill(~valid, -torch.inf).amax((1, 2))

    error = (winds - target).square().masked_fill(~valid[:, None], torch.nan)
    components = error.nanmean((2, 3))
    mae = (peak(winds) - peak(target)).abs()
    return torch.column_stack((mae, components))


def _evaluate(frame, primary, update, control, control_peak, period, device):
    """Rescore the saved wind differences with all other fields unchanged."""
    base = confine(ROOT / period)
    with np.load(base / "verification.npz") as verification:
        mask = verification["mask"][:, 0]
    truth = np.load(base / "analysis.npy", mmap_mode="r")[:, 20:22]
    raw = np.load(base / "forecast.npy", mmap_mode="r")[:, 20:22]
    sources = {
        "raw": "raw",
        "primary": "corrected",
        "adjusted": "corrected",
        "original_control": "control",
        "control": "control",
    }
    errors = {key: [] for key in sources}
    for start in range(0, len(frame), 512):
        sl = slice(start, start + 512)
        ids = frame.sample_index.iloc[sl].to_numpy()
        target = torch.tensor(truth[ids], device=device, dtype=torch.float64)
        valid = torch.tensor(mask[ids], device=device)
        base_control = torch.as_tensor(control[sl], device=device)
        target_peak = torch.as_tensor(control_peak[sl], device=device)
        grids = {
            "raw": raw[ids],
            "primary": primary[sl],
            "adjusted": primary[sl] + update[sl],
            "original_control": base_control,
            "control": restore_peak(base_control, target_peak),
        }
        for name, values in grids.items():
            grid = torch.as_tensor(values, device=device, dtype=torch.float64)
            errors[name].append(_measure(grid, target, valid).cpu().numpy())
    means = {}
    with np.load(confine(PRIMARY / period / "field_errors.npz")) as saved:
        for k in ("sample_id", "snapshot_id"):
            np.testing.assert_array_equal(saved[k], frame[k])
        for name, blocks in errors.items():
            peak, u, v = np.concatenate(blocks).T
            archive = saved[sources[name]].astype(float)
            if name in ("raw", "primary", "original_control"):
                np.testing.assert_allclose(
                    archive[:, 20:22], np.column_stack([u, v]), rtol=2e-5
                )
            if name == "original_control":
                continue
            archive[:, 20] = u
            archive[:, 21] = v
            scaled = archive / saved["scales"].astype(float) ** 2
            records = pd.DataFrame(
                dict(
                    peak_ms=peak,
                    vector_ms=u + v,
                    grid_mse=scaled.mean(1),
                    surface_mse=scaled[:, 20:23].mean(1),
                )
            )
            subset = records.where(frame.ri_label.eq(1)).add_prefix("ri_")
            means[name] = pd.concat([records, subset], axis=1).groupby(frame.storm_id).mean()
    return {
        f"adjusted_vs_{k}": compare(means["adjusted"], means[k], ("vector_ms", "ri_vector_ms"))
        for k in ("raw", "primary", "control")
    }


@torch.inference_mode()
def run(exploratory: bool = False, device: str = "cuda") -> None:
    """Fit on 2016–22, then export and verify the optional wind updates.

    Parameters
    ----------
    exploratory : bool, optional
        Also apply the development choice to the previously inspected 2024–25
        archive. This retrospective diagnostic requires independent validation.
    device : str, optional
        Torch device for field replay and per-pixel verification.

    Notes
    -----
    Join each wind_updates.npz row by both snapshot_id and sample_id, and
    add du and dv (m/s) to the corresponding primary 10u and 10v fields.
    The verification mask and RI outcomes never enter the adjustment.
    The paired control uses only AIFS inputs in both the spatial network
    and the peak regressor. The tree settings and local wind rule are shared.
    """
    source = confine(PRIMARY / "freeze.json", must_exist=True)
    recipe = json.loads(source.read_text())
    development, features = _features("development")
    models = {arm: _fit(development, values) for arm, values in features.items()}
    print("Both peak models fitted", flush=True)
    for period in ("development", "test") if exploratory else ("development",):
        directory = confine(PRIMARY / period, must_exist=True)
        original = json.loads((directory / "scores.json").read_text())
        if original["freeze_sha256"] != digest(source) or original["errors_sha256"] != digest(
            directory / "field_errors.npz"
        ):
            raise ValueError("Changed primary forecast archive")
        if period == "development":
            selected = development.storm_temporal_role.eq("calibration")
            frame = development[selected].reset_index(drop=True)
            values = {arm: x[selected] for arm, x in features.items()}
        else:
            frame, values = _features("test")
            if not frame.storm_temporal_role.eq("test").all():
                raise ValueError("Unexpected temporal split")
        peak = _wind_target(models["observed"], values["observed"])
        control_peak = _wind_target(models["control"], values["control"])
        control, primary = _paired_winds(recipe, period, frame, directory, device)
        increments = []
        for start in range(0, len(frame), 512):
            sl = slice(start, start + 512)
            field = torch.as_tensor(primary[sl], device=device)
            revised = restore_peak(field, torch.as_tensor(peak[sl], device=device))
            increments.append((revised - field).cpu().numpy())
        update = np.concatenate(increments)
        folder = confine(DIRECTORY / period)
        folder.mkdir(parents=True, exist_ok=False)
        path = folder / "wind_updates.npz"
        np.savez_compressed(
            path,
            du=update[:, 0],
            dv=update[:, 1],
            peak_ms=peak,
            snapshot_id=frame.snapshot_id.to_numpy(dtype=str),
            sample_id=frame.sample_id.to_numpy(dtype=str),
        )
        with np.load(path) as saved:
            for k in ("sample_id", "snapshot_id"):
                np.testing.assert_array_equal(saved[k], frame[k])
            recovered = np.stack([saved["du"], saved["dv"]], 1)
            np.testing.assert_array_equal(update, recovered)
        metrics = _evaluate(frame, primary, recovered, control, control_peak, period, device)
        report = dict(
            period=period,
            exploratory=True,
            training="2016–2022",
            settings=TREE,
            primary_scores_sha256=digest(directory / "scores.json"),
            updates_sha256=digest(path),
            queries=len(frame),
            **metrics,
        )
        (folder / "scores.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )
        print(period, report["adjusted_vs_raw"]["ri_peak_ms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--exploratory", action="store_true", help="Also inspect prior test seasons"
    )
    parser.add_argument("--device", default="cuda")
    run(**vars(parser.parse_args()))
