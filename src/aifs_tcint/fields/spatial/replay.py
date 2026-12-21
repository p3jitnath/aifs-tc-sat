"""Replay frozen spatial corrections at the original observation and verification times."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ...paths import confine
from ..field_archive import ROOT, digest
from ..field_data import OUTPUTS
from ..field_replay import _netcdf, masked_errors
from .archive import SPATIAL
from .batches import IssuedForecasts
from .calibration import TERMS, basis, calibrate, moments
from .inputs import ForecastTiles, Verification
from .model import ARCHITECTURES
from .scores import summarize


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
    model = ARCHITECTURES[config["network"]](**config["architecture"])
    model.load_state_dict(saved["state"])
    model.to(device, memory_format=torch.channels_last).eval()
    audit = dict(name=name, epoch=saved["epoch"], sha256=checksum)
    return model, saved["stats"], config, audit


def matched_config(control: dict, observed: dict) -> dict:
    """Require the same architecture, seed, optimizer and schedule in both arms.

    Parameters
    ----------
    control, observed : dict
        Checkpoint settings. The observation source is specific to the second arm.

    Returns
    -------
    dict
        Shared training recipe.
    """
    if (
        control["mode"] != "control"
        or observed["mode"] != "observed"
        or control.get("supplement")
        or control.get("prior_abi")
        or control.get("evolution")
    ):
        raise ValueError("Expected an unobserved control and an observed reissue")
    skip = {"name", "mode", "supplement", "prior_abi", "evolution"}
    left, right = (
        {k: v for k, v in config.items() if k not in skip} for config in (control, observed)
    )
    if left != right:
        raise ValueError("Unmatched training conditions")
    return left


def _same_scales(reference, other):
    """Check that normalization uses the same fitting data throughout the ensemble."""
    for name in ("context", "grid", "scales"):
        torch.testing.assert_close(reference[name], other[name], rtol=0, atol=0)


class PairedEnsemble:
    """Run equally weighted pairs of AIFS-only and observation-conditioned models.

    Parameters
    ----------
    period : str
        Development or test archive.
    pairs : list of dict
        Control and observed checkpoint names and, on test, their frozen digests.
    device : str
        Torch device used for prediction.
    """

    def __init__(self, period: str, pairs: list[dict], device: str):
        """Verify model identities before constructing any test features."""
        self.models = {"control": [], "observed": []}
        self.audit = []
        stats = None
        families = None
        for pair in pairs:
            configs = {}
            record = {}
            for arm in self.models:
                entry = pair[arm]
                if period == "test" and not entry.get("sha256"):
                    raise ValueError("Test replay requires frozen checkpoint digests")
                model, normal, cfg, identity = load_member(
                    entry["name"], device, entry.get("sha256")
                )
                if stats is None:
                    stats = normal
                    families = tuple(cfg["families"])
                else:
                    _same_scales(stats, normal)
                if tuple(cfg["families"]) != families or not cfg["architecture"]["operators"]:
                    raise ValueError("All members must use the same operator and feature set")
                configs[arm] = cfg
                record[arm] = identity
                self.models[arm].append((model, 4 if cfg["rotate"] else 1))
            record["training"] = matched_config(configs["control"], configs["observed"])
            record["supplement"] = configs["observed"].get("supplement")
            record["prior_abi"] = configs["observed"].get("prior_abi")
            record["evolution"] = configs["observed"].get("evolution", False)
            self.audit.append(record)
        if not self.audit:
            raise ValueError("No models specified")
        for arm in self.models:
            if len({r[arm]["name"] for r in self.audit}) != len(self.audit):
                raise ValueError("Duplicate ensemble member")
        tiles = ForecastTiles(period, device, stats)
        evolution = self.audit[0]["evolution"]
        if any(r["evolution"] != evolution for r in self.audit):
            raise ValueError("Cannot mix different representations of earlier imagery")
        self.bank = IssuedForecasts(
            tiles, period, families, True, observed=True, evolution=evolution
        )
        self.tiles = tiles
        role = "calibration" if period == "development" else "test"
        self.frame = tiles.queries[tiles.queries.storm_temporal_role.eq(role)]
        self.rows = tiles._tensor(self.frame.index.to_numpy(copy=True))
        self.labels = Verification(tiles)
        self.core = core_mask(tiles.centers, device)
        self.control = None

    def _mean(self, rows, arm):
        """Average independent seeds and rotate each prediction back to true north."""
        total = 0.0
        for model, n in self.models[arm]:
            value = sum(self.bank.forward(model, rows, arm, k) for k in range(n)) / n
            total = total + value
        return total / len(self.models[arm])

    def terms(self, rows: torch.Tensor, arm: str, prediction: torch.Tensor) -> torch.Tensor:
        """Return the same forecast differences and the eligible sensor term for each arm.

        Parameters
        ----------
        rows : torch.Tensor
            Original issue indices, including any repeated forecasts.
        arm : str
            Control or observed correction.
        prediction : torch.Tensor
            Spatial residual averaged over the selected networks.

        Returns
        -------
        torch.Tensor
            Uncalibrated terms for the selected issues.
        """
        indices = self.bank.sample[rows]
        history = tuple(
            self.bank.history[k][indices].float() for k in ("background", "lagged", "prior1")
        )
        cold_cloud = None
        if arm == "observed":
            obs = self.bank.observations
            cold_cloud = obs.satellite[obs.index[rows], 5:6]
        return basis(
            prediction,
            self.bank.stencils[indices],
            self.tiles.steps[indices],
            history,
            cold_cloud,
        )

    def increments(self, rows):
        """Evaluate every requested reissue while caching the static control.

        Parameters
        ----------
        rows : torch.Tensor
            Indices in the source reissue table.

        Returns
        -------
        dict
            Paired forecast changes in the same units and query order.
        """
        if self.control is None:
            ids = torch.unique(self.bank.sample[self.rows])
            first = self.bank.select(ids, 0.0)
            self.control = torch.zeros_like(self.tiles.raw)
            for block in first.split(192):
                self.control[self.bank.sample[block]] = self._mean(block, "control")
        return {
            "control": self.control[self.bank.sample[rows]],
            "observed": self._mean(rows, "observed"),
        }


def _store(path, record):
    """Publish complete numerical results atomically and disallow missing numbers."""
    pending = path.with_suffix(".pending.json")
    pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


@torch.inference_mode()
def freeze(folder: Path, pairs: list[dict], device: str) -> dict:
    """Fit the two postprocessors on every available 2023 verification pair.

    Parameters
    ----------
    folder : pathlib.Path
        Experiment-specific output directory.
    pairs : list of dict
        Selected model pairs.
    device : str
        Torch device for full calibration inference.

    Returns
    -------
    dict
        Pinned model identities, fitted gains and calibration diagnostics.
    """
    folder = confine(folder)
    folder.mkdir(exist_ok=False, parents=True)
    run = PairedEnsemble("development", pairs, device)
    codes, keys = pd.factorize(run.frame.storm_id, sort=True)
    ids = run.bank.sample[run.rows]
    keep = run.labels.mask[ids].any((1, 2, 3))
    rows = run.rows[keep]
    storms = codes[keep.cpu().numpy()]
    counts = np.bincount(storms, minlength=len(keys))
    width = len(TERMS) + 1
    matrices = {arm: np.zeros((len(keys), 28, width, width)) for arm in run.models}
    start = time.monotonic()
    for i, batch in enumerate(rows.split(192)):
        idx = run.bank.sample[batch]
        group = storms[i * 192 : (i + 1) * 192]
        for arm, pred in run.increments(batch).items():
            terms = run.terms(batch, arm, pred)
            gram = moments(terms, run.labels.target[idx], run.labels.mask[idx])
            np.add.at(matrices[arm], group, gram.cpu().numpy())
        if i % 50 == 0:
            print(
                "calibration",
                i * 192,
                len(rows),
                round(time.monotonic() - start, 1),
                flush=True,
            )
    fits = {}
    for arm, values in matrices.items():
        verified = counts > 0
        grams = values[verified] / counts[verified, None, None, None]
        gains, report = calibrate(grams)
        fits[arm] = dict(coefficients=gains.tolist(), diagnostic=report)
        print(arm, report, flush=True)
    record = dict(
        pairs=run.audit,
        calibration=fits,
        terms=TERMS,
        queries=len(rows),
        raw=run.labels.reference.mean().item(),
        scales=run.tiles.scales.flatten().tolist(),
        channels=OUTPUTS,
    )
    _store(folder / "freeze.json", record)
    return record


def physical_grid(raw, increment, scales):
    """Add signed increments and enforce moisture constraints in physical units.

    Parameters
    ----------
    raw : torch.Tensor
        Original AIFS fields.
    increment, scales : torch.Tensor
        Normalized error corrections and per-variable training RMS errors.

    Returns
    -------
    torch.Tensor
        Fields with nonnegative moisture and dew point at most temperature.
    """
    values = raw + increment * scales
    moisture = [4, 9, 14, 19, 26]
    # Keep the pre-projection values available to the training gradient.
    projected = values.clone()
    projected[:, moisture] = values[:, moisture].clamp_min(0)
    projected[:, 25] = torch.minimum(values[:, 25], values[:, 24])
    return projected


@torch.inference_mode()
def replay(folder: Path, period: str, device: str, export: bool = False) -> dict:
    """Evaluate every reissue after restoring the frozen pair selection.

    Parameters
    ----------
    folder : pathlib.Path
        Experiment directory with the frozen coefficients and checkpoint digests.
    period : str
        Development replays 2023. Test replays the 2024–25 holdout.
    device : str
        Inference device.
    export : bool, optional
        Store the final observation-conditioned physical grids in NetCDF.

    Returns
    -------
    dict
        Verified storm-weighted scores and their paired intervals.
    """
    folder = confine(folder, must_exist=True)
    path = folder / "freeze.json"
    frozen = json.loads(path.read_text())
    run = PairedEnsemble(period, frozen["pairs"], device)
    if tuple(frozen["terms"]) != TERMS:
        raise ValueError("Calibration terms changed")
    if run.audit != frozen["pairs"] or tuple(frozen["channels"]) != OUTPUTS:
        raise ValueError("Model identities or output variables changed")
    scales = run.tiles.scales
    np.testing.assert_array_equal(scales.flatten().cpu().numpy(), frozen["scales"])
    coef = {
        key: torch.tensor(info["coefficients"], device=device, dtype=torch.float32)
        for key, info in frozen["calibration"].items()
    }
    out = folder / period
    out.mkdir(exist_ok=False)
    coords = run.tiles.centers[run.tiles.mapping[run.frame.index]]
    frame = run.frame.reset_index(drop=True)
    archive = _netcdf(out / "fields.nc", frame, coords) if export else None
    records = {}
    start = time.monotonic()
    try:
        for i, batch in enumerate(run.rows.split(192)):
            idx = run.bank.sample[batch]
            raw = run.tiles.raw[idx]
            grids = {"raw": raw}
            for arm, pred in run.increments(batch).items():
                terms = run.terms(batch, arm, pred)
                correction = (terms * coef[arm][None, :, :, None, None]).sum(2)
                key = "control" if arm == "control" else "corrected"
                grids[key] = physical_grid(raw, correction, scales)
            truth, mask = run.labels.truth[idx], run.labels.mask[idx]
            for key, values in grids.items():
                for prefix, area in (("", mask), ("core_", mask & run.core[idx])):
                    errors = masked_errors(values, truth, area)
                    records.setdefault(prefix + key, []).append(errors.cpu().numpy())
            updated = grids["corrected"]
            deviation = (updated - raw).std((2, 3))
            records.setdefault("increment_sd", []).append(deviation.cpu().numpy())
            if archive is not None:
                array = updated.cpu().numpy()
                for j, channel in enumerate(OUTPUTS):
                    archive[channel][i * 192 : i * 192 + len(batch)] = array[:, j]
            if i % 50 == 0:
                print(
                    period, i * 192, len(frame), round(time.monotonic() - start, 1), flush=True
                )
    finally:
        if archive is not None:
            archive.close()
    arrays = {k: np.concatenate(parts) for k, parts in records.items()}
    arrays.update(
        channels=OUTPUTS,
        scales=scales.flatten().cpu().numpy(),
        sample_id=frame.sample_id.to_numpy(dtype=str),
        snapshot_id=frame.snapshot_id.to_numpy(dtype=str),
    )
    with np.load(confine(ROOT / "replay" / period / "maps/field_errors.npz")) as original:
        np.testing.assert_array_equal(arrays["scales"], original["scales"])
        np.testing.assert_allclose(arrays["raw"], original["raw"], rtol=2.0e-5, atol=1.0e-18)
    np.savez(out / "field_errors.npz", **arrays)
    observations = pd.read_csv(
        run.tiles.path / "observed/snapshots.csv", index_col="snapshot_id"
    )
    report = summarize(frame, arrays, observations)
    report["freeze_sha256"] = digest(path)
    report["errors_sha256"] = digest(out / "field_errors.npz")
    _store(out / "scores.json", report)
    print(report["full_grid"]["all"], flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "development", "test"))
    parser.add_argument("name")
    parser.add_argument("--pair", action="append", nargs=2, metavar=("CONTROL", "OBSERVED"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    folder = SPATIAL / "replay" / args.name
    if args.action == "freeze":
        if not args.pair:
            parser.error("Specify paired control and observed checkpoints")
        pairs = [{"control": {"name": a}, "observed": {"name": b}} for a, b in args.pair]
        freeze(folder, pairs, args.device)
    else:
        replay(folder, args.action, args.device, args.export)
