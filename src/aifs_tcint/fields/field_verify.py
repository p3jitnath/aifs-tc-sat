"""Independently verify the exported maps against the matched analysis archive."""

import argparse
import json
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
import torch

from ..paths import confine
from .field_archive import ROOT, digest
from .field_data import OUTPUTS
from .field_scores import compare


def _disk(centers: np.ndarray) -> np.ndarray:
    """Locate the 150 km disk independently via the spherical law of cosines."""
    offset = np.deg2rad(0.25 * (np.arange(32) - 15.5))
    origin = np.deg2rad(centers[:, 1])[:, None, None]
    lat = origin + offset[None, :, None]
    cosine = np.sin(origin) * np.sin(lat) + np.cos(origin) * np.cos(lat) * np.cos(offset)
    return (cosine >= np.cos(150 / 6371.0088))[:, None]


def extrema(fields: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Measure peak 10 m wind speed and minimum pressure on common cells.

    Parameters
    ----------
    fields : torch.Tensor
        Eastward and northward winds in m/s and sea-level pressure in Pa,
        with shape (forecast, 3, y, x).
    mask : torch.Tensor
        Available analysis pixels, shape (forecast, 1, y, x).

    Returns
    -------
    torch.Tensor
        Maximum speed in m/s and minimum pressure in hPa. Unmatched maps
        return NaN for both quantities.
    """
    u, v, pressure = fields.double().unbind(1)
    valid = mask[:, 0]
    peak = torch.hypot(u, v).masked_fill(~valid, -torch.inf).amax((1, 2))
    low = pressure.masked_fill(~valid, torch.inf).amin((1, 2)) / 100
    values = torch.stack([peak, low], 1)
    return values.masked_fill(~valid.any((1, 2))[:, None], torch.nan)


def _extreme_errors(frame, differences):
    """Distinguish errors in within-map extrema from scalar intensity errors."""
    errors = pd.DataFrame(differences, columns=["wind_ms", "pressure_hpa"]).abs()
    during_ri = errors.where(frame.ri_label.eq(1)).add_prefix("ri_")
    return pd.concat([errors, during_ri], axis=1).groupby(frame.storm_id).mean()


def verify(device: str, spatial: Path | None = None) -> dict:
    """Read every delivered NetCDF cell and recompute spatial error statistics.

    Parameters
    ----------
    device : str
        Torch device for independent double-precision verification.
    spatial : pathlib.Path, optional
        Test export of the paired spatial experiment. Also check the cyclone core.

    Returns
    -------
    dict
        File identities, numbers of matched maps and maximum discrepancies.

    Raises
    ------
    AssertionError
        If grid locations, reissue keys or scores differ from the saved replay.
    """
    directory = confine(spatial or ROOT / "replay/test/maps", must_exist=True)
    data = confine(ROOT / "test", must_exist=True)
    if spatial is None:
        scores = confine(ROOT / "scores", must_exist=True)
        queries = scores / "forecasts.csv"
    else:
        scores = directory
        queries = data / "queries.csv"
    path = directory / "fields.nc"
    frame = pd.read_csv(queries)
    differences = []
    core = []
    extreme_changes = []
    spread = []
    truth = torch.as_tensor(np.load(data / "analysis.npy"), device=device)
    raw = torch.as_tensor(np.load(data / "forecast.npy"), device=device)
    with np.load(data / "verification.npz") as verification:
        mask = torch.as_tensor(verification["mask"], device=device)
    with np.load(data / "predictors.npz") as predictors:
        centers = predictors["centers"][frame.sample_index]
    if spatial is not None:
        reference = extrema(truth[:, 20:23], mask)
        forecast = extrema(raw[:, 20:23], mask) - reference
    with nc.Dataset(path) as archive:
        archive.set_auto_mask(False)
        for key in ("snapshot_id", "sample_id", "storm_id", "valid_time", "as_of_time"):
            np.testing.assert_array_equal(archive[key][:], frame[key].to_numpy())
        for name, column in (("latitude", 1), ("longitude", 0)):
            expected = centers[:, column, None] + 0.25 * (np.arange(32) - 15.5)
            np.testing.assert_allclose(archive[name][:], expected, atol=2e-5, rtol=0)
        for start in range(0, len(frame), 512):
            section = slice(start, start + 512)
            ids = torch.as_tensor(
                frame.sample_index.to_numpy(copy=True)[section], device=device
            )
            fields = np.stack([archive[name][section] for name in OUTPUTS], 1)
            if not np.isfinite(fields).all():
                raise ValueError("Nonfinite exported fields")
            grids = torch.as_tensor(fields, device=device)
            if (grids[:, [4, 9, 14, 19, 26]] < 0).any() or (grids[:, 25] > grids[:, 24]).any():
                raise ValueError("Invalid moisture in exported fields")
            residual = (grids.double() - truth[ids]).masked_fill(~mask[ids], float("nan"))
            error = residual.square()
            differences.append(error.nanmean((2, 3)).cpu().numpy())
            if spatial is not None:
                area = torch.as_tensor(_disk(centers[section]), device=device)
                inner = error.masked_fill(~area, float("nan"))
                core.append(inner.nanmean((2, 3)).cpu().numpy())
                revised = extrema(grids[:, 20:23], mask[ids])
                extreme_changes.append((revised - reference[ids]).cpu().numpy())
            spread.append((grids - raw[ids, : len(OUTPUTS)]).std((2, 3)).cpu().numpy())
    with np.load(directory / "field_errors.npz") as stored:
        estimate = np.concatenate(differences)
        expected = stored["corrected"]
        np.testing.assert_allclose(estimate, expected, rtol=2e-5, atol=1e-18, equal_nan=True)
        variation = np.concatenate(spread)
        np.testing.assert_allclose(variation, stored["increment_sd"], rtol=1e-5)
        if spatial is not None:
            np.testing.assert_array_equal(stored["channels"], OUTPUTS)
            for key in ("sample_id", "snapshot_id"):
                np.testing.assert_array_equal(stored[key], frame[key].to_numpy())
            estimated_core = np.concatenate(core)
            expected_core = stored["core_corrected"]
            np.testing.assert_allclose(
                estimated_core, expected_core, rtol=2e-5, atol=1e-18, equal_nan=True
            )
    record = dict(
        queries=len(frame),
        fields=len(OUTPUTS),
        map_count=len(frame) * len(OUTPUTS),
        netcdf_sha256=digest(path),
        forecasts_sha256=digest(queries),
        max_relative_error=float(
            np.nanmax(abs(estimate - expected) / np.maximum(expected, 1e-18))
        ),
    )
    if spatial is not None:
        raw_changes = forecast.cpu().numpy()[frame.sample_index]
        record.update(
            extrema_mae=compare(
                _extreme_errors(frame, np.concatenate(extreme_changes)),
                _extreme_errors(frame, raw_changes),
            ),
            max_core_relative_error=float(
                np.nanmax(
                    abs(estimated_core - expected_core) / np.maximum(expected_core, 1e-18)
                )
            ),
            spatially_varying_maps=int((variation > 0).sum()),
            errors_sha256=digest(directory / "field_errors.npz"),
        )
    (scores / "verification.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n"
    )
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--spatial", type=Path, help="Test directory with fields.nc")
    print(verify(**vars(parser.parse_args())))
