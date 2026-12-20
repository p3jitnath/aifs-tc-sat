"""Independently verify the exported maps against the matched analysis archive."""

import argparse
import json

import netCDF4 as nc
import numpy as np
import pandas as pd
import torch

from ..paths import confine
from .field_archive import ROOT, digest
from .field_data import OUTPUTS


def verify(device: str) -> dict:
    """Read every delivered NetCDF cell and recompute spatial error statistics.

    Parameters
    ----------
    device : str
        Torch device for independent double-precision verification.

    Returns
    -------
    dict
        File identities, numbers of matched maps and maximum discrepancies.

    Raises
    ------
    AssertionError
        If grid locations, reissue keys or scores differ from the saved replay.
    """
    directory = confine(ROOT / "replay/test/maps", must_exist=True)
    data = confine(ROOT / "test", must_exist=True)
    scores = confine(ROOT / "scores", must_exist=True)
    path = directory / "fields.nc"
    frame = pd.read_csv(scores / "forecasts.csv")
    differences = []
    spread = []
    truth = torch.as_tensor(np.load(data / "analysis.npy"), device=device)
    raw = torch.as_tensor(np.load(data / "forecast.npy"), device=device)
    with np.load(data / "verification.npz") as verification:
        mask = torch.as_tensor(verification["mask"], device=device)
    with np.load(data / "predictors.npz") as predictors:
        centers = predictors["centers"][frame.sample_index]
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
            differences.append(residual.square().nanmean((2, 3)).cpu().numpy())
            spread.append((grids - raw[ids, : len(OUTPUTS)]).std((2, 3)).cpu().numpy())
    with np.load(directory / "field_errors.npz") as stored:
        estimate = np.concatenate(differences)
        expected = stored["corrected"]
        np.testing.assert_allclose(estimate, expected, rtol=2e-5, atol=1e-18, equal_nan=True)
        np.testing.assert_allclose(np.concatenate(spread), stored["increment_sd"], rtol=1e-5)
    record = dict(
        queries=len(frame),
        fields=len(OUTPUTS),
        map_count=len(frame) * len(OUTPUTS),
        netcdf_sha256=digest(path),
        forecasts_sha256=digest(scores / "forecasts.csv"),
        max_relative_error=float(
            np.nanmax(abs(estimate - expected) / np.maximum(expected, 1e-18))
        ),
    )
    (scores / "verification.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    print(verify(parser.parse_args().device))
