"""Compare reissues with position-based shifts and check sensitivity to grid overlap."""

import json

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ...paths import confine
from ..field_archive import ROOT, digest
from ..field_replay import masked_errors
from ..spatial.updates import difference, storm_position
from .dataset import analysis
from .experiment import forecast, frozen, write_record
from .reference import OUT
from .reports import operational
from .scores import ARMS, paired


def translate(fields, displacement, local=False):
    """Translate all channels by one persistent displacement per forecast.

    Parameters
    ----------
    fields : torch.Tensor
        Forecasts retaining initial observations in native units.
    displacement : torch.Tensor
        Eastward and northward translations in grid cells, shape (cases, 2).
    local : bool, optional
        Taper the displacement using a Gaussian with a six-cell standard
        deviation centred on the original AIFS patch.

    Returns
    -------
    torch.Tensor
        Bilinearly translated fields with border replication. A missing
        position update is represented by a zero shift and an exact copy.
    """
    height, width = fields.shape[-2:]
    y, x = [
        torch.linspace(-1, 1, size, device=fields.device, dtype=fields.dtype)
        for size in (height, width)
    ]
    xy = torch.stack(torch.meshgrid(x, y, indexing="xy"), -1)
    scale = fields.new_tensor([(width - 1) / 2, (height - 1) / 2])
    motion = (displacement / scale)[:, None, None, :]
    if local:
        radius2 = (xy * scale).square().sum(-1, keepdim=True)
        motion = motion * torch.exp(-radius2 / (2 * 6**2))
    sampling = xy - motion
    mean = fields.mean((2, 3), keepdim=True)
    moved = (
        F.grid_sample(fields - mean, sampling, padding_mode="border", align_corners=True)
        + mean
    )
    return torch.where((displacement == 0).all(1)[:, None, None, None], fields, moved)


def _best_track(frame, fields):
    """Report the gap between gridded extrema and IBTrACS storm-scale targets."""
    with np.load(confine(ROOT / "test/verification.npz")) as bank:
        targets = bank["targets"][frame.initial_row.to_numpy(), :2]
    values = []
    for arm in ARMS:
        maps = fields[arm][:, 20:23].double()
        wind = torch.linalg.vector_norm(maps[:, :2], dim=1).amax((1, 2)) * 3600 / 1852
        pressure = maps[:, 2].amin((1, 2)) / 100
        values.append(torch.stack((wind, pressure), 1).cpu().numpy())
    gap = np.abs(np.stack(values, 1) - targets[:, None, :])
    ri = frame.ri_label.eq(1).to_numpy()
    return dict(
        scope="Diagnostic only. Full-patch extrema and best-track storm intensities "
        "have different spatial support. All forecasts with the target are eligible.",
        wind_mae_kt=paired(frame, gap[:, :, 0]),
        pressure_mae_hpa=paired(frame, gap[:, :, 1]),
        ri_wind_mae_kt=paired(frame, gap[:, :, 0], ri),
        ri_pressure_mae_hpa=paired(frame, gap[:, :, 1], ri),
    )


def _relative(frame, errors, reference, name):
    """Retain the main fresh forecast and give the alternative reference its own name."""
    summary = paired(frame, np.column_stack([errors[:, 0], reference, errors[:, 2]]))
    return {key.replace("held", name): value for key, value in summary.items()}


@torch.inference_mode()
def _compare(period, device, fractions=None):
    """Fit one fraction per shift rule on 2023 or evaluate the two frozen rules."""
    record, identity = frozen(period)
    root = confine(OUT / "replay" / period)
    prior = json.loads((root / "scores.json").read_text())
    audit = root / "scheduled/errors.npz"
    if (
        prior["freeze_sha256"] != identity
        or digest(audit) != prior["clocks"]["scheduled"]["audit_sha256"]
    ):
        raise ValueError("Changed scheduled comparison")
    inputs, fields, scales = forecast(period, "scheduled", record, device)
    frame = inputs.frame
    fixes = operational(frame, period, "scheduled")
    expected = storm_position(fixes.track, fixes.hours)
    delta = difference(fixes.current[:, :2], expected)
    delta[fixes.hours == 0] = 0
    shift = fields["held"].new_tensor(delta)
    truth, mask = analysis(frame, period, device)
    square = scales.flatten().cpu().double().numpy() ** 2

    def loss(grid):
        """Compute normalized error on exactly the original cells."""
        return (masked_errors(grid, truth, mask).cpu().double().numpy() / square).mean(1)

    with np.load(audit) as rows:
        np.testing.assert_array_equal(rows["sample_id"], frame.sample_id)
        errors = np.column_stack([(rows[k] / square).mean(1) for k in ARMS])
    for j, k in enumerate(ARMS):
        np.testing.assert_array_equal(loss(fields[k]), errors[:, j])
    if fractions is None:
        if not frame.storm_temporal_role.eq("calibration").all():
            raise ValueError("Only 2023 can select a shift fraction")
        candidates = {}
        for name in ("translated", "tapered"):
            candidates[name] = []
            for i in range(11):
                moved = translate(fields["held"], shift * (i / 10), local=name == "tapered")
                score = pd.Series(loss(moved)).groupby(frame.storm_id).mean().mean()
                candidates[name].append(dict(fraction=i / 10, mse=score))
        return candidates
    comparisons = {}
    for name, fraction in fractions.items():
        moved = translate(fields["held"], shift * fraction, local=name == "tapered")
        comparisons[name] = _relative(frame, errors, loss(moved), name)
    with np.load(confine(ROOT / period / "verification.npz")) as bank:
        distance = np.linalg.norm(bank["offset"][frame.sample_index], axis=1)
    coverage = mask.float().mean((1, 2, 3)).cpu().numpy()
    return dict(
        freeze_sha256=identity,
        scope="Post hoc checks of the scheduled replay. Grid separation is the "
        "Euclidean difference in patch centres in 0.25 degree grid cells. "
        "Only the scoring groups use the later analysis centre.",
        shifts="Translate every held field by a common fraction of the latest "
        "operational position minus interpolated AIFS position at measurement time. "
        "Choose each fraction by 2023 cyclone-averaged MSE. The tapered rule "
        "attenuates shifts away from the centre using a six-cell Gaussian.",
        fractions=fractions,
        aifs_only=_relative(frame, errors, loss(inputs.control), "aifs_only"),
        **comparisons,
        centre_separation=dict(
            zero=paired(frame, errors, distance == 0),
            up_to_two=paired(frame, errors, (distance > 0) & (distance <= 2)),
            above_two=paired(frame, errors, distance > 2),
        ),
        overlap_90pct=paired(frame, errors, coverage >= 0.9),
        best_track=_best_track(frame, fields),
    )


def controls(device="cuda"):
    """Run the calibration and evaluation in chronological order.

    Parameters
    ----------
    device : str, optional
        Device on which to reconstruct and check the frozen field predictions.

    Returns
    -------
    dict
        Supplementary baselines, overlap strata and storm intensity diagnostics.
    """
    selection = _compare("development", device)
    fractions = {
        name: min(rows, key=lambda x: x["mse"])["fraction"] for name, rows in selection.items()
    }
    print("2023 shift fractions", fractions, flush=True)
    return dict(calibration=selection, **_compare("test", device, fractions))


if __name__ == "__main__":
    write_record(OUT / "replay/test/controls.json", controls())
