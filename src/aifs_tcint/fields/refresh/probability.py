"""Apply a paired observational change to the initial probability of rapid intensification."""

import json

import numpy as np
import pandas as pd
import torch

from ...paths import confine
from ..field_archive import ROOT, digest
from ..spatial import risk
from .features import profiles
from .ranks import _covariates

SEEDS = (12, 23, 37, 58, 69, 71, 82, 93, 100, 107)


def _groups(forecasts, period):
    """Combine original trajectory features with two optional observation groups."""
    frame = forecasts.frame
    archive, initial = risk._predictors(period)
    rows = frame.initial_row.to_numpy()
    for key in ("sample_id", "storm_id"):
        np.testing.assert_array_equal(frame[key], archive[key].iloc[rows])
    np.testing.assert_array_equal(frame.initial_snapshot, archive.snapshot_id.iloc[rows])
    groups = [torch.tensor(x[rows], dtype=torch.float32) for x in initial]
    inputs = forecasts.inputs
    maps = inputs.maps
    groups.append(_covariates(forecasts.raw, inputs.initial).cpu())
    # Each of the eight operational motion vectors contributes a magnitude.
    fixes = maps[:, :32, 0, 0].float()
    lengths = fixes[:, :16].reshape(-1, 8, 2).square().sum(2).sqrt()
    groups.append(torch.cat([fixes, lengths], 1).cpu())
    # The infrared block follows the wind, spatial interpolation and trajectory planes.
    satellite = torch.cat([maps[:, 32:64], maps[:, 172:188]], 1)
    groups.append(profiles(None, satellite).cpu())
    seen = inputs.coverage
    active = torch.tensor(np.column_stack([seen.fix, seen.wind | seen.infrared]))
    return groups, active


def _normalise(groups, active, statistics):
    """Mask absent streams after scaling so an unavailable update has zero effect."""
    scaled = risk._normalize(groups, statistics, True)
    for k in (-2, -1):
        scaled[k] = scaled[k] * active[:, k, None]
    return scaled


def _fit_member(groups, labels, seed):
    """Learn paired changes under random withholding of the two new groups."""
    torch.manual_seed(seed)
    model = risk._RiskModel([x.size(1) for x in groups])
    optimiser = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, 20, eta_min=0.00015)
    for _ in range(20):
        for rows in torch.randperm(len(labels)).split(256):
            optimiser.zero_grad(set_to_none=True)
            keep = (torch.rand(len(rows), 1) > 0.28).float()
            sample = [x[rows] for x in groups[:-2]] + [x[rows] * keep for x in groups[-2:]]
            loss = risk._loss(model(sample), labels[rows])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
        scheduler.step()
    return model.state_dict()


def fit(forecasts):
    """Train a probability update on initial states and six-hour reissues.

    Parameters
    ----------
    forecasts : Forecasts
        Fitting-only forecasts with matched analyses. Each original sample
        contributes once, irrespective of the number of archived snapshots.

    Returns
    -------
    dict
        Fitting moments, model states, response weight and original RI model
        identity. No test outcomes or calibration targets enter optimisation.
    """
    frame = forecasts.frame
    if not (frame.storm_temporal_role.eq("fit") & frame.remaining.eq(6)).all():
        raise ValueError("Expected fitting storms with six hours remaining")
    groups, active = _groups(forecasts, "development")
    stats = []
    for values in groups:
        mean = torch.nanmean(values, 0)
        sd = torch.nanmean((values - mean).square(), 0).sqrt().clamp_min(1e-4)
        stats.append((mean, sd))
    scaled = _normalise(groups, active, stats)
    with np.load(confine(ROOT / "development" / "verification.npz")) as bank:
        targets = np.column_stack([bank["targets"], bank["delta"]])[frame.initial_row]
    np.testing.assert_allclose(targets[:, 2], frame.ri_label, equal_nan=True)
    targets[:, :2] = (targets[:, :2] - groups[0][:, -9:-7].numpy()) / [15, 10]
    labels = torch.tensor(targets, dtype=torch.float32)
    members = {seed: _fit_member(scaled, labels, seed) for seed in SEEDS}
    return dict(
        statistics=stats,
        members=members,
        weight=0.33,
        prior_sha256=digest(confine(risk.RISK / "freeze.json")),
    )


def _initial(frame, period, expected):
    """Load only prediction columns from the verified initial-issue archive."""
    folder = confine(risk.RISK / period)
    manifest = json.loads((folder / "scores.json").read_text())
    path = folder / "probabilities.csv"
    if manifest["freeze_sha256"] != expected or digest(path) != manifest["forecasts_sha256"]:
        raise ValueError("Changed initial RI predictions")
    cols = [
        "sample_id",
        "snapshot_id",
        "anchor_lead_hours",
        "lead_from_as_of_hours",
        "updated",
    ]
    prior = pd.read_csv(path, usecols=cols, float_precision="round_trip")
    first = prior[prior.anchor_lead_hours == prior.lead_from_as_of_hours]
    if first.sample_id.duplicated().any():
        raise ValueError("Ambiguous initial probability")
    selected = first.set_index("sample_id").loc[frame.sample_id]
    np.testing.assert_array_equal(selected.snapshot_id, frame.initial_snapshot)
    return selected.updated.to_numpy()


@torch.inference_mode()
def predict(forecasts, period, state):
    """Estimate the change in risk under a paired observation mask.

    Parameters
    ----------
    forecasts : Forecasts
        All reissues on the selected protocol, before target matching.
    period : str
        Development or test.
    state : dict
        Fitted model states, scaling constants and response weight.

    Returns
    -------
    pandas.DataFrame
        Initial and revised event probabilities plus the two auxiliary scores
        used to obtain the change. No label or verification mask is required.
    """
    frame = forecasts.frame
    inputs, active = _groups(forecasts, period)
    scaled = _normalise(inputs, active, state["statistics"])
    held = scaled[:-2] + [torch.zeros_like(x) for x in scaled[-2:]]
    model = risk._RiskModel([x.size(1) for x in scaled]).eval()
    responses = []
    for weights in state["members"].values():
        model.load_state_dict(weights)
        responses.append(torch.stack([risk._probability(model, g) for g in (held, scaled)]))
    control, observed = torch.stack(responses).mean(0).numpy()
    previous = _initial(frame, period, state["prior_sha256"])
    updated = np.clip(previous + state["weight"] * (observed - control), 0, 1)
    if not np.isfinite(updated).all():
        raise ValueError("Invalid RI probability")
    return frame[["sample_id", "storm_id", "issued", "valid_time"]].assign(
        previous=previous, updated=updated, control=control, observed=observed
    )


def compare(probabilities, frame, matched):
    """Verify the RI probability on the same storms as the spatial fields.

    Parameters
    ----------
    probabilities : pandas.DataFrame
        Four probability columns from predict.
    frame : pandas.DataFrame
        Reissues with event labels at forecast validity.
    matched : numpy.ndarray
        Common per-sample map availability.

    Returns
    -------
    dict
        Paired cyclone-weighted Brier and average precision estimates,
        including whole-cyclone bootstrap intervals and alerts at 20 percent.
    """
    np.testing.assert_array_equal(probabilities.sample_id, frame.sample_id)
    table = probabilities.assign(ri_label=frame.ri_label.to_numpy()).loc[matched]
    scores = risk.risk_scores(table, risk.THRESHOLD)
    return dict(
        labelled=scores["labelled"],
        positives=scores["positives"],
        times=int(scores["times"]),
        positive_storms=int(scores["positive_storms"]),
        threshold=scores["threshold"],
        held=scores["previous"],
        fresh=scores["updated"],
        brier_change=scores["updated_vs_previous"],
        ap_change=risk.precision_intervals(table)["updated_vs_previous"],
    )
