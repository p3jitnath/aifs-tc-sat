"""Keep verification targets separate from the inputs of the spatial update."""

from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

from ...paths import confine
from ..field_archive import ROOT
from ..spatial.freshness import PRIMARY
from .cases import update_cases
from .features import Predictors, build, updated_profile
from .ranks import fit_ranks
from .reference import OUT


class Forecasts(NamedTuple):
    """Collect forecast-time information for one observation clock.

    Attributes
    ----------
    frame : pandas.DataFrame
        The original forecast identifiers and schedule.
    raw, control : torch.Tensor
        Raw AIFS and the frozen AIFS-only field correction.
    inputs : Predictors
        Spatial observations and common forecast predictors.
    """

    frame: pd.DataFrame
    raw: torch.Tensor
    control: torch.Tensor
    inputs: Predictors


def analysis(frame, period, device):
    """Read the common verification footprint and aligned weather fields.

    Parameters
    ----------
    frame : pandas.DataFrame
        Forecast sample indices in prediction order.
    period : str
        Development or test archive.
    device : str or torch.device
        Target tensor device.

    Returns
    -------
    tuple of torch.Tensor
        Physical analyses and shared Boolean masks. Missing pixels are zero.
    """
    indices = frame.sample_index.to_numpy()
    with np.load(confine(ROOT / period / "verification.npz")) as info:
        mask = torch.tensor(info["mask"][indices], device=device)
    archive = np.load(confine(ROOT / period / "analysis.npy"), mmap_mode="r")
    truth = torch.tensor(archive[indices], device=device).masked_fill_(~mask, 0)
    return truth, mask


def _maps(frame, period, device):
    """Index the forecast and its AIFS-only control in their respective archives."""
    original = np.load(confine(ROOT / period / "forecast.npy"), mmap_mode="r")
    control = np.load(confine(OUT / period / "control.npy"), mmap_mode="r")
    return (
        torch.tensor(original[frame.sample_index, :28], device=device),
        torch.tensor(control[frame.tile], device=device),
    )


def fitting(clock, device, history):
    """Prepare matched fitting forecasts and freeze the shared normalisation.

    Parameters
    ----------
    clock : str
        Archived, scheduled or nominal update rule.
    device : str or torch.device
        Training device.
    history : bool
        Include the earlier thermal scan.

    Returns
    -------
    tuple
        Forecasts, fitting labels, matched masks and input statistics. Only
        2016–22 observations contribute to the normalisation or rank estimates.
    """
    period = "development"
    frame = update_cases(period, scheduled=clock != "archived")
    fit = frame.storm_temporal_role.eq("fit")
    if set(frame.storm_id[fit]) & set(frame.storm_id[~fit]):
        raise ValueError("Overlapping training and calibration cyclones")
    frame = frame[fit]
    truth, mask = analysis(frame, period, device)
    valid = mask.any((1, 2, 3))
    frame = frame[valid.cpu().numpy()].reset_index(drop=True)
    truth, mask = truth[valid], mask[valid]
    raw, control = _maps(frame, period, device)
    with np.load(confine(PRIMARY / period / "field_errors.npz")) as scores:
        scales = torch.tensor(scores["scales"], device=device).reshape(1, 28, 1, 1)
    mean = raw.mean((0, 2, 3), keepdim=True)
    std = raw.std((0, 2, 3), keepdim=True)
    inputs = build(frame, period, clock, raw, mean, std, history)
    ranks = fit_ranks(raw, inputs.initial, truth, mask)
    extended = torch.cat([inputs.initial, updated_profile(inputs)], 1)
    satellite_ranks = fit_ranks(raw, extended, truth, mask)
    state = dict(
        mean=mean,
        std=std,
        scales=scales,
        ranks=ranks,
        history=history,
        satellite_ranks=satellite_ranks,
        wind_weight=0.6,
    )
    return Forecasts(frame, raw, control, inputs), truth, mask, state


def replay_inputs(period, clock, device, state):
    """Rebuild every forecast before checking analysis availability.

    Parameters
    ----------
    period, clock : str
        Forecast archive and observation timing rule.
    device : str or torch.device
        Inference device.
    state : dict
        Frozen input statistics and sensor selection.

    Returns
    -------
    tuple
        Forecasts and a shared reference giving equal weight to the existing
        AIFS-only correction and its counterpart retaining initial observations.
    """
    frame = update_cases(period, scheduled=clock != "archived")
    frame = frame[frame.storm_temporal_role.ne("fit")].reset_index(drop=True)
    raw, control = _maps(frame, period, device)
    inputs = build(frame, period, clock, raw, state["mean"], state["std"], state["history"])
    key = "held" if clock == "archived" else "scheduled"
    previous = np.load(confine(OUT / period / f"previous-{key}.npy"), mmap_mode="r")
    if previous.shape != raw.shape:
        raise ValueError("Mismatched reference forecast dimensions")
    reference = (control + torch.tensor(previous, device=device)) * 0.5
    return Forecasts(frame, raw, control, inputs), reference


def reconstruction(frame, scales):
    """Construct training targets for the weather at the observation time.

    Parameters
    ----------
    frame : pandas.DataFrame
        Fitting forecasts with exactly six hours left to run.
    scales : torch.Tensor
        Per-variable RMS errors used to normalise the target.

    Returns
    -------
    tuple of torch.Tensor
        Normalised errors of the earlier forecast and a common spatial mask.
        If the same run has no intermediate tile, no auxiliary loss applies.
        These analysis targets never enter the predictor maps.
    """
    if not (frame.storm_temporal_role.eq("fit") & frame.remaining.eq(6)).all():
        raise ValueError("Reconstruction requires fitting cases with six hours remaining")
    period = "development"
    archive = update_cases(period, include_short=True)
    earlier = archive[archive.storm_temporal_role.eq("fit")].reset_index(drop=True)
    lookup = pd.MultiIndex.from_frame(earlier[["task_id", "anchor_lead_hours"]])
    wanted = pd.MultiIndex.from_arrays([frame.task_id, frame.anchor_lead_hours - 6])
    indices = lookup.get_indexer(wanted)
    selected = earlier.iloc[indices.clip(min=0)]
    available = indices >= 0
    times = pd.to_datetime(selected.valid_time, utc=True, format="mixed")
    np.testing.assert_array_equal(
        times.to_numpy()[available], frame.issued.to_numpy()[available]
    )
    np.testing.assert_array_equal(
        selected.storm_id.to_numpy()[available], frame.storm_id.to_numpy()[available]
    )
    truth, mask = analysis(selected, period, scales.device)
    mask[torch.tensor(~available, device=scales.device)] = False
    raw, control = _maps(selected, period, scales.device)
    error = (truth - raw * 0.45 - control * 0.55) / scales
    return error.masked_fill(~mask, 0).clamp(-10, 10).bfloat16(), mask
