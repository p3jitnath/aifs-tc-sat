"""Calibrate the response to new measurements on whole 2023 cyclones."""

import numpy as np
import pandas as pd
import torch

from ..spatial.inputs import storm_weights
from ..spatial.rotation import WINDS
from .losses import FieldLoss

# Each wind vector shares a gain to preserve its orientation.
VARIABLE = np.array(
    [
        0,
        0,
        1,
        2,
        3,
        4,
        4,
        5,
        6,
        7,
        8,
        8,
        9,
        10,
        11,
        12,
        12,
        13,
        14,
        15,
        16,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
    ]
)
FAMILY = np.array([0, 0, 1, 2, 3] * 4 + [0, 0, 2, 1, 1, 1, 3, 4])


def _group(frame, method):
    """Map a variable and forecast horizon to a response coefficient."""
    lead = frame.anchor_lead_hours.to_numpy()
    if not np.isin(lead, [12, 18, 24]).all():
        raise ValueError("Unexpected original forecast lead")
    start = np.zeros((len(frame), 28), dtype=int)
    if method == "shared":
        return start
    if method == "family":
        return start + FAMILY
    if method == "variable":
        return start + VARIABLE
    if method == "lead_variable":
        return (lead.astype(int)[:, None] // 6 - 2) * 23 + VARIABLE
    raise ValueError("Unknown calibration method")


def _solve(gram, rhs):
    """Bound the response and regularise correlated inputs in their own units."""
    identity = np.eye(rhs.shape[-1])
    diagonal = np.diagonal(gram, axis1=-2, axis2=-1)
    penalty = identity * (0.022 * diagonal[..., None] + 1e-8)
    return np.linalg.solve(gram + penalty, rhs[..., None])[..., 0].clip(0, 2.3)


def _estimate(gram, rhs):
    """Shrink small groups halfway towards the response of the whole grid."""
    shared = _solve(gram.sum(-3, keepdims=True), rhs.sum(-2, keepdims=True))
    return 0.5 * (_solve(gram, rhs) + shared)


def _moments(frame, base, terms, truth, mask, scales):
    """Combine inner products over matched cells with equal weight per cyclone."""
    support = mask.sum((2, 3))
    weights = storm_weights(frame.storm_id, (support[:, 0] > 0).cpu().numpy())
    cells = support.clamp_min(1).cpu().numpy()
    weights = weights[:, None] / cells / 28
    observed = ((truth - base) / scales).masked_fill(~mask, 0)
    drivers = (terms / scales.unsqueeze(2)).masked_fill(~mask.unsqueeze(2), 0)
    matrix = drivers.flatten(3)
    gram = matrix @ matrix.transpose(-1, -2)
    rhs = matrix @ observed.flatten(2).unsqueeze(-1)
    baseline = (observed.square().sum((-1, -2)).cpu().numpy() * weights).sum()
    if not baseline > 0 or not np.isfinite(baseline):
        raise ValueError("Missing calibration support or a zero-error baseline")
    return (
        gram.cpu().numpy() * weights[:, :, None, None],
        rhs[..., 0].cpu().numpy() * weights[:, :, None],
        baseline,
    )


def _resolution(terms, width):
    """Separate broad updates from local departures without diluting map edges."""
    if width == 1:
        return terms
    if width < 1 or width % 2 == 0:
        raise ValueError("Expected a positive odd spatial width")
    broad = torch.nn.functional.avg_pool2d(
        terms.flatten(1, 2), width, 1, width // 2, count_include_pad=False
    ).view_as(terms)
    return torch.cat([broad, terms - broad], dim=2)


def calibrate(frame, base, terms, truth, mask, scales, width=1):
    """Select the response grouping by leaving out each cyclone in turn.

    Parameters
    ----------
    frame : pandas.DataFrame
        Calibration issues with cyclone identifiers and original lead hours.
    base : torch.Tensor
        Predictions that retain the initial observations.
    terms : torch.Tensor
        Candidate physical responses, shaped (cases, fields, terms, y, x).
    truth, mask : torch.Tensor
        Aligned calibration analyses and common verification footprint.
    scales : torch.Tensor
        Fitting-period RMS errors in physical units.
    width : int, optional
        Odd averaging width in cells. Values above one allow different gains
        for the broad update and its local departures.

    Returns
    -------
    dict
        Coefficients estimated on all calibration storms and diagnostic
        reductions from withholding each cyclone in the coefficient fit.
        These diagnostics precede physical projection and rank restoration.
    """
    if not frame.storm_temporal_role.eq("calibration").all():
        raise ValueError("Gains require calibration storms only")
    storms = pd.Categorical(frame.storm_id).codes
    terms = _resolution(terms, width)
    design, target, level = _moments(frame, base, terms, truth, mask, scales)

    def accumulate(values, groups):
        """Sum weighted contributions to the normal equations by storm."""
        shape = (int(storms.max()) + 1, int(groups.max()) + 1, *values.shape[2:])
        aggregate = np.zeros(shape)
        np.add.at(aggregate, (storms[:, None], groups), values)
        return aggregate

    checks = {}
    fits = {}
    for name in ("shared", "family", "variable", "lead_variable"):
        groups = _group(frame, name)
        gram, rhs = accumulate(design, groups), accumulate(target, groups)
        total, cross = gram.sum(0), rhs.sum(0)
        loo = _estimate(total - gram, cross - rhs)
        improvement = (2 * rhs - (gram @ loo[..., None])[..., 0]) * loo
        checks[name] = float(100 * improvement.sum() / level)
        fits[name] = _estimate(total, cross)
    chosen = max(checks, key=checks.get)
    return dict(
        method=chosen, width=width, gains=fits[chosen].tolist(), leave_one_storm_out_pct=checks
    )


def response(frame, terms, spec):
    """Apply fixed gains without reference to verification masks or targets.

    Parameters
    ----------
    frame : pandas.DataFrame
        Forecast metadata with original lead times.
    terms : torch.Tensor
        Physical changes for each measurement stream.
    spec : dict
        Frozen output of calibrate.

    Returns
    -------
    torch.Tensor
        Combined update in the physical units of each variable.
    """
    terms = _resolution(terms, spec.get("width", 1))
    groups = torch.as_tensor(_group(frame, spec["method"]), device=terms.device)
    gains = terms.new_tensor(spec["gains"])[groups]
    if gains.shape != terms.shape[:3]:
        raise ValueError("Unexpected number of observation responses")
    return (terms * gains[..., None, None]).sum(2)


def _bands(scales):
    """Construct the same orthogonal cosine basis used in the regional loss."""
    basis = FieldLoss(scales, "cosine").basis.to(scales.device)
    axis = torch.arange(32, device=scales.device, dtype=torch.float32)
    radius = torch.hypot(axis[:, None], axis[None])
    edges = axis.new_tensor([2, 5, 8, 12, 16, 22, 30])
    return basis, torch.bucketize(radius, edges)


def detail_gains(frame, base, truth, mask, scales):
    """Estimate a common correction for underrepresented cosine bands.

    Parameters
    ----------
    frame : pandas.DataFrame
        Calibration rows with cyclone identities.
    base : torch.Tensor
        Forecasts with no updated observations.
    truth, mask : torch.Tensor
        Calibration target fields and their common valid area.
    scales : torch.Tensor
        Fitting-period RMS errors per channel.

    Returns
    -------
    list
        One gain per field and band. Thirty percent of the missing amplitude
        is restored, with a cap of 45 percent. The two lowest wavenumbers and
        the spatial mean are unchanged.
    """
    if not frame.storm_temporal_role.eq("calibration").all():
        raise ValueError("Spectral gains require calibration storms only")
    basis, bins = _bands(scales)
    radial = torch.nn.functional.one_hot(bins.flatten(), num_classes=8).float()
    area = mask.sum((2, 3))
    weights = storm_weights(frame.storm_id, (area[:, 0] > 0).cpu().numpy())
    support = area.clamp_min(1).float()

    def energy(fields):
        """Measure power after removing the mean of the observed area."""
        valid = fields.masked_fill(~mask, 0) / scales
        mean = valid.sum((2, 3)) / support
        cosine = basis @ (valid - mean[:, :, None, None] * mask) @ basis.T
        bands = cosine.flatten(2).square() @ radial
        weight = fields.new_tensor(weights)[:, None] / support
        power = (bands * weight[:, :, None]).sum(0)
        for start in WINDS:
            power[start : start + 2] = power[start : start + 2].mean(0)
        return power

    initial = energy(base)
    observed = energy(truth)
    gain = ((observed / initial.clamp_min(1e-8)).sqrt() - 1) * 0.3
    gain[initial < 1e-8] = 0
    gain[:, 0] = 0
    return gain.clamp(0, 0.45).tolist()


def restore_detail(fields, scales, gains):
    """Apply the same band gains to the held and updated forecast.

    Parameters
    ----------
    fields : torch.Tensor
        Weather maps in physical units.
    scales : torch.Tensor
        Training RMS errors in the same units.
    gains : list
        Frozen amplitude adjustments per band and variable.

    Returns
    -------
    torch.Tensor
        Adjusted fields before moisture constraints and rank restoration.
    """
    basis, bins = _bands(scales)
    centred = (fields - fields.mean((2, 3), keepdim=True)) / scales
    correction = (basis @ centred @ basis.T) * fields.new_tensor(gains)[:, bins]
    return fields + scales * (basis.T @ correction @ basis)
