"""Measure the field error, storm core and sharpness of matched reissues."""

import numpy as np
import pandas as pd
import torch

from ..field_data import OUTPUTS
from ..field_replay import masked_errors
from ..spatial.inputs import storm_weights
from ..spatial.replay import core_mask
from ..spatial.scores import paired_reductions
from .losses import extremes


def gradients(frame, fields, truth, mask):
    """Measure gradient strength and alignment on shared neighbouring cells.

    Parameters
    ----------
    frame : pandas.DataFrame
        Matched storm identifiers in map order.
    fields, truth : torch.Tensor
        Forecast and verifying fields in physical units.
    mask : torch.Tensor
        Shared valid cells, with shape (cases, 1, y, x).

    Returns
    -------
    dict
        Ratio of root mean square gradients and uncentred cosine similarity
        of the horizontal gradients. Both are computed separately for each
        variable with equal cyclone weights, then averaged across variables.
    """
    energy = fields.new_zeros((len(fields), fields.size(1), 3))
    pairs = fields.new_zeros((len(fields), 1))
    for axis in (-2, -1):
        valid = mask.unfold(axis, 2, 1).all(-1)
        x = fields.diff(dim=axis).masked_fill(~valid, 0)
        y = truth.diff(dim=axis).masked_fill(~valid, 0)
        for j, product in enumerate((x.square(), y.square(), x * y)):
            energy[:, :, j] += product.sum((2, 3))
        pairs += valid.sum((2, 3))
    weights = storm_weights(frame.storm_id, (pairs[:, 0] > 0).cpu().numpy())
    means = (energy / pairs.clamp_min(1).unsqueeze(-1)).cpu().double().numpy()
    x2, y2, xy = np.einsum("n,nck->kc", weights, means)
    if (y2 <= 0).any():
        raise ValueError("An analysis variable has no gradient support")
    coherence = np.divide(xy, np.sqrt(x2 * y2), where=x2 > 0, out=np.zeros_like(x2))
    return dict(
        strength_ratio=float(np.sqrt(x2 / y2).mean()), alignment=float(coherence.mean())
    )


ARMS = ("raw", "held", "fresh")


def paired(frame, errors, selected=None, root=False):
    """Compare three arms by resampling complete cyclones.

    Parameters
    ----------
    frame : pandas.DataFrame
        Sample metadata in map order.
    errors : numpy.ndarray
        Per-forecast errors for raw, held and fresh predictions. All three
        arms must have identical missing rows.
    selected : numpy.ndarray, optional
        Subset such as one original lead time or rapid intensification.
    root : bool, optional
        Take the square root of storm-averaged squared errors.

    Returns
    -------
    dict
        Mean error, reduction and paired 95 percent intervals from 10,000
        bootstrap draws. Each cyclone has the same total weight.
    """
    if errors.shape != (len(frame), 3) or np.isinf(errors).any():
        raise ValueError("Expected three finite errors per matched forecast")
    missing = np.isnan(errors)
    if not (missing == missing[:, :1]).all():
        raise ValueError("Different verification coverage across arms")
    valid = ~missing[:, 0]
    if selected is not None:
        valid &= np.asarray(selected, dtype=bool)
    scores = pd.DataFrame(errors[valid].astype(float))
    storms = scores.groupby(frame.storm_id.to_numpy()[valid], sort=True).mean()
    summary = paired_reductions(storms.to_numpy(), root=root)
    names = {
        k.replace("corrected", "fresh").replace("control", "held"): v
        for k, v in summary.items()
    }
    return dict(forecasts=int(valid.sum()), **names)


def _availability(forecasts, matched):
    """Count sources only on the common set of scored forecasts."""
    seen = forecasts.inputs.coverage.loc[matched]
    frame = forecasts.frame.loc[matched]
    counts = seen.source.value_counts().to_dict()
    return dict(
        candidates=len(forecasts.frame),
        matched=len(frame),
        storms=int(frame.storm_id.nunique()),
        fixes={k: int(v) for k, v in counts.items()},
        motion_winds=int(seen.wind.sum()),
        infrared=int(seen.infrared.sum()),
        fix_and_satellite=int((seen.fix & (seen.wind | seen.infrared)).sum()),
        age_hours_quantiles=frame.age.quantile([0, 0.25, 0.5, 0.75, 1]).tolist(),
        remaining_hours_quantiles=frame.remaining.quantile([0, 0.25, 0.5, 0.75, 1]).tolist(),
        ri_labels=int(frame.ri_label.notna().sum()),
    )


def _diagnostics(frame, all_errors):
    """Retain partial-input effects without assigning the interaction twice."""
    comparisons = {}
    for name, column in all_errors.items():
        if name in ARMS:
            continue
        triplet = np.stack([all_errors["held"], column, all_errors["fresh"]], 1)
        scores = paired(frame, triplet)
        comparisons[name] = dict(
            mse=scores["held"],
            vs_held=scores["held_vs_raw"],
            fresh_vs_single=scores["fresh_vs_held"],
        )
    return comparisons


def verify(forecasts, fields, truth, mask, scales):
    """Verify physical fields on the analysis footprint shared by all arms.

    Parameters
    ----------
    forecasts : Forecasts
        Original forecast times, identifiers and observation coverage.
    fields : dict
        Forecast maps for each arm and sensor masking experiment.
    truth, mask : torch.Tensor
        Later zero-hour AIFS analysis and its common valid area.
    scales : torch.Tensor
        Per-field raw RMS error from fitting cyclones only.

    Returns
    -------
    tuple
        Score summary and per-case arrays for a separate audit of the pairing.
    """
    frame = forecasts.frame
    if frame.sample_id.duplicated().any():
        raise ValueError("Duplicate forecast in the paired evaluation")
    for key, x in fields.items():
        if x.shape != truth.shape or not torch.isfinite(x).all():
            raise ValueError(f"Invalid forecast maps for {key}")
    matched = mask.any((1, 2, 3)).cpu().numpy()
    core = mask & core_mask(forecasts.inputs.centres, truth.device)
    target = extremes(truth, mask, 1)
    scale = scales.flatten().cpu().double().numpy()
    full, inner, peaks = {}, {}, {}
    for key, grid in fields.items():
        full[key] = masked_errors(grid, truth, mask).cpu().double().numpy()
        if key in ARMS:
            inner[key] = masked_errors(grid, truth, core).cpu().double().numpy()
            peaks[key] = (extremes(grid, mask, 1) - target).abs()[:, :, 0].cpu().numpy()
            peaks[key][~matched] = np.nan
    mse = np.stack([full[k] for k in ARMS], axis=1)
    central = np.stack([inner[k] for k in ARMS], axis=1)
    extremes_mae = np.stack([peaks[k] for k in ARMS], axis=1)
    normalized = mse / scale**2
    total = normalized.mean(2)
    surface = normalized[:, :, 20:23].mean(2)
    ri = frame.ri_label.eq(1).to_numpy()
    by_field = {}
    change = ((fields["fresh"] - fields["held"]).abs() * mask).amax((0, 2, 3)).cpu().numpy()
    for i, name in enumerate(OUTPUTS):
        values = paired(frame, normalized[:, :, i])
        by_field[name] = dict(
            raw=values["raw"],
            held=values["held"],
            fresh=values["fresh"],
            gain_pct=values["fresh_vs_held"]["reduction_pct"],
            max_abs_change=float(change[i]),
        )
    summary = dict(
        coverage=_availability(forecasts, matched),
        full_grid=paired(frame, total),
        surface=paired(frame, surface),
        core_150km=paired(frame, (central / scale**2).mean(2)),
        wind_vector_rmse_ms=paired(frame, mse[:, :, 20:22].sum(2), root=True),
        pressure_rmse_hpa=paired(frame, mse[:, :, 22] / 1e4, root=True),
        peak_wind_mae_ms=paired(frame, extremes_mae[:, :, 0]),
        minimum_pressure_mae_hpa=paired(frame, extremes_mae[:, :, 1]),
        rapid_intensification=dict(
            full_grid=paired(frame, total, ri),
            surface=paired(frame, surface, ri),
            core_150km=paired(frame, (central / scale**2).mean(2), ri),
            peak_wind_mae_ms=paired(frame, extremes_mae[:, :, 0], ri),
            minimum_pressure_mae_hpa=paired(frame, extremes_mae[:, :, 1], ri),
        ),
        lead_hours={
            str(h): paired(frame, total, frame.anchor_lead_hours.eq(h)) for h in (12, 18, 24)
        },
        gradients={k: gradients(frame, fields[k], truth, mask) for k in ARMS},
        diagnostics=_diagnostics(frame, {k: (a / scale**2).mean(1) for k, a in full.items()}),
        variables=by_field,
    )
    audit = dict(
        sample_id=frame.sample_id.to_numpy(dtype=str),
        storm_id=frame.storm_id.to_numpy(dtype=str),
        issued=frame.issued.astype(str).to_numpy(dtype=str),
        ri=frame.ri_label.to_numpy(dtype=float),
        leads=frame.anchor_lead_hours.to_numpy(),
        scales=scale,
        core_mse=central,
        extremes_mae=extremes_mae,
        **full,
    )
    return summary, audit
