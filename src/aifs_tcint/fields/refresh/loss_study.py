"""Compare anti-blurring objectives on the same 2023 forecasts across three network seeds."""

from dataclasses import asdict, replace

import torch

from ..field_replay import masked_errors
from ..spatial.inputs import storm_weights
from ..spatial.replay import physical_grid
from .dataset import analysis, fitting, reconstruction, replay_inputs
from .inference import _predict
from .losses import extremes
from .network import Geometry
from .scores import gradients
from .training import Recipe, train_member


@torch.inference_mode()
def _evaluate(forecasts, geometry, model, blend, scales):
    """Score a single uncalibrated member before any restoration of detail."""
    frame = forecasts.frame
    if not frame.storm_temporal_role.eq("calibration").all():
        raise ValueError("Expected calibration cases")
    ids = torch.arange(len(frame), device=scales.device)
    base = blend * forecasts.raw + (1 - blend) * forecasts.control

    def forecast(enabled):
        """Apply the original model with both observation groups on or both off."""
        change = torch.cat(
            [_predict(geometry, model, rows, enabled, enabled) for rows in ids.split(128)]
        )
        return physical_grid(base, change / scales, scales)

    grid = forecast(1)
    held = forecast(0)
    truth, mask = analysis(frame, "development", scales.device)
    errors = masked_errors(grid, truth, mask) / scales.flatten().square()
    valid = mask.any((1, 2, 3)).cpu().numpy()
    weights = storm_weights(frame.storm_id, valid)
    ri = storm_weights(frame.storm_id, valid & frame.ri_label.eq(1).to_numpy())
    peaks = (extremes(grid, mask, 1) - extremes(truth, mask, 1)).abs()[:, 0, 0].cpu().numpy()
    scores = errors.mean(1).cpu().numpy()
    old = (masked_errors(held, truth, mask) / scales.flatten().square()).mean(1).cpu().numpy()
    mse = float(weights[valid] @ scores[valid])
    reference = float(weights[valid] @ old[valid])
    return dict(
        matched=int(valid.sum()),
        mse=mse,
        held_mse=reference,
        fresh_vs_held_pct=100 * (1 - mse / reference),
        peak_wind_mae_ms=float(weights @ peaks),
        ri_peak_wind_mae_ms=float(ri @ peaks),
        **gradients(frame, grid, truth, mask),
    )


def recipes(seed):
    """Define matched loss comparisons and one auxiliary training task.

    Parameters
    ----------
    seed : int
        Common seed for initialisation, rotation and observation withholding.

    Returns
    -------
    list of Recipe
        Six objectives on the same prediction head and one additional
        reconstruction target attached to the pixel-error model.
    """
    control = Recipe(seed, 46, single=0)
    return [
        control,
        replace(control, objective="gradient", detail=0.35),
        replace(control, objective="cosine", detail=0.26),
        replace(control, objective="wavelet", detail=0.24),
        replace(control, objective="wavelet", detail=0.24, tail=0.012),
        replace(control, tail=0.012),
        replace(control, auxiliary=0.45),
    ]


def study(device="cuda"):
    """Compare seven training objectives under each of three shared seeds.

    Parameters
    ----------
    device : str, optional
        Torch device for fitting and verification.

    Returns
    -------
    list
        Uncalibrated errors and spatial diagnostics for each objective.
    """
    train, truth, mask, state = fitting("scheduled", device, False)
    val, _ = replay_inputs("development", "scheduled", device, state)
    scales = state["scales"]
    train_maps = Geometry(train.raw, train.control, scales, train.inputs)
    val_maps = Geometry(val.raw, val.control, scales, val.inputs)
    intermediate = reconstruction(train.frame, scales)
    scores = []
    for seed in (101, 156, 403):
        for recipe in recipes(seed):
            model = train_member(
                train_maps, train, truth, mask, scales, recipe, intermediate=intermediate
            )
            metrics = _evaluate(val, val_maps, model, recipe.blend, scales)
            print(seed, recipe.objective, recipe.tail, recipe.auxiliary, metrics, flush=True)
            scores.append(dict(recipe=asdict(recipe), metrics=metrics))
    return scores
