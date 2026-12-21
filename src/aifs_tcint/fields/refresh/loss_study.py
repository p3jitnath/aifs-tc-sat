"""Compare anti-blurring objectives on the same 2023 forecasts and network seed."""

import json
from dataclasses import asdict, replace

import torch

from ...paths import confine
from ..field_replay import masked_errors
from ..spatial.inputs import storm_weights
from ..spatial.replay import physical_grid
from .dataset import analysis, fitting, replay_inputs
from .inference import _predict
from .losses import extremes
from .network import Geometry
from .reference import OUT
from .scores import gradients
from .training import Recipe, train_member


@torch.inference_mode()
def _evaluate(forecasts, geometry, model, blend, scales):
    """Score a single uncalibrated member before any restoration of detail."""
    frame = forecasts.frame
    if not frame.storm_temporal_role.eq("calibration").all():
        raise ValueError("Expected calibration cases")
    ids = torch.arange(len(frame), device=scales.device)
    change = torch.cat([_predict(geometry, model, rows, 1, 1) for rows in ids.split(128)])
    base = blend * forecasts.raw + (1 - blend) * forecasts.control
    grid = physical_grid(base, change / scales, scales)
    truth, mask = analysis(frame, "development", scales.device)
    errors = masked_errors(grid, truth, mask) / scales.flatten().square()
    valid = mask.any((1, 2, 3)).cpu().numpy()
    weights = storm_weights(frame.storm_id, valid)
    ri = storm_weights(frame.storm_id, valid & frame.ri_label.eq(1).to_numpy())
    peaks = (extremes(grid, mask, 1) - extremes(truth, mask, 1)).abs()[:, 0, 0].cpu().numpy()
    scores = errors.mean(1).cpu().numpy()
    return dict(
        matched=int(valid.sum()),
        mse=float(weights[valid] @ scores[valid]),
        peak_wind_mae_ms=float(weights @ peaks),
        ri_peak_wind_mae_ms=float(ri @ peaks),
        **gradients(frame, grid, truth, mask),
    )


def study(device="cuda"):
    """Change only the objective, keeping the data, seed and optimiser fixed.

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
    control = Recipe(101, 46, single=0)
    trials = [
        control,
        replace(control, objective="gradient", detail=0.35),
        replace(control, objective="cosine", detail=0.26),
        replace(control, objective="wavelet", detail=0.24),
        replace(control, objective="wavelet", detail=0.24, tail=0.012),
    ]
    scores = []
    for recipe in trials:
        model = train_member(train_maps, train, truth, mask, scales, recipe)
        metrics = _evaluate(val, val_maps, model, recipe.blend, scales)
        print(recipe.objective, recipe.tail, metrics, flush=True)
        scores.append(dict(recipe=asdict(recipe), metrics=metrics))
    return scores


if __name__ == "__main__":
    confine(OUT / "losses.json").write_text(
        json.dumps(study(), indent=2, allow_nan=False) + "\n"
    )
