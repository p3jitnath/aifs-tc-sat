"""Missingness-aware neural corrections of excluded-storm intensity forecasts."""

from __future__ import annotations

import atexit
import itertools
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn

from ..data.preprocessing import PreprocessingError
from ..paths import confine
from .correction_features import _sha256, load_correction_features
from .correction_models import (
    WEIGHT_GRID,
    _relative_scores,
    _storm_weights,
    score_correction,
)


class NeuralIntensityCorrection(nn.Module):
    """Combine linear innovations and a nonlinear wind/pressure residual.

    Parameters
    ----------
    input_features
        Number of normalised predictors and their availability indicators.
    """

    def __init__(self, input_features: int) -> None:
        """Initialize the instance with its configured inputs."""
        super().__init__()
        self.linear = nn.Linear(input_features, 2)
        self.nonlinear = nn.Sequential(
            nn.Linear(input_features, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 128),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 2),
        )
        # Start at the cross-fitted forecast, before learning any correction.
        for layer in (self.linear, self.nonlinear[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, predictors: torch.Tensor) -> torch.Tensor:
        """Return wind and pressure residuals divided by 20 physical units.

        Parameters
        ----------
        predictors
            Batch of normalised causal features with availability indicators.

        Returns
        -------
        torch.Tensor
            Two residual columns, in units of 20 kt and 20 hPa respectively.
        """
        return self.linear(predictors) + self.nonlinear(predictors)


def _normalise_features(
    predictors: np.ndarray,
    fit: np.ndarray,
    columns: np.ndarray,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Estimate imputation/scaling from fitting values, retaining missingness."""
    fitting = predictors[fit][:, columns].astype(np.float64)
    mean = np.nanmean(fitting, axis=0)
    scale = np.maximum(np.nanstd(fitting, axis=0), 1e-6)
    statistics = {"columns": columns, "mean": mean, "scale": scale}
    return _transform_features(predictors, statistics), statistics


def _transform_features(
    predictors: np.ndarray, statistics: dict[str, np.ndarray]
) -> np.ndarray:
    """Apply saved fitting statistics without learning from inference inputs."""
    values = predictors[:, statistics["columns"]]
    available = np.isfinite(values)
    standardised = np.where(
        available, (values - statistics["mean"]) / statistics["scale"], 0.0
    )
    return np.column_stack((np.clip(standardised, -8.0, 8.0), available)).astype(np.float32)


def _fit_network(
    predictors: np.ndarray,
    residuals: np.ndarray,
    weights: np.ndarray,
    *,
    epochs: int,
    device: torch.device,
) -> tuple[NeuralIntensityCorrection, list[dict[str, float | int]]]:
    """Optimise fixed-epoch weights using only arrays already restricted to fit."""
    if not os.environ.get("TMPDIR"):
        raise PreprocessingError("neural correction requires a workspace TMPDIR")
    confine(os.environ["TMPDIR"], must_exist=True)
    confine(tempfile.gettempdir(), must_exist=True)
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = NeuralIntensityCorrection(predictors.shape[1]).to(device)
    features = torch.from_numpy(predictors).to(device)
    targets = torch.from_numpy((residuals / 20.0).astype(np.float32)).to(device)
    sample_weights = torch.from_numpy(weights.astype(np.float32)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    # AdamW's lazy imports create this process-lifetime directory in PyTorch 2.6.
    instantiator = sys.modules.get("torch.distributed.nn.jit.instantiator")
    if instantiator is not None:
        confine(instantiator._TEMP_DIR.name, must_exist=True)
        atexit.register(instantiator._TEMP_DIR.cleanup)
    generator = torch.Generator(device=device).manual_seed(42)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(features), generator=generator, device=device)
        total = torch.zeros((), device=device)
        for indices in order.split(512):
            losses = nn.functional.smooth_l1_loss(
                model(features[indices]), targets[indices], beta=0.25, reduction="none"
            )
            loss = (losses * sample_weights[indices]).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(indices)
        epoch_loss = float((total / len(features)).cpu())
        if not np.isfinite(epoch_loss):
            raise PreprocessingError("neural correction training loss is nonfinite")
        history.append({"epoch": epoch, "fit_loss": epoch_loss})
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(json.dumps(history[-1]), flush=True)
    return model.eval(), history


def _predict_residuals(
    model: NeuralIntensityCorrection, predictors: np.ndarray, device: torch.device
) -> np.ndarray:
    """Evaluate a fitted network without changing its state or normalisation."""
    model.eval()
    prediction = np.empty((len(predictors), 2), dtype=np.float64)
    with torch.inference_mode():
        for start in range(0, len(predictors), 4096):
            stop = min(start + 4096, len(predictors))
            features = torch.from_numpy(predictors[start:stop]).to(device)
            prediction[start:stop] = model(features).cpu().numpy() * 20.0
    return prediction


def fit_neural_correction(
    *,
    feature_dir: str | Path,
    ri_model_dir: str | Path,
    output_dir: str | Path,
    system: str,
    ri_positive_weight: float = 1.0,
    epochs: int = 60,
    device: str = "cuda",
) -> dict[str, Any]:
    """Fit a neural intensity correction, then select 2023-only blend weights.

    Parameters
    ----------
    feature_dir
        Audited causal features with excluded-storm first-stage fitting offsets.
    ri_model_dir
        First-screen RI classifier and its already selected probability weight.
    output_dir
        New directory for final weights, normalisation, predictions, and audit.
    system
        ``fix_only`` excludes satellite features; ``full`` retains them.
    ri_positive_weight
        Fixed multiplier for RI-positive fitting wind losses, either 1 or 2.
        RI labels never enter the predictors or inference-time weighting.
    epochs
        Predetermined optimisation length. No intermediate checkpoints are saved.
    device
        Torch device. Production uses CUDA; CPU is permitted for essential tests.

    Returns
    -------
    dict
        Training provenance, matched validation scores, and selection audit.

    Raises
    ------
    PreprocessingError
        If temporal roles, baseline identity, arrays, or arguments are invalid.
    """
    if (
        system not in {"fix_only", "full"}
        or ri_positive_weight not in {1.0, 2.0}
        or epochs < 1
    ):
        raise PreprocessingError("neural correction arguments are invalid")
    frame, arrays, feature_audit = load_correction_features(feature_dir)
    roles, storms = frame["storm_temporal_role"].to_numpy(), frame["storm_id"].to_numpy()
    fit, calibration = roles == "fit", roles == "calibration"
    names = feature_audit["feature_names"]
    if (
        feature_audit.get("feature_kind") != "crossfit_stacking"
        or set(roles) != {"fit", "calibration"}
        or set(storms[fit]) & set(storms[calibration])
        or any(not 2016 <= int(storm[-4:]) <= 2022 for storm in set(storms[fit]))
        or any(not str(storm).endswith("2023") for storm in set(storms[calibration]))
        or arrays["predictors"].shape != (len(frame), len(names))
        or arrays["targets"].shape != (len(frame), 3)
        or arrays["offset"].shape != (len(frame), 2)
        or not np.isfinite(arrays["targets"][:, :2]).all()
        or not np.isfinite(arrays["offset"]).all()
        or np.isinf(arrays["predictors"]).any()
        or not np.array_equal(arrays["offset"][calibration], arrays["blend"][calibration, :2])
    ):
        raise PreprocessingError("neural correction roles, offsets, or arrays are invalid")
    ri_root = confine(ri_model_dir, must_exist=True)
    ri_audit = json.loads((ri_root / "audit.json").read_text())
    if (
        ri_audit["system"] != system
        or ri_audit["storms_by_role"] != feature_audit["storms_by_role"]
        or _sha256(ri_root / "model.joblib") != ri_audit["artifacts"]["model.joblib"]
    ):
        raise PreprocessingError("neural correction RI model identity is invalid")
    ri_model = joblib.load(ri_root / "model.joblib")
    if names[: len(ri_model["feature_names"])] != ri_model["feature_names"]:
        raise PreprocessingError("neural correction RI feature order is invalid")
    support = np.isfinite(arrays["predictors"][fit]).any(axis=0)
    columns = np.asarray(
        [
            index
            for index, name in enumerate(names)
            if support[index] and (system == "full" or not name.startswith("sat_"))
        ]
    )
    predictors, statistics = _normalise_features(arrays["predictors"], fit, columns)
    weights = np.repeat(_storm_weights(storms[fit])[:, None], 2, axis=1)
    weights[arrays["targets"][fit, 2] == 1.0, 0] *= ri_positive_weight
    weights /= weights.mean(axis=0)
    training_device = torch.device(device)
    if training_device.type == "cuda" and not torch.cuda.is_available():
        raise PreprocessingError("neural correction CUDA worker has no visible GPU")
    model, history = _fit_network(
        predictors[fit],
        arrays["targets"][fit, :2] - arrays["offset"][fit],
        weights,
        epochs=epochs,
        device=training_device,
    )
    targets, baseline, validation_storms = (
        arrays["targets"][calibration],
        arrays["blend"][calibration],
        storms[calibration],
    )
    raw_prediction = baseline.copy()
    raw_prediction[:, :2] = np.clip(
        arrays["offset"][calibration]
        + _predict_residuals(model, predictors[calibration], training_device),
        [5.0, 850.0],
        [200.0, 1025.0],
    )
    ri_weight = float(ri_model["weights"][2])
    probability = ri_model["ri_classifier"].predict_proba(
        arrays["predictors"][calibration][:, ri_model["ri_feature_columns"]]
    )[:, 1]
    raw_prediction[:, 2] = ri_weight * probability + (1.0 - ri_weight) * baseline[:, 2]
    reference = score_correction(validation_storms, targets, baseline)
    grid = []
    for wind_weight, pressure_weight in itertools.product(WEIGHT_GRID, repeat=2):
        blend_weights = np.asarray([wind_weight, pressure_weight, 1.0])
        prediction = blend_weights * raw_prediction + (1.0 - blend_weights) * baseline
        scores = score_correction(validation_storms, targets, prediction)
        ratios = _relative_scores(scores, reference)
        grid.append(
            {
                "wind_weight": wind_weight,
                "pressure_weight": pressure_weight,
                **scores,
                "worst_ratio": max(ratios.values()),
                "mean_ratio": float(np.mean(list(ratios.values()))),
                "metrics_improved_at_least_5pct": sum(
                    value <= 0.95 for value in ratios.values()
                ),
            }
        )
    selected = min(
        grid,
        key=lambda row: (
            row["worst_ratio"],
            row["mean_ratio"],
            row["wind_weight"],
            row["pressure_weight"],
        ),
    )
    blend_weights = np.asarray([selected["wind_weight"], selected["pressure_weight"], 1.0])
    prediction = blend_weights * raw_prediction + (1.0 - blend_weights) * baseline
    validation_frame = frame.loc[calibration].copy()
    for column, variable in enumerate(("wind_kt", "pressure_hpa", "ri_probability")):
        validation_frame[f"raw_correction_{variable}"] = raw_prediction[:, column]
        validation_frame[f"selected_correction_{variable}"] = prediction[:, column]
        validation_frame[f"blend_{variable}"] = baseline[:, column]
    destination = confine(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    torch.save(
        {"state_dict": {name: tensor.cpu() for name, tensor in model.state_dict().items()}},
        destination / "intensity.pt",
    )
    np.savez(destination / "normalization.npz", **statistics)
    joblib.dump(
        {
            "ri_classifier": ri_model["ri_classifier"],
            "ri_feature_columns": ri_model["ri_feature_columns"],
            "ri_weight": ri_weight,
        },
        destination / "ri-model.joblib",
    )
    validation_frame.to_csv(destination / "validation-predictions.csv", index=False)
    pd.DataFrame(grid).to_csv(destination / "validation-weight-grid.csv", index=False)
    pd.DataFrame(history).to_csv(destination / "fit-history.csv", index=False)
    report = {
        "schema": "aifs_tcint.neural_correction.v1",
        "seed": 42,
        "system": system,
        "architecture": "linear plus 128/128 SiLU MLP, LayerNorm, dropout 0.1",
        "epochs": epochs,
        "optimizer": {"name": "AdamW", "learning_rate": 3e-4, "weight_decay": 0.01},
        "loss": "Huber, 5 physical-unit transition, two residuals divided by 20",
        "batch_size": 512,
        "ri_positive_wind_loss_weight": ri_positive_weight,
        "normalization_fit_storms": sorted(set(storms[fit])),
        "feature_count": len(columns),
        "input_features_with_masks": predictors.shape[1],
        "feature_names": names,
        "selection_role": "calibration",
        "calibration_rows_used_for_optimization": 0,
        "test_rows_used": 0,
        "intermediate_checkpoints_saved": 0,
        "storms_by_role": feature_audit["storms_by_role"],
        "device": (
            torch.cuda.get_device_name(training_device)
            if training_device.type == "cuda"
            else str(training_device)
        ),
        "reference": reference,
        "raw_correction": score_correction(validation_storms, targets, raw_prediction),
        "selected": selected,
        "ri_probability_weight": ri_weight,
        "ri_head_retrained_or_recalibrated": False,
        "sources": {
            str(path): _sha256(path)
            for path in (
                confine(feature_dir) / "audit.json",
                ri_root / "audit.json",
                Path(__file__),
                Path(__file__).with_name("correction_features.py"),
                Path(__file__).with_name("correction_models.py"),
            )
        },
        "artifacts": {
            name: _sha256(destination / name)
            for name in (
                "intensity.pt",
                "normalization.npz",
                "ri-model.joblib",
                "validation-predictions.csv",
                "validation-weight-grid.csv",
                "fit-history.csv",
            )
        },
    }
    (destination / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"output": str(destination), "selected": selected}), flush=True)
    return report
