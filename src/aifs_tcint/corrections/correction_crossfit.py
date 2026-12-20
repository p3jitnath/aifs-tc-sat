"""Excluded-storm GBM/CNN forecasts for training a stacked intensity correction."""

from __future__ import annotations

import atexit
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
from sklearn.ensemble import GradientBoostingRegressor
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..baseline.baseline_dataset import BASELINE_SCALAR_FEATURE_COUNT
from ..baseline.baseline_models import (
    PatchResidualCNN,
    _float_column,
    _sample_weights,
    _standardize_cnn_inputs,
    load_baseline_data,
)
from ..data.preprocessing import PreprocessingError
from ..paths import confine
from .correction_features import _sha256

CROSSFIT_INPUT_SCHEMA = "aifs_tcint.correction_crossfit_input.v1"
CROSSFIT_FOLDS = 5


def assign_crossfit_storms(frame: pd.DataFrame) -> dict[str, int]:
    """Assign fitting storms to five deterministic seed-42 exclusion folds.

    Parameters
    ----------
    frame
        Sample metadata containing storm identifiers and temporal roles.

    Returns
    -------
    dict
        Fold index per 2016–2022 fitting storm. Calibration storms are excluded.

    Raises
    ------
    PreprocessingError
        If roles conflict, test rows are supplied, or fitting years are invalid.
    """
    if not set(frame["temporal_role"]) <= {"fit", "calibration"}:
        raise PreprocessingError("cross-fitting cannot use test rows")
    if (frame.groupby("storm_id")["temporal_role"].nunique() != 1).any():
        raise PreprocessingError("cross-fitting storm roles conflict")
    storms = sorted(frame.loc[frame["temporal_role"] == "fit", "storm_id"].unique())
    if len(storms) < CROSSFIT_FOLDS or any(
        not 2016 <= int(storm[-4:]) <= 2022 for storm in storms
    ):
        raise PreprocessingError("cross-fitting needs at least five 2016–2022 storms")
    shuffled = np.random.default_rng(42).permutation(storms)
    return {
        str(storm): fold
        for fold, members in enumerate(np.array_split(shuffled, CROSSFIT_FOLDS))
        for storm in members
    }


def prepare_crossfit_inputs(
    *,
    dataset_dir: str | Path,
    baseline_model_dir: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Cache verified fitting-only patches and lock the first-stage recipe.

    Parameters
    ----------
    dataset_dir
        Immutable original fitting/calibration baseline dataset.
    baseline_model_dir
        Original selected-model directory supplying tree counts and epoch counts.
    output_dir
        New workspace cache shared by the five fitting workers.

    Returns
    -------
    dict
        Cache audit binding input hashes, assignments, and fixed hyperparameters.

    Raises
    ------
    PreprocessingError
        If input models, sample roles, or the baseline recipe are inconsistent.
    """
    baseline_root = confine(baseline_model_dir, must_exist=True)
    baseline_audit = json.loads((baseline_root / "audit.json").read_text())
    if not baseline_audit.get("complete") or baseline_audit.get("seed") != 42:
        raise PreprocessingError("cross-fitting requires the completed seed-42 baseline")
    for name, expected in baseline_audit["artifacts"].items():
        if _sha256(confine(baseline_root / name, must_exist=True)) != expected:
            raise PreprocessingError("cross-fitting baseline model hash mismatch")
    baseline = load_baseline_data(dataset_dir)
    frame = pd.DataFrame(baseline.rows)
    assignments = assign_crossfit_storms(frame)
    indices = np.flatnonzero(frame["temporal_role"].to_numpy() == "fit")
    fitting_frame = frame.iloc[indices].copy()
    fitting_frame.insert(0, "sample_index", indices)
    fitting_frame["crossfit_fold"] = fitting_frame["storm_id"].map(assignments)
    destination = confine(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    fitting_frame.to_csv(destination / "samples.csv", index=False)
    np.save(destination / "patches.npy", baseline.patches[indices], allow_pickle=False)
    np.savez(
        destination / "scalars-targets.npz",
        features=baseline.features[indices],
        targets=np.column_stack(
            [
                _float_column(baseline.rows, f"{variable}_residual_{unit}")[indices]
                for variable, unit in (("wind", "kt"), ("pressure", "hpa"))
            ]
        ),
        raw=np.column_stack(
            [
                _float_column(baseline.rows, f"raw_aifs_{variable}_{unit}")[indices]
                for variable, unit in (("wind", "kt"), ("pressure", "hpa"))
            ]
        ),
        weights=_sample_weights(baseline.rows, indices),
    )
    recipe = {
        variable: {
            "gbm_estimators": baseline_audit["diagnostics"][variable]["gbm"][
                "selected_estimators"
            ],
            "cnn_epochs": baseline_audit["diagnostics"][variable]["cnn"]["best_epoch"],
        }
        for variable in ("wind", "pressure")
    }
    audit = {
        "schema": CROSSFIT_INPUT_SCHEMA,
        "seed": 42,
        "folds": CROSSFIT_FOLDS,
        "samples": len(fitting_frame),
        "storm_folds": assignments,
        "recipe": recipe,
        "calibration_samples_cached": 0,
        "test_samples_cached": 0,
        "sources": {
            str(path): _sha256(path)
            for path in (
                confine(dataset_dir) / "audit.json",
                baseline_root / "audit.json",
                Path(__file__),
                Path(__file__).parents[1] / "baseline" / "baseline_models.py",
            )
        },
        "artifacts": {
            name: _sha256(destination / name)
            for name in ("samples.csv", "patches.npy", "scalars-targets.npz")
        },
    }
    (destination / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(
        json.dumps(
            {
                "cache": str(destination),
                "samples": len(fitting_frame),
                "storms": len(assignments),
                "recipe": recipe,
            }
        ),
        flush=True,
    )
    return audit


def _fixed_epoch_cnn(
    scaled_patches: np.ndarray,
    scaled_scalars: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    fit_indices: np.ndarray,
    *,
    epochs: int,
    device: torch.device,
) -> PatchResidualCNN:
    """Fit the original CNN recipe without inspecting excluded-storm targets."""
    if not os.environ.get("TMPDIR"):
        raise PreprocessingError("cross-fitted CNN training requires a workspace TMPDIR")
    confine(os.environ["TMPDIR"], must_exist=True)
    confine(tempfile.gettempdir(), must_exist=True)
    torch.manual_seed(42)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = PatchResidualCNN(scaled_scalars.shape[1])
    # The encoder input is 16x16 here: fixed pooling is adaptive-pool equivalent
    # and supports deterministic CUDA backward, unlike the adaptive implementation.
    model.encoder[5] = nn.AvgPool2d(kernel_size=4, stride=4)
    model.to(device)
    dataset = TensorDataset(
        torch.from_numpy(scaled_patches[fit_indices]),
        torch.from_numpy(scaled_scalars[fit_indices]),
        torch.from_numpy(target[fit_indices]),
        torch.from_numpy(weights[fit_indices]),
    )
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
        pin_memory=device.type == "cuda",
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    # PyTorch 2.6 lazily creates this process-lifetime directory through Adam's
    # imports. Explicit exit cleanup avoids its implicit-cleanup ResourceWarning.
    instantiator = sys.modules.get("torch.distributed.nn.jit.instantiator")
    if instantiator is not None:
        confine(instantiator._TEMP_DIR.name, must_exist=True)
        atexit.register(instantiator._TEMP_DIR.cleanup)
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_weight = 0.0, 0.0
        for batch in loader:
            patches, scalars, labels, batch_weight = (
                tensor.to(device, non_blocking=True) for tensor in batch
            )
            losses = nn.functional.huber_loss(
                model(patches, scalars), labels, reduction="none"
            )
            loss = (losses * batch_weight).sum() / batch_weight.sum()
            if not torch.isfinite(loss):
                raise PreprocessingError("cross-fitted CNN loss is nonfinite")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float((losses.detach() * batch_weight).sum().cpu())
            total_weight += float(batch_weight.sum().cpu())
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "epochs": epochs,
                    "weighted_training_huber": total_loss / total_weight,
                }
            ),
            flush=True,
        )
    return model


def fit_crossfit_fold(
    *,
    cache_dir: str | Path,
    output_dir: str | Path,
    fold: int,
) -> dict[str, Any]:
    """Fit both first-stage models and predict one wholly excluded storm fold.

    Parameters
    ----------
    cache_dir
        Verified fitting-only input cache and fixed model recipe.
    output_dir
        New directory for final fold models, predictions, and exclusion audit.
    fold
        Excluded fold index, from zero through four.

    Returns
    -------
    dict
        Predictions, model hashes, and proof of disjoint fitting/prediction storms.

    Raises
    ------
    PreprocessingError
        If CUDA, input integrity, or excluded-storm invariants are unavailable.
    """
    if fold not in range(CROSSFIT_FOLDS) or not torch.cuda.is_available():
        raise PreprocessingError("cross-fitting requires a valid fold and allocated CUDA GPU")
    root = confine(cache_dir, must_exist=True)
    audit = json.loads((root / "audit.json").read_text())
    if audit["schema"] != CROSSFIT_INPUT_SCHEMA:
        raise PreprocessingError("cross-fitting input schema is unsupported")
    for name, expected in audit["artifacts"].items():
        if _sha256(confine(root / name, must_exist=True)) != expected:
            raise PreprocessingError("cross-fitting cache hash mismatch")
    frame = pd.read_csv(root / "samples.csv", keep_default_na=False)
    assignments = assign_crossfit_storms(frame)
    if assignments != audit["storm_folds"] or set(frame["temporal_role"]) != {"fit"}:
        raise PreprocessingError(
            "cross-fitting cache contains non-fitting or reassigned storms"
        )
    assigned = frame["storm_id"].map(assignments).to_numpy()
    if not np.array_equal(assigned, frame["crossfit_fold"].to_numpy()):
        raise PreprocessingError("cross-fitting row folds disagree with complete-storm folds")
    fitting, excluded = np.flatnonzero(assigned != fold), np.flatnonzero(assigned == fold)
    fitting_storms = sorted(frame.iloc[fitting]["storm_id"].unique())
    excluded_storms = sorted(frame.iloc[excluded]["storm_id"].unique())
    if not len(fitting) or not len(excluded) or set(fitting_storms) & set(excluded_storms):
        raise PreprocessingError("cross-fitting has an empty or overlapping storm partition")
    patches = np.load(root / "patches.npy", mmap_mode="r", allow_pickle=False)
    with np.load(root / "scalars-targets.npz", allow_pickle=False) as payload:
        features, targets, raw, weights = (
            payload[name].copy() for name in ("features", "targets", "raw", "weights")
        )
    scaled_patches, scaled_scalars, statistics = _standardize_cnn_inputs(
        patches,
        features[:, :BASELINE_SCALAR_FEATURE_COUNT],
        fitting,
    )
    device = torch.device("cuda")
    predictions = frame.iloc[excluded][
        ["sample_index", "sample_id", "storm_id", "crossfit_fold"]
    ].copy()
    models = {}
    for column, variable, limits in (
        (0, "wind", (5.0, 200.0)),
        (1, "pressure", (850.0, 1025.0)),
    ):
        recipe = audit["recipe"][variable]
        print(
            json.dumps(
                {
                    "fold": fold,
                    "variable": variable,
                    "fit_samples": len(fitting),
                    "excluded_samples": len(excluded),
                    "recipe": recipe,
                }
            ),
            flush=True,
        )
        gbm = GradientBoostingRegressor(
            loss="huber",
            n_estimators=recipe["gbm_estimators"],
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
        )
        gbm.fit(features[fitting], targets[fitting, column], sample_weight=weights[fitting])
        cnn = _fixed_epoch_cnn(
            scaled_patches,
            scaled_scalars,
            targets[:, column],
            weights,
            fitting,
            epochs=recipe["cnn_epochs"],
            device=device,
        )
        cnn.eval()
        residual = np.empty(len(excluded), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(excluded), 256):
                batch = excluded[start : start + 256]
                residual[start : start + len(batch)] = (
                    cnn(
                        torch.from_numpy(scaled_patches[batch]).to(device),
                        torch.from_numpy(scaled_scalars[batch]).to(device),
                    )
                    .cpu()
                    .numpy()
                )
        gbm_absolute = raw[excluded, column] + gbm.predict(features[excluded])
        cnn_absolute = raw[excluded, column] + residual
        for name, values in (
            ("gbm", gbm_absolute),
            ("cnn", cnn_absolute),
            ("blend", 0.6 * gbm_absolute + 0.4 * cnn_absolute),
        ):
            predictions[f"{name}_{variable}"] = np.clip(values, *limits).astype(np.float32)
        models[variable] = {
            "gbm": gbm,
            "cnn_state": {
                key: value.detach().cpu().clone() for key, value in cnn.state_dict().items()
            },
        }
    destination = confine(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    predictions.to_csv(destination / "predictions.csv", index=False)
    for variable, fitted in models.items():
        joblib.dump(fitted["gbm"], destination / f"{variable}-gbm.joblib")
        torch.save(fitted["cnn_state"], destination / f"{variable}-cnn.pt")
    np.savez(destination / "cnn-statistics.npz", **statistics)
    artifact_names = [
        "predictions.csv",
        "cnn-statistics.npz",
        *(
            f"{variable}-{model}.{extension}"
            for variable in ("wind", "pressure")
            for model, extension in (("gbm", "joblib"), ("cnn", "pt"))
        ),
    ]
    report = {
        "schema": "aifs_tcint.correction_crossfit_fold.v1",
        "fold": fold,
        "seed": 42,
        "fit_storms": fitting_storms,
        "excluded_storms": excluded_storms,
        "fit_samples": len(fitting),
        "excluded_samples": len(excluded),
        "recipe": audit["recipe"],
        "normalization_fit_storms": fitting_storms,
        "held_out_targets_used_for_training_or_selection": False,
        "calibration_samples_used": 0,
        "test_samples_used": 0,
        "cnn_device": torch.cuda.get_device_name(),
        "cnn_pooling": "fixed 4x4 average pooling, equivalent for the 16x16 encoder map",
        "sources": {
            str(path): _sha256(path)
            for path in (
                root / "audit.json",
                Path(__file__),
                Path(__file__).parents[1] / "baseline" / "baseline_models.py",
            )
        },
        "artifacts": {name: _sha256(destination / name) for name in artifact_names},
    }
    (destination / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(destination),
                "excluded_samples": len(excluded),
                "excluded_storms": len(excluded_storms),
            }
        ),
        flush=True,
    )
    return report
