"""Fit the AIFS-TC residual baseline for wind and central pressure.

The boosted trees and patch CNN follow the approach of Anna Allen et al.
(2026), "AIFS-TC: A simple correction competitive with the operational
frontier for tropical cyclone intensity forecasting",
https://arxiv.org/abs/2608.09959.

This independent implementation learns residuals against raw AIFS and blends
the corrected estimates with weights of 0.6 for the trees and 0.4 for the CNN.
The storm partitions, training runs and reported scores belong to this project.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import os
import random
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from netCDF4 import Dataset
from sklearn.ensemble import GradientBoostingRegressor
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ..data.multiyear_splits import MULTIYEAR_SPLIT_SCHEMA
from ..data.preprocessing import PreprocessingError
from ..data.splits_2023 import FOLD_SCHEMA
from ..paths import confine, workspace_root
from .baseline_dataset import (
    BASELINE_DATASET_SCHEMA,
    BASELINE_SCALAR_FEATURE_COUNT,
    MULTIYEAR_BASELINE_DATASET_SCHEMA,
)

BASELINE_RUN_SCHEMA = "aifs_tcint.clean_room_baseline_oof_2023.v3"
TEMPORAL_BASELINE_RUN_SCHEMA = "aifs_tcint.clean_room_baseline_temporal.v1"
TEMPORAL_BASELINE_TEST_SCHEMA = "aifs_tcint.clean_room_baseline_temporal_test.v1"
WIND_LIMITS = (5.0, 200.0)
PRESSURE_LIMITS = (850.0, 1025.0)
BLEND_WEIGHTS = {"gbm": 0.6, "cnn": 0.4}
PREDICTION_COLUMNS = (
    "sample_id",
    "storm_id",
    "outer_fold",
    "valid_time",
    "lead_hours",
    "observed_wind_kt",
    "raw_aifs_wind_kt",
    "gbm_wind_kt",
    "cnn_wind_kt",
    "blend_wind_kt",
    "observed_pressure_hpa",
    "raw_aifs_pressure_hpa",
    "gbm_pressure_hpa",
    "cnn_pressure_hpa",
    "blend_pressure_hpa",
)
TEMPORAL_PREDICTION_COLUMNS = tuple(
    "temporal_role" if name == "outer_fold" else name for name in PREDICTION_COLUMNS
)


@dataclass(frozen=True)
class BaselineData:
    """Validated sample metadata, engineered features, and forecast patches."""

    rows: tuple[dict[str, str], ...]
    features: np.ndarray
    patches: np.ndarray
    audit: dict[str, Any]


class PatchResidualCNN(nn.Module):
    """Small disclosed-style CNN for one scalar intensity residual."""

    def __init__(self, scalar_feature_count: int = BASELINE_SCALAR_FEATURE_COUNT) -> None:
        """Initialize the instance with its configured inputs."""
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(20, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.regressor = nn.Sequential(
            nn.Linear(32 * 4 * 4 + scalar_feature_count, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, patches: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        """Predict one residual from patch and scalar features."""
        encoded = self.encoder(patches).flatten(1)
        return self.regressor(torch.cat((encoded, scalars), dim=1)).squeeze(1)


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_json(path: Path, label: str) -> dict[str, Any]:
    """Decode the stored JSON document."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreprocessingError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise PreprocessingError(f"{label} is not a JSON object")
    return payload


def _required_file(path: Path, label: str) -> Path:
    """Check that a required model input is a regular file."""
    source = confine(path, must_exist=True)
    if source.is_symlink() or not source.is_file():
        raise PreprocessingError(f"{label} must be a regular workspace file")
    return source


def load_baseline_data(dataset_dir: str | Path) -> BaselineData:
    """Load and verify the immutable Phase 3 dataset, including patch identity."""
    root = confine(dataset_dir, must_exist=True)
    audit_path = _required_file(root / "audit.json", "baseline audit")
    samples_path = _required_file(root / "samples.csv", "baseline samples")
    features_path = _required_file(root / "features.npy", "baseline features")
    audit = _read_json(audit_path, "baseline audit")
    if audit.get("schema") not in {
        BASELINE_DATASET_SCHEMA,
        MULTIYEAR_BASELINE_DATASET_SCHEMA,
    }:
        raise PreprocessingError("baseline dataset schema is not supported")
    freeze_record = audit.get("model_selection_freeze")
    if "test" in audit.get("temporal_roles", []) and freeze_record is None:
        raise PreprocessingError("test baseline data requires a model-selection freeze")
    if freeze_record is not None:
        from ..corrections.model_selection import verify_temporal_roles

        verify_temporal_roles({}, freeze_record)
    artifacts = audit.get("artifacts")
    if (
        not isinstance(artifacts, dict)
        or artifacts.get("samples_sha256") != _sha256(samples_path)
        or artifacts.get("features_sha256") != _sha256(features_path)
    ):
        raise PreprocessingError("baseline dataset artifact hash mismatch")
    with samples_path.open(encoding="utf-8", newline="") as handle:
        rows = tuple(csv.DictReader(handle))
    if audit["schema"] == MULTIYEAR_BASELINE_DATASET_SCHEMA:
        from ..corrections.model_selection import verify_temporal_roles

        roles_by_storm = {}
        for row in rows:
            role = roles_by_storm.setdefault(row["storm_id"], row["temporal_role"])
            if role != row["temporal_role"]:
                raise PreprocessingError("baseline storm has conflicting temporal roles")
        verify_temporal_roles(
            roles_by_storm, freeze_record
        )
    features = np.load(features_path, allow_pickle=False)
    if features.shape != (len(rows), audit.get("feature_count")):
        raise PreprocessingError("baseline sample and feature dimensions disagree")

    patch_cache: dict[Path, np.ndarray] = {}
    input_artifacts = audit.get("input_artifacts")
    if input_artifacts is not None:
        if not isinstance(input_artifacts, dict) or any(
            row["patch_uri"] not in input_artifacts for row in rows
        ):
            raise PreprocessingError("baseline CNN input artifact inventory is incomplete")
        for uri, checksum in input_artifacts.items():
            source = _required_file(workspace_root() / uri, "baseline CNN input")
            if _sha256(source) != checksum:
                raise PreprocessingError("baseline CNN input artifact hash mismatch")
    patches: list[np.ndarray] = []
    for row in rows:
        patch_path = _required_file(workspace_root() / row["patch_uri"], "forecast patch")
        if patch_path not in patch_cache:
            with Dataset(patch_path) as dataset:
                patch_cache[patch_path] = np.asarray(
                    dataset.variables["forecast_patch"][:], dtype=np.float32
                )
        try:
            patch = patch_cache[patch_path][int(row["patch_time_index"])]
        except (IndexError, ValueError) as exc:
            raise PreprocessingError("baseline patch time index is invalid") from exc
        if patch.shape != (20, 32, 32) or not np.isfinite(patch).all():
            raise PreprocessingError("baseline forecast patch is invalid")
        patches.append(patch)
    return BaselineData(rows, features.astype(np.float32), np.stack(patches), audit)


def _float_column(rows: Iterable[dict[str, str]], name: str) -> np.ndarray:
    """Read a named numeric feature as a floating-point array."""
    try:
        values = np.asarray([float(row[name]) for row in rows], dtype=np.float32)
    except (KeyError, ValueError) as exc:
        raise PreprocessingError(f"baseline column {name} is missing or invalid") from exc
    if not np.isfinite(values).all():
        raise PreprocessingError(f"baseline column {name} is not finite")
    return values


def _sample_weights(rows: tuple[dict[str, str], ...], indices: np.ndarray) -> np.ndarray:
    """Construct observation weights for fitting the baseline."""
    return np.asarray(
        [2.0 if rows[index]["ri_label"] == "1" else 1.0 for index in indices],
        dtype=np.float32,
    )


def _storm_balanced_mae(
    rows: tuple[dict[str, str], ...],
    indices: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
) -> float:
    """Average the within-cyclone mean absolute errors."""
    errors: dict[str, list[float]] = {}
    for index, observed, predicted in zip(indices, truth, prediction, strict=True):
        errors.setdefault(rows[index]["storm_id"], []).append(abs(float(observed - predicted)))
    return float(np.mean([np.mean(values) for values in errors.values()]))


def _fit_gbm(
    features: np.ndarray,
    target: np.ndarray,
    rows: tuple[dict[str, str], ...],
    fit_indices: np.ndarray,
    validation_indices: np.ndarray,
    seed: int,
) -> tuple[GradientBoostingRegressor, dict[str, Any]]:
    """Fit GBM."""
    candidates = (100, 200)
    validation_scores: dict[int, float] = {}
    for estimators in candidates:
        candidate = GradientBoostingRegressor(
            loss="huber",
            n_estimators=estimators,
            max_depth=3,
            learning_rate=0.05,
            random_state=seed,
        )
        candidate.fit(
            features[fit_indices],
            target[fit_indices],
            sample_weight=_sample_weights(rows, fit_indices),
        )
        validation_scores[estimators] = _storm_balanced_mae(
            rows,
            validation_indices,
            target[validation_indices],
            candidate.predict(features[validation_indices]),
        )
    selected = min(candidates, key=lambda value: (validation_scores[value], value))
    model = GradientBoostingRegressor(
        loss="huber",
        n_estimators=selected,
        max_depth=3,
        learning_rate=0.05,
        random_state=seed,
    )
    model.fit(
        features[fit_indices],
        target[fit_indices],
        sample_weight=_sample_weights(rows, fit_indices),
    )
    return model, {
        "candidate_estimators": list(candidates),
        "validation_storm_balanced_mae": validation_scores,
        "selected_estimators": selected,
    }


def _standardize_cnn_inputs(
    patches: np.ndarray, scalars: np.ndarray, fit_indices: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Standardize CNN inputs."""
    patch_mean = patches[fit_indices].mean(axis=(0, 2, 3), keepdims=True)
    patch_scale = patches[fit_indices].std(axis=(0, 2, 3), keepdims=True)
    patch_scale[patch_scale < 1e-6] = 1.0
    scalar_mean = scalars[fit_indices].mean(axis=0, keepdims=True)
    scalar_scale = scalars[fit_indices].std(axis=0, keepdims=True)
    scalar_scale[scalar_scale < 1e-6] = 1.0
    return (
        ((patches - patch_mean) / patch_scale).astype(np.float32),
        ((scalars - scalar_mean) / scalar_scale).astype(np.float32),
        {
            "patch_mean": patch_mean,
            "patch_scale": patch_scale,
            "scalar_mean": scalar_mean,
            "scalar_scale": scalar_scale,
        },
    )


def _fit_cnn(
    patches: np.ndarray,
    scalars: np.ndarray,
    target: np.ndarray,
    rows: tuple[dict[str, str], ...],
    fit_indices: np.ndarray,
    validation_indices: np.ndarray,
    seed: int,
    epochs: int,
) -> tuple[PatchResidualCNN, dict[str, np.ndarray], dict[str, Any]]:
    """Fit CNN."""
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    scaled_patches, scaled_scalars, statistics = _standardize_cnn_inputs(
        patches, scalars, fit_indices
    )
    dataset = TensorDataset(
        torch.from_numpy(scaled_patches[fit_indices]),
        torch.from_numpy(scaled_scalars[fit_indices]),
        torch.from_numpy(target[fit_indices]),
        torch.from_numpy(_sample_weights(rows, fit_indices)),
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=32, shuffle=True, generator=generator)
    model = PatchResidualCNN(scalars.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_function = nn.HuberLoss(reduction="none")
    best_score = math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    patience = 5
    epochs_without_improvement = 0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch_patches, batch_scalars, batch_target, batch_weight in loader:
            optimizer.zero_grad()
            losses = loss_function(model(batch_patches, batch_scalars), batch_target)
            loss = (losses * batch_weight).sum() / batch_weight.sum()
            loss.backward()
            optimizer.step()
        prediction = _predict_cnn(
            model, scaled_patches[validation_indices], scaled_scalars[validation_indices]
        )
        score = _storm_balanced_mae(
            rows, validation_indices, target[validation_indices], prediction
        )
        if score < best_score - 1e-6:
            best_score = score
            best_epoch = epoch
            best_state = {
                name: value.detach().clone() for name, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break
    if best_state is None:
        raise PreprocessingError("CNN training did not produce a finite validation state")
    model.load_state_dict(best_state)
    return (
        model,
        statistics,
        {
            "best_epoch": best_epoch,
            "epochs_run": epoch,
            "validation_storm_balanced_mae": best_score,
            "patience": patience,
        },
    )


def _predict_cnn(
    model: PatchResidualCNN, patches: np.ndarray, scalars: np.ndarray
) -> np.ndarray:
    """Predict CNN."""
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(patches), torch.from_numpy(scalars)).numpy()


def _apply_cnn_statistics(
    patches: np.ndarray, scalars: np.ndarray, statistics: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Apply CNN statistics."""
    return (
        ((patches - statistics["patch_mean"]) / statistics["patch_scale"]).astype(np.float32),
        ((scalars - statistics["scalar_mean"]) / statistics["scalar_scale"]).astype(
            np.float32
        ),
    )


def _fit_baseline_models(
    data: BaselineData,
    fit_indices: np.ndarray,
    validation_indices: np.ndarray,
    prediction_indices: np.ndarray,
    *,
    seed: int,
    cnn_epochs: int,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, dict[str, np.ndarray]]]:
    """Fit both residual targets and predict one declared partition."""
    wind_target = _float_column(data.rows, "wind_residual_kt")
    pressure_target = _float_column(data.rows, "pressure_residual_hpa")
    models: dict[str, Any] = {}
    diagnostics: dict[str, Any] = {}
    predictions: dict[str, dict[str, np.ndarray]] = {}
    for target_name, target in (("wind", wind_target), ("pressure", pressure_target)):
        target_seed = seed + (0 if target_name == "wind" else 1)
        gbm, gbm_diagnostics = _fit_gbm(
            data.features, target, data.rows, fit_indices, validation_indices, target_seed
        )
        cnn, statistics, cnn_diagnostics = _fit_cnn(
            data.patches,
            data.features[:, :BASELINE_SCALAR_FEATURE_COUNT],
            target,
            data.rows,
            fit_indices,
            validation_indices,
            target_seed,
            cnn_epochs,
        )
        scaled_patches, scaled_scalars = _apply_cnn_statistics(
            data.patches[prediction_indices],
            data.features[prediction_indices, :BASELINE_SCALAR_FEATURE_COUNT],
            statistics,
        )
        predictions[target_name] = {
            "gbm": gbm.predict(data.features[prediction_indices]),
            "cnn": _predict_cnn(cnn, scaled_patches, scaled_scalars),
        }
        models[target_name] = {"gbm": gbm, "cnn": cnn, "statistics": statistics}
        diagnostics[target_name] = {"gbm": gbm_diagnostics, "cnn": cnn_diagnostics}
    return models, diagnostics, predictions


def _baseline_prediction_rows(
    data: BaselineData,
    prediction_indices: np.ndarray,
    predictions: dict[str, dict[str, np.ndarray]],
    *,
    assignment_field: str,
    assignment_values: list[int | str],
) -> list[dict[str, Any]]:
    """Assemble clipped intensity predictions for one declared partition."""
    if len(assignment_values) != len(prediction_indices):
        raise PreprocessingError("baseline prediction assignments do not align")
    raw_wind = _float_column(data.rows, "raw_aifs_wind_kt")
    raw_pressure = _float_column(data.rows, "raw_aifs_pressure_hpa")
    observed_wind = _float_column(data.rows, "target_wind_kt")
    observed_pressure = _float_column(data.rows, "target_pressure_hpa")
    output_rows: list[dict[str, Any]] = []
    for offset, index in enumerate(prediction_indices):
        wind_gbm = raw_wind[index] + predictions["wind"]["gbm"][offset]
        wind_cnn = raw_wind[index] + predictions["wind"]["cnn"][offset]
        pressure_gbm = raw_pressure[index] + predictions["pressure"]["gbm"][offset]
        pressure_cnn = raw_pressure[index] + predictions["pressure"]["cnn"][offset]
        output_rows.append(
            {
                "sample_id": data.rows[index]["sample_id"],
                "storm_id": data.rows[index]["storm_id"],
                assignment_field: assignment_values[offset],
                "valid_time": data.rows[index]["valid_time"],
                "lead_hours": float(data.rows[index]["lead_hours"]),
                "observed_wind_kt": float(observed_wind[index]),
                "raw_aifs_wind_kt": float(raw_wind[index]),
                "gbm_wind_kt": float(np.clip(wind_gbm, *WIND_LIMITS)),
                "cnn_wind_kt": float(np.clip(wind_cnn, *WIND_LIMITS)),
                "blend_wind_kt": float(
                    np.clip(
                        BLEND_WEIGHTS["gbm"] * wind_gbm
                        + BLEND_WEIGHTS["cnn"] * wind_cnn,
                        *WIND_LIMITS,
                    )
                ),
                "observed_pressure_hpa": float(observed_pressure[index]),
                "raw_aifs_pressure_hpa": float(raw_pressure[index]),
                "gbm_pressure_hpa": float(np.clip(pressure_gbm, *PRESSURE_LIMITS)),
                "cnn_pressure_hpa": float(np.clip(pressure_cnn, *PRESSURE_LIMITS)),
                "blend_pressure_hpa": float(
                    np.clip(
                        BLEND_WEIGHTS["gbm"] * pressure_gbm
                        + BLEND_WEIGHTS["cnn"] * pressure_cnn,
                        *PRESSURE_LIMITS,
                    )
                ),
            }
        )
    return output_rows


def train_baseline_fold(
    data: BaselineData,
    protocol: dict[str, Any],
    *,
    seed: int = 20260804,
    cnn_epochs: int = 30,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    """Fit one outer-fold baseline using only its declared fit and validation storms."""
    outer_fold = int(protocol["outer_test_fold"])
    validation_fold = int(protocol["validation_calibration_fold"])
    fit_folds = set(int(value) for value in protocol["fit_folds"])
    fold_values = np.asarray([int(row["outer_fold"]) for row in data.rows])
    fit_indices = np.flatnonzero(np.isin(fold_values, list(fit_folds)))
    validation_indices = np.flatnonzero(fold_values == validation_fold)
    test_indices = np.flatnonzero(fold_values == outer_fold)
    if not len(fit_indices) or not len(validation_indices) or not len(test_indices):
        raise PreprocessingError("outer-fold protocol produced an empty partition")
    partition_storms = [
        {data.rows[index]["storm_id"] for index in indices}
        for indices in (fit_indices, validation_indices, test_indices)
    ]
    if any(
        partition_storms[left] & partition_storms[right]
        for left, right in ((0, 1), (0, 2), (1, 2))
    ):
        raise PreprocessingError("storm leakage across outer-fold partitions")

    models, diagnostics, predictions = _fit_baseline_models(
        data,
        fit_indices,
        validation_indices,
        test_indices,
        seed=seed + outer_fold * 10,
        cnn_epochs=cnn_epochs,
    )
    output_rows = _baseline_prediction_rows(
        data,
        test_indices,
        predictions,
        assignment_field="outer_fold",
        assignment_values=[outer_fold] * len(test_indices),
    )
    diagnostics["partition"] = {
        "outer_test_fold": outer_fold,
        "validation_fold": validation_fold,
        "fit_folds": sorted(fit_folds),
        "fit_storms": sorted(partition_storms[0]),
        "validation_storms": sorted(partition_storms[1]),
        "test_storms": sorted(partition_storms[2]),
        "fit_samples": len(fit_indices),
        "validation_samples": len(validation_indices),
        "test_samples": len(test_indices),
    }
    return output_rows, models, diagnostics


def _atomic_text(path: Path, content: str) -> None:
    """Publish the complete text through an atomic rename."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, path)


def _prediction_csv(
    rows: list[dict[str, Any]], columns: tuple[str, ...] = PREDICTION_COLUMNS
) -> str:
    """Serialize the held-out predictions in the required column order."""
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def _write_baseline_models(destination: Path, models: dict[str, Any]) -> list[Path]:
    """Write GBM, CNN, and normalization artifacts for both intensity targets."""
    artifact_paths: list[Path] = []
    for target_name in ("wind", "pressure"):
        gbm_path = destination / f"{target_name}-gbm.joblib"
        gbm_temporary = gbm_path.with_name(gbm_path.name + ".tmp")
        joblib.dump(models[target_name]["gbm"], gbm_temporary)
        os.replace(gbm_temporary, gbm_path)
        cnn_path = destination / f"{target_name}-cnn.pt"
        cnn_temporary = cnn_path.with_name(cnn_path.name + ".tmp")
        torch.save(models[target_name]["cnn"].state_dict(), cnn_temporary)
        os.replace(cnn_temporary, cnn_path)
        statistics_path = destination / f"{target_name}-cnn-statistics.npz"
        statistics_temporary = statistics_path.with_name(statistics_path.name + ".tmp")
        with statistics_temporary.open("wb") as handle:
            np.savez(handle, **models[target_name]["statistics"])
        os.replace(statistics_temporary, statistics_path)
        artifact_paths.extend((gbm_path, cnn_path, statistics_path))
    return artifact_paths


def _write_fold_artifact(
    destination: Path,
    predictions: list[dict[str, Any]],
    models: dict[str, Any],
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    """Write fold artifact."""
    destination.mkdir(parents=True, exist_ok=True)
    prediction_path = destination / "predictions.csv"
    _atomic_text(prediction_path, _prediction_csv(predictions))
    artifact_paths = [prediction_path, *_write_baseline_models(destination, models)]
    audit = {
        "schema": BASELINE_RUN_SCHEMA,
        "outer_fold": diagnostics["partition"]["outer_test_fold"],
        "rows": len(predictions),
        "diagnostics": diagnostics,
        "artifacts": {path.name: _sha256(path) for path in artifact_paths},
        "complete": True,
    }
    _atomic_text(
        destination / "audit.json", json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )
    return audit


def _load_complete_fold(destination: Path, expected_fold: int) -> list[dict[str, str]] | None:
    """Load complete fold."""
    audit_path = destination / "audit.json"
    if not audit_path.exists():
        return None
    audit = _read_json(audit_path, "baseline fold audit")
    if (
        audit.get("schema") != BASELINE_RUN_SCHEMA
        or audit.get("outer_fold") != expected_fold
        or audit.get("complete") is not True
    ):
        raise PreprocessingError(f"baseline fold {expected_fold} audit is invalid")
    artifacts = audit.get("artifacts")
    if not isinstance(artifacts, dict):
        raise PreprocessingError(f"baseline fold {expected_fold} lacks artifact hashes")
    for name, digest in artifacts.items():
        path = _required_file(destination / name, f"baseline fold {expected_fold} artifact")
        if _sha256(path) != digest:
            raise PreprocessingError(f"baseline fold {expected_fold} artifact hash mismatch")
    prediction_path = destination / "predictions.csv"
    with prediction_path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != audit.get("rows"):
        raise PreprocessingError(f"baseline fold {expected_fold} prediction count mismatch")
    return rows


def _predict_baseline_model_all(
    data: BaselineData, destination: Path
) -> dict[str, np.ndarray]:
    """Apply one already-verified baseline model to every dataset sample."""
    raw_wind = _float_column(data.rows, "raw_aifs_wind_kt")
    raw_pressure = _float_column(data.rows, "raw_aifs_pressure_hpa")
    predictions: dict[str, np.ndarray] = {}
    for target_name, raw_values, limits in (
        ("wind", raw_wind, WIND_LIMITS),
        ("pressure", raw_pressure, PRESSURE_LIMITS),
    ):
        gbm = joblib.load(destination / f"{target_name}-gbm.joblib")
        cnn = PatchResidualCNN(BASELINE_SCALAR_FEATURE_COUNT)
        state = torch.load(
            destination / f"{target_name}-cnn.pt",
            map_location="cpu",
            weights_only=True,
        )
        cnn.load_state_dict(state)
        with np.load(
            destination / f"{target_name}-cnn-statistics.npz", allow_pickle=False
        ) as statistics_file:
            statistics = {name: statistics_file[name] for name in statistics_file.files}
        scaled_patches, scaled_scalars = _apply_cnn_statistics(
            data.patches,
            data.features[:, :BASELINE_SCALAR_FEATURE_COUNT],
            statistics,
        )
        gbm_values = raw_values + gbm.predict(data.features)
        cnn_values = raw_values + _predict_cnn(cnn, scaled_patches, scaled_scalars)
        predictions[f"gbm_{target_name}"] = np.clip(gbm_values, *limits).astype(np.float32)
        predictions[f"cnn_{target_name}"] = np.clip(cnn_values, *limits).astype(np.float32)
        predictions[f"blend_{target_name}"] = np.clip(
            BLEND_WEIGHTS["gbm"] * gbm_values + BLEND_WEIGHTS["cnn"] * cnn_values,
            *limits,
        ).astype(np.float32)
    return predictions


def predict_baseline_fold_all(
    data: BaselineData, fold_dir: str | Path, outer_fold: int
) -> dict[str, np.ndarray]:
    """Apply one verified frozen outer-fold baseline to every dataset sample."""
    if outer_fold not in range(5):
        raise PreprocessingError("baseline outer fold must be in [0, 4]")
    destination = confine(fold_dir, must_exist=True)
    if _load_complete_fold(destination, outer_fold) is None:
        raise PreprocessingError(f"baseline fold {outer_fold} is incomplete")
    return _predict_baseline_model_all(data, destination)


def predict_baseline_temporal_all(
    data: BaselineData, model_dir: str | Path
) -> dict[str, np.ndarray]:
    """Apply a verified unfrozen temporal model to its bound fit/calibration data."""
    if data.audit.get("schema") != MULTIYEAR_BASELINE_DATASET_SCHEMA or any(
        row.get("temporal_role") not in {"fit", "calibration"} for row in data.rows
    ):
        raise PreprocessingError("temporal baseline data roles are unsupported")
    destination = confine(model_dir, must_exist=True)
    audit_path = _required_file(destination / "audit.json", "temporal baseline audit")
    audit = _read_json(audit_path, "temporal baseline audit")
    invariants = audit.get("invariants")
    artifacts = audit.get("artifacts")
    sources = audit.get("sources")
    if (
        audit.get("schema") != TEMPORAL_BASELINE_RUN_SCHEMA
        or audit.get("complete") is not True
        or not isinstance(invariants, dict)
        or invariants.get("test_role_materialized") is not False
        or invariants.get("model_selection_frozen") is not False
        or not isinstance(artifacts, dict)
        or not isinstance(sources, dict)
        or sources.get("dataset_artifacts") != data.audit.get("artifacts")
        or sources.get("split_protocol_sha256")
        != data.audit.get("sources", {}).get("fold_protocol_sha256")
    ):
        raise PreprocessingError("temporal baseline model audit is invalid")
    for name, digest in artifacts.items():
        path = _required_file(destination / name, "temporal baseline artifact")
        if _sha256(path) != digest:
            raise PreprocessingError("temporal baseline artifact hash mismatch")
    return _predict_baseline_model_all(data, destination)


def predict_frozen_temporal_baseline(
    data: BaselineData, model_selection_freeze_path: str | Path
) -> dict[str, np.ndarray]:
    """Apply frozen GBM/CNN models to a separately materialised test dataset.

    Parameters
    ----------
    data
        Immutable test-role samples bound to the same selection freeze.
    model_selection_freeze_path
        Verified model identities, preprocessing, and calibration evidence.

    Returns
    -------
    dict
        GBM, CNN, and blended wind and pressure forecasts. No fitting or model
        selection is performed on these samples.
    """
    from ..corrections.model_selection import load_model_selection_freeze

    freeze_path = _required_file(Path(model_selection_freeze_path), "model-selection freeze")
    freeze = load_model_selection_freeze(freeze_path)
    protocol = _read_json(
        _required_file(Path(freeze["split_protocol"]["uri"]), "frozen split protocol"),
        "frozen split protocol",
    )
    test_storms = {row["storm_id"] for row in protocol["rows"] if row["role"] == "test"}
    if (
        data.audit.get("schema") != MULTIYEAR_BASELINE_DATASET_SCHEMA
        or not data.rows
        or any(
            row.get("temporal_role") != "test" or row["storm_id"] not in test_storms
            for row in data.rows
        )
        or data.audit.get("sources", {}).get("fold_protocol_sha256")
        != freeze["split_protocol"]["sha256"]
        or data.audit.get("model_selection_freeze")
        != {
            "uri": freeze_path.relative_to(workspace_root()).as_posix(),
            "sha256": _sha256(freeze_path),
        }
    ):
        raise PreprocessingError("test baseline dataset is not bound to this model freeze")
    return _predict_baseline_model_all(data, confine(freeze["models"]["baseline"]))


def write_frozen_baseline_predictions(
    *,
    dataset_dir: str | Path,
    model_selection_freeze_path: str | Path,
    output_dir: str | Path,
) -> dict[str, Any]:
    """Publish held-out predictions without fitting or selecting any parameters.

    Parameters
    ----------
    dataset_dir
        Test-only baseline dataset created after model selection was frozen.
    model_selection_freeze_path
        Immutable evidence binding every selected model and calibration.
    output_dir
        New immutable directory for the prediction table and audit.

    Returns
    -------
    dict
        Prediction coverage, source hashes, and the completed inference audit.
    """
    from ..corrections.model_selection import load_model_selection_freeze

    destination = confine(output_dir)
    if destination.exists():
        raise PreprocessingError(f"refusing to overwrite frozen predictions {destination}")
    freeze_path = _required_file(Path(model_selection_freeze_path), "model-selection freeze")
    freeze = load_model_selection_freeze(freeze_path)
    data = load_baseline_data(dataset_dir)
    predictions = predict_frozen_temporal_baseline(data, freeze_path)
    rows = _baseline_prediction_rows(
        data,
        np.arange(len(data.rows)),
        predictions,
        assignment_field="temporal_role",
        assignment_values=["test"] * len(data.rows),
    )
    destination.mkdir(parents=True)
    prediction_path = destination / "predictions.csv"
    _atomic_text(prediction_path, _prediction_csv(rows, TEMPORAL_PREDICTION_COLUMNS))
    audit = {
        "schema": TEMPORAL_BASELINE_TEST_SCHEMA,
        "rows": len(rows),
        "storms": len({row["storm_id"] for row in rows}),
        "temporal_role": "test",
        "sources": {
            "dataset_audit_sha256": _sha256(
                _required_file(Path(dataset_dir) / "audit.json", "test dataset audit")
            ),
            "model_selection_freeze_uri": freeze_path.relative_to(workspace_root()).as_posix(),
            "model_selection_freeze_sha256": _sha256(freeze_path),
            "split_protocol_sha256": freeze["split_protocol"]["sha256"],
        },
        "artifacts": {"predictions.csv": _sha256(prediction_path)},
        "invariants": {
            "model_selection_frozen": True,
            "test_years_used_for_model_selection": False,
            "preprocessing_refit_on_test": False,
        },
        "complete": True,
    }
    _atomic_text(
        destination / "audit.json", json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )
    return audit


def _oof_metric(rows: list[dict[str, Any]], target: str, prediction: str) -> float:
    """Summarize predictions made with each cyclone held out."""
    errors: dict[str, list[float]] = {}
    for row in rows:
        errors.setdefault(str(row["storm_id"]), []).append(
            abs(float(row[target]) - float(row[prediction]))
        )
    return float(np.mean([np.mean(values) for values in errors.values()]))


def train_baseline_temporal(
    *,
    dataset_dir: str | Path,
    split_protocol_path: str | Path,
    output_dir: str | Path,
    seed: int = 42,
    cnn_epochs: int = 30,
) -> dict[str, Any]:
    """Fit multiyear-role data and predict only the calibration partition.

    Parameters
    ----------
    dataset_dir
        Protocol-bound dataset containing fit and calibration roles only.
    split_protocol_path
        Fixed 2016--2025 complete-storm temporal protocol.
    output_dir
        New immutable model checkpoint directory.
    seed
        Deterministic training seed.
    cnn_epochs
        Maximum CNN epochs before validation early stopping.

    Returns
    -------
    dict
        Completed calibration-checkpoint audit. This artifact does not authorize
        test-role materialization or claim a frozen model selection.
    """
    if cnn_epochs < 1:
        raise PreprocessingError("CNN epochs must be positive")
    data = load_baseline_data(dataset_dir)
    if data.audit.get("schema") != MULTIYEAR_BASELINE_DATASET_SCHEMA:
        raise PreprocessingError("temporal training requires a multiyear dataset")
    dataset_artifacts = data.audit.get("artifacts")
    if not isinstance(dataset_artifacts, dict):
        raise PreprocessingError("multiyear dataset lacks artifact provenance")
    protocol_path = _required_file(Path(split_protocol_path), "multiyear split protocol")
    protocol = _read_json(protocol_path, "multiyear split protocol")
    boundary = protocol.get("causal_boundary")
    if (
        protocol.get("schema") != MULTIYEAR_SPLIT_SCHEMA
        or not isinstance(boundary, dict)
        or boundary.get("test_years_used_for_model_selection") is not False
    ):
        raise PreprocessingError("multiyear split protocol is unsupported")
    dataset_sources = data.audit.get("sources")
    if (
        not isinstance(dataset_sources, dict)
        or dataset_sources.get("fold_protocol_sha256") != _sha256(protocol_path)
    ):
        raise PreprocessingError("multiyear dataset and split protocol disagree")
    protocol_roles = {
        row.get("storm_id"): row.get("role")
        for row in protocol.get("rows", [])
        if isinstance(row, dict)
    }
    role_values = np.asarray([row.get("temporal_role") for row in data.rows])
    if any(
        protocol_roles.get(row.get("storm_id")) != row.get("temporal_role")
        for row in data.rows
    ) or any(role not in {"fit", "calibration"} for role in role_values):
        raise PreprocessingError("multiyear sample roles violate the split protocol")
    fit_indices = np.flatnonzero(role_values == "fit")
    calibration_indices = np.flatnonzero(role_values == "calibration")
    if not len(fit_indices) or not len(calibration_indices):
        raise PreprocessingError("temporal training requires fit and calibration samples")
    fit_storms = {data.rows[index]["storm_id"] for index in fit_indices}
    calibration_storms = {
        data.rows[index]["storm_id"] for index in calibration_indices
    }
    if fit_storms & calibration_storms:
        raise PreprocessingError("storm leakage across temporal partitions")

    models, diagnostics, predictions = _fit_baseline_models(
        data,
        fit_indices,
        calibration_indices,
        calibration_indices,
        seed=seed,
        cnn_epochs=cnn_epochs,
    )
    output_rows = _baseline_prediction_rows(
        data,
        calibration_indices,
        predictions,
        assignment_field="temporal_role",
        assignment_values=["calibration"] * len(calibration_indices),
    )
    diagnostics["partition"] = {
        "fit_role": "fit",
        "calibration_role": "calibration",
        "fit_storms": sorted(fit_storms),
        "calibration_storms": sorted(calibration_storms),
        "fit_samples": len(fit_indices),
        "calibration_samples": len(calibration_indices),
        "test_samples": 0,
    }
    metrics = {
        "wind_storm_balanced_mae_kt": {
            "raw_aifs": _oof_metric(
                output_rows, "observed_wind_kt", "raw_aifs_wind_kt"
            ),
            "gbm": _oof_metric(output_rows, "observed_wind_kt", "gbm_wind_kt"),
            "cnn": _oof_metric(output_rows, "observed_wind_kt", "cnn_wind_kt"),
            "blend": _oof_metric(output_rows, "observed_wind_kt", "blend_wind_kt"),
        },
        "pressure_storm_balanced_mae_hpa": {
            "raw_aifs": _oof_metric(
                output_rows, "observed_pressure_hpa", "raw_aifs_pressure_hpa"
            ),
            "gbm": _oof_metric(
                output_rows, "observed_pressure_hpa", "gbm_pressure_hpa"
            ),
            "cnn": _oof_metric(
                output_rows, "observed_pressure_hpa", "cnn_pressure_hpa"
            ),
            "blend": _oof_metric(
                output_rows, "observed_pressure_hpa", "blend_pressure_hpa"
            ),
        },
    }
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite temporal baseline {destination}")
    destination.mkdir(parents=True)
    prediction_path = destination / "predictions.csv"
    _atomic_text(
        prediction_path,
        _prediction_csv(output_rows, TEMPORAL_PREDICTION_COLUMNS),
    )
    artifact_paths = [prediction_path, *_write_baseline_models(destination, models)]
    audit = {
        "schema": TEMPORAL_BASELINE_RUN_SCHEMA,
        "rows": len(output_rows),
        "storms": len(calibration_storms),
        "seed": seed,
        "cnn_max_epochs": cnn_epochs,
        "blend_weights": BLEND_WEIGHTS,
        "clipping": {"wind_kt": WIND_LIMITS, "pressure_hpa": PRESSURE_LIMITS},
        "metrics": metrics,
        "diagnostics": diagnostics,
        "sources": {
            "dataset_audit_sha256": _sha256(
                _required_file(Path(dataset_dir) / "audit.json", "baseline dataset audit")
            ),
            "dataset_artifacts": dataset_artifacts,
            "split_protocol_sha256": _sha256(protocol_path),
        },
        "artifacts": {path.name: _sha256(path) for path in artifact_paths},
        "invariants": {
            "fit_and_calibration_storms_disjoint": True,
            "test_role_materialized": False,
            "test_years_used_for_model_selection": False,
            "model_selection_frozen": False,
        },
        "scope": "multiyear_fit_to_2023_calibration_checkpoint",
        "complete": True,
    }
    _atomic_text(
        destination / "audit.json", json.dumps(audit, indent=2, sort_keys=True) + "\n"
    )
    return audit


def train_baseline_oof(
    *,
    dataset_dir: str | Path,
    fold_protocol_path: str | Path,
    output_dir: str | Path,
    seed: int = 20260804,
    cnn_epochs: int = 30,
) -> dict[str, Any]:
    """Train or resume all five folds and publish complete 2023 OOF predictions."""
    if cnn_epochs < 1:
        raise PreprocessingError("CNN epochs must be positive")
    data = load_baseline_data(dataset_dir)
    protocol_path = _required_file(Path(fold_protocol_path), "2023 fold protocol")
    protocol = _read_json(protocol_path, "2023 fold protocol")
    if protocol.get("schema") != FOLD_SCHEMA or protocol.get("fold_count") != 5:
        raise PreprocessingError("2023 fold protocol is not supported")
    protocols = protocol.get("outer_protocols")
    if not isinstance(protocols, list) or len(protocols) != 5:
        raise PreprocessingError("2023 fold protocol lacks five outer partitions")
    destination = confine(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    final_audit_path = destination / "audit.json"
    if final_audit_path.exists():
        final_audit = _read_json(final_audit_path, "baseline OOF audit")
        prediction_path = _required_file(
            destination / "predictions.csv", "baseline OOF predictions"
        )
        if (
            final_audit.get("schema") != BASELINE_RUN_SCHEMA
            or final_audit.get("complete") is not True
            or final_audit.get("predictions_sha256") != _sha256(prediction_path)
        ):
            raise PreprocessingError("existing baseline OOF audit is invalid")
        for fold in range(5):
            if _load_complete_fold(destination / f"fold-{fold}", fold) is None:
                raise PreprocessingError("existing baseline OOF fold is incomplete")
        return final_audit

    all_predictions: list[dict[str, Any]] = []
    fold_audits: dict[str, Any] = {}
    for outer_protocol in protocols:
        outer_fold = int(outer_protocol["outer_test_fold"])
        fold_dir = destination / f"fold-{outer_fold}"
        completed = _load_complete_fold(fold_dir, outer_fold)
        if completed is None:
            predictions, models, diagnostics = train_baseline_fold(
                data,
                outer_protocol,
                seed=seed,
                cnn_epochs=cnn_epochs,
            )
            fold_audits[str(outer_fold)] = _write_fold_artifact(
                fold_dir, predictions, models, diagnostics
            )
            all_predictions.extend(predictions)
        else:
            fold_audits[str(outer_fold)] = _read_json(
                fold_dir / "audit.json", "baseline fold audit"
            )
            all_predictions.extend(completed)
    if len(all_predictions) != len(data.rows) or len(
        {str(row["sample_id"]) for row in all_predictions}
    ) != len(data.rows):
        raise PreprocessingError("OOF predictions do not cover each baseline sample once")
    all_predictions.sort(key=lambda row: str(row["sample_id"]))
    prediction_path = destination / "predictions.csv"
    _atomic_text(prediction_path, _prediction_csv(all_predictions))
    metrics = {
        "wind_storm_balanced_mae_kt": {
            "raw_aifs": _oof_metric(all_predictions, "observed_wind_kt", "raw_aifs_wind_kt"),
            "gbm": _oof_metric(all_predictions, "observed_wind_kt", "gbm_wind_kt"),
            "cnn": _oof_metric(all_predictions, "observed_wind_kt", "cnn_wind_kt"),
            "blend": _oof_metric(all_predictions, "observed_wind_kt", "blend_wind_kt"),
        },
        "pressure_storm_balanced_mae_hpa": {
            "raw_aifs": _oof_metric(
                all_predictions, "observed_pressure_hpa", "raw_aifs_pressure_hpa"
            ),
            "gbm": _oof_metric(all_predictions, "observed_pressure_hpa", "gbm_pressure_hpa"),
            "cnn": _oof_metric(all_predictions, "observed_pressure_hpa", "cnn_pressure_hpa"),
            "blend": _oof_metric(
                all_predictions, "observed_pressure_hpa", "blend_pressure_hpa"
            ),
        },
    }
    audit = {
        "schema": BASELINE_RUN_SCHEMA,
        "year": 2023,
        "rows": len(all_predictions),
        "storms": len({str(row["storm_id"]) for row in all_predictions}),
        "seed": seed,
        "cnn_max_epochs": cnn_epochs,
        "blend_weights": BLEND_WEIGHTS,
        "clipping": {"wind_kt": WIND_LIMITS, "pressure_hpa": PRESSURE_LIMITS},
        "ri_positive_sample_weight": 2.0,
        "model_contract": {
            "gbm": {
                "implementation": "sklearn.ensemble.GradientBoostingRegressor",
                "loss": "huber",
                "learning_rate": 0.05,
                "max_depth": 3,
                "candidate_estimators": [100, 200],
            },
            "cnn": {
                "input": "20x32x32 forecast patch plus 16 causal scalar features",
                "convolution_channels": [16, 32],
                "loss": "Huber",
                "optimizer": "Adam",
                "learning_rate": 0.001,
                "early_stopping_patience": 5,
            },
        },
        "metrics": metrics,
        "sources": {
            "dataset_audit_sha256": _sha256(
                _required_file(Path(dataset_dir) / "audit.json", "baseline dataset audit")
            ),
            "fold_protocol_sha256": _sha256(protocol_path),
        },
        "fold_artifact_audit_sha256": {
            fold: _sha256(destination / f"fold-{fold}" / "audit.json") for fold in fold_audits
        },
        "predictions_sha256": _sha256(prediction_path),
        "scope": "retrospective_2023_storm_disjoint_out_of_fold_proof_of_concept",
        "external_test_claim": False,
        "complete": True,
    }
    _atomic_text(final_audit_path, json.dumps(audit, indent=2, sort_keys=True) + "\n")
    return audit


__all__ = [
    "BASELINE_RUN_SCHEMA",
    "BLEND_WEIGHTS",
    "BaselineData",
    "PatchResidualCNN",
    "load_baseline_data",
    "predict_baseline_fold_all",
    "predict_baseline_temporal_all",
    "train_baseline_fold",
    "train_baseline_oof",
    "train_baseline_temporal",
]
