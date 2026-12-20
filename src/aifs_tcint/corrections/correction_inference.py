"""Frozen-recipe inference and evaluation-only first-stage feature preparation."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch

from ..data.preprocessing import PreprocessingError
from ..paths import confine
from .correction_features import _sha256, load_correction_features
from .correction_neural import (
    NeuralIntensityCorrection,
    _predict_residuals,
    _transform_features,
)
from .correction_stacking import STACKING_FEATURE_NAMES, STAGE_PREDICTION_NAMES


def _system_recipe(recipe: dict[str, Any], system: str) -> dict[str, Any]:
    """Use matched fix-only constituents with the full-system weights unchanged."""
    if system not in {"full", "fix_only"}:
        raise PreprocessingError("correction inference system is invalid")
    selected = json.loads(json.dumps(recipe))
    if system == "fix_only":
        for variable in ("wind", "pressure"):
            selected[variable]["sources"] = [
                str(Path(source).with_name(Path(source).name.replace("-full-", "-fix_only-")))
                if source != "blend"
                else source
                for source in selected[variable]["sources"]
            ]
        source = Path(selected["ri"]["source"])
        selected["ri"]["source"] = str(
            source.with_name(source.name.replace("-full-", "-fix_only-"))
        )
    return selected


def freeze_correction_recipe(
    *,
    model_dir: str | Path,
    output_path: str | Path,
    extra_bound_files: tuple[str | Path, ...] = (),
) -> dict[str, Any]:
    """Bind the selected recipe, constituent models, and modern parent audits.

    Parameters
    ----------
    model_dir
        Completed validation-selected convex correction directory.
    output_path
        New JSON freeze file; an existing freeze cannot be overwritten.
    extra_bound_files
        Additional sources such as the original baseline freeze and run script.

    Returns
    -------
    dict
        UTC freeze timestamp, full/fix-only recipes, and exact artifact hashes.

    Raises
    ------
    PreprocessingError
        If a parent artifact or recorded source version has changed.
    """
    root = confine(model_dir, must_exist=True)
    bound: dict[str, str] = {}
    visited: set[str] = set()

    def bind(path: str | Path, expected: str | None = None) -> Path:
        """Resolve an input and verify its content digest when supplied."""
        resolved = confine(path, must_exist=True)
        actual = _sha256(resolved)
        if expected is not None and actual != expected:
            raise PreprocessingError(f"correction freeze source changed: {resolved}")
        bound[str(resolved)] = actual
        return resolved

    def visit(audit_path: str | Path) -> None:
        """Verify the source audit and traverse its recorded dependencies."""
        path = bind(audit_path)
        if str(path) in visited:
            return
        visited.add(str(path))
        audit = json.loads(path.read_text())
        # Legacy artifact schemas are protected by the original baseline freeze.
        if "correction" not in audit.get("schema", ""):
            return
        for name, expected in audit.get("artifacts", {}).items():
            bind(path.parent / name, expected)
        for source, expected in audit.get("sources", {}).items():
            source_path = bind(source, expected)
            if source_path.name == "audit.json":
                visit(source_path)

    visit(root / "audit.json")
    audit = json.loads((root / "audit.json").read_text())
    if audit["schema"] != "aifs_tcint.correction_ensemble.v1" or audit["test_rows_used"]:
        raise PreprocessingError("correction freeze requires a validation-only ensemble")
    recipes = {
        system: _system_recipe(audit["recipe"], system) for system in ("full", "fix_only")
    }
    for recipe in recipes.values():
        directories = {recipe["ri"]["source"]}
        for variable in ("wind", "pressure"):
            directories.update(
                source for source in recipe[variable]["sources"] if source != "blend"
            )
        for directory in sorted(directories):
            visit(confine(directory) / "audit.json")
    for path in (
        Path(__file__),
        Path(__file__).with_name("correction_neural.py"),
        Path(__file__).with_name("correction_stacking.py"),
        *extra_bound_files,
    ):
        bind(path)
    freeze = {
        "schema": "aifs_tcint.correction_recipe_freeze.v1",
        "created_at": datetime.now(UTC).isoformat(),
        "seed": 42,
        "fit_years": list(range(2016, 2023)),
        "selection_years": [2023],
        "evaluation_years": [2024, 2025],
        "evaluation_is_exploratory": True,
        "reason": "2024–2025 were inspected in the original completed experiment",
        "recipes": recipes,
        "fix_only_ablation": "same weights; corresponding no-satellite fitted constituents",
        "validation_selected": audit["selected"],
        "bound_artifacts": bound,
    }
    destination = confine(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("x") as stream:
        stream.write(json.dumps(freeze, indent=2) + "\n")
    return freeze


def verify_correction_recipe(path: str | Path) -> dict[str, Any]:
    """Verify every artifact bound before exploratory evaluation.

    Parameters
    ----------
    path
        Existing correction-recipe freeze file.

    Returns
    -------
    dict
        Verified selection contract and immutable constituent recipes.

    Raises
    ------
    PreprocessingError
        If the schema, study roles, or any artifact hash has changed.
    """
    freeze = json.loads(confine(path, must_exist=True).read_text())
    if (
        freeze["schema"] != "aifs_tcint.correction_recipe_freeze.v1"
        or freeze["selection_years"] != [2023]
        or freeze["evaluation_years"] != [2024, 2025]
        or not freeze["evaluation_is_exploratory"]
    ):
        raise PreprocessingError("correction freeze contract is invalid")
    for source, expected in freeze["bound_artifacts"].items():
        if _sha256(confine(source, must_exist=True)) != expected:
            raise PreprocessingError(f"frozen correction artifact changed: {source}")
    return freeze


def prepare_evaluation_stacking(
    *, feature_dir: str | Path, episode_dir: str | Path, output_dir: str | Path
) -> dict[str, Any]:
    """Append original GBM/CNN forecasts to evaluation-only causal features.

    Parameters
    ----------
    feature_dir
        Verified test-only causal cache, never used for fitting or selection.
    episode_dir
        Matching frozen episodes containing the original first-stage forecasts.
    output_dir
        New cache using the training feature order and inference blend offsets.

    Returns
    -------
    dict
        Feature audit explicitly marking the cache as evaluation-only.

    Raises
    ------
    PreprocessingError
        If roles, original forecasts, or episode identities are inconsistent.
    """
    frame, arrays, feature_audit = load_correction_features(feature_dir)
    if set(frame["storm_temporal_role"]) != {"test"} or any(
        storm[-4:] not in {"2024", "2025"} for storm in frame["storm_id"]
    ):
        raise PreprocessingError("evaluation stacking requires 2024–2025 test rows only")
    episode_root = confine(episode_dir, must_exist=True)
    episode_audit_path = episode_root / "audit.json"
    if feature_audit["sources"].get(str(episode_audit_path)) != _sha256(episode_audit_path):
        raise PreprocessingError("evaluation stacking episode source is inconsistent")
    episode_audit = json.loads(episode_audit_path.read_text())
    baseline_path = episode_root / "baseline-temporal.npz"
    if _sha256(baseline_path) != episode_audit["artifacts"]["baseline-temporal.npz"]:
        raise PreprocessingError("evaluation stacking first-stage forecast changed")
    indices = frame["sample_index"].to_numpy(dtype=np.int64)
    with np.load(baseline_path, allow_pickle=False) as baseline:
        stages = np.column_stack([baseline[name][indices] for name in STAGE_PREDICTION_NAMES])
    if not np.array_equal(stages[:, [2, 5]], arrays["blend"][:, :2]):
        raise PreprocessingError("evaluation stacking reference does not match the blend")
    predictors = np.column_stack(
        (
            arrays["predictors"],
            stages,
            stages[:, [2, 5]] - arrays["persistence"],
            stages[:, [0, 3]] - stages[:, [1, 4]],
        )
    ).astype(np.float32)
    destination = confine(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    frame.to_csv(destination / "queries.csv", index=False)
    np.savez(
        destination / "features.npz",
        **{**arrays, "predictors": predictors, "offset": stages[:, [2, 5]]},
    )
    audit = {
        **feature_audit,
        "feature_kind": "frozen_stacking_evaluation",
        "feature_names": [*feature_audit["feature_names"], *STACKING_FEATURE_NAMES],
        "intensity_offset": "original comparison blend; no evaluation-year fitting",
        "learned_blend_used_as_feature_or_training_offset": True,
        "sources": {
            str(path): _sha256(path)
            for path in (
                confine(feature_dir) / "audit.json",
                episode_audit_path,
                baseline_path,
                Path(__file__),
                Path(__file__).with_name("correction_stacking.py"),
            )
        },
        "artifacts": {
            name: _sha256(destination / name) for name in ("queries.csv", "features.npz")
        },
    }
    (destination / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    return audit


def _predict_model(
    directory: str | Path,
    predictors: np.ndarray,
    persistence: np.ndarray,
    blend: np.ndarray,
    feature_names: list[str],
    device: torch.device,
) -> np.ndarray:
    """Apply final model weights to causal inputs without any target argument."""
    root = confine(directory, must_exist=True)
    audit = json.loads((root / "audit.json").read_text())
    for name, expected in audit["artifacts"].items():
        if _sha256(confine(root / name, must_exist=True)) != expected:
            raise PreprocessingError("correction inference model artifact changed")
    prediction = blend.copy()
    if audit["schema"] == "aifs_tcint.neural_correction.v1":
        names = audit["feature_names"]
        if names != feature_names:
            raise PreprocessingError("neural inference feature order differs from fitting")
        with np.load(root / "normalization.npz", allow_pickle=False) as cached:
            statistics = {name: cached[name] for name in cached.files}
        model = NeuralIntensityCorrection(audit["input_features_with_masks"]).to(device)
        payload = torch.load(root / "intensity.pt", weights_only=True, map_location=device)
        model.load_state_dict(payload["state_dict"])
        residual = _predict_residuals(
            model, _transform_features(predictors, statistics), device
        )
        prediction[:, :2] += residual
        ri = joblib.load(root / "ri-model.joblib")
        ri_weight = ri["ri_weight"]
    elif audit["schema"] in {
        "aifs_tcint.tree_correction.v1",
        "aifs_tcint.stacked_correction.v1",
    }:
        ri = joblib.load(root / "model.joblib")
        if feature_names[: len(ri["feature_names"])] != ri["feature_names"]:
            raise PreprocessingError("tree inference feature order differs from fitting")
        offset = (
            persistence if audit["schema"] == "aifs_tcint.tree_correction.v1" else blend[:, :2]
        )
        for column, model in enumerate(ri["intensity_models"]):
            prediction[:, column] = offset[:, column] + model.predict(
                predictors[:, ri["feature_columns"]]
            )
        ri_weight = ri.get("ri_weight", ri["weights"][2])
    else:
        raise PreprocessingError("correction inference model schema is unsupported")
    prediction[:, :2] = np.clip(prediction[:, :2], [5.0, 850.0], [200.0, 1025.0])
    probability = ri["ri_classifier"].predict_proba(predictors[:, ri["ri_feature_columns"]])[
        :, 1
    ]
    prediction[:, 2] = ri_weight * probability + (1.0 - ri_weight) * blend[:, 2]
    return prediction


def predict_correction_recipe(
    *,
    recipe: dict[str, Any],
    predictors: np.ndarray,
    persistence: np.ndarray,
    blend: np.ndarray,
    feature_names: list[str],
    device: str = "cuda",
) -> np.ndarray:
    """Apply a frozen convex recipe without target values or optimisation.

    Parameters
    ----------
    recipe
        Validated component paths and convex weights for one input system.
    predictors
        Causal first-stage, available-fix, and satellite features in fitting order.
    persistence
        Latest available wind and pressure fixes for each forecast query.
    blend
        Original wind/pressure blend and fitting-only RI climatology.
    feature_names
        Exact audited feature order, including the appended first-stage forecasts.
    device
        Torch inference device for the neural constituent.

    Returns
    -------
    numpy.ndarray
        Wind, pressure, and RI probability on the supplied query order.

    Raises
    ------
    PreprocessingError
        If inputs, model identities, feature order, or convex weights are invalid.
    """
    if (
        predictors.shape != (len(blend), len(feature_names))
        or blend.shape != (len(predictors), 3)
        or persistence.shape != (len(predictors), 2)
        or not np.isfinite(blend).all()
        or not np.isfinite(persistence).all()
        or np.isinf(predictors).any()
    ):
        raise PreprocessingError("correction inference arrays are invalid")
    recipes = [recipe[variable] for variable in ("wind", "pressure")]
    for component in recipes:
        weights = np.asarray(component["weights"])
        if (
            weights.shape != (len(component["sources"]),)
            or not np.isfinite(weights).all()
            or (weights < 0).any()
            or not np.isclose(weights.sum(), 1.0, rtol=0, atol=1e-12)
        ):
            raise PreprocessingError("correction inference weights are not convex")
    needed = {recipe["ri"]["source"]}
    for component in recipes:
        needed.update(
            source
            for source, weight in zip(component["sources"], component["weights"], strict=True)
            if source != "blend" and weight > 0
        )
    forecasts = {"blend": blend}
    for directory in sorted(needed):
        forecasts[directory] = _predict_model(
            directory, predictors, persistence, blend, feature_names, torch.device(device)
        )
    prediction = blend.copy()
    for column, component in enumerate(recipes):
        prediction[:, column] = sum(
            weight * forecasts[source][:, column]
            for source, weight in zip(component["sources"], component["weights"], strict=True)
            if weight > 0
        )
    prediction[:, 2] = forecasts[recipe["ri"]["source"]][:, 2]
    if not np.isfinite(prediction).all():
        raise PreprocessingError("correction inference produced nonfinite forecasts")
    return prediction
