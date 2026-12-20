"""Storm-balanced five-fold training for the causal multimodal updater."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ..data.preprocessing import PreprocessingError
from ..paths import confine
from .multimodal_updater import CausalMultimodalUpdater, UpdaterEvent
from .updater_data import (
    EventLoader,
    UpdaterEpisodeData,
    compute_fold_normalizations,
    load_updater_episode_data,
)

UPDATER_RUN_SCHEMA = "aifs_tcint.multimodal_updater_2023.v1"
VALIDATION_SNAPSHOTS_PER_STORM = 32


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _queries_by_snapshot(
    data: UpdaterEpisodeData,
) -> dict[str, tuple[dict[str, str], ...]]:
    """Group all requested verification times by issue snapshot."""
    grouped: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for query in data.queries:
        grouped[query["snapshot_id"]].append(query)
    return {
        snapshot_id: tuple(
            sorted(
                rows, key=lambda row: (float(row["lead_from_as_of_hours"]), row["sample_id"])
            )
        )
        for snapshot_id, rows in grouped.items()
    }


def _partition_snapshots(
    data: UpdaterEpisodeData, outer_fold: int
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, tuple[dict[str, str], ...]]]:
    """Separate training and validation snapshots by storm."""
    queries = _queries_by_snapshot(data)
    storm_fold = {row["storm_id"]: int(row["storm_outer_fold"]) for row in data.queries}
    fit_folds = set(int(value) for value in data.baselines[outer_fold]["fit_folds"])
    validation_fold = int(data.baselines[outer_fold]["validation_fold"])
    partitions: dict[str, list[dict[str, Any]]] = {
        "fit": [],
        "validation": [],
        "test": [],
    }
    for snapshot in data.snapshots:
        if snapshot["snapshot_id"] not in queries:
            continue
        fold = storm_fold[snapshot["storm_id"]]
        if fold in fit_folds:
            partition = "fit"
        elif fold == validation_fold:
            partition = "validation"
        elif fold == outer_fold:
            partition = "test"
        else:
            raise PreprocessingError("updater snapshot is outside the outer protocol")
        partitions[partition].append(snapshot)
    storm_sets = [
        {snapshot["storm_id"] for snapshot in partitions[name]}
        for name in ("fit", "validation", "test")
    ]
    if any(storm_sets[left] & storm_sets[right] for left, right in ((0, 1), (0, 2), (1, 2))):
        raise PreprocessingError("updater storm leakage across partitions")
    return partitions, queries


def _system_events(
    events: list[UpdaterEvent], system: str, rng: random.Random | None = None
) -> list[UpdaterEvent]:
    """Keep the observation types allowed for the chosen forecast system."""
    if system == "fix_only":
        return [event for event in events if event.modality == "fix"]
    if system != "full":
        raise PreprocessingError(f"unsupported updater system: {system}")
    if rng is None:
        return events
    if rng.random() < 0.25:
        return [event for event in events if event.modality == "fix"]
    dropped = {modality for modality in ("geo", "pmw", "sar") if rng.random() < 0.15}
    return [event for event in events if event.modality not in dropped]


def _validation_subset(
    snapshots: list[dict[str, Any]], limit_per_storm: int
) -> list[dict[str, Any]]:
    """Select deterministic, time-spanning validation snapshots within each storm."""
    by_storm: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for snapshot in snapshots:
        by_storm[snapshot["storm_id"]].append(snapshot)
    selected = []
    for storm in sorted(by_storm):
        ordered = sorted(by_storm[storm], key=lambda row: row["as_of_time"])
        if len(ordered) <= limit_per_storm:
            selected.extend(ordered)
            continue
        indices = np.linspace(0, len(ordered) - 1, limit_per_storm, dtype=int)
        selected.extend(ordered[index] for index in indices)
    return selected


def _query_arrays(
    rows: tuple[dict[str, str], ...], baseline: dict[str, np.ndarray | float | int]
) -> dict[str, np.ndarray]:
    """Assemble targets and predictors for the requested lead times."""
    indices = np.asarray([int(row["sample_index"]) for row in rows], dtype=np.int64)
    wind = np.asarray(baseline["blend_wind"])[indices].astype(np.float32)
    pressure = np.asarray(baseline["blend_pressure"])[indices].astype(np.float32)
    ri_probability = np.full(len(rows), float(baseline["ri_climatology"]), dtype=np.float32)
    return {
        "lead": np.asarray(
            [float(row["lead_from_as_of_hours"]) for row in rows], dtype=np.float32
        ),
        "wind": wind,
        "pressure": pressure,
        "ri_probability": ri_probability,
        "target_wind": np.asarray(
            [float(row["target_wind_kt"]) for row in rows], dtype=np.float32
        ),
        "target_pressure": np.asarray(
            [float(row["target_pressure_hpa"]) for row in rows], dtype=np.float32
        ),
        "ri_label": np.asarray(
            [
                float(row["ri_label"]) if row["ri_label"] in {"0", "1"} else np.nan
                for row in rows
            ],
            dtype=np.float32,
        ),
    }


def _query_tensor(arrays: dict[str, np.ndarray]) -> torch.Tensor:
    """Move numeric query features to the model device."""
    probability = np.clip(arrays["ri_probability"], 1e-6, 1.0 - 1e-6)
    logit = np.log(probability / (1.0 - probability))
    return torch.from_numpy(
        np.stack(
            (
                arrays["lead"] / 24.0,
                arrays["wind"] / 200.0,
                arrays["pressure"] / 1000.0,
                logit / 8.0,
            ),
            axis=1,
        ).astype(np.float32)
    )


def _training_loss(residual: torch.Tensor, arrays: dict[str, np.ndarray]) -> torch.Tensor:
    """Combine the intensity and rapid intensification objectives."""
    device = residual.device
    target_wind = torch.from_numpy(arrays["target_wind"] - arrays["wind"]).to(device)
    target_pressure = torch.from_numpy(arrays["target_pressure"] - arrays["pressure"]).to(
        device
    )
    wind_loss = nn.functional.smooth_l1_loss(residual[:, 0] / 20.0, target_wind / 20.0)
    pressure_loss = nn.functional.smooth_l1_loss(residual[:, 1] / 20.0, target_pressure / 20.0)
    available = np.isfinite(arrays["ri_label"])
    if available.any():
        probability = np.clip(arrays["ri_probability"][available], 1e-6, 1.0 - 1e-6)
        baseline_logit = torch.from_numpy(
            np.log(probability / (1.0 - probability)).astype(np.float32)
        ).to(device)
        labels = torch.from_numpy(arrays["ri_label"][available]).to(device)
        ri_loss = nn.functional.binary_cross_entropy_with_logits(
            baseline_logit + residual[torch.from_numpy(available).to(device), 2], labels
        )
    else:
        ri_loss = residual[:, 2].sum() * 0.0
    return wind_loss + pressure_loss + ri_loss


def _storm_balanced_validation(
    model: CausalMultimodalUpdater,
    snapshots: list[dict[str, Any]],
    queries: dict[str, tuple[dict[str, str], ...]],
    baseline: dict[str, np.ndarray | float | int],
    loader: EventLoader,
    system: str,
) -> dict[str, float]:
    """Evaluate validation errors with equal weight per storm."""
    errors: defaultdict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"wind": [], "pressure": [], "brier": []}
    )
    model.eval()
    with torch.no_grad():
        for snapshot in snapshots:
            rows = queries[snapshot["snapshot_id"]]
            arrays = _query_arrays(rows, baseline)
            events = _system_events(loader.load(snapshot["event_ids"]), system)
            prediction = model.predict(
                events=events,
                as_of_time=datetime.fromisoformat(snapshot["as_of_time"]),
                lead_hours=arrays["lead"],
                baseline_wind_kt=arrays["wind"],
                baseline_pressure_hpa=arrays["pressure"],
                baseline_ri_probability=arrays["ri_probability"],
            )
            storm = snapshot["storm_id"]
            errors[storm]["wind"].extend(
                np.abs(prediction["wind_kt"] - arrays["target_wind"]).tolist()
            )
            errors[storm]["pressure"].extend(
                np.abs(prediction["pressure_hpa"] - arrays["target_pressure"]).tolist()
            )
            available = np.isfinite(arrays["ri_label"])
            errors[storm]["brier"].extend(
                np.square(
                    prediction["ri_probability"][available] - arrays["ri_label"][available]
                ).tolist()
            )
    metrics = {
        name: float(
            np.mean([np.mean(values[name]) for values in errors.values() if values[name]])
        )
        for name in ("wind", "pressure", "brier")
    }
    metrics["selection_score"] = (
        metrics["wind"] / 20.0 + metrics["pressure"] / 20.0 + metrics["brier"]
    )
    return metrics


def train_updater_fold(
    data: UpdaterEpisodeData,
    normalizations: dict[int, dict[str, dict[str, list[float]]]],
    *,
    outer_fold: int,
    system: str,
    seed: int = 20260804,
    epochs: int = 8,
    steps_per_epoch: int = 500,
    device: str = "cpu",
) -> tuple[CausalMultimodalUpdater, dict[str, Any]]:
    """Fit one outer fold with uniform storm sampling and validation early stopping."""
    if outer_fold not in range(5) or epochs < 1 or steps_per_epoch < 1:
        raise PreprocessingError("updater fold or training limits are invalid")
    if device not in {"auto", "cpu", "cuda"}:
        raise PreprocessingError("training device must be auto, cpu, or cuda")
    resolved_name = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    resolved_device = torch.device(resolved_name)
    if resolved_device.type == "cuda" and not torch.cuda.is_available():
        raise PreprocessingError("CUDA training requested but CUDA is unavailable")
    cublas_workspace_config = None
    if resolved_device.type == "cuda":
        cublas_workspace_config = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if cublas_workspace_config not in {":4096:8", ":16:8"}:
            raise PreprocessingError("unsupported deterministic CuBLAS workspace config")
        torch.cuda.manual_seed_all(seed + outer_fold)
    torch.manual_seed(seed + outer_fold)
    torch.use_deterministic_algorithms(True)
    rng = random.Random(seed + outer_fold)
    partitions, queries = _partition_snapshots(data, outer_fold)
    by_storm: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for snapshot in partitions["fit"]:
        by_storm[snapshot["storm_id"]].append(snapshot)
    storms = sorted(by_storm)
    if not storms or not partitions["validation"]:
        raise PreprocessingError("updater fold has an empty fit or validation partition")
    loader = EventLoader(data.events, normalizations[outer_fold], cache_size=512)
    validation_snapshots = _validation_subset(
        partitions["validation"], VALIDATION_SNAPSHOTS_PER_STORM
    )
    model = CausalMultimodalUpdater(embedding_dim=64, attention_heads=4).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best_score = math.inf
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    history = []
    patience = 3
    stale_epochs = 0
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        attempts = 0
        while len(losses) < steps_per_epoch and attempts < steps_per_epoch * 4:
            attempts += 1
            storm = rng.choice(storms)
            snapshot = rng.choice(by_storm[storm])
            events = _system_events(loader.load(snapshot["event_ids"]), system, rng)
            if not events:
                continue
            arrays = _query_arrays(
                queries[snapshot["snapshot_id"]], data.baselines[outer_fold]
            )
            residual = model(
                events,
                datetime.fromisoformat(snapshot["as_of_time"]),
                _query_tensor(arrays),
            )
            loss = _training_loss(residual, arrays)
            if not torch.isfinite(loss):
                raise PreprocessingError("updater training loss is non-finite")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if not losses:
            raise PreprocessingError("updater fold produced no trainable episodes")
        validation = _storm_balanced_validation(
            model,
            validation_snapshots,
            queries,
            data.baselines[outer_fold],
            loader,
            system,
        )
        history.append(
            {
                "epoch": epoch,
                "training_loss": float(np.mean(losses)),
                "steps": len(losses),
                "validation": validation,
            }
        )
        if validation["selection_score"] < best_score - 1e-6:
            best_score = validation["selection_score"]
            best_epoch = epoch
            best_state = {
                name: value.detach().clone() for name, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break
    if best_state is None:
        raise PreprocessingError("updater training produced no validation checkpoint")
    model.load_state_dict(best_state)
    diagnostics = {
        "schema": UPDATER_RUN_SCHEMA,
        "outer_fold": outer_fold,
        "system": system,
        "execution_device": str(resolved_device),
        "cublas_workspace_config": cublas_workspace_config,
        "seed": seed,
        "embedding_dim": 64,
        "attention_heads": 4,
        "input_spatial_shape": [32, 32],
        "epochs_requested": epochs,
        "steps_per_epoch": steps_per_epoch,
        "early_stopping_patience": patience,
        "validation_snapshots_per_storm": VALIDATION_SNAPSHOTS_PER_STORM,
        "validation_selection_snapshots": len(validation_snapshots),
        "best_epoch": best_epoch,
        "best_validation_score": best_score,
        "partition": {
            name: {
                "snapshots": len(values),
                "storms": sorted({snapshot["storm_id"] for snapshot in values}),
            }
            for name, values in partitions.items()
        },
        "history": history,
    }
    return model, diagnostics


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    """Publish the JSON artifact through an atomic rename."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def train_updater_oof(
    *,
    episode_dir: str | Path,
    output_dir: str | Path,
    system: str,
    seed: int = 20260804,
    epochs: int = 8,
    steps_per_epoch: int = 500,
    outer_fold: int | None = None,
    device: str = "cpu",
) -> dict[str, Any]:
    """Train or resume one or all five updater folds and publish fold audits."""
    if system not in {"fix_only", "full"}:
        raise PreprocessingError("updater system must be fix_only or full")
    data = load_updater_episode_data(episode_dir)
    normalizations = compute_fold_normalizations(data)
    destination = confine(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    folds = [outer_fold] if outer_fold is not None else list(range(5))
    fold_audits = {}
    for fold in folds:
        if fold not in range(5):
            raise PreprocessingError("updater outer fold must be in [0, 4]")
        fold_dir = destination / f"fold-{fold}"
        audit_path = fold_dir / "audit.json"
        if audit_path.exists():
            audit = json.loads(audit_path.read_text())
            model_path = fold_dir / "model.pt"
            if (
                audit.get("schema") != UPDATER_RUN_SCHEMA
                or audit.get("system") != system
                or audit.get("seed") != seed
                or audit.get("epochs_requested") != epochs
                or audit.get("steps_per_epoch") != steps_per_epoch
                or audit.get("model_sha256") != _sha256(model_path)
            ):
                raise PreprocessingError(f"existing updater fold {fold} is invalid")
            fold_audits[str(fold)] = audit
            continue
        model, diagnostics = train_updater_fold(
            data,
            normalizations,
            outer_fold=fold,
            system=system,
            seed=seed,
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            device=device,
        )
        fold_dir.mkdir(parents=True)
        model_path = fold_dir / "model.pt"
        temporary_model = model_path.with_name(model_path.name + ".tmp")
        torch.save(model.state_dict(), temporary_model)
        os.replace(temporary_model, model_path)
        normalization_path = fold_dir / "normalization.json"
        _atomic_json(normalization_path, normalizations[fold])
        audit = {
            **diagnostics,
            "episode_audit_sha256": _sha256(data.root / "audit.json"),
            "model_sha256": _sha256(model_path),
            "normalization_sha256": _sha256(normalization_path),
            "complete": True,
        }
        _atomic_json(audit_path, audit)
        fold_audits[str(fold)] = audit
    for fold in range(5):
        if str(fold) in fold_audits:
            continue
        fold_dir = destination / f"fold-{fold}"
        audit_path = fold_dir / "audit.json"
        if not audit_path.is_file():
            continue
        audit = json.loads(audit_path.read_text())
        model_path = fold_dir / "model.pt"
        normalization_path = fold_dir / "normalization.json"
        if (
            audit.get("schema") != UPDATER_RUN_SCHEMA
            or audit.get("system") != system
            or audit.get("seed") != seed
            or audit.get("epochs_requested") != epochs
            or audit.get("steps_per_epoch") != steps_per_epoch
            or audit.get("episode_audit_sha256") != _sha256(data.root / "audit.json")
            or audit.get("model_sha256") != _sha256(model_path)
            or audit.get("normalization_sha256") != _sha256(normalization_path)
        ):
            raise PreprocessingError(f"existing updater fold {fold} is invalid")
        fold_audits[str(fold)] = audit
    summary = {
        "schema": UPDATER_RUN_SCHEMA,
        "system": system,
        "seed": seed,
        "epochs": epochs,
        "steps_per_epoch": steps_per_epoch,
        "completed_folds": sorted(int(value) for value in fold_audits),
        "execution_devices": sorted(
            {
                str(audit.get("execution_device", "unrecorded"))
                for audit in fold_audits.values()
            }
        ),
        "fold_audit_sha256": {
            fold: _sha256(destination / f"fold-{fold}" / "audit.json") for fold in fold_audits
        },
        "episode_audit_sha256": _sha256(data.root / "audit.json"),
        "complete": set(int(value) for value in fold_audits) == set(range(5)),
    }
    _atomic_json(destination / "audit.json", summary)
    return summary


__all__ = [
    "UPDATER_RUN_SCHEMA",
    "train_updater_fold",
    "train_updater_oof",
]
