"""Immutable model-selection evidence for the multiyear held-out experiment."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..data.preprocessing import PreprocessingError
from ..paths import confine, workspace_root

MODEL_SELECTION_SCHEMA = "aifs_tcint.temporal_model_selection_freeze.v1"


def _bind(path: str | Path, artifacts: dict[str, str], expected: str | None = None) -> Path:
    """Resolve an input and verify its content digest when supplied."""
    source = confine(path, must_exist=True)
    if not source.is_file():
        raise PreprocessingError("model-selection source must be a regular file")
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    checksum = digest.hexdigest()
    if expected is not None and checksum != expected:
        raise PreprocessingError(f"model-selection artifact hash mismatch: {source}")
    artifacts[source.relative_to(workspace_root()).as_posix()] = checksum
    return source


def _json(
    path: str | Path, artifacts: dict[str, str], expected: str | None = None
) -> dict[str, Any]:
    """Read the JSON payload associated with an artifact."""
    source = _bind(path, artifacts, expected)
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PreprocessingError("model-selection source must be a JSON object")
    return payload


def _baseline_selection(
    model_root: Path,
    dataset_root: Path,
    role_by_storm: dict[str, str],
    protocol_hash: str,
    artifacts: dict[str, str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Identify the baseline settings chosen on the calibration period."""
    from ..baseline.baseline_dataset import MULTIYEAR_BASELINE_DATASET_SCHEMA
    from ..baseline.baseline_models import TEMPORAL_BASELINE_RUN_SCHEMA

    audit = _json(model_root / "audit.json", artifacts)
    invariants = audit.get("invariants", {})
    sources = audit.get("sources", {})
    if (
        audit.get("schema") != TEMPORAL_BASELINE_RUN_SCHEMA
        or audit.get("complete") is not True
        or audit.get("seed") != 42
        or invariants.get("test_role_materialized") is not False
        or invariants.get("test_years_used_for_model_selection") is not False
        or invariants.get("model_selection_frozen") is not False
        or sources.get("split_protocol_sha256") != protocol_hash
    ):
        raise PreprocessingError("baseline selection is not an eligible seed-42 fit")
    dataset_audit = _json(
        dataset_root / "audit.json", artifacts, sources["dataset_audit_sha256"]
    )
    dataset_artifacts = dataset_audit.get("artifacts", {})
    if (
        dataset_audit.get("schema") != MULTIYEAR_BASELINE_DATASET_SCHEMA
        or dataset_audit.get("sources", {}).get("fold_protocol_sha256") != protocol_hash
        or dataset_artifacts != sources.get("dataset_artifacts")
    ):
        raise PreprocessingError("baseline selection and dataset disagree")
    for name in ("samples", "features"):
        _bind(
            dataset_root / ("samples.csv" if name == "samples" else "features.npy"),
            artifacts,
            dataset_artifacts[f"{name}_sha256"],
        )
    with (dataset_root / "samples.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (
        not rows
        or len(rows) != dataset_audit.get("rows")
        or len({row["sample_id"] for row in rows}) != len(rows)
        or {row.get("temporal_role") for row in rows} != {"fit", "calibration"}
        or any(role_by_storm.get(row["storm_id"]) != row.get("temporal_role") for row in rows)
    ):
        raise PreprocessingError("baseline selection contains invalid or test-role samples")
    input_artifacts = dataset_audit.get("input_artifacts")
    if not isinstance(input_artifacts, dict) or any(
        row["patch_uri"] not in input_artifacts for row in rows
    ):
        raise PreprocessingError("baseline selection lacks its CNN input artifact inventory")
    for uri, digest in input_artifacts.items():
        _bind(uri, artifacts, digest)
    partition = audit.get("diagnostics", {}).get("partition", {})
    for role in ("fit", "calibration"):
        selected = [row for row in rows if row["temporal_role"] == role]
        if partition.get(f"{role}_samples") != len(selected) or partition.get(
            f"{role}_storms"
        ) != sorted({row["storm_id"] for row in selected}):
            raise PreprocessingError("baseline selection partition does not reconcile")
    if partition.get("test_samples") != 0:
        raise PreprocessingError("baseline selection used test samples")
    required = {
        f"{target}-{suffix}"
        for target in ("wind", "pressure")
        for suffix in ("gbm.joblib", "cnn.pt", "cnn-statistics.npz")
    } | {"predictions.csv"}
    if set(audit.get("artifacts", {})) != required:
        raise PreprocessingError("baseline model artifact inventory is incomplete")
    for name, digest in audit["artifacts"].items():
        _bind(model_root / name, artifacts, digest)
    return audit, dataset_audit


def _updater_selection(
    root: Path,
    system: str,
    episode_hash: str,
    partitions: dict[str, list[dict[str, Any]]],
    artifacts: dict[str, str],
    device: Any,
) -> tuple[Any, dict[str, Any]]:
    """Identify the event updater chosen on the calibration period."""
    import torch

    from ..updater.multimodal_updater import CausalMultimodalUpdater
    from ..updater.updater_training import TEMPORAL_UPDATER_RUN_SCHEMA

    root_audit = _json(root / "audit.json", artifacts)
    if (
        root_audit.get("schema") != TEMPORAL_UPDATER_RUN_SCHEMA
        or root_audit.get("complete") is not True
        or root_audit.get("system") != system
        or root_audit.get("seed") != 42
        or root_audit.get("episode_audit_sha256") != episode_hash
        or root_audit.get("completed_assignments") != ["temporal"]
        or set(root_audit.get("assignment_audit_sha256", {})) != {"temporal"}
    ):
        raise PreprocessingError(f"{system} updater root is not an eligible selection")
    run_root = root / "temporal"
    audit = _json(
        run_root / "audit.json",
        artifacts,
        root_audit["assignment_audit_sha256"]["temporal"],
    )
    expected_partitions = {
        name: {
            "snapshots": len(snapshots),
            "storms": sorted({snapshot["storm_id"] for snapshot in snapshots}),
        }
        for name, snapshots in partitions.items()
    }
    if (
        audit.get("schema") != TEMPORAL_UPDATER_RUN_SCHEMA
        or audit.get("complete") is not True
        or audit.get("system") != system
        or audit.get("seed") != 42
        or audit.get("model_assignment") != "temporal"
        or audit.get("episode_audit_sha256") != episode_hash
        or audit.get("partition") != expected_partitions
    ):
        raise PreprocessingError(f"{system} updater selection partition is invalid")
    model_path = _bind(run_root / "model.pt", artifacts, audit["model_sha256"])
    normalization = _json(
        run_root / "normalization.json", artifacts, audit["normalization_sha256"]
    )
    model = CausalMultimodalUpdater(
        embedding_dim=int(audit["embedding_dim"]),
        attention_heads=int(audit["attention_heads"]),
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model, normalization


def freeze_temporal_models(
    *,
    split_protocol_path: str | Path,
    baseline_dataset_dir: str | Path,
    baseline_model_dir: str | Path,
    episode_dir: str | Path,
    fix_model_dir: str | Path,
    full_model_dir: str | Path,
    output_path: str | Path,
    device: str = "cpu",
) -> dict[str, Any]:
    """Calibrate on 2023 and freeze all selected models before test materialisation.

    Parameters
    ----------
    split_protocol_path
        Fixed, whole-storm multiyear protocol.
    baseline_dataset_dir
        The exact fit/calibration dataset used by the baseline models.
    baseline_model_dir
        Completed seed-42 temporal GBM and CNN model directory.
    episode_dir
        Fit/calibration episodes shared by both updaters.
    fix_model_dir, full_model_dir
        Completed seed-42 temporal updater directories.
    output_path
        New immutable JSON file binding selection evidence and RI calibration.
    device
        Calibration inference device, either ``cpu`` or ``cuda``.

    Returns
    -------
    dict
        Frozen model identities, calibration parameters, and evidence hashes.
    """
    import torch

    from ..baseline.baseline_dataset import _protocol_assignments
    from ..forecast.aifs_bulk import _write_immutable_json
    from ..updater.intermittent_replay import IntermittentAvailabilityScenario
    from ..updater.updater_data import EventLoader, load_updater_episode_data
    from ..updater.updater_episodes import MULTIYEAR_UPDATER_EPISODE_SCHEMA
    from ..updater.updater_replay import _fit_calibrator
    from ..updater.updater_training import _partition_snapshots

    destination = confine(output_path)
    if destination.exists():
        raise PreprocessingError(f"refusing to overwrite model-selection freeze {destination}")
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise PreprocessingError("model-selection calibration device is unavailable")
    artifacts: dict[str, str] = {}
    protocol_source = _bind(split_protocol_path, artifacts)
    protocol_uri = protocol_source.relative_to(workspace_root()).as_posix()
    protocol_hash = artifacts[protocol_uri]
    roles, _, _, _ = _protocol_assignments(protocol_source, ("fit", "calibration"))
    model_root = confine(baseline_model_dir, must_exist=True)
    dataset_root = confine(baseline_dataset_dir, must_exist=True)
    baseline_audit, _ = _baseline_selection(
        model_root, dataset_root, roles, protocol_hash, artifacts
    )
    episodes = load_updater_episode_data(episode_dir)
    episode_audit_path = _bind(episodes.root / "audit.json", artifacts)
    episode_uri = episode_audit_path.relative_to(workspace_root()).as_posix()
    episode_hash = artifacts[episode_uri]
    baseline_uri = (model_root / "audit.json").relative_to(workspace_root()).as_posix()
    dataset_uri = (dataset_root / "audit.json").relative_to(workspace_root()).as_posix()
    episode_sources = episodes.audit.get("sources", {})
    if (
        episodes.audit.get("schema") != MULTIYEAR_UPDATER_EPISODE_SCHEMA
        or episode_sources.get("baseline_model_audit_sha256") != artifacts[baseline_uri]
        or episode_sources.get("baseline_dataset_audit_sha256")
        != baseline_audit["sources"]["dataset_audit_sha256"]
        or episode_sources.get("fold_protocol_sha256") != protocol_hash
        or any(
            row.get("storm_temporal_role") != roles.get(row["storm_id"])
            for row in episodes.queries
        )
    ):
        raise PreprocessingError(
            "model-selection episodes violate the fit/calibration boundary"
        )
    scenario = episodes.audit.get("scenario")
    if not isinstance(scenario, dict):
        raise PreprocessingError("model-selection episodes lack their availability scenario")
    IntermittentAvailabilityScenario(**scenario)
    for name, digest in episodes.audit["artifacts"].items():
        _bind(episodes.root / name, artifacts, digest)
    partitions, queries = _partition_snapshots(episodes, "temporal")
    if not partitions["fit"] or not partitions["validation"] or partitions["test"]:
        raise PreprocessingError("model selection needs fit and calibration, without test")
    baseline = episodes.baselines["temporal"]
    climatology = float(baseline["ri_climatology"])
    if not math.isfinite(climatology) or not 0 < climatology < 1:
        raise PreprocessingError("frozen fit-only RI climatology is invalid")
    calibrations = {}
    model_roots = {"baseline": model_root}
    fix_normalization = None
    for system, model_dir in (("fix_only", fix_model_dir), ("full", full_model_dir)):
        root = confine(model_dir, must_exist=True)
        model_roots[system] = root
        model, normalization = _updater_selection(
            root, system, episode_hash, partitions, artifacts, torch.device(device)
        )
        if system == "fix_only":
            fix_normalization = normalization.get("fix")
        elif fix_normalization is None or normalization.get("fix") != fix_normalization:
            raise PreprocessingError("matched updater fix normalizations disagree")
        _, calibrations[system] = _fit_calibrator(
            model,
            EventLoader(episodes.events, normalization, cache_size=512),
            partitions["validation"],
            queries,
            baseline,
            system,
        )
    for relative_path in (
        "baseline/baseline_dataset.py",
        "baseline/baseline_models.py",
        "corrections/model_selection.py",
        "evaluation/updater_evaluation.py",
        "fixes/fix_events.py",
        "observations/event_centers.py",
        "observations/satellite_crops.py",
        "updater/intermittent_replay.py",
        "updater/multimodal_updater.py",
        "updater/updater_data.py",
        "updater/updater_episodes.py",
        "updater/updater_replay.py",
        "updater/updater_training.py",
    ):
        _bind(workspace_root() / "src" / "aifs_tcint" / relative_path, artifacts)
    freeze = {
        "schema": MODEL_SELECTION_SCHEMA,
        "created_at": datetime.now(UTC).isoformat(),
        "seed": 42,
        "split_protocol": {"uri": protocol_uri, "sha256": protocol_hash},
        "models": {
            system: root.relative_to(workspace_root()).as_posix()
            for system, root in model_roots.items()
        },
        "training_episode_audit": {"uri": episode_uri, "sha256": episode_hash},
        "baseline_dataset_audit": {"uri": dataset_uri, "sha256": artifacts[dataset_uri]},
        "availability_scenario": scenario,
        "ri_climatology": climatology,
        "ri_calibrations": calibrations,
        "artifacts": artifacts,
        "invariants": {
            "model_selection_frozen": True,
            "fit_role": "fit",
            "calibration_role": "calibration",
            "test_role_materialized": False,
            "test_years_used_for_model_selection": False,
        },
        "complete": True,
    }
    _write_immutable_json(destination, freeze)
    return freeze


def load_model_selection_freeze(path: str | Path) -> dict[str, Any]:
    """Verify all frozen evidence before permitting held-out inference.

    Parameters
    ----------
    path
        Immutable model-selection JSON produced after calibration.

    Returns
    -------
    dict
        Frozen model and calibration configuration with verified artifact hashes.
    """
    from ..updater.intermittent_replay import IntermittentAvailabilityScenario

    freeze = _json(path, {})
    invariants = freeze.get("invariants", {})
    artifacts = freeze.get("artifacts")
    if (
        freeze.get("schema") != MODEL_SELECTION_SCHEMA
        or freeze.get("complete") is not True
        or freeze.get("seed") != 42
        or invariants.get("model_selection_frozen") is not True
        or invariants.get("fit_role") != "fit"
        or invariants.get("calibration_role") != "calibration"
        or invariants.get("test_role_materialized") is not False
        or invariants.get("test_years_used_for_model_selection") is not False
        or not isinstance(artifacts, dict)
        or not artifacts
        or set(freeze.get("models", {})) != {"baseline", "fix_only", "full"}
        or set(freeze.get("ri_calibrations", {})) != {"fix_only", "full"}
    ):
        raise PreprocessingError("model-selection freeze is incomplete")
    IntermittentAvailabilityScenario(**freeze["availability_scenario"])
    if not math.isfinite(freeze["ri_climatology"]) or not 0 < freeze["ri_climatology"] < 1:
        raise PreprocessingError("frozen RI climatology is invalid")
    for calibration in freeze["ri_calibrations"].values():
        if calibration.get("method") == "storm_balanced_platt_scaling":
            if any(
                not isinstance(calibration.get(name), (int, float))
                or not math.isfinite(calibration[name])
                for name in ("coefficient", "intercept")
            ):
                raise PreprocessingError("frozen RI calibration parameters are invalid")
        elif calibration.get("method") != "identity_single_class_fallback":
            raise PreprocessingError("frozen RI calibration method is invalid")
    for record in (
        freeze["split_protocol"],
        freeze["training_episode_audit"],
        freeze["baseline_dataset_audit"],
    ):
        if artifacts.get(record["uri"]) != record["sha256"]:
            raise PreprocessingError("frozen source is absent from the artifact inventory")
    for root in freeze["models"].values():
        if str(Path(root) / "audit.json") not in artifacts:
            raise PreprocessingError("frozen model is absent from the artifact inventory")
    verified: dict[str, str] = {}
    for uri, digest in artifacts.items():
        if not isinstance(digest, str) or len(digest) != 64:
            raise PreprocessingError("frozen artifact checksum is invalid")
        _bind(uri, verified, digest)
    dataset_audit = _json(freeze["baseline_dataset_audit"]["uri"], {})
    if not dataset_audit.get("input_artifacts") or any(
        artifacts.get(uri) != digest
        for uri, digest in dataset_audit["input_artifacts"].items()
    ):
        raise PreprocessingError("frozen CNN input artifact inventory is incomplete")
    for system, root in freeze["models"].items():
        model_root = confine(root, must_exist=True)
        audit = _json(model_root / "audit.json", {})
        if system == "baseline":
            expected = {
                str(Path(root) / name): digest for name, digest in audit["artifacts"].items()
            }
        else:
            run_uri = str(Path(root) / "temporal")
            run_audit = _json(model_root / "temporal" / "audit.json", {})
            expected = {
                f"{run_uri}/audit.json": audit["assignment_audit_sha256"]["temporal"],
                f"{run_uri}/model.pt": run_audit["model_sha256"],
                f"{run_uri}/normalization.json": run_audit["normalization_sha256"],
            }
        if any(artifacts.get(uri) != digest for uri, digest in expected.items()):
            raise PreprocessingError("frozen model artifact inventory is incomplete")
    return freeze


def verify_temporal_roles(
    role_by_storm: dict[str, str], freeze_record: dict[str, str] | None = None
) -> dict[str, Any] | None:
    """Validate a preparation stage's roles and its frozen test boundary.

    Parameters
    ----------
    role_by_storm
        Complete-storm assignments selected by the preparation stage.
    freeze_record
        Selection-freeze URI and SHA-256 from the parent artifact. Test stages
        require this record, including when no satellite events are available.

    Returns
    -------
    dict or None
        Verified frozen configuration for test-only preparation, or ``None``
        for a fit/calibration stage that cannot materialise test samples.
    """
    roles = set(role_by_storm.values())
    if freeze_record is None:
        if not roles <= {"fit", "calibration"}:
            raise PreprocessingError("test-role preparation requires model-selection freeze")
        return None
    if not roles <= {"test"} or set(freeze_record) != {"uri", "sha256"}:
        raise PreprocessingError("frozen test preparation must be separate from model fitting")
    if not isinstance(freeze_record["sha256"], str) or len(freeze_record["sha256"]) != 64:
        raise PreprocessingError("test model-selection checksum is invalid")
    path = _bind(freeze_record["uri"], {}, freeze_record["sha256"])
    freeze = load_model_selection_freeze(path)
    protocol = _json(freeze["split_protocol"]["uri"], {})
    test_storms = {row["storm_id"] for row in protocol["rows"] if row["role"] == "test"}
    if not set(role_by_storm) <= test_storms:
        raise PreprocessingError("test preparation contains a storm outside the frozen split")
    return freeze
