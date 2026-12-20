"""Whole-pipeline checks for temporal selection and immutable model evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from aifs_tcint.baseline import baseline_models
from aifs_tcint.baseline.baseline_dataset import (
    MULTIYEAR_BASELINE_DATASET_SCHEMA,
    _protocol_assignments,
    write_baseline_dataset,
)
from aifs_tcint.baseline.baseline_models import BaselineData, train_baseline_temporal
from aifs_tcint.corrections.model_selection import (
    freeze_temporal_models,
    load_model_selection_freeze,
)
from aifs_tcint.data.multiyear_splits import MULTIYEAR_SPLIT_SCHEMA
from aifs_tcint.data.preprocessing import PreprocessingError
from aifs_tcint.paths import workspace_root
from aifs_tcint.updater import updater_replay
from aifs_tcint.updater.multimodal_updater import CausalMultimodalUpdater
from aifs_tcint.updater.updater_data import (
    compute_fold_normalizations,
    load_updater_episode_data,
)
from aifs_tcint.updater.updater_episodes import (
    MULTIYEAR_UPDATER_EPISODE_SCHEMA,
    write_updater_episode_index,
)
from aifs_tcint.updater.updater_training import (
    TEMPORAL_UPDATER_RUN_SCHEMA,
    _partition_snapshots,
)


def _hash(path: Path) -> str:
    """Prepare the hash fixture."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    """Write JSON for the test case."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _selection_inputs(root: Path, monkeypatch) -> dict:
    """Prepare the selection inputs fixture."""
    storms = ("AL012022", "EP012022", "AL012023")
    roles = ("fit", "fit", "calibration")
    patch_path = root / "synthetic-patches.npy"
    patches = np.ones((6, 20, 32, 32), np.float32)
    np.save(patch_path, patches)
    protocol_path = root / "protocol.json"
    _write_json(
        protocol_path,
        {
            "schema": MULTIYEAR_SPLIT_SCHEMA,
            "rows": [
                {"storm_id": storm, "season": int(storm[-4:]), "role": role}
                for storm, role in zip((*storms, "AL012024"), (*roles, "test"), strict=True)
            ],
            "causal_boundary": {
                "future_information_used": False,
                "target_values_used": False,
                "best_track_centers_used": False,
                "complete_storm_roles": True,
                "test_years_used_for_model_selection": False,
            },
        },
    )
    rows, snapshots, queries, events = [], [], [], {}
    for storm_index, (storm, role) in enumerate(zip(storms, roles, strict=True)):
        issue = f"{storm[-4:]}-08-01T00:00:00+00:00"
        event_id = f"fix-{storm}"
        events[event_id] = {
            "event_id": event_id,
            "storm_id": storm,
            "temporal_role": role,
            "modality": "fix",
            "acquisition_end": issue,
            "available_at": issue,
            "max_wind_kt": 45.0,
            "min_pressure_hpa": 995.0,
            "center_lat": 15.0,
            "center_lon": -60.0,
        }
        crop_path = root / f"crop-{storm_index}.npz"
        np.savez_compressed(
            crop_path,
            values=np.full((16, 32, 32), 250.0, dtype=np.float32),
            mask=np.ones((16, 32, 32), dtype=bool),
        )
        geo_id = f"geo-{storm}"
        events[geo_id] = {
            "event_id": geo_id, "storm_id": storm, "temporal_role": role,
            "modality": "geo", "acquisition_end": issue, "available_at": issue,
            "artifact_uri": crop_path.relative_to(workspace_root()).as_posix(),
            "artifact_sha256": _hash(crop_path),
        }
        snapshots.append(
            {
                "snapshot_id": storm,
                "episode_id": storm,
                "task_id": storm,
                "storm_id": storm,
                "temporal_role": role,
                "anchor_issue_time": issue,
                "as_of_time": issue,
                "trigger": "anchor",
                "event_ids": [event_id, geo_id],
            }
        )
        for offset, lead in enumerate((6, 12)):
            valid_time = f"{storm[-4:]}-08-01T{lead:02d}:00:00+00:00"
            sample_id = f"{storm}:{lead}"
            queries.append(
                {
                    "snapshot_id": storm,
                    "sample_index": len(rows),
                    "sample_id": sample_id,
                    "task_id": storm,
                    "storm_id": storm,
                    "storm_temporal_role": role,
                    "as_of_time": issue,
                    "valid_time": valid_time,
                    "lead_from_as_of_hours": lead,
                    "anchor_lead_hours": lead,
                    "target_wind_kt": 47.0,
                    "target_pressure_hpa": 993.0,
                    "ri_label": str(offset),
                }
            )
            rows.append(
                {
                    "sample_id": sample_id,
                    "task_id": storm,
                    "storm_id": storm,
                    "temporal_role": role,
                    "initialization_time": issue,
                    "valid_time": valid_time,
                    "lead_hours": str(lead),
                    "patch_uri": patch_path.relative_to(workspace_root()).as_posix(),
                    "patch_time_index": str(offset),
                    "raw_aifs_wind_kt": "45.0",
                    "raw_aifs_pressure_hpa": "995.0",
                    "target_wind_kt": "47.0",
                    "target_pressure_hpa": "993.0",
                    "wind_residual_kt": "2.0",
                    "pressure_residual_hpa": "-2.0",
                    "ri_label": str(offset),
                }
            )
    features = np.arange(6 * 96, dtype=np.float32).reshape(6, 96) / 100
    dataset_root = root / "dataset"
    dataset_paths = write_baseline_dataset(
        rows,
        features,
        {
            "schema": MULTIYEAR_BASELINE_DATASET_SCHEMA,
            "rows": 6,
            "feature_count": 96,
            "input_artifacts": {
                patch_path.relative_to(workspace_root()).as_posix(): _hash(patch_path)
            },
            "sources": {"fold_protocol_sha256": _hash(protocol_path)},
        },
        dataset_root,
    )
    dataset_audit = json.loads(dataset_paths["audit"].read_text())
    data = BaselineData(
        tuple(rows), features, patches, dataset_audit
    )
    monkeypatch.setattr(baseline_models, "load_baseline_data", lambda path: data)
    baseline_root = root / "baseline"
    train_baseline_temporal(
        dataset_dir=dataset_root,
        split_protocol_path=protocol_path,
        output_dir=baseline_root,
        seed=42,
        cnn_epochs=1,
    )
    baseline = baseline_models.predict_baseline_temporal_all(data, baseline_root)
    baseline.update(ri_climatology=0.5, fit_role="fit", calibration_role="calibration")
    episode_root = root / "episodes"
    write_updater_episode_index(
        snapshots,
        queries,
        events,
        {"temporal": baseline},
        {
            "schema": MULTIYEAR_UPDATER_EPISODE_SCHEMA,
            "snapshots": len(snapshots),
            "queries": len(queries),
            "events": len(events),
            "scenario": {
                "name": "acquisition",
                "mode": "acquisition_time",
                "pmw_sar_delay_hours": 0.0,
            },
            "sources": {
                "baseline_model_audit_sha256": _hash(baseline_root / "audit.json"),
                "baseline_dataset_audit_sha256": _hash(dataset_root / "audit.json"),
                "fold_protocol_sha256": _hash(protocol_path),
            },
        },
        episode_root,
    )
    episode_hash = _hash(episode_root / "audit.json")
    normalization = {"fix": {"mean": [0.0] * 4, "scale": [1.0] * 4}}
    for system in ("fix_only", "full"):
        run_root = root / system / "temporal"
        run_root.mkdir(parents=True)
        torch.manual_seed(42)
        model = CausalMultimodalUpdater(embedding_dim=8, attention_heads=2)
        torch.save(model.state_dict(), run_root / "model.pt")
        model_normalization = dict(normalization)
        if system == "full":
            model_normalization["geo"] = {"mean": [250.0] * 16, "scale": [1.0] * 16}
        _write_json(run_root / "normalization.json", model_normalization)
        _write_json(
            run_root / "audit.json",
            {
                "schema": TEMPORAL_UPDATER_RUN_SCHEMA,
                "complete": True,
                "system": system,
                "seed": 42,
                "model_assignment": "temporal",
                "episode_audit_sha256": episode_hash,
                "embedding_dim": 8,
                "attention_heads": 2,
                "model_sha256": _hash(run_root / "model.pt"),
                "normalization_sha256": _hash(run_root / "normalization.json"),
                "partition": {
                    "fit": {"snapshots": 2, "storms": sorted(storms[:2])},
                    "validation": {"snapshots": 1, "storms": [storms[2]]},
                    "test": {"snapshots": 0, "storms": []},
                },
            },
        )
        _write_json(
            root / system / "audit.json",
            {
                "schema": TEMPORAL_UPDATER_RUN_SCHEMA,
                "complete": True,
                "system": system,
                "seed": 42,
                "completed_assignments": ["temporal"],
                "episode_audit_sha256": episode_hash,
                "assignment_audit_sha256": {"temporal": _hash(run_root / "audit.json")},
            },
        )
    return {
        "split_protocol_path": protocol_path,
        "baseline_dataset_dir": dataset_root,
        "baseline_model_dir": baseline_root,
        "episode_dir": episode_root,
        "fix_model_dir": root / "fix_only",
        "full_model_dir": root / "full",
        "output_path": root / "freeze.json",
    }


def test_selection_calibrates_only_2023_and_detects_changed_models(confined_tmp, monkeypatch):
    """Check selection calibrates only 2023 and detects changed models."""
    arguments = _selection_inputs(confined_tmp, monkeypatch)

    freeze = freeze_temporal_models(**arguments)

    assert load_model_selection_freeze(arguments["output_path"]) == freeze
    assert freeze["invariants"]["test_role_materialized"] is False
    assert freeze["ri_calibrations"]["full"]["samples"] == 2
    assert freeze["ri_calibrations"]["fix_only"]["storms"] == 1
    assignments, _, _, _ = _protocol_assignments(
        arguments["split_protocol_path"],
        ("test",),
        model_selection_freeze_path=arguments["output_path"],
    )
    assert assignments == {"AL012024": "test"}
    with pytest.raises(PreprocessingError, match="temporal roles are invalid"):
        _protocol_assignments(arguments["split_protocol_path"], ("test",))
    training_data = baseline_models.load_baseline_data(arguments["baseline_dataset_dir"])
    test_row = {
        **training_data.rows[0],
        "storm_id": "AL012024",
        "temporal_role": "test",
        "initialization_time": "2024-08-01T00:00:00+00:00",
        "valid_time": "2024-08-01T06:00:00+00:00",
    }
    test_audit = {
        **training_data.audit,
        "model_selection_freeze": {
            "uri": arguments["output_path"].relative_to(workspace_root()).as_posix(),
            "sha256": _hash(arguments["output_path"]),
        },
    }
    test_data = BaselineData(
        (test_row,), training_data.features[:1], training_data.patches[:1], test_audit
    )
    predictions = baseline_models.predict_frozen_temporal_baseline(
        test_data, arguments["output_path"]
    )
    changed_targets = BaselineData(
        ({**test_row, "target_wind_kt": "190.0", "target_pressure_hpa": "855.0"},),
        test_data.features,
        test_data.patches,
        test_audit,
    )
    repeated = baseline_models.predict_frozen_temporal_baseline(
        changed_targets, arguments["output_path"]
    )
    for name in predictions:
        np.testing.assert_array_equal(predictions[name], repeated[name])
    with pytest.raises(PreprocessingError, match="refusing to overwrite"):
        freeze_temporal_models(**arguments)
    patch_path = confined_tmp / "synthetic-patches.npy"
    original_patch = patch_path.read_bytes()
    patch_path.write_bytes(original_patch + b"changed")
    with pytest.raises(PreprocessingError, match="hash mismatch"):
        load_model_selection_freeze(arguments["output_path"])
    patch_path.write_bytes(original_patch)
    model_path = confined_tmp / "full" / "temporal" / "model.pt"
    original = model_path.read_bytes()
    model_path.write_bytes(original + b"changed")
    with pytest.raises(PreprocessingError, match="hash mismatch"):
        load_model_selection_freeze(arguments["output_path"])
    model_path.write_bytes(original)
    del freeze["artifacts"][model_path.relative_to(workspace_root()).as_posix()]
    _write_json(confined_tmp / "incomplete-freeze.json", freeze)
    with pytest.raises(PreprocessingError, match="artifact inventory is incomplete"):
        load_model_selection_freeze(confined_tmp / "incomplete-freeze.json")


def test_selection_rejects_rehashed_test_queries(confined_tmp, monkeypatch):
    """Check selection rejects rehashed test queries."""
    arguments = _selection_inputs(confined_tmp, monkeypatch)
    query_path = arguments["episode_dir"] / "queries.csv"
    query_path.write_text(query_path.read_text().replace("calibration", "test"))
    audit_path = arguments["episode_dir"] / "audit.json"
    audit = json.loads(audit_path.read_text())
    audit["artifacts"]["queries.csv"] = _hash(query_path)
    _write_json(audit_path, audit)

    with pytest.raises(PreprocessingError, match="test-role preparation requires"):
        freeze_temporal_models(**arguments)

    assert not arguments["output_path"].exists()


def test_query_free_storms_keep_role_checks_without_entering_training(
    confined_tmp, monkeypatch,
):
    """Check query free storms keep role checks without entering training."""
    arguments = _selection_inputs(confined_tmp, monkeypatch)
    original = load_updater_episode_data(arguments["episode_dir"])
    modalities = frozenset({"fix"})
    normalization = compute_fold_normalizations(original, modalities)
    partitions, _ = _partition_snapshots(original, "temporal")
    snapshots = list(original.snapshots)
    events = dict(original.events)
    for storm, role in (("EP022022", "fit"), ("AL062023", "calibration")):
        event_id = f"fix-{storm}"
        issue = f"{storm[-4:]}-08-01T00:00:00+00:00"
        events[event_id] = {
            **events["fix-AL012022"], "event_id": event_id, "storm_id": storm,
            "temporal_role": role, "max_wind_kt": 200.0,
            "acquisition_end": issue, "available_at": issue,
        }
        snapshots.append({
            **snapshots[0], "snapshot_id": storm, "episode_id": storm,
            "task_id": storm, "storm_id": storm, "temporal_role": role,
            "event_ids": [event_id],
            "anchor_issue_time": issue, "as_of_time": issue,
        })
    episode_root = confined_tmp / "query-free-episodes"
    audit = {
        **original.audit, "snapshots": len(snapshots), "events": len(events),
    }
    write_updater_episode_index(
        snapshots, list(original.queries), events, original.baselines, audit, episode_root,
    )

    loaded = load_updater_episode_data(episode_root)

    assert len(loaded.snapshots) == len(original.snapshots) + 2
    assert loaded.queries == original.queries
    assert compute_fold_normalizations(loaded, modalities) == normalization
    assert _partition_snapshots(loaded, "temporal")[0] == partitions
    for name, changed_snapshot, message in (
        ("unfrozen-test", {"temporal_role": "test"}, "test-role preparation requires"),
        ("conflicting-role", {"storm_id": "AL012023", "temporal_role": "fit"},
         "snapshots disagree with query temporal roles"),
    ):
        changed = [*snapshots[:-1], {**snapshots[-1], **changed_snapshot}]
        rejected_root = confined_tmp / name
        write_updater_episode_index(
            changed, list(original.queries), events, original.baselines, audit, rejected_root,
        )
        with pytest.raises(PreprocessingError, match=message):
            load_updater_episode_data(rejected_root)


def test_frozen_replay_keeps_six_methods_paired_without_refitting(confined_tmp, monkeypatch):
    """Check frozen replay keeps six methods paired without refitting."""
    arguments = _selection_inputs(confined_tmp, monkeypatch)
    freeze = freeze_temporal_models(**arguments)
    training = load_updater_episode_data(arguments["episode_dir"])
    snapshot = json.loads(json.dumps(training.snapshots[0]).replace("2022", "2024"))
    snapshot["temporal_role"] = "test"
    queries = json.loads(json.dumps(training.queries[:2]).replace("2022", "2024"))
    for query in queries:
        query["storm_temporal_role"] = "test"
    test_events = {}
    for event_id in training.snapshots[0]["event_ids"]:
        event = dict(training.events[event_id])
        for field in ("event_id", "storm_id", "acquisition_end", "available_at"):
            event[field] = event[field].replace("2022", "2024")
        event["temporal_role"] = "test"
        test_events[event["event_id"]] = event
    baseline = {
        name: values[:2] if isinstance(values, np.ndarray) else values
        for name, values in training.baselines["temporal"].items()
    }
    baseline.update(raw_wind=np.full(2, 45.0), raw_pressure=np.full(2, 995.0))
    test_root = confined_tmp / "test-episodes"
    write_updater_episode_index(
        [snapshot], queries, test_events, {"temporal": baseline},
        {
            "schema": MULTIYEAR_UPDATER_EPISODE_SCHEMA,
            "snapshots": 1, "queries": 2, "events": 2,
            "scenario": freeze["availability_scenario"],
            "sources": training.audit["sources"],
            "model_selection_freeze": {
                "uri": arguments["output_path"].relative_to(workspace_root()).as_posix(),
                "sha256": _hash(arguments["output_path"]),
            },
        },
        test_root,
    )

    def forbidden_refit(*args, **kwargs):
        """Fail if evaluation attempts to fit a model on held-out storms."""
        pytest.fail("held-out replay must never fit a calibrator")

    monkeypatch.setattr(updater_replay, "_fit_calibrator", forbidden_refit)
    rows, audit = updater_replay.build_frozen_temporal_replay(
        episode_dir=test_root, model_selection_freeze_path=arguments["output_path"],
    )
    assert len(rows) == 2
    assert {row["storm_id"] for row in rows} == {"AL012024"}
    for row in rows:
        for method in ("raw_aifs", "gbm", "cnn", "baseline", "fix_only", "full"):
            assert np.isfinite(row[f"{method}_wind_kt"])
        assert 0 <= row["full_ri_probability"] <= 1
    assert audit["calibrations"] == freeze["ri_calibrations"]
    paths = updater_replay.write_matched_replay(rows, audit, confined_tmp / "test-replay")
    assert paths["predictions"].is_file()
    from aifs_tcint.evaluation.updater_evaluation import (
        evaluate_frozen_replay,
        write_updater_evaluation,
    )

    diagnostics = evaluate_frozen_replay(
        prediction_path=paths["predictions"], bootstrap_replicates=10,
    )
    assert diagnostics["storms"] == 1
    assert len(diagnostics["methods"]) == 6
    assert "raw_aifs" not in diagnostics["storm_balanced"]["brier"]
    assert diagnostics["storm_balanced"]["wind_mae"]["raw_aifs"] == 2.0
    assert diagnostics["storm_balanced"]["wind_rmse"]["raw_aifs"] == 2.0
    output = write_updater_evaluation(diagnostics, confined_tmp / "test-accuracy")
    assert output.is_file()
    assert len((output.parent / "accuracy.csv").read_text().splitlines()) == 7
    for row in rows:
        row["ri_label"] = "0"
    no_ri = updater_replay.write_matched_replay(rows, audit, confined_tmp / "no-ri-replay")
    diagnostics = evaluate_frozen_replay(
        prediction_path=no_ri["predictions"], bootstrap_replicates=10,
    )
    assert diagnostics["paired_bootstrap"]["ri_positive_wind_mae"]["ci_95"] is None
    assert diagnostics["ri_probability_diagnostics"]["full"]["roc_auc"] is None
