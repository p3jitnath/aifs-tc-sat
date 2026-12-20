"""Tests for reproducible causal AIFS forecast-patch publication."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from netCDF4 import Dataset

import aifs_tcint.forecast.forecast_patches as forecast_patches
from aifs_tcint.cli import build_parser
from aifs_tcint.data.preprocessing import PreprocessingError
from aifs_tcint.forecast.forecast_patches import (
    MULTIYEAR_PATCH_WORKLIST_SCHEMA,
    PATCH_ARTIFACT_SCHEMA,
    PATCH_WORKLIST_SCHEMA,
    _select_causal_track,
    build_forecast_patch_artifact,
    build_forecast_patch_worklist,
    load_forecast_patch_artifact,
    patch_task_shard_index,
    run_forecast_patch_worklist,
    write_forecast_patch_worklist,
)

REAL_RESULT = Path(
    "outputs/aifs-bulk/2023-real/cycles/2023-2023102418/attempt-0001/result.json"
)


def _write_multiyear_protocol(path: Path, rows: list[dict]) -> Path:
    """Write multiyear protocol for the test case."""
    path.write_text(
        json.dumps(
            {
                "schema": "aifs_tcint.multiyear_storm_split.v1",
                "causal_boundary": {
                    "future_information_used": False,
                    "target_values_used": False,
                    "best_track_centers_used": False,
                    "complete_storm_roles": True,
                    "test_years_used_for_model_selection": False,
                },
                "rows": rows,
            }
        ),
        encoding="utf-8",
    )
    return path


def _write_successful_cycle(bulk_root: Path, storm_id: str = "EP032016") -> Path:
    """Write successful cycle for the test case."""
    attempt = bulk_root / "cycles" / "2016-2016070406" / "attempt-0001"
    attempt.mkdir(parents=True)
    association_path = attempt / "storm_association.json"
    association_path.write_text(
        json.dumps(
            {
                "storm_associations": [
                    {
                        "storm_id": storm_id,
                        "association_valid": True,
                        "forecast_valid": True,
                        "aifs_track_points": [{"time": index} for index in range(5)],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    result_path = attempt / "result.json"
    result_path.write_text(
        json.dumps(
            {
                "status": "success",
                "forecast": {"time_steps": 5},
                "tracker": {"association_uri": str(association_path)},
            }
        ),
        encoding="utf-8",
    )
    return result_path


def test_worklist_is_deterministic_storm_level_and_immutable(confined_tmp):
    """Check worklist is deterministic storm level and immutable."""
    bulk_root = confined_tmp / "bulk"
    attempt = bulk_root / "cycles" / "2023-2023010100" / "attempt-0001"
    attempt.mkdir(parents=True)
    association_path = attempt / "storm_association.json"
    association_path.write_text(
        json.dumps(
            {
                "storm_associations": [
                    {
                        "storm_id": "EP022023",
                        "association_valid": True,
                        "forecast_valid": True,
                        "aifs_track_points": [{"time": index} for index in range(5)],
                    },
                    {
                        "storm_id": "AL012023",
                        "association_valid": True,
                        "forecast_valid": True,
                        "aifs_track_points": [{"time": index} for index in range(5)],
                    },
                    {
                        "storm_id": "AL992023",
                        "association_valid": False,
                        "forecast_valid": True,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    result_path = attempt / "result.json"
    result_path.write_text(
        json.dumps(
            {
                "status": "success",
                "tracker": {"association_uri": str(association_path)},
                "forecast": {"time_steps": 5},
            }
        ),
        encoding="utf-8",
    )
    failed_attempt = bulk_root / "cycles" / "2023-2023010106" / "attempt-0001"
    failed_attempt.mkdir(parents=True)
    (failed_attempt / "result.json").write_text(
        json.dumps({"status": "failure"}), encoding="utf-8"
    )

    first = build_forecast_patch_worklist(
        bulk_output_dir=bulk_root,
        config_path="configs/default.yaml",
    )
    second = build_forecast_patch_worklist(
        bulk_output_dir=bulk_root,
        config_path="configs/default.yaml",
    )

    assert first == second
    assert first["schema"] == PATCH_WORKLIST_SCHEMA
    assert [task["task_id"] for task in first["tasks"]] == [
        "2023-2023010100:AL012023",
        "2023-2023010100:EP022023",
    ]
    assert first["counts"] == {
        "cycle_directories": 2,
        "eligible_patch_tasks": 2,
        "excluded_cycles": 1,
        "excluded_storm_tasks": 0,
    }
    assert first["exclusions"] == [
        {"initialization_id": "2023-2023010106", "reason": "no_successful_result"}
    ]
    output = write_forecast_patch_worklist(first, confined_tmp / "worklist.json")
    assert json.loads(output.read_text(encoding="utf-8")) == first
    with pytest.raises(PreprocessingError, match="refusing to overwrite"):
        write_forecast_patch_worklist(first, output)


def test_worklist_recovers_valid_storm_from_partial_cycle(confined_tmp, monkeypatch):
    """Check worklist recovers valid storm from partial cycle."""
    bulk_root = confined_tmp / "bulk"
    attempt = bulk_root / "cycles" / "2016-2016070406" / "attempt-0001"
    attempt.mkdir(parents=True)
    association_path = attempt / "storm_association.json"
    association = {
        "storm_associations": [
            {
                "storm_id": "EP032016",
                "association_valid": True,
                "forecast_valid": True,
                "aifs_track_points": [{"time": index} for index in range(5)],
            },
            {
                "storm_id": "EP022016",
                "association_valid": False,
                "forecast_valid": False,
                "aifs_track_points": [],
            },
        ]
    }
    association_path.write_text(json.dumps(association), encoding="utf-8")
    result_path = attempt / "result.json"
    result = {
        "status": "failure",
        "forecast_artifact_valid": True,
        "forecast": {"time_steps": 5},
        "tracker": {"association_uri": str(association_path)},
    }
    result_path.write_text(json.dumps(result), encoding="utf-8")

    def load_partial_result(path):
        """Load partial result for the test case."""
        assert Path(path) == result_path
        return {
            "result": result,
            "effective_status": "failure",
            "association": association,
            "association_uri": str(association_path),
        }

    monkeypatch.setattr(
        "aifs_tcint.forecast.forecast_patches.load_effective_bulk_result",
        load_partial_result,
    )

    worklist = build_forecast_patch_worklist(
        bulk_output_dir=bulk_root,
        config_path="configs/default.yaml",
    )

    assert [task["task_id"] for task in worklist["tasks"]] == [
        "2016-2016070406:EP032016"
    ]
    assert worklist["exclusions"] == []


def test_multiyear_worklist_binds_every_task_to_frozen_temporal_role(confined_tmp):
    """Check multiyear worklist binds every task to frozen temporal role."""
    bulk_root = confined_tmp / "bulk"
    _write_successful_cycle(bulk_root)
    protocol_path = _write_multiyear_protocol(
        confined_tmp / "protocol.json",
        [{"storm_id": "EP032016", "season": 2016, "role": "fit"}],
    )

    worklist = build_forecast_patch_worklist(
        bulk_output_dir=bulk_root,
        config_path="configs/default.yaml",
        split_protocol_path=protocol_path,
    )

    assert worklist["schema"] == MULTIYEAR_PATCH_WORKLIST_SCHEMA
    assert worklist["tasks"][0]["temporal_role"] == "fit"
    assert worklist["counts"]["tasks_by_temporal_role"] == {
        "fit": 1,
        "calibration": 0,
        "test": 0,
    }
    assert worklist["causal_boundary"]["complete_storm_roles"] is True
    assert worklist["causal_boundary"]["test_years_used_for_model_selection"] is False


def test_multiyear_worklist_rejects_storm_absent_from_protocol(confined_tmp):
    """Check multiyear worklist rejects storm absent from protocol."""
    bulk_root = confined_tmp / "bulk"
    _write_successful_cycle(bulk_root)
    protocol_path = _write_multiyear_protocol(
        confined_tmp / "protocol.json",
        [{"storm_id": "AL012016", "season": 2016, "role": "fit"}],
    )

    with pytest.raises(PreprocessingError, match="absent from the multiyear"):
        build_forecast_patch_worklist(
            bulk_output_dir=bulk_root,
            config_path="configs/default.yaml",
            split_protocol_path=protocol_path,
        )


def test_worklist_cycle_count_uses_same_snapshot_as_processing(confined_tmp, monkeypatch):
    """Check worklist cycle count uses same snapshot as processing."""
    bulk_root = confined_tmp / "bulk"
    result_path = _write_successful_cycle(bulk_root)
    original_read_json = forecast_patches._read_json

    def add_cycle_after_snapshot(path, label):
        """Add cycle after snapshot for the test case."""
        if path == result_path:
            (bulk_root / "cycles" / "2016-2016070412").mkdir()
        return original_read_json(path, label)

    monkeypatch.setattr(forecast_patches, "_read_json", add_cycle_after_snapshot)

    worklist = build_forecast_patch_worklist(
        bulk_output_dir=bulk_root,
        config_path="configs/default.yaml",
    )

    assert worklist["counts"]["cycle_directories"] == 1
    assert len(worklist["tasks"]) == 1


def test_multiyear_runner_revalidates_task_role_against_protocol(confined_tmp):
    """Check multiyear runner revalidates task role against protocol."""
    protocol_path = _write_multiyear_protocol(
        confined_tmp / "protocol.json",
        [{"storm_id": "AL012024", "season": 2024, "role": "test"}],
    )
    worklist_path = confined_tmp / "worklist.json"
    worklist_path.write_text(
        json.dumps(
            {
                "schema": MULTIYEAR_PATCH_WORKLIST_SCHEMA,
                "sampling_config": {},
                "split_protocol": {
                    "uri": str(protocol_path),
                    "sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
                },
                "causal_boundary": {
                    "future_information_used": False,
                    "target_values_used": False,
                    "best_track_centers_used": False,
                    "complete_storm_roles": True,
                    "test_years_used_for_model_selection": False,
                },
                "tasks": [
                    {
                        "task_id": "2024-2024060100:AL012024",
                        "initialization_id": "2024-2024060100",
                        "storm_id": "AL012024",
                        "result_uri": "outputs/result.json",
                        "result_sha256": "0" * 64,
                        "temporal_role": "fit",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(PreprocessingError, match="disagrees with its temporal role"):
        run_forecast_patch_worklist(
            worklist_path=worklist_path,
            output_dir=confined_tmp / "patches",
        )


def test_patch_task_shards_are_deterministic_disjoint_and_complete():
    """Check patch task shards are deterministic disjoint and complete."""
    task_ids = [f"2023-20230101{hour:02d}:AL012023" for hour in range(24)]
    assignments = {
        shard: {task_id for task_id in task_ids if patch_task_shard_index(task_id, 4) == shard}
        for shard in range(4)
    }
    assert set().union(*assignments.values()) == set(task_ids)
    assert sum(len(task_ids) for task_ids in assignments.values()) == len(task_ids)
    assert all(
        assignments[left].isdisjoint(assignments[right])
        for left in range(4)
        for right in range(left + 1, 4)
    )
    with pytest.raises(PreprocessingError, match="shard count"):
        patch_task_shard_index("task", 0)


def test_runner_reuses_a_matching_immutable_patch_root(confined_tmp, monkeypatch):
    """Check runner reuses a matching immutable patch root."""
    config_path = Path("configs/default.yaml")
    result_uri = "outputs/aifs-bulk/2016-real/cycles/cycle/result.json"
    result_sha256 = "1" * 64
    worklist_path = confined_tmp / "worklist.json"
    worklist_path.write_text(
        json.dumps(
            {
                "schema": PATCH_WORKLIST_SCHEMA,
                "sampling_config": {
                    "uri": config_path.as_posix(),
                    "sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                },
                "tasks": [
                    {
                        "task_id": "2016-cycle:EP032016",
                        "initialization_id": "2016-cycle",
                        "storm_id": "EP032016",
                        "result_uri": result_uri,
                        "result_sha256": result_sha256,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    existing_root = confined_tmp / "existing"
    manifest_path = existing_root / "2016-cycle" / "EP032016" / "manifest.json"
    manifest_path.parent.mkdir(parents=True)
    manifest_path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        forecast_patches,
        "load_forecast_patch_artifact",
        lambda path: {
            "storm_id": "EP032016",
            "source_result": {"uri": result_uri, "sha256": result_sha256},
            "patch": {"sha256": "2" * 64},
        },
    )

    state = run_forecast_patch_worklist(
        worklist_path=worklist_path,
        output_dir=confined_tmp / "new",
        existing_output_dirs=(existing_root,),
    )

    assert state["processed_this_invocation"] == 0
    assert state["reused_existing_artifacts"] == 1
    assert state["successes_this_invocation"] == 0


def test_patch_worklist_cli_accepts_multiyear_split_protocol():
    """Check patch worklist CLI accepts multiyear split protocol."""
    args = build_parser().parse_args(
        [
            "build-aifs-patch-worklist",
            "--bulk-output",
            "outputs/aifs-bulk/2016-real",
            "--split-protocol",
            "outputs/splits/2016-2025-fixed-v1/protocol.json",
            "--output",
            "outputs/aifs-bulk/2016-worklist.json",
        ]
    )

    assert args.split_protocol.endswith("protocol.json")


def test_select_causal_track_rejects_invalid_or_ambiguous_associations():
    """Check select causal track rejects invalid or ambiguous associations."""
    valid = {
        "storm_associations": [
            {
                "storm_id": "AL202023",
                "association_valid": True,
                "forecast_valid": True,
                "aifs_track_points": [
                    {"valid_time": "2023-10-24T18:00:00+00:00", "lat": 24.0, "lon": -62.0}
                ],
            }
        ]
    }
    assert _select_causal_track(valid, "AL202023")[0]["lat"] == 24.0

    invalid = json.loads(json.dumps(valid))
    invalid["storm_associations"][0]["forecast_valid"] = False
    with pytest.raises(PreprocessingError, match="valid causal forecast track"):
        _select_causal_track(invalid, "AL202023")

    ambiguous = json.loads(json.dumps(valid))
    ambiguous["storm_associations"].append(ambiguous["storm_associations"][0].copy())
    with pytest.raises(PreprocessingError, match="exactly one"):
        _select_causal_track(ambiguous, "AL202023")


@pytest.mark.skipif(not REAL_RESULT.is_file(), reason="bounded real AIFS result is absent")
@pytest.mark.parametrize("forecast_flag", [True, None, False])
def test_real_ri_patch_artifact_is_reproducible_and_immutable(
    confined_tmp, monkeypatch, forecast_flag
):
    """Check real RI patch artifact is reproducible and immutable."""
    load_effective = forecast_patches.load_effective_bulk_result

    def load_verified_result(path):
        """Load verified result for the test case."""
        effective = load_effective(path)
        effective["result"] = dict(effective["result"])
        if forecast_flag is None:
            effective["result"].pop("forecast_artifact_valid", None)
        else:
            effective["result"]["forecast_artifact_valid"] = forecast_flag
        return effective

    monkeypatch.setattr(
        forecast_patches, "load_effective_bulk_result", load_verified_result
    )
    if forecast_flag is False:
        with pytest.raises(PreprocessingError, match="no validated forecast artifact"):
            build_forecast_patch_artifact(
                result_path=REAL_RESULT,
                storm_id="AL202023",
                config_path="configs/default.yaml",
                output_dir=confined_tmp / "rejected",
            )
        return

    paths = build_forecast_patch_artifact(
        result_path=REAL_RESULT,
        storm_id="AL202023",
        config_path="configs/default.yaml",
        output_dir=confined_tmp / "AL202023-2023102418",
    )

    manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    assert manifest["schema"] == PATCH_ARTIFACT_SCHEMA
    assert manifest["storm_id"] == "AL202023"
    assert manifest["patch"]["shape"] == [5, 20, 32, 32]
    assert (
        manifest["patch"]["tensor_sha256"]
        == "f82aedb407c79bc204240d770dce4b86db1340d3a5d6742079c8b3095eb70556"
    )
    assert manifest["causal_boundary"] == {
        "future_information_used": False,
        "target_values_used": False,
        "best_track_centers_used": False,
    }
    with Dataset(paths["patch"]) as dataset:
        assert dataset.variables["forecast_patch"].shape == (5, 20, 32, 32)
    assert load_forecast_patch_artifact(paths["manifest"])["storm_id"] == "AL202023"

    with pytest.raises(PreprocessingError, match="refusing to overwrite"):
        build_forecast_patch_artifact(
            result_path=REAL_RESULT,
            storm_id="AL202023",
            config_path="configs/default.yaml",
            output_dir=confined_tmp / "AL202023-2023102418",
        )

    manifest["patch"]["tensor_sha256"] = "0" * 64
    paths["manifest"].write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(PreprocessingError, match="tensor hash mismatch"):
        load_forecast_patch_artifact(paths["manifest"])
