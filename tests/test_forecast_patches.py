"""Tests for reproducible causal AIFS forecast-patch publication."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from netCDF4 import Dataset

from aifs_tcint.data.preprocessing import PreprocessingError
from aifs_tcint.forecast.forecast_patches import (
    PATCH_ARTIFACT_SCHEMA,
    PATCH_WORKLIST_SCHEMA,
    _select_causal_track,
    build_forecast_patch_artifact,
    build_forecast_patch_worklist,
    load_forecast_patch_artifact,
    patch_task_shard_index,
    write_forecast_patch_worklist,
)

REAL_RESULT = Path(
    "outputs/aifs-bulk/2023-real/cycles/2023-2023102418/attempt-0001/result.json"
)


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
def test_real_ri_patch_artifact_is_reproducible_and_immutable(confined_tmp):
    """Check real RI patch artifact is reproducible and immutable."""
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
