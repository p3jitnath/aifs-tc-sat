"""Focused tests for the date-only AIFS bulk inventory and resume gate."""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
from datetime import UTC, datetime
from threading import Event

import pytest

from aifs_tcint.cli import build_parser
from aifs_tcint.forecast import aifs_bulk
from aifs_tcint.forecast.aifs_bulk import (
    BULK_PRODUCT,
    BULK_SCHEMA,
    AIFSBulkError,
    _associate_cycle_tracks,
    build_cycle_inventory,
    cycle_shard_index,
    load_cycle_inventory,
    run_bulk,
    shard_cycles,
    write_bulk_preflight,
    write_cycle_inventory,
)
from aifs_tcint.forecast.tempest_tracker import read_stitched_csv

TEST_STOP_AT = "2999-12-31T23:59:59Z"


def test_prefetch_yields_ready_inputs_and_honors_cutoff(confined_tmp, monkeypatch):
    """Check prefetch yields ready inputs and honors cutoff."""
    release_first = Event()
    selected = [{"initialization_id": str(index)} for index in range(3)]
    calls = []

    def prepare(cycle, root, stop_time):
        """Set up the inputs required by the scenario."""
        identifier = cycle["initialization_id"]
        calls.append(identifier)
        if identifier == "0":
            assert release_first.wait(timeout=5)
        return root / identifier

    monkeypatch.setattr(aifs_bulk, "_prefetch_cycle", prepare)
    future = datetime(2999, 12, 31, tzinfo=UTC)
    stream = aifs_bulk._prefetched_cycles(selected, confined_tmp, future, 1)
    try:
        first = next(stream)
        assert first[0] == selected[1]
    finally:
        release_first.set()
    prepared = [first, *stream]
    assert sorted(cycle["initialization_id"] for cycle, _ in prepared) == ["0", "1", "2"]
    assert sorted(calls) == ["0", "1", "2"]
    calls.clear()
    expired = datetime(2000, 1, 1, tzinfo=UTC)
    assert list(aifs_bulk._prefetched_cycles(selected, confined_tmp, expired, 1)) == []
    assert calls == []


def test_prepared_attempt_reuse_rejects_changes_and_started_inference(confined_tmp):
    """Check prepared attempt reuse rejects changes and started inference."""
    cycle_dir = confined_tmp / "cycles" / "2022-cycle"
    attempt = cycle_dir / "attempt-0001"
    (attempt / "era5-cache").mkdir(parents=True)
    artifacts = {}
    for name in (
        "earthkit.yaml", "prefetch.log",
        "era5-cache/cache-2.db", "era5-cache/a.cache",
    ):
        (attempt / name).write_text("verified")
        artifacts[name] = hashlib.sha256(b"verified").hexdigest()
    cycle_time = datetime(2022, 5, 26, tzinfo=UTC)
    config = aifs_bulk._make_aifs_config(
        cycle_time, attempt / "aifs_forecast.nc", attempt
    )
    artifacts[config.name] = hashlib.sha256(config.read_bytes()).hexdigest()
    (attempt / "prefetch.json").write_text(json.dumps({
        "returncode": 0, "initialization_id": cycle_dir.name,
        "prepared_artifacts": artifacts,
    }))
    assert aifs_bulk._prepared_cycle_attempt(cycle_dir) == attempt
    assert aifs_bulk._prefetch_cycle(
        {"initialization_id": cycle_dir.name, "cycle_time": cycle_time.isoformat()},
        confined_tmp,
        datetime(2999, 12, 31, tzinfo=UTC),
    ) == attempt
    assert len(list(cycle_dir.glob("attempt-*"))) == 1
    (attempt / "era5-cache/a.cache").write_text("changed")
    with pytest.raises(AIFSBulkError, match="hash mismatch"):
        aifs_bulk._prepared_cycle_attempt(cycle_dir)
    (attempt / "anemoi.log").write_text("started")
    assert aifs_bulk._prepared_cycle_attempt(cycle_dir) is None


def _date_only_inputs(root):
    """Prepare the date only inputs fixture."""
    split_path = root / "splits.csv"
    split_path.write_text(
        "sid,storm_id,identifier_source,season,basin,fold,role\n"
        "s001,AL012023,USA_ATCF_ID,2023,AL,2023,test\n",
        encoding="utf-8",
    )
    raw_root = root / "nhc"
    raw_root.mkdir()
    source = raw_root / "aal012023.dat.gz"
    lines = [
        "AL, 01, 2023010100, 01, CARQ, 0, 25.0N, 40.0W, 990, 40, 0, 0\n",
        "AL, 01, 2023010100, 02, CARQ, 0, 26.0N, 41.0W, 989, 42, 0, 0\n",
        "AL, 01, 2023010106, 01, CARQ, 6, 25.0N, 40.0W, 990, 40, 0, 0\n",
        "AL, 01, 2023010106, 01, CARQ, 0, 27.0N, 42.0W, 988, 44, 0, 0\n",
        "AL, 01, 2023010112, 01, BEST, 0, 28.0N, 43.0W, 987, 45, 0, 0\n",
    ]
    with gzip.open(source, "wt", encoding="ascii") as handle:
        handle.writelines(lines)
    return split_path, raw_root


def _causal_track_inputs(root, *, invalid_forecast=False):
    """Prepare the causal track inputs fixture."""
    issue_time = datetime(2023, 1, 1, tzinfo=UTC)
    source = root / "aal012023.dat.gz"
    with gzip.open(source, "wt", encoding="ascii") as handle:
        handle.write("AL, 01, 2023010100, 01, CARQ, 0, 10.0N, 20.0E, 990, 40, 0, 0\n")
    track_rows = [
        "track_id,year,month,day,hour,minute,second,lon,lat,msl,wind,z_850",
        "near,2023,1,1,0,0,0,20.5,10.5,100000,15,15000",
        "near,2023,1,1,6,0,0,21.0,11.0,99900,16,15010",
        f"near,2023,1,1,12,0,0,21.5,{51.0 if invalid_forecast else 11.5},99800,17,15020",
        "long,2023,1,1,0,0,0,30.0,10.0,100000,15,15000",
        "long,2023,1,1,6,0,0,30.5,10.5,99900,16,15010",
        "long,2023,1,1,12,0,0,31.0,11.0,99800,17,15020",
        "long,2023,1,1,18,0,0,31.5,11.5,99700,18,15030",
        "long,2023,1,2,0,0,0,32.0,12.0,99600,19,15040",
    ]
    stitch_path = root / "stitch_nodes.csv"
    stitch_path.write_text("\n".join(track_rows) + "\n", encoding="utf-8")
    cycle = {
        "initialization_id": "2023-2023010100",
        "cycle_time": issue_time.isoformat(),
        "storm_ids": ["AL012023"],
        "source_refs": [
            {
                "storm_id": "AL012023",
                "source_uri": source.relative_to(aifs_bulk.workspace_root()).as_posix(),
                "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "technique": "CARQ",
                "tau": 0,
            }
        ],
    }
    return cycle, issue_time, read_stitched_csv(stitch_path)


def _prepared_bulk_run(root):
    """Prepare the prepared bulk run fixture."""
    split_path, raw_root = _date_only_inputs(root)
    inventory = build_cycle_inventory(splits_csv=split_path, raw_nhc_root=raw_root)
    paths = write_cycle_inventory(inventory, root / "inventory")
    output_dir = root / "bulk"
    write_bulk_preflight(
        {
            "product": BULK_PRODUCT,
            "schema": BULK_SCHEMA,
            "inventory": {
                "inventory_sha256": hashlib.sha256(paths["inventory"].read_bytes()).hexdigest()
            },
            "estimate": {"safe_seconds_per_cycle": 1.0},
        },
        output_dir,
    )
    return inventory, paths["inventory"], output_dir


def test_inventory_reads_only_date_prefix_and_publishes_immutable_evidence(confined_tmp):
    """Check inventory reads only date prefix and publishes immutable evidence."""
    split_path, raw_root = _date_only_inputs(confined_tmp)

    inventory = build_cycle_inventory(splits_csv=split_path, raw_nhc_root=raw_root)
    assert inventory["counts"] == {
        "carq_tau0_rows": 3,
        "deduplicated_storm_cycles": 2,
        "duplicate_storm_cycle_rows": 1,
        "excluded_storms": 0,
        "malformed_prefix_rows": 0,
        "matched_nhc_storms": 1,
        "source_files": 1,
        "split_storms": 1,
        "unique_initialization_cycles": 2,
    }
    assert [cycle["initialization_id"] for cycle in inventory["cycles"]] == [
        "2023-2023010100",
        "2023-2023010106",
    ]
    assert inventory["causal_boundary"]["fields_after_atcf_tau_parsed"] is False
    assert set(inventory["cycles"][0]) == {
        "cycle_time",
        "initialization_id",
        "source_refs",
        "storm_count",
        "storm_ids",
    }

    paths = write_cycle_inventory(inventory, confined_tmp / "inventory")
    loaded = load_cycle_inventory(paths["inventory"])
    assert loaded == inventory
    assert hashlib.sha256(paths["inventory"].read_bytes()).hexdigest()
    with pytest.raises(AIFSBulkError, match="overwrite"):
        write_cycle_inventory(inventory, confined_tmp / "inventory")


def test_inventory_supports_pre_2023_fit_season_without_legacy_schema(confined_tmp):
    """Check inventory supports pre 2023 fit season without legacy schema."""
    split_path = confined_tmp / "splits-2022.csv"
    split_path.write_text(
        "sid,storm_id,identifier_source,season,basin,fold,role\n"
        "s001,AL012022,USA_ATCF_ID,2022,AL,2023,fit\n",
        encoding="utf-8",
    )
    raw_root = confined_tmp / "nhc-2022"
    raw_root.mkdir()
    with gzip.open(raw_root / "aal012022.dat.gz", "wt", encoding="ascii") as handle:
        handle.write("AL, 01, 2022080100, 01, CARQ, 0, 25.0N, 40.0W, 990, 40, 0, 0\n")

    inventory = build_cycle_inventory(
        splits_csv=split_path,
        raw_nhc_root=raw_root,
        fold="2023",
        role="fit",
        season=2022,
    )

    assert inventory["schema"] == "aifs_tcint.aifs_cycle_inventory.v2"
    assert inventory["cycles"][0]["initialization_id"] == "2022-2022080100"
    paths = write_cycle_inventory(inventory, confined_tmp / "inventory-2022")
    assert load_cycle_inventory(paths["inventory"]) == inventory


def test_inventory_rejects_external_value_fields_before_writing(confined_tmp):
    """Check inventory rejects external value fields before writing."""
    split_path, raw_root = _date_only_inputs(confined_tmp)
    inventory = build_cycle_inventory(splits_csv=split_path, raw_nhc_root=raw_root)
    forged = copy.deepcopy(inventory)
    forged["cycles"][0]["target_lat"] = 20.0

    with pytest.raises(AIFSBulkError, match="forbidden field"):
        write_cycle_inventory(forged, confined_tmp / "rejected")


def test_bulk_driver_uses_causal_track_instead_of_longest_global_track(
    confined_tmp, monkeypatch
):
    """Check bulk driver uses causal track instead of longest global track."""
    cycle, issue_time, points = _causal_track_inputs(confined_tmp)

    def fail_if_called(*_args, **_kwargs):
        """Fail if the cached execution path repeats the operation."""
        raise AssertionError("legacy longest-track selector was called")

    monkeypatch.setattr(aifs_bulk, "select_aifs_track", fail_if_called, raising=False)
    association = _associate_cycle_tracks(cycle, points, issue_time=issue_time)

    storm_association = association["storm_associations"][0]
    assert storm_association["selected_track_id"] == "near"
    assert [item["track_id"] for item in storm_association["candidate_tracks"]] == ["near"]


def test_bulk_driver_records_association_and_forecast_validity_separately(confined_tmp):
    """Check bulk driver records association and forecast validity separately."""
    cycle, issue_time, points = _causal_track_inputs(confined_tmp, invalid_forecast=True)

    association = _associate_cycle_tracks(cycle, points, issue_time=issue_time)
    storm_association = association["storm_associations"][0]

    assert association["aggregate_status"] == "associated"
    assert storm_association["association_valid"] is True
    assert storm_association["forecast_valid"] is False
    assert storm_association["forecast_invalid_reasons"] == ["latitude_out_of_bounds"]


def test_bulk_resume_skips_validated_completed_cycles_without_running_again(
    confined_tmp, monkeypatch
):
    """Check bulk resume skips validated completed cycles without running again."""
    split_path, raw_root = _date_only_inputs(confined_tmp)
    inventory = build_cycle_inventory(splits_csv=split_path, raw_nhc_root=raw_root)
    paths = write_cycle_inventory(inventory, confined_tmp / "inventory")
    inventory_sha256 = hashlib.sha256(paths["inventory"].read_bytes()).hexdigest()
    output_dir = confined_tmp / "bulk"
    write_bulk_preflight(
        {
            "product": BULK_PRODUCT,
            "schema": BULK_SCHEMA,
            "inventory": {"inventory_sha256": inventory_sha256},
            "estimate": {"safe_seconds_per_cycle": 1.0},
        },
        output_dir,
    )
    calls = []
    for cycle in inventory["cycles"]:
        (output_dir / "cycles" / cycle["initialization_id"]).mkdir(parents=True)
    monkeypatch.setattr(
        aifs_bulk, "_completed_result", lambda _cycle_dir: {"status": "success"}
    )
    monkeypatch.setattr(
        aifs_bulk,
        "_run_cycle",
        lambda *_args: calls.append(True),
    )

    state = run_bulk(
        inventory_path=paths["inventory"],
        output_dir=output_dir,
        stop_at=TEST_STOP_AT,
    )
    assert state["skipped_completed_or_failed"] == 2
    assert state["processed_this_invocation"] == 0
    assert calls == []


def test_bulk_retry_requires_flag_and_preserves_failed_attempt(confined_tmp, monkeypatch):
    """Check bulk retry requires flag and preserves failed attempt."""
    inventory, inventory_path, output_dir = _prepared_bulk_run(confined_tmp)
    cycle = inventory["cycles"][0]
    failed_bytes = b'{"status":"failure","error":"CDS retrieval failed"}\n'
    for inventory_cycle in inventory["cycles"]:
        attempt = output_dir / "cycles" / inventory_cycle["initialization_id"] / "attempt-0001"
        attempt.mkdir(parents=True)
        (attempt / "result.json").write_bytes(failed_bytes)
    cycle_dir = output_dir / "cycles" / cycle["initialization_id"]
    failed_result = cycle_dir / "attempt-0001" / "result.json"
    calls = []

    def fake_run_cycle(retry_cycle, root, _preflight):
        """Simulate run cycle without external services."""
        retry_cycle_dir = root / "cycles" / retry_cycle["initialization_id"]
        attempt_number = aifs_bulk._attempt_number(retry_cycle_dir)
        retry_attempt = retry_cycle_dir / f"attempt-{attempt_number:04d}"
        retry_attempt.mkdir()
        calls.append(retry_attempt.name)
        return {"initialization_id": retry_cycle["initialization_id"], "status": "failure"}

    monkeypatch.setattr(aifs_bulk, "_run_cycle", fake_run_cycle)
    without_retry = run_bulk(
        inventory_path=inventory_path,
        output_dir=output_dir,
        stop_at=TEST_STOP_AT,
        max_cycles=1,
    )

    assert without_retry["processed_this_invocation"] == 0
    assert without_retry["skipped_completed_or_failed"] == len(inventory["cycles"])
    assert calls == []
    assert failed_result.read_bytes() == failed_bytes

    with_retry = run_bulk(
        inventory_path=inventory_path,
        output_dir=output_dir,
        stop_at=TEST_STOP_AT,
        max_cycles=1,
        retry_failed=True,
    )

    assert with_retry["processed_this_invocation"] == 1
    assert calls == ["attempt-0002"]
    assert failed_result.read_bytes() == failed_bytes
    assert (cycle_dir / "attempt-0002").is_dir()


def test_transient_cds_retry_is_bounded_and_fail_closed(confined_tmp):
    """Check transient cds retry is bounded and fail closed."""
    cycle_dir = confined_tmp / "cycles" / "2016-2016070818"
    attempt = cycle_dir / "attempt-0001"
    attempt.mkdir(parents=True)
    (attempt / "result.json").write_text(
        json.dumps(
            {
                "status": "failure",
                "error": "anemoi-inference failed with exit code 1",
                "forecast_artifact_valid": False,
            }
        ),
        encoding="utf-8",
    )
    (attempt / "anemoi.log").write_text(
        "status has been updated to failed\n"
        "requests.exceptions.HTTPError: cds.climate.copernicus.eu\n"
        "The job has failed\n",
        encoding="utf-8",
    )

    assert aifs_bulk._retryable_cds_failure(cycle_dir) is True

    (attempt / "anemoi.log").write_text(
        "earthkit/data/sources/cds.py\n"
        "ecmwf.datastores.processing.DownloadError: Download failed: "
        "downloaded 0 byte(s) out of 13026576\n",
        encoding="utf-8",
    )
    assert aifs_bulk._retryable_cds_failure(cycle_dir) is True

    second = cycle_dir / "attempt-0002"
    second.mkdir()
    (second / "result.json").write_text(
        '{"status":"failure","error":"storm association failed closed"}',
        encoding="utf-8",
    )
    assert aifs_bulk._retryable_cds_failure(cycle_dir) is False


def test_transient_gpu_retry_matches_observed_failures_only(confined_tmp):
    """Check transient GPU retry matches observed failures only."""
    cycle_dir = confined_tmp / "cycles" / "2021-2021090406"
    attempt = cycle_dir / "attempt-0001"
    attempt.mkdir(parents=True)
    (attempt / "result.json").write_text(
        json.dumps(
            {
                "status": "failure",
                "error": "anemoi-inference failed with exit code 1",
                "forecast_artifact_valid": False,
            }
        ),
        encoding="utf-8",
    )

    for signature in (
        "torch.OutOfMemoryError: CUDA out of memory",
        "RuntimeError: Attempting to deserialize object on a CUDA device "
        "but torch.cuda.is_available() is False",
    ):
        (attempt / "anemoi.log").write_text(signature, encoding="utf-8")
        assert aifs_bulk._retryable_gpu_failure(cycle_dir) is True

    (attempt / "anemoi.log").write_text(
        "storm association failed closed", encoding="utf-8"
    )
    assert aifs_bulk._retryable_gpu_failure(cycle_dir) is False


def test_bulk_resume_rejects_a_preflight_bound_to_different_inventory(confined_tmp):
    """Check bulk resume rejects a preflight bound to different inventory."""
    split_path, raw_root = _date_only_inputs(confined_tmp)
    inventory = build_cycle_inventory(splits_csv=split_path, raw_nhc_root=raw_root)
    paths = write_cycle_inventory(inventory, confined_tmp / "inventory")
    write_bulk_preflight(
        {
            "product": BULK_PRODUCT,
            "schema": BULK_SCHEMA,
            "inventory": {"inventory_sha256": "0" * 64},
            "estimate": {"safe_seconds_per_cycle": 1.0},
        },
        confined_tmp / "bulk",
    )

    with pytest.raises(AIFSBulkError, match="different inventory"):
        run_bulk(
            inventory_path=paths["inventory"],
            output_dir=confined_tmp / "bulk",
            stop_at=TEST_STOP_AT,
        )


def test_bulk_shard_assignment_matches_sha256_modulo_and_is_stable():
    """Check bulk shard assignment matches SHA256 modulo and is stable."""
    cycles = [{"initialization_id": f"2023-20230101{hour:02d}"} for hour in (0, 6, 12, 18, 23)]
    expected = {
        cycle["initialization_id"]: int.from_bytes(
            hashlib.sha256(cycle["initialization_id"].encode("utf-8")).digest(),
            byteorder="big",
        )
        % 3
        for cycle in cycles
    }

    assert {
        cycle["initialization_id"]: cycle_shard_index(cycle["initialization_id"], 3)
        for cycle in cycles
    } == expected
    assert {
        cycle["initialization_id"]: cycle_shard_index(cycle["initialization_id"], 3)
        for cycle in reversed(cycles)
    } == expected


def test_bulk_shard_filter_precedes_max_cycles(confined_tmp, monkeypatch):
    """Check bulk shard filter precedes max cycles."""
    base_inventory, _inventory_path, _output_dir = _prepared_bulk_run(confined_tmp)
    inventory = copy.deepcopy(base_inventory)
    inventory["cycles"] = [
        {
            "initialization_id": f"2023-20230101{hour:02d}",
            "cycle_time": f"2023-01-01T{hour:02d}:00:00+00:00",
            "storm_ids": [],
            "storm_count": 0,
            "source_refs": [],
        }
        for hour in range(24)
    ]
    inventory["counts"]["unique_initialization_cycles"] = len(inventory["cycles"])
    paths = write_cycle_inventory(inventory, confined_tmp / "filtered-inventory")
    output_dir = confined_tmp / "filtered-bulk"
    write_bulk_preflight(
        {
            "product": BULK_PRODUCT,
            "schema": BULK_SCHEMA,
            "inventory": {
                "inventory_sha256": hashlib.sha256(paths["inventory"].read_bytes()).hexdigest()
            },
            "estimate": {"safe_seconds_per_cycle": 1.0},
        },
        output_dir,
    )
    assigned = shard_cycles(inventory["cycles"], shard_count=2, shard_index=0)
    assert len(assigned) > 1
    calls = []

    def fake_run_cycle(cycle, *_args):
        """Simulate run cycle without external services."""
        calls.append(cycle["initialization_id"])
        return {"initialization_id": cycle["initialization_id"], "status": "success"}

    monkeypatch.setattr(aifs_bulk, "_run_cycle", fake_run_cycle)
    state = run_bulk(
        inventory_path=paths["inventory"],
        output_dir=output_dir,
        stop_at=TEST_STOP_AT,
        max_cycles=1,
        shard_count=2,
        shard_index=0,
    )

    assert calls == [assigned[0]["initialization_id"]]
    assert state["stopped"] == "max_cycles"
    assert state["processed_this_invocation"] == 1


def test_bulk_shards_are_disjoint_and_complete():
    """Check bulk shards are disjoint and complete."""
    cycles = [{"initialization_id": f"2023-20230101{hour:02d}"} for hour in (0, 6, 12, 18, 23)]
    shards = [shard_cycles(cycles, shard_count=3, shard_index=index) for index in range(3)]
    shard_ids = [{cycle["initialization_id"] for cycle in selected} for selected in shards]

    assert set.union(*shard_ids) == {cycle["initialization_id"] for cycle in cycles}
    assert sum(len(ids) for ids in shard_ids) == len(cycles)
    assert not (shard_ids[0] & shard_ids[1])
    assert not (shard_ids[0] & shard_ids[2])
    assert not (shard_ids[1] & shard_ids[2])


def test_subworkers_partition_original_shard_and_resume_separate_state(
    confined_tmp, monkeypatch
):
    """Check subworkers partition original shard and resume separate state."""
    inventory, inventory_path, output_dir = _prepared_bulk_run(confined_tmp)
    monkeypatch.setattr(
        aifs_bulk, "_run_cycle",
        lambda cycle, *_args: {
            "initialization_id": cycle["initialization_id"], "status": "success"
        },
    )
    states = []
    for worker_index in range(2):
        states.append(run_bulk(
            inventory_path=inventory_path, output_dir=output_dir,
            stop_at=TEST_STOP_AT, worker_count=2, worker_index=worker_index,
        ))
    first_ids, second_ids = (set(state["result_ids"]) for state in states)
    assert first_ids and second_ids
    assert not first_ids & second_ids
    assert first_ids | second_ids == {
        cycle["initialization_id"] for cycle in inventory["cycles"]
    }
    assert len(list(output_dir.glob("state-shard-*-worker-*.json"))) == 2
    assert not (output_dir / "state.json").exists()
    resumed = run_bulk(
        inventory_path=inventory_path, output_dir=output_dir,
        stop_at=TEST_STOP_AT, worker_count=2, worker_index=0,
    )
    assert resumed["result_ids"] == states[0]["result_ids"]
    second_path = output_dir / "state-shard-0000-of-0001-worker-0001-of-0002.json"
    forged = json.loads(second_path.read_text())
    forged["result_ids"] = list(first_ids)
    second_path.write_text(json.dumps(forged))
    with pytest.raises(AIFSBulkError, match="outside its shard"):
        run_bulk(
            inventory_path=inventory_path, output_dir=output_dir,
            stop_at=TEST_STOP_AT, worker_count=2, worker_index=0,
        )


@pytest.mark.parametrize(
    ("shard_count", "shard_index"),
    [(0, 0), (-1, 0), (2, -1), (2, 2)],
)
def test_bulk_shard_arguments_fail_closed(shard_count, shard_index):
    """Check bulk shard arguments fail closed."""
    with pytest.raises(AIFSBulkError, match="shard_"):
        shard_cycles(
            [{"initialization_id": "2023-2023010100"}],
            shard_count=shard_count,
            shard_index=shard_index,
        )


def test_bulk_cli_exposes_shard_flags():
    """Check bulk CLI exposes shard flags."""
    args = build_parser().parse_args(
        [
            "run-aifs-bulk",
            "--stop-at",
            "2026-08-09T19:46:00Z",
            "--shard-count",
            "2",
            "--shard-index",
            "1",
            "--worker-count",
            "2",
            "--worker-index",
            "1",
        ]
    )

    assert args.shard_count == 2
    assert args.shard_index == 1
    assert args.worker_count == 2
    assert args.worker_index == 1


@pytest.mark.parametrize(
    "option_values",
    [
        ("--shard-count", "0"),
        ("--shard-count", "-1"),
        ("--shard-index", "-1"),
        ("--max-cycles", "-1"),
    ],
)
def test_bulk_cli_rejects_invalid_shard_flags(option_values):
    """Check bulk CLI rejects invalid shard flags."""
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            [
                "run-aifs-bulk",
                "--stop-at",
                TEST_STOP_AT,
                *option_values,
            ]
        )


def test_bulk_shard_state_is_separate_from_default_state(confined_tmp, monkeypatch):
    """Check bulk shard state is separate from default state."""
    inventory, inventory_path, output_dir = _prepared_bulk_run(confined_tmp)
    calls = []

    def fake_run_cycle(cycle, *_args):
        """Simulate run cycle without external services."""
        calls.append(cycle["initialization_id"])
        return {"initialization_id": cycle["initialization_id"], "status": "success"}

    monkeypatch.setattr(aifs_bulk, "_run_cycle", fake_run_cycle)
    state = run_bulk(
        inventory_path=inventory_path,
        output_dir=output_dir,
        stop_at=TEST_STOP_AT,
        shard_count=2,
        shard_index=0,
    )

    state_path = output_dir / "state-shard-0000-of-0002.json"
    assert state_path.is_file()
    assert not (output_dir / "state.json").exists()
    assert state["shard"] == {
        "assigned_cycle_count": len(
            shard_cycles(inventory["cycles"], shard_count=2, shard_index=0)
        ),
        "assignment": "sha256(initialization_id) mod shard_count",
        "shard_count": 2,
        "shard_index": 0,
    }
    assert json.loads(state_path.read_text(encoding="utf-8")) == state
    assert set(calls) == {
        cycle["initialization_id"]
        for cycle in shard_cycles(inventory["cycles"], shard_count=2, shard_index=0)
    }


def test_bulk_shard_resume_skips_validated_completed_cycles(confined_tmp, monkeypatch):
    """Check bulk shard resume skips validated completed cycles."""
    _inventory, inventory_path, output_dir = _prepared_bulk_run(confined_tmp)
    completed_ids = set()
    calls = []

    def fake_completed(cycle_dir):
        """Simulate completed without external services."""
        if cycle_dir.name in completed_ids:
            return {"initialization_id": cycle_dir.name, "status": "success"}
        return None

    def fake_run_cycle(cycle, root, *_args):
        """Simulate run cycle without external services."""
        completed_ids.add(cycle["initialization_id"])
        (root / "cycles" / cycle["initialization_id"]).mkdir(parents=True, exist_ok=True)
        calls.append(cycle["initialization_id"])
        return {"initialization_id": cycle["initialization_id"], "status": "success"}

    monkeypatch.setattr(aifs_bulk, "_completed_result", fake_completed)
    monkeypatch.setattr(aifs_bulk, "_run_cycle", fake_run_cycle)
    first = run_bulk(
        inventory_path=inventory_path,
        output_dir=output_dir,
        stop_at=TEST_STOP_AT,
        shard_count=2,
        shard_index=0,
    )
    second = run_bulk(
        inventory_path=inventory_path,
        output_dir=output_dir,
        stop_at=TEST_STOP_AT,
        shard_count=2,
        shard_index=0,
    )

    assert first["processed_this_invocation"] == len(calls)
    assert second["processed_this_invocation"] == 0
    assert second["skipped_completed_or_failed"] == second["shard"]["assigned_cycle_count"]


def test_bulk_rejects_invalid_shard_state_metadata(confined_tmp):
    """Check bulk rejects invalid shard state metadata."""
    _inventory, inventory_path, output_dir = _prepared_bulk_run(confined_tmp)
    state_path = output_dir / "state-shard-0000-of-0002.json"
    state_path.write_text(
        json.dumps(
            {
                "schema": BULK_SCHEMA,
                "product": BULK_PRODUCT,
                "inventory_sha256": hashlib.sha256(inventory_path.read_bytes()).hexdigest(),
                "inventory_cycle_count": 2,
                "processed_this_invocation": 0,
                "successes_this_invocation": 0,
                "failures_this_invocation": 0,
                "skipped_completed_or_failed": 0,
                "stopped": "inventory_exhausted",
                "result_ids": [],
                "output_uri": output_dir.relative_to(aifs_bulk.workspace_root()).as_posix(),
                "shard": {
                    "assignment": "not-the-pinned-assignment",
                    "assigned_cycle_count": 1,
                    "shard_count": 2,
                    "shard_index": 0,
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(AIFSBulkError, match="incompatible shard metadata"):
        run_bulk(
            inventory_path=inventory_path,
            output_dir=output_dir,
            stop_at=TEST_STOP_AT,
            shard_count=2,
            shard_index=0,
        )


def test_bulk_rejects_malformed_shard_state(confined_tmp):
    """Check bulk rejects malformed shard state."""
    _inventory, inventory_path, output_dir = _prepared_bulk_run(confined_tmp)
    state_path = output_dir / "state-shard-0000-of-0002.json"
    state_path.write_text(
        json.dumps(
            {
                "product": BULK_PRODUCT,
                "schema": BULK_SCHEMA,
                "inventory_sha256": hashlib.sha256(inventory_path.read_bytes()).hexdigest(),
                "inventory_cycle_count": 2,
                "processed_this_invocation": 0,
                "successes_this_invocation": 0,
                "failures_this_invocation": 0,
                "skipped_completed_or_failed": 0,
                "stopped": "inventory_exhausted",
                "output_uri": output_dir.relative_to(aifs_bulk.workspace_root()).as_posix(),
                "shard": {
                    "assignment": "sha256(initialization_id) mod shard_count",
                    "assigned_cycle_count": 1,
                    "shard_count": 2,
                    "shard_index": 0,
                },
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(AIFSBulkError, match="missing result IDs"):
        run_bulk(
            inventory_path=inventory_path,
            output_dir=output_dir,
            stop_at=TEST_STOP_AT,
            shard_count=2,
            shard_index=0,
        )


def test_bulk_rejects_resumption_with_changed_shard_count(confined_tmp, monkeypatch):
    """Check bulk rejects resumption with changed shard count."""
    _inventory, inventory_path, output_dir = _prepared_bulk_run(confined_tmp)

    monkeypatch.setattr(
        aifs_bulk,
        "_run_cycle",
        lambda cycle, *_args: {
            "initialization_id": cycle["initialization_id"],
            "status": "success",
        },
    )
    run_bulk(
        inventory_path=inventory_path,
        output_dir=output_dir,
        stop_at=TEST_STOP_AT,
        shard_count=2,
        shard_index=0,
    )

    with pytest.raises(AIFSBulkError, match="incompatible with shard_count=3"):
        run_bulk(
            inventory_path=inventory_path,
            output_dir=output_dir,
            stop_at=TEST_STOP_AT,
            shard_count=3,
            shard_index=0,
        )


def test_bulk_default_shard_keeps_legacy_state_json_compatible(confined_tmp, monkeypatch):
    """Check bulk default shard keeps legacy state JSON compatible."""
    inventory, inventory_path, output_dir = _prepared_bulk_run(confined_tmp)
    (output_dir / "cycles").mkdir(parents=True)
    for cycle in inventory["cycles"]:
        (output_dir / "cycles" / cycle["initialization_id"]).mkdir()
    (output_dir / "state.json").write_text(
        json.dumps(
            {
                "product": BULK_PRODUCT,
                "schema": BULK_SCHEMA,
                "inventory_cycle_count": len(inventory["cycles"]),
                "processed_this_invocation": 0,
                "successes_this_invocation": 0,
                "failures_this_invocation": 0,
                "stopped": "inventory_exhausted",
                "result_ids": [],
                "output_uri": output_dir.relative_to(aifs_bulk.workspace_root()).as_posix(),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        aifs_bulk,
        "_completed_result",
        lambda cycle_dir: {"initialization_id": cycle_dir.name, "status": "success"},
    )
    monkeypatch.setattr(aifs_bulk, "_run_cycle", lambda *_args: pytest.fail("must skip"))

    state = run_bulk(
        inventory_path=inventory_path,
        output_dir=output_dir,
        stop_at=TEST_STOP_AT,
    )

    assert (output_dir / "state.json").is_file()
    assert not (output_dir / "state-shard-0000-of-0001.json").exists()
    assert state["shard"]["shard_count"] == 1


def test_bulk_shards_reuse_historical_unsharded_completed_state(confined_tmp, monkeypatch):
    """Check bulk shards reuse historical unsharded completed state."""
    inventory, inventory_path, output_dir = _prepared_bulk_run(confined_tmp)
    (output_dir / "cycles").mkdir(parents=True)
    for cycle in inventory["cycles"]:
        (output_dir / "cycles" / cycle["initialization_id"]).mkdir()
    (output_dir / "state.json").write_text(
        json.dumps(
            {
                "product": BULK_PRODUCT,
                "schema": BULK_SCHEMA,
                "inventory_cycle_count": len(inventory["cycles"]),
                "processed_this_invocation": 0,
                "successes_this_invocation": 0,
                "failures_this_invocation": 0,
                "stopped": "inventory_exhausted",
                "result_ids": [],
                "output_uri": output_dir.relative_to(aifs_bulk.workspace_root()).as_posix(),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        aifs_bulk,
        "_completed_result",
        lambda cycle_dir: {"initialization_id": cycle_dir.name, "status": "success"},
    )
    monkeypatch.setattr(aifs_bulk, "_run_cycle", lambda *_args: pytest.fail("must skip"))

    state = run_bulk(
        inventory_path=inventory_path,
        output_dir=output_dir,
        stop_at=TEST_STOP_AT,
        shard_count=2,
        shard_index=0,
    )

    assert state["processed_this_invocation"] == 0
    assert state["skipped_completed_or_failed"] == len(
        shard_cycles(inventory["cycles"], shard_count=2, shard_index=0)
    )
    assert (output_dir / "state-shard-0000-of-0002.json").is_file()


def test_bulk_two_simulated_workers_never_run_the_same_cycle(confined_tmp, monkeypatch):
    """Check bulk two simulated workers never run the same cycle."""
    inventory, inventory_path, output_dir = _prepared_bulk_run(confined_tmp)
    calls = []

    def fake_run_cycle(cycle, *_args):
        """Simulate run cycle without external services."""
        calls.append(cycle["initialization_id"])
        return {"initialization_id": cycle["initialization_id"], "status": "success"}

    monkeypatch.setattr(aifs_bulk, "_run_cycle", fake_run_cycle)
    for shard_index in range(2):
        run_bulk(
            inventory_path=inventory_path,
            output_dir=output_dir,
            stop_at=TEST_STOP_AT,
            shard_count=2,
            shard_index=shard_index,
        )

    expected_ids = {cycle["initialization_id"] for cycle in inventory["cycles"]}
    assert len(calls) == len(set(calls))
    assert set(calls) == expected_ids
