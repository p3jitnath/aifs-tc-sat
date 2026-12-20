"""Command-line tools for constructing, replaying and scoring cyclone forecasts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from . import __version__
from .paths import confine, data_root, workspace_root
from .runtime import configure_logging, new_run, write_run_metadata

COMMANDS: dict[str, str] = {
    "build-manifest": "Build the provisional product index from filenames (Phase 1).",
    "build-aifs-cycle-inventory": "Build a date-only AIFS initialization inventory.",
    "preflight-aifs-bulk": "Preflight the pinned real AIFS/TempestExtremes bulk gate.",
    "run-aifs-bulk": "Resume the pinned real AIFS/TempestExtremes bulk workflow.",
    "audit-aifs-forecasts": "Reconcile the inventory and reload forecast evidence.",
    "extract-aifs-patch": "Publish a causal storm patch from a validated bulk result.",
    "build-aifs-patch-worklist": "Build a deterministic AIFS patch task worklist.",
    "build-omitted-2023-inventory": "Inventory incomplete-track 2023 patch tasks.",
    "recover-omitted-2023-tracks": "Run tracking-only recovery for omitted 2023 tasks.",
    "build-omitted-2023-patches": "Extract patches for admitted 2023 recoveries.",
    "build-unified-2023-worklist": "Combine standard and recovered 2023 patch tasks.",
    "build-2023-folds": "Build fixed storm-disjoint 2023 outer folds.",
    "build-multiyear-splits": "Build fixed 2016--2025 complete-storm temporal roles.",
    "run-aifs-patches": "Resume deterministic patch extraction from a worklist.",
    "build-baseline-dataset": "Build protocol-bound clean-room baseline samples.",
    "generate-hindcasts": "Generate AIFS-Single hindcasts and storm patches (Phase 2).",
    "track-aifs": "Track the real AIFS forecast with pinned TempestExtremes.",
    "train-baseline": "Train the clean-room AIFS-TC residual baseline (Phase 3).",
    "freeze-temporal-models": "Freeze selected temporal models and 2023 RI calibration.",
    "predict-frozen-baseline": "Apply frozen GBM/CNN models to held-out test samples.",
    "evaluate-baseline": "Evaluate frozen 2023 baseline OOF predictions (Phase 3).",
    "build-satellite-events": "Build protocol-bound content-verified satellite events.",
    "build-fix-events": "Build pseudo-operational 2023 CARQ events (Phase 4).",
    "build-replay-schedule": "Build intermittent 2023 reissue schedules (Phase 4).",
    "build-event-centers": "Build causal centres for selected satellite events (Phase 4).",
    "build-satellite-crop-worklist": "Build causal satellite crop tasks (Phase 4).",
    "run-satellite-crops": "Resume deterministic causal satellite crops (Phase 4).",
    "build-updater-episodes": "Build fold-safe 2023 updater episodes (Phase 4).",
    "train-updater": "Train the multimodal event updater (Phase 4/5).",
    "replay": "Replay event-driven forecast updates under a latency scenario (Phase 4/5).",
    "replay-frozen": "Replay held-out episodes with frozen temporal models and calibration.",
    "evaluate-frozen": "Report matched held-out accuracy with frozen temporal models.",
    "finalize-replay-provenance": "Publish exact per-forecast replay provenance (Phase 5).",
    "evaluate": "Compute evaluation-ladder metrics from saved predictions (Phase 6).",
    "evaluate-input-ablation": "Compare frozen-model input subsets with full replay.",
    "evaluate-latency": "Compare pseudo-operational latency at matched checkpoints.",
    "summarize-seeds": "Summarize three matched updater training seeds.",
    "replay-arrivals": "Replay held-out satellite-arrival counterfactuals.",
    "evaluate-arrivals": "Evaluate same-issuance satellite-arrival refinements.",
    "build-scientific-audit": "Apply the locked Phase 6 scientific claim gates.",
    "audit-causality": "Audit replay causality and path confinement (Phase 1/6).",
}


def _positive_int(value: str) -> int:
    """Reject command arguments below one."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("expected an integer greater than or equal to 1")
    return parsed


def _nonnegative_int(value: str) -> int:
    """Reject negative command arguments."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected an integer") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer")
    return parsed


def _not_implemented(args: argparse.Namespace) -> int:
    """Report a command that is unavailable in this release."""
    print(
        f"command '{args.command}' is not implemented yet "
        f"(planned: {COMMANDS.get(args.command, 'unknown')})",
        file=sys.stderr,
    )
    return 2


def _version(_args: argparse.Namespace) -> int:
    """Report the installed package version."""
    print(__version__)
    return 0


def _paths(_args: argparse.Namespace) -> int:
    """Report configured workspace locations."""
    print(f"workspace_root: {workspace_root()}")
    print(f"data_root: {data_root()}")
    print(f"confined_check: {confine('outputs')}")
    return 0


def _build_aifs_cycle_inventory(args: argparse.Namespace) -> int:
    """Run the build-aifs-cycle-inventory command with parsed arguments."""
    from .forecast.aifs_bulk import build_cycle_inventory, write_cycle_inventory

    inventory = build_cycle_inventory(
        splits_csv=args.splits,
        raw_nhc_root=args.raw_nhc_root,
        fold=args.fold,
        role=args.role,
        season=args.season,
    )
    paths = write_cycle_inventory(inventory, args.output)
    counts = inventory["counts"]
    print(f"aifs_cycle_inventory: {paths['inventory'].parent}")
    print(f"  split_storms:                {counts['split_storms']}")
    print(f"  matched_nhc_storms:          {counts['matched_nhc_storms']}")
    print(f"  excluded_storms:             {counts['excluded_storms']}")
    print(f"  source_files:                {counts['source_files']}")
    print(f"  unique_initialization_cycles: {counts['unique_initialization_cycles']}")
    print(f"  inventory:                   {paths['inventory']}")
    print(f"  audit:                       {paths['audit']}")
    return 0


def _preflight_aifs_bulk(args: argparse.Namespace) -> int:
    """Run the preflight-aifs-bulk command with parsed arguments."""
    from .forecast.aifs_bulk import (
        build_bulk_preflight,
        load_cycle_inventory,
        write_bulk_preflight,
    )

    inventory_path = confine(args.inventory, must_exist=True)
    output_dir = confine(args.output, must_exist=False)
    inventory = load_cycle_inventory(inventory_path)
    preflight = build_bulk_preflight(
        inventory,
        output_dir=output_dir,
        stop_at=args.stop_at,
        reserve_seconds=args.reserve_seconds,
        safety_factor=args.safety_factor,
        inventory_sha256=hashlib.sha256(inventory_path.read_bytes()).hexdigest(),
    )
    path = write_bulk_preflight(preflight, output_dir)
    estimate = preflight["estimate"]
    print(f"aifs_bulk_preflight: {path}")
    print(f"  calculated_safe_tranche_cycles: {estimate['calculated_safe_tranche_cycles']}")
    print(f"  safe_seconds_per_cycle:          {estimate['safe_seconds_per_cycle']:.3f}")
    print(
        "  known_storage_for_safe_tranche:  "
        f"{estimate['known_storage_for_safe_tranche_bytes']}"
    )
    return 0


def _run_aifs_bulk(args: argparse.Namespace) -> int:
    """Run the run-aifs-bulk command with parsed arguments."""
    from .forecast.aifs_bulk import run_bulk

    state = run_bulk(
        inventory_path=args.inventory,
        output_dir=args.output,
        stop_at=args.stop_at,
        max_cycles=args.max_cycles,
        retry_failed=args.retry_failed,
        retry_transient_cds=args.retry_transient_cds,
        retry_transient_gpu=args.retry_transient_gpu,
        prefetch=args.prefetch,
        reserve_seconds=args.reserve_seconds,
        safety_factor=args.safety_factor,
        shard_count=args.shard_count,
        shard_index=args.shard_index,
        worker_count=args.worker_count,
        worker_index=args.worker_index,
    )
    print(f"aifs_bulk_state: {state['output_uri']}")
    print(f"  stopped:       {state['stopped']}")
    print(f"  processed:     {state['processed_this_invocation']}")
    print(f"  successes:     {state['successes_this_invocation']}")
    print(f"  failures:      {state['failures_this_invocation']}")
    return 0 if state["failures_this_invocation"] == 0 else 1


def _audit_aifs_forecasts(args: argparse.Namespace) -> int:
    """Run the audit-aifs-forecasts command with parsed arguments."""
    from .forecast.forecast_integrity import audit_forecast_inventory, write_forecast_integrity

    audit = audit_forecast_inventory(
        inventory_path=args.inventory, bulk_output=args.bulk_output
    )
    path = write_forecast_integrity(audit, args.output)
    print(f"forecast_integrity: {path}")
    print(json.dumps(audit["counts"], sort_keys=True))
    return 0 if audit["complete"] else 1


def _extract_aifs_patch(args: argparse.Namespace) -> int:
    """Run the extract-aifs-patch command with parsed arguments."""
    from .forecast.forecast_patches import build_forecast_patch_artifact

    paths = build_forecast_patch_artifact(
        result_path=args.result,
        storm_id=args.storm_id,
        config_path=args.config,
        output_dir=args.output,
    )
    print(f"forecast_patch: {paths['patch']}")
    print(f"manifest:       {paths['manifest']}")
    return 0


def _build_aifs_patch_worklist(args: argparse.Namespace) -> int:
    """Run the build-aifs-patch-worklist command with parsed arguments."""
    from .forecast.forecast_patches import (
        build_forecast_patch_worklist,
        write_forecast_patch_worklist,
    )

    worklist = build_forecast_patch_worklist(
        bulk_output_dir=args.bulk_output,
        config_path=args.config,
        split_protocol_path=args.split_protocol,
    )
    path = write_forecast_patch_worklist(worklist, args.output)
    print(f"forecast_patch_worklist: {path}")
    print(f"  eligible_tasks: {worklist['counts']['eligible_patch_tasks']}")
    print(f"  excluded_cycles: {worklist['counts']['excluded_cycles']}")
    return 0


def _build_omitted_2023_inventory(args: argparse.Namespace) -> int:
    """Run the build-omitted-2023-inventory command with parsed arguments."""
    from .forecast.omitted_2023 import (
        build_omitted_2023_inventory,
        write_omitted_2023_inventory,
    )

    inventory = build_omitted_2023_inventory(source_worklist_path=args.worklist)
    path = write_omitted_2023_inventory(inventory, args.output)
    print(f"omitted_2023_inventory: {path}")
    print(f"  tasks:               {inventory['counts']['tasks']}")
    print(f"  storms:              {inventory['counts']['storms']}")
    print(f"  missing_track_times: {inventory['counts']['missing_track_times']}")
    print(f"  admitted_tasks:      {inventory['counts']['admitted_tasks']}")
    return 0


def _recover_omitted_2023_tracks(args: argparse.Namespace) -> int:
    """Run the recover-omitted-2023-tracks command with parsed arguments."""
    from .forecast.omitted_2023 import run_omitted_2023_recovery
    from .forecast.tempest_tracker import write_json_artifact

    summary = run_omitted_2023_recovery(
        inventory_path=args.inventory,
        output_dir=args.output,
        max_tasks=args.max_tasks,
    )
    summary_path = write_json_artifact(args.summary, summary)
    print(f"omitted_2023_recovery: {summary_path}")
    print(f"  processed_tasks:    {summary['processed_tasks']}")
    print(f"  admitted_tasks:     {summary['admitted_tasks']}")
    print(f"  failed_closed_tasks:{summary['failed_closed_tasks']}")
    print(f"  reasons:            {summary['reasons']}")
    return 0


def _build_omitted_2023_patches(args: argparse.Namespace) -> int:
    """Run the build-omitted-2023-patches command with parsed arguments."""
    from .forecast.omitted_2023 import run_recovered_patch_expansion
    from .forecast.tempest_tracker import write_json_artifact

    summary = run_recovered_patch_expansion(
        recovery_summary_path=args.recovery_summary,
        config_path=args.config,
        output_dir=args.output,
    )
    summary_path = write_json_artifact(args.summary, summary)
    print(f"omitted_2023_patches: {summary_path}")
    print(f"  patch_tasks:        {summary['patch_tasks']}")
    print(f"  failed_closed_tasks:{summary['failed_closed_tasks']}")
    return 0


def _build_unified_2023_worklist(args: argparse.Namespace) -> int:
    """Run the build-unified-2023-worklist command with parsed arguments."""
    from .forecast.forecast_patches import write_forecast_patch_worklist
    from .forecast.omitted_2023 import build_unified_2023_worklist

    worklist = build_unified_2023_worklist(
        source_worklist_path=args.worklist,
        patch_summary_path=args.patch_summary,
    )
    path = write_forecast_patch_worklist(worklist, args.output)
    print(f"unified_2023_worklist: {path}")
    print(f"  eligible_tasks:       {worklist['counts']['eligible_patch_tasks']}")
    print(f"  failed_closed_tasks:  {worklist['counts']['excluded_storm_tasks']}")
    return 0


def _build_2023_folds(args: argparse.Namespace) -> int:
    """Run the build-2023-folds command with parsed arguments."""
    from .data.splits_2023 import build_2023_storm_folds, write_2023_storm_folds

    payload = build_2023_storm_folds(
        worklist_path=args.worklist,
        split_csv=args.splits,
        target_csv=args.targets,
        seed=args.seed,
        fold_count=5,
    )
    paths = write_2023_storm_folds(payload, args.output)
    print(f"storm_folds_2023: {paths['protocol'].parent}")
    print(f"  storms:        {payload['counts']['storms']}")
    print(f"  patch_tasks:   {payload['counts']['patch_tasks']}")
    print(f"  folds:         {paths['folds']}")
    print(f"  protocol:      {paths['protocol']}")
    print(f"  audit:         {paths['audit']}")
    return 0


def _build_multiyear_splits(args: argparse.Namespace) -> int:
    """Build the fixed fit/calibration/test protocol from cycle inventories."""
    from .data.multiyear_splits import (
        STUDY_YEARS,
        build_multiyear_split_protocol,
        write_multiyear_split_protocol,
    )

    inventory_root = confine(args.inventory_root, must_exist=True)
    inventory_paths = {
        year: inventory_root / f"{year}-cycle-inventory" / "inventory.json"
        for year in STUDY_YEARS
    }
    protocol = build_multiyear_split_protocol(inventory_paths)
    paths = write_multiyear_split_protocol(protocol, args.output)
    counts = protocol["counts"]
    print(f"multiyear_splits: {paths['protocol'].parent}")
    print(f"  cycles:      {counts['initialization_cycles']}")
    print(f"  storms:      {counts['storms']}")
    print(f"  role_counts: {counts['storms_by_role']}")
    return 0


def _run_aifs_patches(args: argparse.Namespace) -> int:
    """Run the run-aifs-patches command with parsed arguments."""
    from .forecast.forecast_patches import run_forecast_patch_worklist

    state = run_forecast_patch_worklist(
        worklist_path=args.worklist,
        output_dir=args.output,
        existing_output_dirs=tuple(args.existing_output),
        max_tasks=args.max_tasks,
        shard_count=args.shard_count,
        shard_index=args.shard_index,
    )
    print(f"aifs_patch_state: {state['processed_this_invocation']} processed")
    print(f"  successes: {state['successes_this_invocation']}")
    print(f"  failures:  {state['failures_this_invocation']}")
    print(f"  skipped:   {state['skipped_valid_artifacts']}")
    print(f"  reused:    {state['reused_existing_artifacts']}")
    return 0 if state["failures_this_invocation"] == 0 else 1


def _build_baseline_dataset(args: argparse.Namespace) -> int:
    """Run the build-baseline-dataset command with parsed arguments."""
    from .baseline.baseline_dataset import build_baseline_dataset, write_baseline_dataset

    rows, features, audit = build_baseline_dataset(
        patch_root=args.patches,
        fold_protocol_path=args.folds,
        target_csv=args.targets,
        additional_patch_roots=tuple(args.additional_patches),
        temporal_roles=(
            tuple(args.temporal_role) if args.temporal_role is not None else None
        ),
        model_selection_freeze_path=args.model_freeze,
    )
    paths = write_baseline_dataset(rows, features, audit, args.output)
    print(f"baseline_dataset: {paths['audit'].parent}")
    print(f"  samples:  {audit['rows']}")
    print(f"  storms:   {audit['storms']}")
    print(f"  features: {audit['feature_count']}")
    return 0


def _train_baseline(args: argparse.Namespace) -> int:
    """Run the train-baseline command with parsed arguments."""
    from .baseline.baseline_dataset import MULTIYEAR_BASELINE_DATASET_SCHEMA
    from .baseline.baseline_models import train_baseline_oof, train_baseline_temporal

    dataset_root = confine(args.dataset, must_exist=True)
    dataset_audit = json.loads((dataset_root / "audit.json").read_text(encoding="utf-8"))
    if dataset_audit.get("schema") == MULTIYEAR_BASELINE_DATASET_SCHEMA:
        audit = train_baseline_temporal(
            dataset_dir=args.dataset,
            split_protocol_path=args.folds,
            output_dir=args.output,
            seed=args.seed,
            cnn_epochs=args.cnn_epochs,
        )
        label = "baseline_temporal_calibration"
    else:
        audit = train_baseline_oof(
            dataset_dir=args.dataset,
            fold_protocol_path=args.folds,
            output_dir=args.output,
            seed=args.seed,
            cnn_epochs=args.cnn_epochs,
        )
        label = "baseline_oof"
    print(f"{label}: {confine(args.output)}")
    print(f"  samples: {audit['rows']}")
    print(f"  storms:  {audit['storms']}")
    print(
        "  wind_mae_raw/blend: "
        f"{audit['metrics']['wind_storm_balanced_mae_kt']['raw_aifs']:.3f}/"
        f"{audit['metrics']['wind_storm_balanced_mae_kt']['blend']:.3f} kt"
    )
    return 0


def _freeze_temporal_models(args: argparse.Namespace) -> int:
    """Run the freeze-temporal-models command with parsed arguments."""
    from .corrections.model_selection import freeze_temporal_models

    if args.seed != 42:
        raise SystemExit("the temporal model-selection freeze requires seed 42")
    freeze = freeze_temporal_models(
        split_protocol_path=args.folds,
        baseline_dataset_dir=args.dataset,
        baseline_model_dir=args.baseline_model,
        episode_dir=args.episodes,
        fix_model_dir=args.fix_model,
        full_model_dir=args.full_model,
        output_path=args.output,
        device=args.device,
    )
    print(f"model_selection_freeze: {confine(args.output)}")
    print(f"  frozen_artifacts: {len(freeze['artifacts'])}")
    print("  calibration_role: calibration (2023)")
    return 0


def _predict_frozen_baseline(args: argparse.Namespace) -> int:
    """Run the predict-frozen-baseline command with parsed arguments."""
    from .baseline.baseline_models import write_frozen_baseline_predictions

    audit = write_frozen_baseline_predictions(
        dataset_dir=args.dataset,
        model_selection_freeze_path=args.model_freeze,
        output_dir=args.output,
    )
    print(f"frozen_baseline_predictions: {confine(args.output)}")
    print(f"  samples: {audit['rows']}")
    print(f"  storms: {audit['storms']}")
    return 0


def _evaluate_baseline(args: argparse.Namespace) -> int:
    """Run the evaluate-baseline command with parsed arguments."""
    from .baseline.baseline_evaluation import (
        build_baseline_diagnostics,
        write_baseline_diagnostics,
    )

    diagnostics = build_baseline_diagnostics(
        prediction_path=args.predictions,
        fold_protocol_path=args.folds,
    )
    path = write_baseline_diagnostics(diagnostics, args.output)
    selected = diagnostics["lead_6_to_24_hours"]["wind"]
    print(f"baseline_diagnostics: {path}")
    print(
        "  6-24h wind_mae_raw/blend: "
        f"{selected['raw_aifs']['storm_balanced_mae']:.3f}/"
        f"{selected['blend']['storm_balanced_mae']:.3f} kt"
    )
    return 0


def _build_satellite_events(args: argparse.Namespace) -> int:
    """Run the build-satellite-events command with parsed arguments."""
    from .observations.satellite_events import (
        build_satellite_event_catalog,
        write_satellite_event_catalog,
    )

    events, audit = build_satellite_event_catalog(
        manifest_csv=args.manifest,
        inspections_json=args.inspections,
        fold_protocol_path=args.folds,
    )
    paths = write_satellite_event_catalog(events, audit, args.output)
    print(f"satellite_events: {paths['events']}")
    print(f"  events:         {audit['events']}")
    print(f"  model_eligible: {audit['model_eligible_events']}")
    print(f"  storms:         {audit['storms_with_events']}")
    return 0


def _build_replay_schedule(args: argparse.Namespace) -> int:
    """Run the build-replay-schedule command with parsed arguments."""
    from .updater.intermittent_replay import (
        IntermittentAvailabilityScenario,
        build_replay_schedule,
        write_replay_schedule,
    )

    scenario = IntermittentAvailabilityScenario(
        name=args.scenario_name,
        mode=args.mode,
        pmw_sar_delay_hours=args.pmw_sar_delay_hours,
    )
    schedules, audit = build_replay_schedule(
        event_catalog_path=args.events,
        baseline_samples_path=args.samples,
        scenario=scenario,
        fix_event_catalog_path=args.fix_events,
    )
    paths = write_replay_schedule(schedules, audit, args.output)
    print(f"replay_schedule: {paths['schedule']}")
    print(f"  tasks:          {audit['tasks']}")
    print(f"  scheduled_rows: {audit['scheduled_rows']}")
    print(f"  rows_with_events: {audit['rows_with_events']}")
    return 0


def _build_fix_events(args: argparse.Namespace) -> int:
    """Run the build-fix-events command with parsed arguments."""
    import csv

    from .data.preprocessing import PreprocessingError
    from .fixes.fix_events import build_fix_events, write_fix_events
    from .paths import confine

    samples = confine(args.samples, must_exist=True)
    with samples.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fieldnames = set(reader.fieldnames or ())
    storm_ids = sorted({row["storm_id"] for row in rows})
    temporal_roles = None
    model_selection_freeze = None
    if "temporal_role" in fieldnames:
        sample_audit = json.loads((samples.parent / "audit.json").read_text())
        if sample_audit.get("artifacts", {}).get("samples_sha256") != hashlib.sha256(
            samples.read_bytes()
        ).hexdigest():
            raise PreprocessingError("CARQ source sample hash mismatch")
        model_selection_freeze = sample_audit.get("model_selection_freeze")
        temporal_roles = {}
        for row in rows:
            storm_id = row["storm_id"]
            role = row["temporal_role"]
            if storm_id in temporal_roles and temporal_roles[storm_id] != role:
                raise PreprocessingError("baseline storm has conflicting temporal roles")
            temporal_roles[storm_id] = role
    events, audit = build_fix_events(
        storm_ids=storm_ids,
        deck_root=args.deck_root,
        temporal_roles=temporal_roles,
        model_selection_freeze=model_selection_freeze,
    )
    paths = write_fix_events(events, audit, args.output)
    print(f"fix_events: {paths['events']}")
    print(f"  events: {audit['events']}")
    print(f"  storms: {audit['storms']}")
    return 0


def _build_event_centers(args: argparse.Namespace) -> int:
    """Run the build-event-centers command with parsed arguments."""
    from .observations.event_centers import build_event_centers, write_event_centers

    centers, audit = build_event_centers(
        event_catalog_path=args.events,
        schedule_path=args.schedule,
        deck_root=args.deck_root,
    )
    paths = write_event_centers(centers, audit, args.output)
    print(f"event_centers: {paths['centers']}")
    print(f"  selected_events: {audit['selected_events']}")
    print(f"  centers:         {audit['centers']}")
    print(f"  excluded:        {audit['excluded_events']}")
    return 0


def _build_updater_episodes(args: argparse.Namespace) -> int:
    """Run the build-updater-episodes command with parsed arguments."""
    from .updater.updater_episodes import (
        build_updater_episode_index,
        write_updater_episode_index,
    )

    snapshots, queries, events, fold_predictions, audit = build_updater_episode_index(
        baseline_dataset_dir=args.baseline_dataset,
        baseline_model_dir=args.baseline_models,
        fold_protocol_path=args.folds,
        schedule_path=args.schedule,
        satellite_event_catalog_path=args.satellite_events,
        fix_event_catalog_path=args.fix_events,
        crop_worklist_path=args.crop_worklist,
        crop_root=args.crop_root,
        additional_crop_roots=tuple(args.additional_crop_root),
    )
    paths = write_updater_episode_index(
        snapshots, queries, events, fold_predictions, audit, args.output
    )
    print(f"updater_episodes: {paths['audit'].parent}")
    print(f"  snapshots: {audit['snapshots']}")
    print(f"  queries:   {audit['queries']}")
    print(f"  events:    {audit['events']}")
    return 0


def _train_updater(args: argparse.Namespace) -> int:
    """Run the train-updater command with parsed arguments."""
    from .updater.updater_training import train_updater_oof

    audit = train_updater_oof(
        episode_dir=args.episodes,
        output_dir=args.output,
        system=args.system,
        seed=args.seed,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        outer_fold=args.outer_fold,
        device=args.device,
    )
    print(f"updater_models: {args.output}")
    print(f"  system:          {audit['system']}")
    completed = audit.get("completed_assignments", audit.get("completed_folds"))
    print(f"  completed:       {completed}")
    print(f"  complete:        {audit['complete']}")
    return 0


def _replay_updater(args: argparse.Namespace) -> int:
    """Run the replay-updater command with parsed arguments."""
    from .updater.updater_replay import build_matched_replay, write_matched_replay

    rows, audit = build_matched_replay(
        episode_dir=args.episodes,
        fix_model_dir=args.fix_models,
        full_model_dir=args.full_models,
        full_modalities=tuple(args.full_modalities),
        device=args.device,
    )
    paths = write_matched_replay(rows, audit, args.output)
    print(f"matched_replay: {paths['predictions']}")
    print(f"  rows:   {audit['rows']}")
    print(f"  storms: {audit['storms']}")
    print(f"  folds:  {audit['folds']}")
    return 0


def _finalize_replay_provenance(args: argparse.Namespace) -> int:
    """Run the finalize-replay-provenance command with parsed arguments."""
    from .updater.replay_provenance import build_replay_provenance, write_replay_provenance

    rows, audit = build_replay_provenance(
        episode_dir=args.episodes,
        replay_dir=args.replay,
        fix_model_dir=args.fix_models,
        full_model_dir=args.full_models,
    )
    paths = write_replay_provenance(rows, audit, args.output)
    print(f"replay_provenance: {paths['provenance']}")
    print(f"  rows: {audit['rows']}")
    return 0


def _replay_frozen_updater(args: argparse.Namespace) -> int:
    """Run the replay-frozen-updater command with parsed arguments."""
    from .updater.updater_replay import build_frozen_temporal_replay, write_matched_replay

    rows, audit = build_frozen_temporal_replay(
        episode_dir=args.episodes,
        model_selection_freeze_path=args.model_freeze,
        device=args.device,
    )
    paths = write_matched_replay(rows, audit, args.output)
    print(f"frozen_matched_replay: {paths['predictions']}")
    print(f"  rows: {audit['rows']}")
    print(f"  storms: {audit['storms']}")
    return 0


def _evaluate_frozen(args: argparse.Namespace) -> int:
    """Run the evaluate-frozen command with parsed arguments."""
    from .evaluation.updater_evaluation import evaluate_frozen_replay, write_updater_evaluation

    diagnostics = evaluate_frozen_replay(
        prediction_path=args.predictions,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    path = write_updater_evaluation(diagnostics, args.output)
    print(f"frozen_evaluation: {path}")
    print(f"accuracy_table: {path.parent / 'accuracy.csv'}")
    print(f"matched_queries: {diagnostics['rows']}; storms: {diagnostics['storms']}")
    return 0


def _evaluate_updater(args: argparse.Namespace) -> int:
    """Run the evaluate-updater command with parsed arguments."""
    from .evaluation.updater_evaluation import (
        evaluate_updater_replay,
        write_updater_evaluation,
    )

    diagnostics = evaluate_updater_replay(
        prediction_path=args.predictions,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    path = write_updater_evaluation(diagnostics, args.output)
    wind = diagnostics["storm_balanced"]["wind_mae"]
    ri = diagnostics["storm_balanced"]["brier"]
    print(f"updater_evaluation: {path}")
    print(
        "  wind_mae_fix/full/delta: "
        f"{wind['fix_only']:.3f}/{wind['full']:.3f}/{wind['full_minus_fix_only']:.3f} kt"
    )
    print(
        "  RI_brier_fix/full/delta: "
        f"{ri['fix_only']:.4f}/{ri['full']:.4f}/{ri['full_minus_fix_only']:.4f}"
    )
    return 0


def _evaluate_input_ablation(args: argparse.Namespace) -> int:
    """Run the evaluate-input-ablation command with parsed arguments."""
    from .data.preprocessing import PreprocessingError
    from .evaluation.input_ablation_evaluation import (
        evaluate_input_ablation,
        write_input_ablation_evaluation,
    )

    conditions = {}
    for declaration in args.condition:
        name, separator, path = declaration.partition("=")
        if not separator or not name or not path or name in conditions:
            raise PreprocessingError("each --condition must be a unique NAME=PREDICTIONS_PATH")
        conditions[name] = path
    diagnostics = evaluate_input_ablation(
        reference_path=args.reference,
        conditions=conditions,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    path = write_input_ablation_evaluation(diagnostics, args.output)
    print(f"input_ablation_evaluation: {path}")
    print(f"  conditions: {len(diagnostics['conditions'])}")
    return 0


def _evaluate_latency(args: argparse.Namespace) -> int:
    """Run the evaluate-latency command with parsed arguments."""
    from .data.preprocessing import PreprocessingError
    from .evaluation.latency_evaluation import (
        evaluate_latency_scenarios,
        write_latency_evaluation,
    )

    scenarios = {}
    for declaration in args.scenario:
        name, separator, path = declaration.partition("=")
        if not separator or not name or not path or name in scenarios:
            raise PreprocessingError("each --scenario must be a unique NAME=PREDICTIONS_PATH")
        scenarios[name] = path
    diagnostics = evaluate_latency_scenarios(
        reference_path=args.reference,
        scenarios=scenarios,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    path = write_latency_evaluation(diagnostics, args.output)
    print(f"latency_evaluation: {path}")
    print(f"  scenarios: {len(diagnostics['scenarios'])}")
    return 0


def _summarize_seeds(args: argparse.Namespace) -> int:
    """Run the summarize-seeds command with parsed arguments."""
    from .data.preprocessing import PreprocessingError
    from .evaluation.seed_robustness import summarize_seed_robustness, write_seed_robustness

    evaluations = {}
    for declaration in args.evaluation:
        seed, separator, path = declaration.partition("=")
        if not separator or not seed or not path or seed in evaluations:
            raise PreprocessingError(
                "each --evaluation must be a unique SEED=DIAGNOSTICS_PATH"
            )
        evaluations[seed] = path
    summary = summarize_seed_robustness(evaluations)
    path = write_seed_robustness(summary, args.output)
    print(f"seed_robustness: {path}")
    print(f"  seeds: {summary['seeds']}")
    return 0


def _replay_arrivals(args: argparse.Namespace) -> int:
    """Run the replay-arrivals command with parsed arguments."""
    from .updater.arrival_timing import (
        build_arrival_counterfactual,
        write_arrival_counterfactual,
    )

    rows, audit = build_arrival_counterfactual(
        episode_dir=args.episodes,
        full_model_dir=args.full_models,
        canonical_replay_dir=args.canonical_replay,
        device=args.device,
    )
    paths = write_arrival_counterfactual(rows, audit, args.output)
    print(f"arrival_replay: {paths['predictions']}")
    print(f"  rows:              {audit['rows']}")
    print(f"  arrival_snapshots: {audit['arrival_snapshots']}")
    return 0


def _evaluate_arrivals(args: argparse.Namespace) -> int:
    """Run the evaluate-arrivals command with parsed arguments."""
    from .updater.arrival_timing import (
        evaluate_arrival_counterfactual,
        write_arrival_evaluation,
    )

    diagnostics = evaluate_arrival_counterfactual(
        prediction_path=args.predictions,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
    )
    path = write_arrival_evaluation(diagnostics, args.output)
    print(f"arrival_evaluation: {path}")
    wind = diagnostics["storm_balanced"]["wind_mae"]
    print(f"  wind_mae_with_minus_without: {wind['candidate_minus_reference']:+.3f} kt")
    return 0


def _build_scientific_audit(args: argparse.Namespace) -> int:
    """Run the build-scientific-audit command with parsed arguments."""
    from .evaluation.scientific_audit import build_scientific_audit, write_scientific_audit

    audit = build_scientific_audit(
        seed_summary=args.seed_summary,
        arrival_evaluation=args.arrival_evaluation,
        input_ablation=args.input_ablation,
        latency_evaluation=args.latency_evaluation,
    )
    path = write_scientific_audit(audit, args.output)
    print(f"scientific_audit: {path}")
    print(f"  central_claim: {audit['central_claim_decision']}")
    return 0


def _build_satellite_crop_worklist(args: argparse.Namespace) -> int:
    """Run the build-satellite-crop-worklist command with parsed arguments."""
    from .observations.satellite_crops import (
        build_satellite_crop_worklist,
        write_satellite_crop_worklist,
    )

    worklist = build_satellite_crop_worklist(
        event_catalog_path=args.events,
        event_centers_path=args.centers,
    )
    path = write_satellite_crop_worklist(worklist, args.output)
    print(f"satellite_crop_worklist: {path}")
    print(f"  tasks: {worklist['counts']['tasks']}")
    print(f"  by_modality: {worklist['counts']['by_modality']}")
    return 0


def _run_satellite_crops(args: argparse.Namespace) -> int:
    """Run the run-satellite-crops command with parsed arguments."""
    from .observations.satellite_crops import run_satellite_crop_worklist

    state = run_satellite_crop_worklist(
        worklist_path=args.worklist,
        event_catalog_path=args.events,
        event_centers_path=args.centers,
        output_dir=args.output,
        existing_output_dirs=tuple(args.existing_output),
        max_tasks=args.max_tasks,
        shard_count=args.shard_count,
        shard_index=args.shard_index,
        modality=args.modality,
    )
    print(f"satellite_crop_state: {state['processed_this_invocation']} processed")
    print(f"  successes: {state['successes_this_invocation']}")
    print(f"  failures:  {state['failures_this_invocation']}")
    print(f"  skipped:   {state['skipped_valid_artifacts']}")
    print(f"  reused:    {state['reused_existing_artifacts']}")
    return 0 if state["failures_this_invocation"] == 0 else 1


def _load_yaml(path: Path) -> dict:
    """Run the load-yaml command with parsed arguments."""
    import yaml

    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _write_json_checkpoint(path: Path, payload: object) -> None:
    """Atomically write a small resumable-run checkpoint."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _checkpoint_uri(value: object, root: Path) -> str:
    """Normalize a checkpoint row URI to the relative discovery URI contract."""
    if not isinstance(value, str):
        raise SystemExit(f"inspection checkpoint row has a non-string uri: {value!r}")
    path = Path(value)
    if path.is_absolute():
        try:
            return path.relative_to(root).as_posix()
        except ValueError as exc:
            raise SystemExit(
                f"inspection checkpoint row is outside the data root: {value!r}"
            ) from exc
    return path.as_posix()


def _validate_existing_inspection_batches(
    batches_dir: Path,
    files: list[Path],
    root: Path,
    batch_size: int,
) -> None:
    """Validate existing checkpoints before a resume can create new batches."""
    expected_count = (len(files) + batch_size - 1) // batch_size
    expected_names = {f"batch-{index:06d}.json" for index in range(expected_count)}
    existing = sorted(batches_dir.glob("batch-*.json"))
    unexpected = {path.name for path in existing} - expected_names
    if unexpected:
        raise SystemExit(
            f"inspection checkpoint set contains unexpected batch names: {sorted(unexpected)}"
        )

    for path in existing:
        index_text = path.stem.removeprefix("batch-")
        if len(index_text) != 6 or not index_text.isdigit():
            raise SystemExit(f"invalid inspection checkpoint filename: {path.name}")
        batch_index = int(index_text)
        start = batch_index * batch_size
        expected_rows = min(batch_size, len(files) - start)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SystemExit(f"cannot read inspection checkpoint {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise SystemExit(f"inspection checkpoint is not an object: {path}")
        if payload.get("batch_index") != batch_index:
            raise SystemExit(
                f"inspection checkpoint index mismatch in {path}: "
                f"payload={payload.get('batch_index')!r}, filename={batch_index}"
            )
        inspections = payload.get("inspections")
        errors = payload.get("errors")
        if not isinstance(inspections, list) or not isinstance(errors, list):
            raise SystemExit(f"inspection checkpoint rows are not lists: {path}")
        if len(inspections) + len(errors) != expected_rows:
            raise SystemExit(
                f"inspection checkpoint row count does not match --batch-size in {path}: "
                f"{len(inspections) + len(errors)} != {expected_rows}"
            )
        expected_uris = [
            file.relative_to(root).as_posix() for file in files[start : start + expected_rows]
        ]
        actual_uris = [
            _checkpoint_uri(entry.get("uri"), root)
            for entry in inspections
            if isinstance(entry, dict)
        ] + [
            _checkpoint_uri(error.get("uri"), root)
            for error in errors
            if isinstance(error, dict)
        ]
        if len(actual_uris) != len(inspections) + len(errors) or sorted(actual_uris) != sorted(
            expected_uris
        ):
            raise SystemExit(f"inspection checkpoint URI identity mismatch in {path}")


def _build_manifest(args: argparse.Namespace, argv: list[str] | None) -> int:
    """Build the provisional product index from filenames (Phase 1 implemented behavior)."""
    from .observations.manifest import IndexerConfig, build_manifest, write_manifest

    logger = configure_logging()
    meta = new_run("build-manifest", list(argv or []), seed=getattr(args, "seed", 20260804))
    # Atomically allocate the run directory and write metadata.json first; the manifest
    # outputs go into the same directory so a run is self-contained.
    meta_path = write_run_metadata(meta, subdir="manifests")
    run_dir = meta_path.parent

    cfg = _load_yaml(Path(getattr(args, "config", "configs/default.yaml")))
    manifest_cfg = cfg.get("manifest", {})
    data_root_str = getattr(args, "data_root", None) or manifest_cfg.get(
        "data_root", "data/toy-dataset"
    )
    if getattr(args, "modalities", None):
        modalities = tuple(m.strip() for m in args.modalities.split(",") if m.strip())
    else:
        modalities = tuple(manifest_cfg.get("modalities", ["geo", "pmw", "sar"]))

    inspections_path = getattr(args, "inspections", None) or manifest_cfg.get("inspections")
    include_derived_exclusions = bool(
        getattr(args, "include_derived_exclusions", False)
        or manifest_cfg.get("include_derived_exclusions", False)
    )

    config = IndexerConfig(
        data_root=confine(data_root_str),
        modalities=modalities,
        output_dir=run_dir,
        inspections_path=Path(inspections_path) if inspections_path else None,
        include_derived_exclusions=include_derived_exclusions,
    )
    result = build_manifest(config, run_id=meta.run_id)
    paths = write_manifest(result)
    totals = result.audit["totals"]
    logger.info(
        "build-manifest %s: %s observations, %s exclusions, %s storms -> %s",
        meta.run_id,
        totals["observations"],
        totals["exclusions"],
        totals["storms"],
        run_dir,
    )
    print(f"manifest: {run_dir}")
    print(f"  observations: {totals['observations']} ({paths['observations'].name})")
    print(f"  exclusions:   {totals['exclusions']} ({paths['exclusions'].name})")
    print(f"  storms:       {totals['storms']}")
    print(
        f"  causal_centering_claim: {result.audit['center_audit']['causal_centering_claim']}"
    )
    if "enrichment" in result.audit:
        en = result.audit["enrichment"]
        print(
            f"  enrichment:   {en['matched_count']} matched, "
            f"{en['unenriched_count']} unenriched, "
            f"{en['extra_inspections_count']} extra inspections"
        )
    return 0


def _inspect_netcdf(args: argparse.Namespace, argv: list[str] | None) -> int:
    """Inspect explicit files or the declared full product tree.

    Inspection command: records deterministic file/product metadata
    needed for the canonical manifest (channels, quality/mask, coverage, time, and
    exclusion flags) without loading field arrays or claiming causal centers.
    """
    from concurrent.futures import ProcessPoolExecutor

    from .observations.inspect_nc import (
        INSPECTION_SOURCE_DIRS,
        discover_netcdf_files,
        finalize_inspection_batches,
        infer_modality,
        inspect_path,
        inspect_path_job,
        write_inspection_batch,
        write_inspections,
    )

    logger = configure_logging()
    cfg = _load_yaml(Path(getattr(args, "config", "configs/default.yaml")))
    manifest_cfg = cfg.get("manifest", {})
    data_root_str = getattr(args, "data_root", None) or manifest_cfg.get(
        "data_root", "data/toy-dataset"
    )
    data_root_path = confine(data_root_str)
    forced_modality = getattr(args, "modality", None)
    all_mode = bool(getattr(args, "all", False))
    batch_size = int(getattr(args, "batch_size", 1000))
    if batch_size < 1:
        raise SystemExit("--batch-size must be at least 1")
    resume_path = getattr(args, "resume", None)
    if resume_path:
        if not all_mode:
            raise SystemExit("--resume requires --all")
        run_dir = confine(resume_path, must_exist=True)
        metadata_path = run_dir / "metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SystemExit(f"could not read inspection run metadata: {exc}") from exc
        if metadata.get("command") != "inspect-netcdf":
            raise SystemExit(f"run is not an inspect-netcdf artifact: {run_dir}")
        if (run_dir / "audit.json").exists():
            raise SystemExit(f"inspection run is already complete: {run_dir}")
        metadata_extra = metadata.get("extra", {})
        recorded_root = (
            metadata_extra.get("data_root") if isinstance(metadata_extra, dict) else None
        )
        if recorded_root and recorded_root != str(data_root_path):
            raise SystemExit(
                "--data-root does not match the incomplete run metadata: "
                f"{data_root_path} != {recorded_root}"
            )
        recorded_batch_size = (
            metadata_extra.get("batch_size") if isinstance(metadata_extra, dict) else None
        )
        if recorded_batch_size is not None and recorded_batch_size != batch_size:
            raise SystemExit(
                "--batch-size does not match the incomplete run metadata: "
                f"{batch_size} != {recorded_batch_size}"
            )
        run_id = metadata.get("run_id")
        if not isinstance(run_id, str) or not run_id:
            raise SystemExit(f"inspection metadata has no run_id: {metadata_path}")
    else:
        meta = new_run(
            "inspect-netcdf", list(argv or []), seed=getattr(args, "seed", 20260804)
        )
        meta.extra = {
            "data_root": str(data_root_path),
            "mode": "declared_full_tree" if all_mode else "explicit_files",
        }
        if all_mode:
            meta.extra["batch_size"] = batch_size
        meta_path = write_run_metadata(meta, subdir="inspections")
        run_dir = meta_path.parent
        run_id = meta.run_id

    if all_mode:
        modalities = (forced_modality,) if forced_modality else tuple(INSPECTION_SOURCE_DIRS)
        files = discover_netcdf_files(data_root_path, modalities=modalities)
    else:
        files = list(args.files)
        if not files:
            raise SystemExit("inspect-netcdf requires files or --all")

    workers = int(getattr(args, "workers", 1))
    if workers < 1:
        raise SystemExit("--workers must be at least 1")
    discovery = None
    if all_mode:
        root = data_root_path
        by_modality: dict[str, int] = {}
        by_directory: dict[str, int] = {}
        for path in files:
            relative = path.relative_to(root).as_posix()
            modality = infer_modality(path, root)
            by_modality[modality] = by_modality.get(modality, 0) + 1
            directory = next(
                (
                    candidate
                    for candidate in INSPECTION_SOURCE_DIRS[modality]
                    if relative.startswith(candidate + "/")
                ),
                "unknown",
            )
            by_directory[directory] = by_directory.get(directory, 0) + 1
        discovery = {
            "mode": "declared_full_tree",
            "data_root": str(root),
            "directories": by_directory,
            "by_modality": dict(sorted(by_modality.items())),
            "discovered_files": len(files),
            "batch_size": batch_size,
            "file_list_sha256": hashlib.sha256(
                "\n".join(path.relative_to(root).as_posix() for path in files).encode("utf-8")
            ).hexdigest(),
        }

        discovery_path = run_dir / "discovery.json"
        if resume_path:
            try:
                recorded_discovery = json.loads(discovery_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise SystemExit(
                    f"cannot resume without a valid discovery checkpoint: {exc}"
                ) from exc
            if not isinstance(recorded_discovery, dict):
                raise SystemExit("cannot resume without an object discovery checkpoint")
            comparable_discovery = dict(discovery)
            if "batch_size" not in recorded_discovery:
                comparable_discovery.pop("batch_size")
            if recorded_discovery != comparable_discovery:
                raise SystemExit(
                    "discovered file set differs from the incomplete inspection run; "
                    "start a new run instead of mixing checkpoints"
                )
        else:
            _write_json_checkpoint(discovery_path, discovery)

        batches_dir = run_dir / "batches"
        batches_dir.mkdir(parents=True, exist_ok=True)
        _validate_existing_inspection_batches(
            batches_dir,
            files,
            root,
            batch_size,
        )
        processed = 0
        pool = ProcessPoolExecutor(max_workers=workers) if workers > 1 else None
        try:
            for batch_index, start in enumerate(range(0, len(files), batch_size)):
                batch_path = batches_dir / f"batch-{batch_index:06d}.json"
                if batch_path.exists():
                    processed += min(batch_size, len(files) - start)
                    continue
                batch_files = files[start : start + batch_size]
                jobs = [(f, data_root_path, forced_modality) for f in batch_files]
                if pool is None:
                    results = (inspect_path(*job) for job in jobs)
                else:
                    results = pool.map(inspect_path_job, jobs, chunksize=32)
                batch_inspections = []
                batch_errors: list[dict] = []
                for inspection, error in results:
                    if inspection is not None:
                        batch_inspections.append(inspection)
                    if error is not None:
                        batch_errors.append(error)
                        logger.warning(
                            "inspect failed for %s: %s", error["uri"], error["error"]
                        )
                write_inspection_batch(
                    batch_inspections,
                    batch_errors,
                    run_dir,
                    batch_index=batch_index,
                )
                processed += len(batch_inspections) + len(batch_errors)
                if processed % 10000 == 0 or processed == len(files):
                    logger.info(
                        "inspect-netcdf: checkpointed %s/%s files", processed, len(files)
                    )
        finally:
            if pool is not None:
                pool.shutdown()

        expected_batches = {
            f"batch-{batch_index:06d}.json"
            for batch_index in range((len(files) + batch_size - 1) // batch_size)
        }
        actual_batches = {path.name for path in batches_dir.glob("batch-*.json")}
        if actual_batches != expected_batches:
            raise SystemExit(
                "inspection checkpoint set does not match the discovered file count "
                "and --batch-size; resume with the original batch size"
            )
        paths = finalize_inspection_batches(
            run_dir,
            run_id=run_id,
            discovery=discovery,
        )
    else:
        inspections = []
        errors: list[dict] = []
        jobs = [(f, data_root_path, forced_modality) for f in files]
        if workers == 1:
            results = (inspect_path(*job) for job in jobs)
        else:
            pool = ProcessPoolExecutor(max_workers=workers)
            results = pool.map(inspect_path_job, jobs, chunksize=32)
        try:
            for inspection, error in results:
                if inspection is not None:
                    inspections.append(inspection)
                if error is not None:
                    errors.append(error)
                    logger.warning("inspect failed for %s: %s", error["uri"], error["error"])
        finally:
            if workers > 1:
                pool.shutdown()

        paths = write_inspections(
            inspections,
            run_dir,
            run_id=run_id,
            errors=errors,
            discovery=discovery,
        )
    audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
    logger.info(
        "inspect-netcdf %s: %s files, %s errors -> %s",
        run_id,
        audit["totals"]["files"],
        audit["totals"]["errors"],
        run_dir,
    )
    print(f"inspections: {run_dir}")
    print(f"  files:     {audit['totals']['files']}")
    print(f"  errors:    {audit['totals']['errors']}")
    if discovery is not None:
        print(f"  discovered: {discovery['discovered_files']}")
    print(f"  by_modality: {audit['by_modality']}")
    print(f"  by_product:  {audit['by_product']}")
    print(f"  causal_centering_claim: {audit['causal_centering_claim']}")
    return 1 if audit["totals"]["errors"] else 0


def _build_targets(args: argparse.Namespace, argv: list[str] | None) -> int:
    """Build the IBTrACS target-only index + RI-by-split audit (Phase 1g tool command).

    Target command: produces the DEDICATED target/
    verification artifact (wind/pressure targets + 24 h RI label) joined to the existing
    complete-storm split map. Target fields never enter ObservationRecord/inputs/centers/
    normalization/splits (hard guard in aifs_tcint.targets.write_targets).
    """
    from .data.targets import build_targets, load_splits, write_targets

    logger = configure_logging()
    meta = new_run("build-targets", list(argv or []), seed=getattr(args, "seed", 20260804))
    meta_path = write_run_metadata(meta, subdir="targets")
    run_dir = meta_path.parent

    cfg = _load_yaml(Path(getattr(args, "config", "configs/default.yaml")))
    tcfg = cfg.get("targets", {})
    ibtracs_csv = getattr(args, "ibtracs", None) or tcfg.get(
        "ibtracs_csv", "data/IBTrACs/ibtracs.ALL.list.v04r01.csv"
    )
    splits_csv = getattr(args, "splits", None) or tcfg.get("splits_csv")
    if not splits_csv:
        raise SystemExit("no splits CSV: pass --splits or set targets.splits_csv in config")

    splits_df = load_splits(splits_csv)
    result = build_targets(
        ibtracs_csv,
        splits_df,
        run_id=meta.run_id,
        source_csv_label=ibtracs_csv,
        splits_csv_label=splits_csv,
    )
    paths = write_targets(result, run_dir)
    t = result.audit["totals"]
    logger.info(
        "build-targets %s: %s storms, %s target rows, RI +=%s -=%s ?=%s -> %s",
        meta.run_id,
        t["storms_with_targets"],
        t["target_rows"],
        t["ri_positive"],
        t["ri_negative"],
        t["ri_unavailable"],
        run_dir,
    )
    print(f"targets: {run_dir}")
    print(f"  storms:        {t['storms_with_targets']}")
    print(f"  target_rows:   {t['target_rows']}")
    print(f"  valid_wind:    {t['valid_wind_rows']}")
    print(f"  valid_pressure:{t['valid_pressure_rows']}")
    print(f"  ri_positive:   {t['ri_positive']}")
    print(f"  ri_negative:   {t['ri_negative']}")
    print(f"  ri_unavailable:{t['ri_unavailable']}")
    print(f"  targets_csv:   {paths['targets'].name}")
    print(f"  audit:         {paths['audit'].name}")
    return 0


def _audit_modality_splits(args: argparse.Namespace, argv: list[str] | None) -> int:
    """Build the bounded GEO/PMW/SAR modality-by-split audit."""
    from .evaluation.modality_audit import build_modality_audit, write_modality_audit

    logger = configure_logging()
    meta = new_run(
        "audit-modality-splits",
        list(argv or []),
        seed=getattr(args, "seed", 20260804),
    )
    meta_path = write_run_metadata(meta, subdir="modality-audits")
    run_dir = meta_path.parent

    cfg = _load_yaml(Path(getattr(args, "config", "configs/default.yaml")))
    audit_cfg = cfg.get("modality_audit", {})
    manifest_dir = getattr(args, "manifest", None) or audit_cfg.get("manifest_dir")
    splits_dir = getattr(args, "splits", None) or audit_cfg.get("splits_dir")
    if not manifest_dir or not splits_dir:
        raise SystemExit(
            "no completed artifacts: pass --manifest and --splits or set "
            "modality_audit.manifest_dir and modality_audit.splits_dir in config"
        )

    result = build_modality_audit(
        manifest_dir,
        splits_dir,
        run_id=meta.run_id,
    )
    paths = write_modality_audit(result, run_dir)
    totals = result.audit["totals"]
    logger.info(
        "audit-modality-splits %s: %s manifest observations, %s matched storms -> %s",
        meta.run_id,
        totals["manifest_observations"],
        totals["matched_manifest_storms"],
        run_dir,
    )
    print(f"modality_audit: {run_dir}")
    print(f"  manifest_observations: {totals['manifest_observations']}")
    print(f"  matched_storms:        {totals['matched_manifest_storms']}")
    print(f"  unmatched_manifest:    {totals['unmatched_manifest_storms']}")
    print(f"  split_without_obs:     {totals['split_storms_without_observations']}")
    print(f"  audit_txt:             {paths['audit_txt'].name}")
    print(f"  audit_json:            {paths['audit'].name}")
    return 0


def _audit_temporal(args: argparse.Namespace, argv: list[str] | None) -> int:
    """Audit an explicit small raw GEO/PMW/SAR sample for temporal provenance."""
    from .evaluation.temporal_audit import (
        audit_temporal_samples,
        load_sample_selection,
        write_temporal_audit,
    )

    logger = configure_logging()
    meta = new_run(
        "audit-temporal",
        list(argv or []),
        seed=getattr(args, "seed", 20260804),
    )
    meta_path = write_run_metadata(meta, subdir="temporal-audits")
    run_dir = meta_path.parent

    cfg = _load_yaml(Path(getattr(args, "config", "configs/default.yaml")))
    audit_cfg = cfg.get("temporal_audit", {})
    data_root_str = getattr(args, "data_root", None) or audit_cfg.get("data_root", "data")
    sample_list = getattr(args, "sample_list", None) or audit_cfg.get(
        "sample_list", "configs/temporal_audit_samples.json"
    )
    data_root_path = confine(data_root_str, must_exist=True)
    samples = load_sample_selection(sample_list, data_root_path)
    result = audit_temporal_samples(samples, data_root_path, run_id=meta.run_id)
    paths = write_temporal_audit(result, run_dir)
    logger.info(
        "audit-temporal %s: %s samples, %s verified -> %s",
        meta.run_id,
        result.audit["totals"]["samples"],
        result.audit["totals"]["verified_observations"],
        run_dir,
    )
    print(f"temporal_audit: {run_dir}")
    print(f"  samples:                {result.audit['totals']['samples']}")
    print(f"  verified_observations:   {result.audit['totals']['verified_observations']}")
    print(f"  excluded_samples:        {result.audit['totals']['excluded_samples']}")
    print(f"  audit_txt:               {paths['audit_txt'].name}")
    print(f"  audit_json:              {paths['audit'].name}")
    return 0 if result.audit["all_invariants_hold"] else 1


def _build_preprocessing_bridge(args: argparse.Namespace, argv: list[str] | None) -> int:
    """Join completed temporal and rolling-origin artifacts at the fit boundary."""
    from .data.preprocessing_bridge import (
        build_preprocessing_bridge,
        load_feature_input,
        write_preprocessing_bridge,
    )
    from .schema import AvailabilityScenario

    logger = configure_logging()
    meta = new_run(
        "build-preprocessing-bridge",
        list(argv or []),
        seed=getattr(args, "seed", 20260804),
    )
    meta_path = write_run_metadata(meta, subdir="preprocessing-bridges")
    run_dir = meta_path.parent

    cfg = _load_yaml(Path(getattr(args, "config", "configs/default.yaml")))
    bridge_cfg = cfg.get("preprocessing_bridge", {})
    splits_dir = getattr(args, "splits", None) or bridge_cfg.get("splits_dir")
    temporal_dir = getattr(args, "temporal", None) or bridge_cfg.get("temporal_audit_dir")
    if not splits_dir or not temporal_dir:
        raise SystemExit(
            "no completed artifacts: pass --splits and --temporal or set "
            "preprocessing_bridge.splits_dir/temporal_audit_dir in config"
        )
    fold = str(getattr(args, "fold", None) or bridge_cfg.get("fold", "2025"))
    role = str(getattr(args, "role", None) or bridge_cfg.get("role", "fit"))
    scenario_name = getattr(args, "scenario", None) or bridge_cfg.get(
        "scenario_name", "acquisition_time"
    )
    scenarios = {
        entry.get("name"): entry
        for entry in cfg.get("availability_scenarios", [])
        if isinstance(entry, dict) and entry.get("name")
    }
    scenario_cfg = scenarios.get(scenario_name)
    if scenario_cfg is None:
        raise SystemExit(f"unknown availability scenario in config: {scenario_name!r}")
    scenario = AvailabilityScenario(
        name=str(scenario_cfg["name"]),
        rule=str(scenario_cfg["rule"]),
        delay_hours=float(scenario_cfg.get("delay_hours", 0.0)),
    )
    feature_path = getattr(args, "feature_rows", None) or bridge_cfg.get("feature_rows")
    feature_input = load_feature_input(feature_path) if feature_path else None
    result = build_preprocessing_bridge(
        temporal_dir,
        splits_dir,
        scenario=scenario,
        fold=fold,
        role=role,
        feature_input=feature_input,
        run_id=meta.run_id,
    )
    paths = write_preprocessing_bridge(result, run_dir)
    totals = result.audit["totals"]
    logger.info(
        "build-preprocessing-bridge %s: %s verified, %s metadata rows, %s fit rows -> %s",
        meta.run_id,
        totals["verified_observations"],
        totals["resolved_observations"],
        totals["fit_rows"],
        run_dir,
    )
    print(f"preprocessing_bridge: {run_dir}")
    print(f"  verified_observations: {totals['verified_observations']}")
    print(f"  metadata_rows:         {totals['resolved_observations']}")
    print(f"  unmatched_observations:{totals['unmatched_observations']}")
    print(f"  fit_rows:              {totals['fit_rows']}")
    print(
        "  normalization_computed:"
        f"{result.audit['feature_boundary']['normalization_computed']}"
    )
    print(f"  observations:          {paths['observations'].name}")
    print(f"  audit:                 {paths['audit'].name}")
    return 0 if result.audit["all_invariants_hold"] else 1


def _ingest_operational_fixes(args: argparse.Namespace, argv: list[str] | None) -> int:
    """Ingest a bounded official ATCF A-deck without inferring dissemination timing."""
    from .fixes.operational_fixes import (
        build_operational_fix_evidence,
        write_operational_fix_evidence,
    )

    logger = configure_logging()
    meta = new_run(
        "ingest-operational-fixes",
        list(argv or []),
        seed=getattr(args, "seed", 20260804),
    )
    meta_path = write_run_metadata(meta, subdir="operational-fixes")
    run_dir = meta_path.parent

    cfg = _load_yaml(
        confine(Path(getattr(args, "config", "configs/default.yaml")), must_exist=True)
    )
    fix_cfg = cfg.get("operational_fixes", {})
    acquisition_manifest = getattr(args, "acquisition_manifest", None) or fix_cfg.get(
        "acquisition_manifest"
    )
    temporal_audit = getattr(args, "temporal", None) or fix_cfg.get("temporal_audit")
    if not acquisition_manifest or not temporal_audit:
        raise SystemExit(
            "no operational-fix inputs: pass --acquisition-manifest and --temporal or "
            "set operational_fixes.acquisition_manifest/temporal_audit in config"
        )
    technique_arg = getattr(args, "techniques", None)
    if technique_arg is not None:
        techniques = tuple(
            technique.strip().upper()
            for technique in technique_arg.split(",")
            if technique.strip()
        )
    else:
        techniques = tuple(
            str(technique).upper()
            for technique in fix_cfg.get("selected_techniques", ["CARQ"])
        )
    result = build_operational_fix_evidence(
        acquisition_manifest,
        temporal_audit,
        selected_techniques=techniques,
        run_id=meta.run_id,
        availability_mode=str(fix_cfg.get("availability_mode", "unverified")),
    )
    paths = write_operational_fix_evidence(result, run_dir)
    totals = result.audit["totals"]
    logger.info(
        "ingest-operational-fixes %s: %s fixes, %s causal matches -> %s",
        meta.run_id,
        totals["fixes"],
        totals["matched_satellite_observations"],
        run_dir,
    )
    print(f"operational_fix_evidence: {run_dir}")
    print(f"  fixes:                    {totals['fixes']}")
    print(f"  satellite_observations:   {totals['satellite_observations_considered']}")
    print(f"  causal_matches:           {totals['matched_satellite_observations']}")
    print(f"  unmatched:                {totals['unmatched_satellite_observations']}")
    print(f"  fixes_payload:            {paths['fixes'].name}")
    print(f"  audit:                    {paths['audit'].name}")
    return 0 if result.audit["invariants"]["all_invariants_hold"] else 1


def _acquire_operational_fixes(args: argparse.Namespace, argv: list[str] | None) -> int:
    """Inventory the complete storm universe or resume public NHC downloads."""
    from .fixes.operational_acquisition import (
        build_inventory,
        download_sources,
        load_manifest,
        write_manifest,
    )

    cfg = _load_yaml(
        confine(Path(getattr(args, "config", "configs/default.yaml")), must_exist=True)
    )
    acquisition_cfg = cfg.get("operational_acquisition", {})
    splits = getattr(args, "splits", None) or acquisition_cfg.get("splits_csv")
    manifest = getattr(args, "manifest", None) or acquisition_cfg.get(
        "manifest", "data/operational-fixes/dataset_acquisition_manifest.json"
    )
    if not splits:
        raise SystemExit(
            "no split artifact: pass --splits or set operational_acquisition.splits_csv"
        )
    mode = getattr(args, "mode", "inventory")
    if mode == "inventory":
        years_arg = getattr(args, "years", None)
        if years_arg:
            years = tuple(int(value) for value in years_arg.split(",") if value.strip())
        else:
            years = tuple(
                int(value) for value in acquisition_cfg.get("years", range(2016, 2026))
            )
        result = build_inventory(
            splits,
            expected_years=years,
            legacy_manifest=acquisition_cfg.get(
                "legacy_manifest", "data/operational-fixes/acquisition_manifest.json"
            ),
        )
        manifest_path, sidecar_path = write_manifest(result, manifest)
        scope = result["scope"]
        print(f"operational_acquisition_manifest: {manifest_path}")
        print(f"  sidecar:                 {sidecar_path}")
        print(f"  years:                   {scope['years']}")
        print(f"  project_basins:          {scope['project_basins']}")
        print(f"  storms:                  {scope['storm_count']}")
        print(f"  agency_identifier_storms:{scope['agency_identifier_storm_count']}")
        print(f"  authority_counts:        {scope['authority_counts']}")
        print(f"  status_counts:           {scope['status_counts']}")
        return 0
    if mode == "download":
        stats = download_sources(manifest, limit=int(getattr(args, "limit", 0)))
        loaded = load_manifest(manifest)
        print(f"operational_acquisition_manifest: {confine(manifest, must_exist=True)}")
        print(f"  downloaded_this_run:     {stats.get('downloaded', 0)}")
        print(f"  not_found_at_source:     {stats.get('not_found', 0)}")
        print(f"  failed_this_run:         {stats.get('failed', 0)}")
        print(f"  remaining_public_nhc:    {stats.get('remaining_nhc', 0)}")
        print(f"  total_sources:           {len(loaded['sources'])}")
        return 0 if stats.get("failed", 0) == 0 else 1
    raise SystemExit(f"unknown operational acquisition mode: {mode}")


def _index_operational_fixes(args: argparse.Namespace, argv: list[str] | None) -> int:
    """Build the fail-closed dataset-wide NHC CARQ index."""
    from .fixes.operational_index import (
        build_nhc_operational_fix_index,
        write_nhc_operational_fix_index,
    )

    configure_logging()
    meta = new_run(
        "index-operational-fixes",
        list(argv or []),
        seed=getattr(args, "seed", 20260804),
    )
    write_run_metadata(meta, subdir="operational-fixes")
    cfg = _load_yaml(
        confine(Path(getattr(args, "config", "configs/default.yaml")), must_exist=True)
    )
    acquisition_cfg = cfg.get("operational_acquisition", {})
    index_cfg = cfg.get("operational_fix_index", {})
    manifest = getattr(args, "acquisition_manifest", None) or index_cfg.get(
        "acquisition_manifest",
        acquisition_cfg.get(
            "manifest", "data/operational-fixes/dataset_acquisition_manifest.json"
        ),
    )
    output = getattr(args, "output", None) or index_cfg.get(
        "output", "outputs/operational-fixes/nhc-index"
    )
    result = build_nhc_operational_fix_index(manifest)
    paths = write_nhc_operational_fix_index(result, output)
    totals = result.audit["totals"]
    coverage = result.audit["source_coverage"]
    print(f"nhc_operational_fix_index: {paths['audit'].parent}")
    print(f"  downloaded_nhc_sources: {coverage['downloaded_nhc_sources']}")
    print(f"  explicit_gaps:           {coverage['explicit_gap_storm_ids']}")
    print(f"  carq_tau0_fixes:         {totals['carq_tau0_fixes']}")
    print(f"  duplicate_rows_removed:  {totals['duplicate_carq_tau0_rows_removed']}")
    print(f"  audit:                   {paths['audit'].name}")
    return 0


def _prepare_operational_fix_replay(args: argparse.Namespace, argv: list[str] | None) -> int:
    """Prepare indexed NHC fixes for replay while retaining their unverified status."""
    from .fixes.operational_replay import (
        OperationalReplayError,
        prepare_operational_fix_replay,
        write_operational_fix_replay_preparation,
    )

    configure_logging()
    meta = new_run(
        "prepare-operational-fix-replay",
        list(argv or []),
        seed=getattr(args, "seed", 20260804),
    )
    meta_path = write_run_metadata(meta, subdir="operational-fixes")
    run_dir = meta_path.parent
    cfg = _load_yaml(
        confine(Path(getattr(args, "config", "configs/default.yaml")), must_exist=True)
    )
    replay_cfg = cfg.get("operational_fix_replay", {})
    index = getattr(args, "index", None) or replay_cfg.get(
        "index", "outputs/operational-fixes/nhc-index-v2"
    )
    splits = getattr(args, "splits", None) or replay_cfg.get("splits_dir")
    if not splits:
        raise SystemExit(
            "no completed splits artifact: pass --splits or set "
            "operational_fix_replay.splits_dir in config"
        )
    destination = getattr(args, "output", None) or replay_cfg.get("output")
    if not destination:
        destination = run_dir / "replay-preparation"
    try:
        result = prepare_operational_fix_replay(index, splits)
        paths = write_operational_fix_replay_preparation(result, destination)
    except OperationalReplayError:
        raise
    totals = result.audit["totals"]
    print(f"operational_fix_replay_preparation: {paths['audit'].parent}")
    print(f"  indexed_fixes:            {totals['indexed_fixes']}")
    print(f"  indexed_storms:           {totals['indexed_storms']}")
    print(f"  split_matched_fixes:      {totals['split_matched_fixes']}")
    print(f"  unverified_availability:  {totals['unverified_availability']}")
    print(f"  causal_events_emitted:    {totals['causal_events_emitted']}")
    print(f"  events:                   {paths['events'].name}")
    print(f"  audit:                    {paths['audit'].name}")
    return 0 if result.audit["all_invariants_hold"] else 1


def _promote_operational_fixes(args: argparse.Namespace, argv: list[str] | None) -> int:
    """Join independent availability evidence without fabricating missing evidence."""
    from .fixes.operational_availability import (
        promote_operational_fixes,
        write_operational_fix_promotion,
    )

    configure_logging()
    meta = new_run(
        "promote-operational-fixes",
        list(argv or []),
        seed=getattr(args, "seed", 20260804),
    )
    meta_path = write_run_metadata(meta, subdir="operational-fixes")
    run_dir = meta_path.parent
    cfg = _load_yaml(
        confine(Path(getattr(args, "config", "configs/default.yaml")), must_exist=True)
    )
    promotion_cfg = cfg.get("operational_fix_promotion", {})
    replay = getattr(args, "replay", None) or promotion_cfg.get("replay_preparation")
    if not replay:
        raise SystemExit(
            "no replay-preparation artifact: pass --replay or set "
            "operational_fix_promotion.replay_preparation in config"
        )
    evidence = getattr(args, "evidence", None) or promotion_cfg.get("availability_evidence")
    destination = getattr(args, "output", None) or promotion_cfg.get("output")
    if not destination:
        destination = run_dir / "promotion"
    result = promote_operational_fixes(replay, evidence)
    paths = write_operational_fix_promotion(result, destination)
    totals = result.audit["totals"]
    print(f"operational_fix_promotion: {paths['audit'].parent}")
    print(f"  replay_events:             {totals['replay_events']}")
    print(f"  evidence_records:          {totals['evidence_records']}")
    print(f"  promoted_events:           {totals['promoted_events']}")
    print(f"  unverified_events:         {totals['unverified_events']}")
    print(f"  events:                    {paths['events'].name}")
    print(f"  audit:                     {paths['audit'].name}")
    return 0 if result.audit["all_invariants_hold"] else 1


def _build_operational_fix_causal_feed(
    args: argparse.Namespace, argv: list[str] | None
) -> int:
    """Adapt only validated promoted fixes into causal episode snapshots."""
    from datetime import datetime

    from .fixes.operational_causal_adapter import (
        build_operational_fix_causal_adapter,
        write_operational_fix_causal_adapter,
    )

    configure_logging()
    meta = new_run(
        "build-operational-fix-causal-feed",
        list(argv or []),
        seed=getattr(args, "seed", 20260804),
    )
    meta_path = write_run_metadata(meta, subdir="operational-fixes")
    run_dir = meta_path.parent
    cfg = _load_yaml(
        confine(Path(getattr(args, "config", "configs/default.yaml")), must_exist=True)
    )
    adapter_cfg = cfg.get("operational_fix_causal_adapter", {})
    promotion = getattr(args, "promotion", None) or adapter_cfg.get("promotion")
    if not promotion:
        raise SystemExit(
            "no promotion artifact: pass --promotion or set "
            "operational_fix_causal_adapter.promotion in config"
        )
    anchor_artifact = getattr(args, "anchor_artifact", None) or adapter_cfg.get(
        "anchor_artifact"
    )
    destination = getattr(args, "output", None) or adapter_cfg.get("output")
    if not destination:
        destination = run_dir / "causal-feed"
    storm_id = getattr(args, "storm_id", None) or adapter_cfg.get("storm_id")
    anchor_id = getattr(args, "anchor_id", None) or adapter_cfg.get("anchor_id")
    issue_value = getattr(args, "issue_time", None) or adapter_cfg.get("issue_time")
    issue_time = datetime.fromisoformat(issue_value) if issue_value else None
    checkpoint_value = getattr(args, "checkpoints", None)
    if checkpoint_value:
        checkpoint_hours = tuple(int(value) for value in checkpoint_value.split(","))
    else:
        checkpoint_hours = tuple(adapter_cfg.get("checkpoint_hours", [0, 3, 6, 12, 24]))
    result = build_operational_fix_causal_adapter(
        promotion,
        anchor_artifact=anchor_artifact,
        storm_id=storm_id,
        anchor_id=anchor_id,
        issue_time=issue_time,
        checkpoint_hours=checkpoint_hours,
    )
    paths = write_operational_fix_causal_adapter(result, destination)
    totals = result.audit["totals"]
    print(f"operational_fix_causal_feed: {paths['audit'].parent}")
    print(f"  promoted_events:           {totals['promoted_events']}")
    print(f"  causal_observations:       {totals['causal_observations']}")
    print(f"  causal_snapshots:          {totals['causal_snapshots']}")
    print(f"  observations:              {paths['observations'].name}")
    print(f"  snapshots:                 {paths['snapshots'].name}")
    print(f"  audit:                     {paths['audit'].name}")
    return 0 if result.audit["all_invariants_hold"] else 1


def _generate_hindcasts(args: argparse.Namespace, argv: list[str] | None) -> int:
    """Prepare or execute the single pinned AIFS-Single 2023 pilot."""
    from .forecast.aifs_pilot import (
        AIFSPilotError,
        execute_aifs_pilot,
        prepare_aifs_pilot,
        write_pilot_preflight,
        write_pilot_provenance,
    )

    configure_logging()
    meta = new_run(
        "generate-hindcasts",
        list(argv or []),
        seed=getattr(args, "seed", 20260804),
    )
    meta_path = write_run_metadata(meta, subdir="aifs-pilots")
    config_path = getattr(args, "config", "configs/aifs_single_2023_pilot.yaml")
    try:
        preparation = prepare_aifs_pilot(config_path)
        preflight = write_pilot_preflight(preparation, meta_path.parent / "preflight.json")
        print(f"aifs_pilot_preflight: {preflight}")
        print(f"  checkpoint_sha256: {preparation.checkpoint_sha256}")
        print(f"  initialization:    {preparation.initialization_time.isoformat()}")
        print("  anchor_publishable: false (track extraction is pending)")
        if not getattr(args, "execute", False):
            print("  execution:          not requested")
            return 0
        output = execute_aifs_pilot(config_path)
    except AIFSPilotError as exc:
        raise SystemExit(str(exc)) from exc
    provenance = write_pilot_provenance(
        preparation, output, meta_path.parent / "provenance.json"
    )
    print(f"aifs_raw_forecast: {output}")
    print(f"aifs_pilot_provenance: {provenance}")
    print("  anchor_publishable: false (track extraction is pending)")
    return 0


def _track_aifs(args: argparse.Namespace, argv: list[str] | None) -> int:
    """Run and provenance-bind the real AIFS-only TempestExtremes pilot."""
    from datetime import timedelta

    from netCDF4 import Dataset

    from .data.anchors import (
        AIFSAnchorContext,
        AIFSTrackPoint,
        load_aifs_anchor_context,
        write_aifs_anchor_context,
    )
    from .forecast.tempest_tracker import (
        REQUIRED_FORECAST_FIELDS,
        TEMPEST_RELEASE,
        TEMPEST_SOURCE_REVISION,
        TEMPEST_SOURCE_URI,
        build_connectivity,
        executable_probe,
        forecast_times,
        run_tempest_tracker,
        select_aifs_track,
        sha256_file,
        write_json_artifact,
    )

    configure_logging()
    meta = new_run("track-aifs", list(argv or []), seed=getattr(args, "seed", 20260804))
    meta_path = write_run_metadata(meta, subdir="aifs-pilots")
    run_dir = meta_path.parent
    config_path = confine(
        Path(getattr(args, "config", "configs/aifs_tempest_tracker_2023.yaml")),
        must_exist=True,
    )
    config = _load_yaml(config_path)
    forecast_config = config.get("forecast", {})
    tracker_config = config.get("tempest_extremes", {})
    grid_config = config.get("grid", {})
    detect_config = config.get("detect", {})
    stitch_config = config.get("stitch", {})
    forecast = confine(forecast_config.get("path"), must_exist=True)
    expected_forecast_sha256 = forecast_config.get("sha256")
    actual_forecast_sha256 = sha256_file(forecast)
    if actual_forecast_sha256 != expected_forecast_sha256:
        raise SystemExit(
            "the real AIFS forecast hash does not match the pinned tracker config"
        )
    required_fields = tuple(forecast_config.get("required_fields", REQUIRED_FORECAST_FIELDS))
    with Dataset(forecast, "r") as dataset:
        missing_fields = sorted(set(required_fields) - set(dataset.variables))
        if missing_fields:
            raise SystemExit(f"the real AIFS forecast is missing fields: {missing_fields}")

    build_provenance = confine(
        "runtime/tempestextremes-v2.4.2-arm64/build-provenance.json", must_exist=True
    )
    connectivity, grid = build_connectivity(
        forecast,
        run_dir / "aifs_grid_connectivity.txt",
        latitude_name=grid_config.get("latitude", "latitude"),
        longitude_name=grid_config.get("longitude", "longitude"),
    )
    tracker_output = run_tempest_tracker(
        forecast_path=forecast,
        output_dir=run_dir / "tempest-extremes",
        connectivity_path=connectivity,
        detect_executable=confine(tracker_config["detect_executable"], must_exist=True),
        stitch_executable=confine(tracker_config["stitch_executable"], must_exist=True),
        detect_options=detect_config,
        stitch_options=stitch_config,
    )
    times = forecast_times(forecast)
    issue_time = times[0]
    track_id, selected_track = select_aifs_track(
        tracker_output["points"], issue_time=issue_time, minimum_duration=timedelta(hours=12)
    )
    if any(point.valid_time not in times for point in selected_track):
        raise SystemExit("selected TempestExtremes track contains a time outside the forecast")

    detect_output = tracker_output["detect_output"]
    stitch_output = tracker_output["stitch_output"]
    tracker_summary = {
        "release": TEMPEST_RELEASE,
        "source_uri": tracker_config.get("source_uri", TEMPEST_SOURCE_URI),
        "source_revision": tracker_config.get("source_revision", TEMPEST_SOURCE_REVISION),
        "source_archive_sha256": tracker_config.get("source_archive_sha256"),
        "build_provenance_uri": build_provenance.relative_to(workspace_root()).as_posix(),
        "build_provenance_sha256": sha256_file(build_provenance),
        "connectivity_uri": connectivity.relative_to(workspace_root()).as_posix(),
        "connectivity_sha256": sha256_file(connectivity),
        "connectivity_grid_points": grid.size,
        "connectivity_rows": len(grid.row_starts),
        "detect_output_uri": detect_output.relative_to(workspace_root()).as_posix(),
        "detect_output_sha256": sha256_file(detect_output),
        "stitch_output_uri": stitch_output.relative_to(workspace_root()).as_posix(),
        "stitch_output_sha256": sha256_file(stitch_output),
        "detect_executable": executable_probe(
            confine(tracker_config["detect_executable"], must_exist=True)
        ),
        "stitch_executable": executable_probe(
            confine(tracker_config["stitch_executable"], must_exist=True)
        ),
        "detect_command": list(tracker_output["detect_command"]),
        "stitch_command": list(tracker_output["stitch_command"]),
        "total_stitched_points": len(tracker_output["points"]),
        "stitched_track_count": len({point.track_id for point in tracker_output["points"]}),
        "selected_track_id": track_id,
        "selected_track_points": len(selected_track),
        "selected_track_start": selected_track[0].valid_time.isoformat(),
        "selected_track_end": selected_track[-1].valid_time.isoformat(),
        "selection_rule": (
            "AIFS-only longest eligible TempestExtremes track starting at issue time; "
            "no best-track, IBTrACS, operational fix, or target values"
        ),
        "fields_used": [
            "latitude",
            "longitude",
            "time",
            "msl",
            "u_850",
            "v_850",
            "z_850",
            "z_300",
            "z_500",
        ],
        "tcbench_conventions": {
            "mslp_closed_contour_pa": 200.0,
            "mslp_closed_contour_distance_degrees": 6.5,
            "warm_core_expression": "_DIFF(z_300,z_500)",
            "warm_core_delta_m2_s2": -58.8,
            "warm_core_distance_degrees": 5.5,
            "warm_core_minmax_distance_degrees": 1.0,
            "merge_distance_degrees": 6.0,
            "stitch_range_degrees": 8.0,
            "minimum_track_duration": "12h",
            "wind_threshold_m_s": 10.0,
            "latitude_bounds_degrees": [-50.0, 50.0],
            "short_pilot_threshold_count": 1,
        },
    }

    source_uri = forecast.relative_to(workspace_root()).as_posix()
    safe_track_id = track_id.replace("/", "_").replace(" ", "_")
    anchor_id = f"aifs-{issue_time:%Y%m%dT%H%M%SZ}-{safe_track_id}"
    storm_id = f"aifs-tempest-track-{safe_track_id}"
    anchor_context = AIFSAnchorContext(
        anchor_id=anchor_id,
        storm_id=storm_id,
        initialization_time=issue_time,
        issue_time=issue_time,
        model_version="aifs-single-1.0",
        source_uri=source_uri,
        source_sha256=actual_forecast_sha256,
        track_points=tuple(
            AIFSTrackPoint(
                point_id=f"{safe_track_id}-{index:03d}",
                valid_time=point.valid_time,
                available_at=issue_time,
                lat=point.lat,
                lon=((point.lon + 180.0) % 360.0) - 180.0,
            )
            for index, point in enumerate(selected_track)
        ),
        provenance={
            "data_boundary": "retrospective_era5_hindcast",
            "operational_availability_claim": False,
            "operational_availability_verified": False,
            "best_track_used": False,
            "ibtracs_used": False,
            "target_fields_used": False,
            "tracker": tracker_summary,
        },
    )
    anchor_artifact = write_aifs_anchor_context(anchor_context, run_dir / "anchor")
    reloaded_anchor = load_aifs_anchor_context(anchor_artifact)
    if reloaded_anchor != anchor_context:
        raise SystemExit("published AIFS anchor did not survive adversarial reload")

    causal_paths = None
    causal_config = config.get("causal_episode", {})
    promotion = causal_config.get("promotion")
    if promotion:
        from .fixes.operational_causal_adapter import (
            build_operational_fix_causal_adapter,
            write_operational_fix_causal_adapter,
        )

        promotion_path = confine(promotion, must_exist=True)
        episode = build_operational_fix_causal_adapter(
            promotion_path,
            anchor_artifact=anchor_artifact,
            storm_id=storm_id,
            anchor_id=anchor_id,
            issue_time=issue_time,
            checkpoint_hours=tuple(causal_config.get("checkpoints", [0, 3, 6, 12, 24])),
        )
        if not episode.audit["all_invariants_hold"]:
            raise SystemExit("causal episode invariants did not hold")
        causal_paths = write_operational_fix_causal_adapter(episode, run_dir / "causal-feed")

    provenance = {
        "product": "aifs_tcint.aifs_tempest_tracker",
        "schema": "aifs_tcint.aifs_tempest_tracker.v1",
        "status": "validated",
        "config_uri": config_path.relative_to(workspace_root()).as_posix(),
        "config_sha256": sha256_file(config_path),
        "forecast": {
            "uri": source_uri,
            "bytes": forecast.stat().st_size,
            "sha256": actual_forecast_sha256,
            "time_steps": len(times),
            "times": [value.isoformat() for value in times],
            "required_fields": list(required_fields),
        },
        "tempest_extremes": tracker_summary,
        "anchor": {
            "publishable": True,
            "artifact_uri": anchor_artifact.relative_to(workspace_root()).as_posix(),
            "artifact_sha256": sha256_file(anchor_artifact),
            "anchor_id": anchor_id,
            "storm_id": storm_id,
            "issue_time": issue_time.isoformat(),
        },
        "causal_episode": (
            {
                "status": "validated",
                "audit_uri": causal_paths["audit"].relative_to(workspace_root()).as_posix(),
                "snapshots_uri": causal_paths["snapshots"]
                .relative_to(workspace_root())
                .as_posix(),
                "observations_uri": causal_paths["observations"]
                .relative_to(workspace_root())
                .as_posix(),
            }
            if causal_paths is not None
            else {"status": "not_requested"}
        ),
        "causal_guards": {
            "operational_availability_claim": False,
            "best_track_used": False,
            "ibtracs_used": False,
            "target_fields_used": False,
        },
    }
    provenance_path = write_json_artifact(run_dir / "tracker_provenance.json", provenance)
    print(f"aifs_tempest_tracker: {run_dir}")
    print(f"  detect_nodes:     {detect_output}")
    print(f"  stitch_nodes:     {stitch_output}")
    print(f"  selected_track:   {track_id} ({len(selected_track)} points)")
    print(f"  anchor_context:   {anchor_artifact}")
    if causal_paths is not None:
        print(f"  causal_feed:      {causal_paths['audit'].parent}")
    print(f"  provenance:       {provenance_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(prog="aifs-tcint")
    parser.add_argument(
        "--version", action="store_true", help="print package version and exit"
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("version", help="print package version")
    sub.add_parser("paths", help="print resolved workspace and data paths")

    for name, desc in COMMANDS.items():
        p = sub.add_parser(name, help=desc)
        p.add_argument("--seed", type=int, default=20260804, help="RNG seed")
        if name == "build-manifest":
            p.add_argument("--config", default="configs/default.yaml", help="config YAML path")
            p.add_argument("--data-root", default=None, help="override manifest.data_root")
            p.add_argument(
                "--modalities",
                default=None,
                help="comma-separated modalities (default: geo,pmw,sar)",
            )
            p.add_argument(
                "--inspections",
                default=None,
                help="optional path to a completed inspections.json artifact (sibling "
                "audit.json required as the completion marker); when set, matched "
                "records are enriched with content-derived channels/product/"
                "product_created/grid fields and quality/mask field names are recorded "
                "in provenance only (default: no enrichment)",
            )
            p.add_argument(
                "--include-derived-exclusions",
                action="store_true",
                help="record files in explicitly excluded derived-product trees (for "
                "full-tree source reconciliation; never creates model observations)",
            )
        if name == "build-aifs-cycle-inventory":
            p.add_argument(
                "--splits",
                default="outputs/splits/20260808T165232Z/splits.csv",
                help="complete-storm split CSV for the selected season/fold/role scope",
            )
            p.add_argument("--season", type=int, default=2023)
            p.add_argument("--fold", default="2023", choices=("2023", "2024", "2025"))
            p.add_argument("--role", default="test", choices=("fit", "calibration", "test"))
            p.add_argument(
                "--raw-nhc-root",
                default="data/operational-fixes/raw/nhc/2023",
                help="local authoritative NHC A-deck source directory",
            )
            p.add_argument(
                "--output",
                default="outputs/aifs-bulk/2023-cycle-inventory",
                help="new immutable inventory artifact directory",
            )
        if name == "preflight-aifs-bulk":
            p.add_argument(
                "--inventory",
                default="outputs/aifs-bulk/2023-cycle-inventory/inventory.json",
            )
            p.add_argument("--output", default="outputs/aifs-bulk/2023-real")
            p.add_argument("--stop-at", required=True, help="aware UTC ISO-8601 stop time")
            p.add_argument("--reserve-seconds", type=int, default=900)
            p.add_argument("--safety-factor", type=float, default=1.25)
        if name == "run-aifs-bulk":
            p.add_argument(
                "--inventory",
                default="outputs/aifs-bulk/2023-cycle-inventory/inventory.json",
            )
            p.add_argument("--output", default="outputs/aifs-bulk/2023-real")
            p.add_argument("--stop-at", required=True, help="aware UTC ISO-8601 stop time")
            p.add_argument("--max-cycles", type=_nonnegative_int, default=0)
            p.add_argument("--retry-failed", action="store_true")
            p.add_argument(
                "--prefetch", action="store_true",
                help="prepare up to two cycle inputs concurrently per GPU shard",
            )
            p.add_argument(
                "--retry-transient-cds",
                action="store_true",
                help=(
                    "retry one preserved CDS job failure once; scientific failures "
                    "stay terminal"
                ),
            )
            p.add_argument(
                "--retry-transient-gpu",
                action="store_true",
                help=(
                    "retry one preserved CUDA placement failure once; scientific "
                    "failures stay terminal"
                ),
            )
            p.add_argument("--reserve-seconds", type=int, default=900)
            p.add_argument("--safety-factor", type=float, default=1.25)
            p.add_argument(
                "--worker-count", type=_positive_int, default=1,
                help="disjoint workers within a stopped logical shard",
            )
            p.add_argument("--worker-index", type=_nonnegative_int, default=0)
            p.add_argument(
                "--shard-count",
                type=_positive_int,
                default=1,
                help="number of deterministic parallel bulk shards",
            )
            p.add_argument(
                "--shard-index",
                type=_nonnegative_int,
                default=0,
                help="zero-based index of this bulk shard",
            )
        if name == "audit-aifs-forecasts":
            p.add_argument("--inventory", required=True)
            p.add_argument("--bulk-output", required=True)
            p.add_argument("--output", required=True)
        if name == "extract-aifs-patch":
            p.add_argument("--result", required=True, help="validated bulk result.json")
            p.add_argument("--storm-id", required=True, help="canonical storm ID")
            p.add_argument("--config", default="configs/default.yaml")
            p.add_argument("--output", required=True, help="new immutable artifact directory")
        if name == "build-aifs-patch-worklist":
            p.add_argument("--bulk-output", default="outputs/aifs-bulk/2023-real")
            p.add_argument("--config", default="configs/default.yaml")
            p.add_argument(
                "--split-protocol",
                help="optional fixed multiyear storm-role protocol",
            )
            p.add_argument(
                "--output",
                default="outputs/aifs-bulk/2023-patch-worklist.json",
                help="new immutable worklist JSON",
            )
        if name == "build-omitted-2023-inventory":
            p.add_argument(
                "--worklist",
                default="outputs/aifs-bulk/2023-patch-worklist-v3.json",
            )
            p.add_argument(
                "--output",
                default="outputs/expansion/2023-omitted-cyclones-v1/inventory.json",
                help="new immutable omitted-task inventory JSON",
            )
        if name == "recover-omitted-2023-tracks":
            p.add_argument(
                "--inventory",
                default="outputs/expansion/2023-omitted-cyclones-v1/inventory.json",
            )
            p.add_argument(
                "--output",
                default="outputs/expansion/2023-omitted-cyclones-v1/recovery-v1",
            )
            p.add_argument(
                "--summary",
                default=(
                    "outputs/expansion/2023-omitted-cyclones-v1/"
                    "recovery-v1-summary.json"
                ),
                help="new immutable recovery summary JSON",
            )
            p.add_argument("--max-tasks", type=_nonnegative_int, default=0)
        if name == "build-omitted-2023-patches":
            p.add_argument(
                "--recovery-summary",
                default=(
                    "outputs/expansion/2023-omitted-cyclones-v1/"
                    "recovery-v1-summary.json"
                ),
            )
            p.add_argument("--config", default="configs/default.yaml")
            p.add_argument(
                "--output",
                default="outputs/expansion/2023-omitted-cyclones-v1/patches-v1",
            )
            p.add_argument(
                "--summary",
                default=(
                    "outputs/expansion/2023-omitted-cyclones-v1/"
                    "patches-v1-summary.json"
                ),
                help="new immutable recovered-patch summary JSON",
            )
        if name == "build-unified-2023-worklist":
            p.add_argument(
                "--worklist",
                default="outputs/aifs-bulk/2023-patch-worklist-v3.json",
            )
            p.add_argument(
                "--patch-summary",
                default=(
                    "outputs/expansion/2023-omitted-cyclones-v1/"
                    "patches-v1-summary.json"
                ),
            )
            p.add_argument(
                "--output",
                default=(
                    "outputs/expansion/2023-omitted-cyclones-v1/"
                    "unified-worklist-v1.json"
                ),
                help="new immutable unified 2023 worklist JSON",
            )
        if name == "build-2023-folds":
            p.add_argument(
                "--worklist", default="outputs/aifs-bulk/2023-patch-worklist-v3.json"
            )
            p.add_argument("--splits", default="outputs/splits/20260808T165232Z/splits.csv")
            p.add_argument(
                "--targets",
                default="outputs/targets/20260808T194138506339Z/targets.csv",
            )
            p.add_argument("--output", default="outputs/splits/2023-out-of-fold-v2")
        if name == "build-multiyear-splits":
            p.add_argument(
                "--inventory-root",
                default="outputs/aifs-bulk",
                help="directory containing YEAR-cycle-inventory artifacts",
            )
            p.add_argument(
                "--output",
                default="outputs/splits/2016-2025-fixed-v1",
                help="new immutable multiyear split directory",
            )
        if name == "run-aifs-patches":
            p.add_argument(
                "--worklist", default="outputs/aifs-bulk/2023-patch-worklist-v3.json"
            )
            p.add_argument("--output", default="outputs/aifs-patches/2023-v2")
            p.add_argument(
                "--existing-output",
                action="append",
                default=[],
                help="verified immutable patch root to reuse; repeat as needed",
            )
            p.add_argument("--max-tasks", type=_nonnegative_int, default=0)
            p.add_argument("--shard-count", type=_positive_int, default=1)
            p.add_argument("--shard-index", type=_nonnegative_int, default=0)
        if name == "build-baseline-dataset":
            p.add_argument("--patches", default="outputs/aifs-patches/2023-v2")
            p.add_argument(
                "--additional-patches",
                action="append",
                default=[],
                help="additional separately versioned patch root; repeat as needed",
            )
            p.add_argument(
                "--folds", default="outputs/splits/2023-out-of-fold-v2/protocol.json"
            )
            p.add_argument(
                "--temporal-role",
                action="append",
                choices=("fit", "calibration", "test"),
                help=(
                    "multiyear role to include; repeat as needed (default: fit only)"
                ),
            )
            p.add_argument(
                "--model-freeze",
                help="immutable model-selection evidence required for test-only samples",
            )
            p.add_argument(
                "--targets",
                default="outputs/targets/20260808T194138506339Z/targets.csv",
            )
            p.add_argument("--output", default="outputs/baseline-datasets/2023-v2")
        if name == "train-baseline":
            p.add_argument("--dataset", default="outputs/baseline-datasets/2023-v2")
            p.add_argument(
                "--folds", default="outputs/splits/2023-out-of-fold-v2/protocol.json"
            )
            p.add_argument("--output", default="outputs/baseline-models/2023-oof-v3")
            p.add_argument("--cnn-epochs", type=_positive_int, default=30)
        if name == "freeze-temporal-models":
            p.set_defaults(seed=42)
            p.add_argument("--folds", required=True)
            p.add_argument("--dataset", required=True)
            p.add_argument("--baseline-model", required=True)
            p.add_argument("--episodes", required=True)
            p.add_argument("--fix-model", required=True)
            p.add_argument("--full-model", required=True)
            p.add_argument("--output", required=True)
            p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        if name == "predict-frozen-baseline":
            p.set_defaults(seed=42)
            p.add_argument("--dataset", required=True)
            p.add_argument("--model-freeze", required=True)
            p.add_argument("--output", required=True)
        if name == "evaluate-baseline":
            p.add_argument(
                "--predictions",
                default="outputs/baseline-models/2023-oof-v3/predictions.csv",
            )
            p.add_argument(
                "--folds", default="outputs/splits/2023-out-of-fold-v2/protocol.json"
            )
            p.add_argument("--output", default="outputs/baseline-evaluation/2023-oof-v1")
        if name == "build-satellite-events":
            p.add_argument(
                "--manifest",
                default="outputs/manifests/20260808T223323246224Z/observations.csv",
            )
            p.add_argument(
                "--inspections",
                default="outputs/inspections/20260808T212237651268Z/inspections.json",
            )
            p.add_argument(
                "--folds", default="outputs/splits/2023-out-of-fold-v2/protocol.json"
            )
            p.add_argument("--output", default="outputs/satellite-events/2023-v1")
        if name == "build-replay-schedule":
            p.add_argument("--events", default="outputs/satellite-events/2023-v1/events.json")
            p.add_argument(
                "--samples", default="outputs/baseline-datasets/2023-v2/samples.csv"
            )
            p.add_argument("--fix-events", default="outputs/fix-events/2023-v2/events.json")
            p.add_argument("--scenario-name", default="acquisition-time")
            p.add_argument(
                "--mode",
                choices=("acquisition_time", "pseudo_operational"),
                default="acquisition_time",
            )
            p.add_argument("--pmw-sar-delay-hours", type=float, default=0.0)
            p.add_argument("--output", default="outputs/replay-schedules/2023-acquisition-v5")
        if name == "build-fix-events":
            p.add_argument(
                "--samples", default="outputs/baseline-datasets/2023-v2/samples.csv"
            )
            p.add_argument("--deck-root", default="data/operational-fixes/raw/nhc/2023")
            p.add_argument("--output", default="outputs/fix-events/2023-v2")
        if name == "build-event-centers":
            p.add_argument("--events", default="outputs/satellite-events/2023-v1/events.json")
            p.add_argument(
                "--schedule",
                default="outputs/replay-schedules/2023-acquisition-v2/schedule.json",
            )
            p.add_argument("--deck-root", default="data/operational-fixes/raw/nhc/2023")
            p.add_argument("--output", default="outputs/event-centers/2023-acquisition-v1")
        if name == "build-satellite-crop-worklist":
            p.add_argument("--events", default="outputs/satellite-events/2023-v1/events.json")
            p.add_argument(
                "--centers",
                default="outputs/event-centers/2023-acquisition-v1/centers.json",
            )
            p.add_argument("--output", default="outputs/satellite-crops/2023-worklist-v1.json")
        if name == "run-satellite-crops":
            p.add_argument(
                "--worklist", default="outputs/satellite-crops/2023-worklist-v1.json"
            )
            p.add_argument("--events", default="outputs/satellite-events/2023-v1/events.json")
            p.add_argument(
                "--centers",
                default="outputs/event-centers/2023-acquisition-v1/centers.json",
            )
            p.add_argument("--output", default="outputs/satellite-crops/2023-v1")
            p.add_argument("--existing-output", action="append", default=[])
            p.add_argument("--max-tasks", type=_nonnegative_int, default=0)
            p.add_argument("--shard-count", type=_positive_int, default=1)
            p.add_argument("--shard-index", type=_nonnegative_int, default=0)
            p.add_argument("--modality", choices=("geo", "pmw", "sar"), default=None)
        if name == "build-updater-episodes":
            p.add_argument("--baseline-dataset", default="outputs/baseline-datasets/2023-v2")
            p.add_argument("--baseline-models", default="outputs/baseline-models/2023-oof-v3")
            p.add_argument(
                "--folds", default="outputs/splits/2023-out-of-fold-v2/protocol.json"
            )
            p.add_argument(
                "--schedule",
                default="outputs/replay-schedules/2023-acquisition-v5/schedule.json",
            )
            p.add_argument(
                "--satellite-events",
                default="outputs/satellite-events/2023-v1/events.json",
            )
            p.add_argument("--fix-events", default="outputs/fix-events/2023-v2/events.json")
            p.add_argument(
                "--crop-worklist",
                default="outputs/satellite-crops/2023-worklist-v1.json",
            )
            p.add_argument("--crop-root", default="outputs/satellite-crops/2023-v1")
            p.add_argument("--additional-crop-root", action="append", default=[])
            p.add_argument("--output", default="outputs/updater-episodes/2023-v2")
        if name == "train-updater":
            p.add_argument("--episodes", default="outputs/updater-episodes/2023-v2")
            p.add_argument("--system", choices=("fix_only", "full"), default="full")
            p.add_argument("--epochs", type=_positive_int, default=8)
            p.add_argument("--steps-per-epoch", type=_positive_int, default=500)
            p.add_argument("--outer-fold", type=int, choices=range(5), default=None)
            p.add_argument("--output", default="outputs/updater-models/2023-full-v1")
            p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        if name == "replay":
            p.add_argument("--episodes", default="outputs/updater-episodes/2023-v2")
            p.add_argument("--fix-models", default="outputs/updater-models/2023-fix-only-v1")
            p.add_argument("--full-models", default="outputs/updater-models/2023-full-v1")
            p.add_argument("--output", default="outputs/updater-replay/2023-matched-v1")
            p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
            p.add_argument(
                "--full-modalities",
                nargs="+",
                choices=("fix", "geo", "pmw", "sar"),
                default=("fix", "geo", "pmw", "sar"),
                help="modalities exposed to the frozen full updater",
            )
        if name == "replay-frozen":
            p.set_defaults(seed=42)
            p.add_argument("--episodes", required=True)
            p.add_argument("--model-freeze", required=True)
            p.add_argument("--output", required=True)
            p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
        if name == "evaluate-frozen":
            p.set_defaults(seed=42)
            p.add_argument("--predictions", required=True)
            p.add_argument("--bootstrap-replicates", type=_positive_int, default=10_000)
            p.add_argument("--output", required=True)
        if name == "finalize-replay-provenance":
            p.add_argument("--episodes", default="outputs/updater-episodes/2023-v2")
            p.add_argument("--replay", default="outputs/updater-replay/2023-matched-v1")
            p.add_argument("--fix-models", default="outputs/updater-models/2023-fix-only-v1")
            p.add_argument("--full-models", default="outputs/updater-models/2023-full-v1")
            p.add_argument("--output", default="outputs/updater-replay/2023-provenance-v1")
        if name == "evaluate":
            p.add_argument(
                "--predictions",
                default="outputs/updater-replay/2023-matched-v1/predictions.csv",
            )
            p.add_argument("--bootstrap-replicates", type=_positive_int, default=10_000)
            p.add_argument("--output", default="outputs/updater-evaluation/2023-v2")
        if name == "evaluate-input-ablation":
            p.add_argument(
                "--reference",
                default="outputs/updater-replay/2023-matched-v1/predictions.csv",
            )
            p.add_argument(
                "--condition",
                action="append",
                required=True,
                help="input subset as a unique NAME=PREDICTIONS_PATH declaration",
            )
            p.add_argument("--bootstrap-replicates", type=_positive_int, default=10_000)
            p.add_argument(
                "--output",
                default="outputs/updater-evaluation/2023-input-ablation-summary-v1",
            )
        if name == "evaluate-latency":
            p.add_argument(
                "--reference",
                default="outputs/updater-replay/2023-matched-v1/predictions.csv",
            )
            p.add_argument(
                "--scenario",
                action="append",
                required=True,
                help="latency scenario as a unique NAME=PREDICTIONS_PATH declaration",
            )
            p.add_argument("--bootstrap-replicates", type=_positive_int, default=10_000)
            p.add_argument(
                "--output",
                default="outputs/updater-evaluation/2023-latency-summary-v1",
            )
        if name == "summarize-seeds":
            p.add_argument(
                "--evaluation",
                action="append",
                required=True,
                help="seed result as a unique SEED=DIAGNOSTICS_PATH declaration",
            )
            p.add_argument(
                "--output",
                default="outputs/updater-evaluation/2023-three-seed-v1",
            )
        if name == "replay-arrivals":
            p.add_argument("--episodes", default="outputs/updater-episodes/2023-v2")
            p.add_argument("--full-models", default="outputs/updater-models/2023-full-v1")
            p.add_argument(
                "--canonical-replay",
                default="outputs/updater-replay/2023-matched-v1",
            )
            p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
            p.add_argument(
                "--output", default="outputs/updater-replay/2023-arrival-counterfactual-v1"
            )
        if name == "evaluate-arrivals":
            p.add_argument(
                "--predictions",
                default=(
                    "outputs/updater-replay/2023-arrival-counterfactual-v1/predictions.csv"
                ),
            )
            p.add_argument("--bootstrap-replicates", type=_positive_int, default=10_000)
            p.add_argument("--output", default="outputs/updater-evaluation/2023-arrival-v1")
        if name == "build-scientific-audit":
            p.add_argument(
                "--seed-summary",
                default="outputs/updater-evaluation/2023-three-seed-v1/diagnostics.json",
            )
            p.add_argument(
                "--arrival-evaluation",
                default="outputs/updater-evaluation/2023-arrival-v2/diagnostics.json",
            )
            p.add_argument(
                "--input-ablation",
                default=(
                    "outputs/updater-evaluation/"
                    "2023-input-ablation-summary-v2/diagnostics.json"
                ),
            )
            p.add_argument(
                "--latency-evaluation",
                default=(
                    "outputs/updater-evaluation/"
                    "2023-latency-summary-v2/diagnostics.json"
                ),
            )
            p.add_argument("--output", default="outputs/scientific-audit/2023-v2")
        if name == "generate-hindcasts":
            p.set_defaults(config="configs/aifs_single_2023_pilot.yaml")
            p.add_argument("--config", default="configs/aifs_single_2023_pilot.yaml")
            p.add_argument(
                "--execute",
                action="store_true",
                help="run Anemoi after preflight validation; requires a GPU runtime",
            )
        if name == "track-aifs":
            p.add_argument("--config", default="configs/aifs_tempest_tracker_2023.yaml")

    # Tool commands for bounded inspection work.
    insp = sub.add_parser(
        "inspect-netcdf",
        help="Inspect a bounded list of NetCDF files and write content-metadata "
        "artifacts (Phase 1 tool).",
    )
    insp.add_argument("--seed", type=int, default=20260804, help="RNG seed")
    insp.add_argument("--config", default="configs/default.yaml", help="config YAML path")
    insp.add_argument("--data-root", default=None, help="override manifest.data_root")
    insp.add_argument(
        "--modality",
        default=None,
        choices=["geo", "pmw", "sar"],
        help="force a modality for all files (default: infer from path)",
    )
    insp.add_argument(
        "--all",
        action="store_true",
        help="discover and inspect every NetCDF under the declared non-toy product trees",
    )
    insp.add_argument(
        "--workers",
        type=int,
        default=1,
        help="process workers for inspection (full-tree runs; default: 1)",
    )
    insp.add_argument(
        "--batch-size",
        type=int,
        default=1000,
        help="files per resumable full-tree checkpoint batch (default: 1000)",
    )
    insp.add_argument(
        "--resume",
        default=None,
        help="resume an incomplete --all run directory from its batch checkpoints",
    )
    insp.add_argument(
        "files",
        nargs="*",
        help="list of NetCDF files to inspect (relative to workspace root)",
    )

    # Tool command: IBTrACS target-only index + RI-by-split audit (Phase 1g).
    tgt = sub.add_parser(
        "build-targets",
        help="Build the IBTrACS target-only index + RI-by-split audit (Phase 1g tool).",
    )
    tgt.add_argument("--seed", type=int, default=20260804, help="RNG seed")
    tgt.add_argument("--config", default="configs/default.yaml", help="config YAML path")
    tgt.add_argument(
        "--ibtracs",
        default=None,
        help="IBTrACS ALL list CSV path (default: targets.ibtracs_csv in config)",
    )
    tgt.add_argument(
        "--splits",
        default=None,
        help="complete-storm splits.csv path (default: targets.splits_csv in config)",
    )

    # Tool command: bounded modality-by-split coverage audit.
    audit = sub.add_parser(
        "audit-modality-splits",
        help="Audit GEO/PMW/SAR coverage by complete-storm fold and role.",
    )
    audit.add_argument("--seed", type=int, default=20260804, help="RNG seed")
    audit.add_argument("--config", default="configs/default.yaml", help="config YAML path")
    audit.add_argument(
        "--manifest",
        default=None,
        help="completed manifest artifact directory "
        "(default: modality_audit.manifest_dir in config)",
    )
    audit.add_argument(
        "--splits",
        default=None,
        help="completed splits artifact directory "
        "(default: modality_audit.splits_dir in config)",
    )

    temporal = sub.add_parser(
        "audit-temporal",
        help="Audit temporal provenance for an explicit small GEO/PMW/SAR sample.",
    )
    temporal.add_argument("--seed", type=int, default=20260804, help="RNG seed")
    temporal.add_argument("--config", default="configs/default.yaml", help="config YAML path")
    temporal.add_argument(
        "--data-root", default=None, help="override temporal_audit.data_root"
    )
    temporal.add_argument(
        "--sample-list",
        default=None,
        help="explicit sample-list JSON (default: temporal_audit.sample_list in config)",
    )

    bridge = sub.add_parser(
        "build-preprocessing-bridge",
        help="Join completed temporal observations to a rolling-origin fit fold.",
    )
    bridge.add_argument("--seed", type=int, default=20260804, help="RNG seed")
    bridge.add_argument("--config", default="configs/default.yaml", help="config YAML path")
    bridge.add_argument(
        "--splits",
        default=None,
        help="completed rolling-origin splits artifact directory",
    )
    bridge.add_argument(
        "--temporal",
        default=None,
        help="completed temporal-audit directory or verified_observations.json",
    )
    bridge.add_argument("--fold", default=None, help="rolling-origin fold, e.g. 2025")
    bridge.add_argument(
        "--role", default=None, help="fit role; only the exact role 'fit' is accepted"
    )
    bridge.add_argument(
        "--scenario", default=None, help="availability scenario name from config"
    )
    bridge.add_argument(
        "--feature-rows",
        default=None,
        help="optional explicit real numeric feature-row contract JSON",
    )

    acquire = sub.add_parser(
        "acquire-operational-fixes",
        help=(
            "Inventory the rolling-origin storm universe or resume official NHC "
            "A-deck downloads."
        ),
    )
    acquire.add_argument("--seed", type=int, default=20260804, help="RNG seed")
    acquire.add_argument("--config", default="configs/default.yaml", help="config YAML path")
    acquire.add_argument(
        "--mode", choices=["inventory", "download"], default="inventory", help="workflow stage"
    )
    acquire.add_argument("--splits", default=None, help="accepted rolling-origin splits.csv")
    acquire.add_argument("--manifest", default=None, help="dataset acquisition manifest path")
    acquire.add_argument(
        "--years", default=None, help="comma-separated seasons for inventory (default: config)"
    )
    acquire.add_argument(
        "--limit",
        type=int,
        default=0,
        help="maximum pending public NHC sources to download; 0 means all",
    )

    fixes = sub.add_parser(
        "ingest-operational-fixes",
        help="Ingest official ATCF A-deck tracker records and audit explicit timing.",
    )
    fixes.add_argument("--seed", type=int, default=20260804, help="RNG seed")
    fixes.add_argument("--config", default="configs/default.yaml", help="config YAML path")
    fixes.add_argument(
        "--acquisition-manifest",
        default=None,
        help="immutable raw-download acquisition manifest",
    )
    fixes.add_argument(
        "--temporal",
        default=None,
        help="completed temporal audit directory or verified_observations.json",
    )
    fixes.add_argument(
        "--techniques",
        default=None,
        help="comma-separated A-deck techniques to select (default: CARQ)",
    )
    index = sub.add_parser(
        "index-operational-fixes",
        help="Validate all acquired NHC A-decks and build a deterministic CARQ index.",
    )
    index.add_argument("--config", default="configs/default.yaml", help="config YAML path")
    index.add_argument(
        "--acquisition-manifest", default=None, help="dataset-wide acquisition manifest"
    )
    index.add_argument("--output", default=None, help="new output artifact directory")
    replay = sub.add_parser(
        "prepare-operational-fix-replay",
        help=(
            "Prepare the validated NHC operational-fix index for replay without "
            "claiming causal availability."
        ),
    )
    replay.add_argument("--seed", type=int, default=20260804, help="RNG seed")
    replay.add_argument("--config", default="configs/default.yaml", help="config YAML path")
    replay.add_argument("--index", default=None, help="validated NHC index artifact directory")
    replay.add_argument(
        "--splits", default=None, help="completed rolling-origin splits artifact"
    )
    replay.add_argument(
        "--output", default=None, help="new replay-preparation artifact directory"
    )
    promotion = sub.add_parser(
        "promote-operational-fixes",
        help=(
            "Bind strict independent issue/dissemination/receipt evidence to the "
            "unverified NHC replay feed"
        ),
    )
    promotion.add_argument("--seed", type=int, default=20260804, help="RNG seed")
    promotion.add_argument("--config", default="configs/default.yaml", help="config YAML path")
    promotion.add_argument(
        "--replay", default=None, help="replay-preparation artifact directory"
    )
    promotion.add_argument(
        "--evidence", default=None, help="strict independent availability evidence JSON"
    )
    promotion.add_argument("--output", default=None, help="new promotion artifact directory")
    adapter = sub.add_parser(
        "build-operational-fix-causal-feed",
        help="Adapt only validated promoted operational fixes into causal episodes",
    )
    adapter.add_argument("--seed", type=int, default=20260804, help="RNG seed")
    adapter.add_argument("--config", default="configs/default.yaml", help="config YAML path")
    adapter.add_argument("--promotion", default=None, help="validated promotion artifact")
    adapter.add_argument(
        "--anchor-artifact",
        default=None,
        help="source-verified AIFS anchor context artifact",
    )
    adapter.add_argument("--output", default=None, help="new causal-feed artifact directory")
    adapter.add_argument("--storm-id", default=None, help="explicit storm episode identity")
    adapter.add_argument("--anchor-id", default=None, help="explicit AIFS anchor identity")
    adapter.add_argument("--issue-time", default=None, help="aware ISO-8601 AIFS issue time")
    adapter.add_argument(
        "--checkpoints",
        default=None,
        help="comma-separated checkpoint hours (default: 0,3,6,12,24)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the command-line interface and return its exit status."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if getattr(args, "version", False):
        return _version(args)

    if args.command is None:
        parser.print_help()
        return 0

    if args.command in {"version", "paths"}:
        return {"version": _version, "paths": _paths}[args.command](args)

    if args.command == "build-manifest":
        return _build_manifest(args, argv)

    if args.command == "build-aifs-cycle-inventory":
        return _build_aifs_cycle_inventory(args)

    if args.command == "preflight-aifs-bulk":
        return _preflight_aifs_bulk(args)

    if args.command == "run-aifs-bulk":
        return _run_aifs_bulk(args)

    if args.command == "audit-aifs-forecasts":
        return _audit_aifs_forecasts(args)

    if args.command == "extract-aifs-patch":
        return _extract_aifs_patch(args)

    if args.command == "build-aifs-patch-worklist":
        return _build_aifs_patch_worklist(args)

    if args.command == "build-omitted-2023-inventory":
        return _build_omitted_2023_inventory(args)

    if args.command == "recover-omitted-2023-tracks":
        return _recover_omitted_2023_tracks(args)

    if args.command == "build-omitted-2023-patches":
        return _build_omitted_2023_patches(args)

    if args.command == "build-unified-2023-worklist":
        return _build_unified_2023_worklist(args)

    if args.command == "build-2023-folds":
        return _build_2023_folds(args)

    if args.command == "build-multiyear-splits":
        return _build_multiyear_splits(args)

    if args.command == "run-aifs-patches":
        return _run_aifs_patches(args)

    if args.command == "build-baseline-dataset":
        return _build_baseline_dataset(args)

    if args.command == "train-baseline":
        return _train_baseline(args)

    if args.command == "freeze-temporal-models":
        return _freeze_temporal_models(args)

    if args.command == "predict-frozen-baseline":
        return _predict_frozen_baseline(args)

    if args.command == "replay-frozen":
        return _replay_frozen_updater(args)

    if args.command == "evaluate-frozen":
        return _evaluate_frozen(args)

    if args.command == "evaluate-baseline":
        return _evaluate_baseline(args)

    if args.command == "build-satellite-events":
        return _build_satellite_events(args)

    if args.command == "build-replay-schedule":
        return _build_replay_schedule(args)

    if args.command == "build-fix-events":
        return _build_fix_events(args)

    if args.command == "build-event-centers":
        return _build_event_centers(args)

    if args.command == "build-satellite-crop-worklist":
        return _build_satellite_crop_worklist(args)

    if args.command == "run-satellite-crops":
        return _run_satellite_crops(args)

    if args.command == "build-updater-episodes":
        return _build_updater_episodes(args)

    if args.command == "train-updater":
        return _train_updater(args)

    if args.command == "replay":
        return _replay_updater(args)

    if args.command == "finalize-replay-provenance":
        return _finalize_replay_provenance(args)

    if args.command == "evaluate":
        return _evaluate_updater(args)

    if args.command == "evaluate-input-ablation":
        return _evaluate_input_ablation(args)

    if args.command == "evaluate-latency":
        return _evaluate_latency(args)

    if args.command == "summarize-seeds":
        return _summarize_seeds(args)

    if args.command == "replay-arrivals":
        return _replay_arrivals(args)

    if args.command == "evaluate-arrivals":
        return _evaluate_arrivals(args)

    if args.command == "build-scientific-audit":
        return _build_scientific_audit(args)

    if args.command == "inspect-netcdf":
        return _inspect_netcdf(args, argv)

    if args.command == "build-targets":
        return _build_targets(args, argv)

    if args.command == "audit-modality-splits":
        return _audit_modality_splits(args, argv)

    if args.command == "audit-temporal":
        return _audit_temporal(args, argv)

    if args.command == "build-preprocessing-bridge":
        return _build_preprocessing_bridge(args, argv)

    if args.command == "ingest-operational-fixes":
        return _ingest_operational_fixes(args, argv)

    if args.command == "acquire-operational-fixes":
        return _acquire_operational_fixes(args, argv)

    if args.command == "index-operational-fixes":
        return _index_operational_fixes(args, argv)

    if args.command == "prepare-operational-fix-replay":
        return _prepare_operational_fix_replay(args, argv)

    if args.command == "promote-operational-fixes":
        return _promote_operational_fixes(args, argv)

    if args.command == "build-operational-fix-causal-feed":
        return _build_operational_fix_causal_feed(args, argv)

    if args.command == "generate-hindcasts":
        return _generate_hindcasts(args, argv)

    if args.command == "track-aifs":
        return _track_aifs(args, argv)

    # Planned command: record run metadata, then stub.
    logger = configure_logging()
    meta = new_run(args.command, list(argv or []), seed=getattr(args, "seed", 20260804))
    meta_path = write_run_metadata(meta)
    logger.info("run %s metadata written to %s", meta.run_id, meta_path)
    return _not_implemented(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
