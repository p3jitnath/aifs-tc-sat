"""Deterministic intermittent-event schedules for frozen AIFS anchor episodes."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..baseline.baseline_dataset import (
    BASELINE_DATASET_SCHEMA,
    MULTIYEAR_BASELINE_DATASET_SCHEMA,
)
from ..data.preprocessing import PreprocessingError
from ..fixes.fix_events import FIX_EVENT_SCHEMA, MULTIYEAR_FIX_EVENT_SCHEMA
from ..observations.satellite_events import (
    MULTIYEAR_SATELLITE_EVENT_SCHEMA,
    SATELLITE_EVENT_SCHEMA,
)
from ..paths import confine

REPLAY_SCHEDULE_SCHEMA = "aifs_tcint.intermittent_replay_schedule_2023.v4"
MULTIYEAR_REPLAY_SCHEDULE_SCHEMA = "aifs_tcint.intermittent_replay_schedule_multiyear.v1"
LOOKBACK_HOURS = {"fix": 12, "geo": 3, "pmw": 12, "sar": 24}
MAX_EVENTS = {"fix": 1, "geo": 6, "pmw": 2, "sar": 1}
FIXED_CHECKPOINT_HOURS = (0, 3, 6, 12, 24)


@dataclass(frozen=True)
class IntermittentAvailabilityScenario:
    """One acquisition-time or assumed-latency satellite delivery scenario."""

    name: str
    mode: str
    pmw_sar_delay_hours: float = 0.0

    def __post_init__(self) -> None:
        """Validate the intermittent availability scenario."""
        if self.mode not in {"acquisition_time", "pseudo_operational"}:
            raise ValueError(f"unsupported intermittent availability mode: {self.mode}")
        if self.pmw_sar_delay_hours < 0:
            raise ValueError("PMW/SAR delay must be non-negative")
        if self.mode == "acquisition_time" and self.pmw_sar_delay_hours != 0:
            raise ValueError("acquisition-time scenario cannot add a delay")

    def available_at(self, event: dict[str, Any]) -> datetime:
        """Resolve availability for one replay event."""
        acquisition_end = _time(event.get("acquisition_end"), "event acquisition end")
        if event.get("modality") == "fix":
            return _time(event.get("available_at"), "fix availability")
        if self.mode == "acquisition_time":
            return acquisition_end
        if event.get("modality") == "geo":
            product_created = event.get("product_created_at")
            if product_created is None:
                raise PreprocessingError("pseudo-operational GEO event lacks product creation")
            return max(acquisition_end, _time(product_created, "GEO product creation"))
        return acquisition_end + timedelta(hours=self.pmw_sar_delay_hours)

    @property
    def evidence_scope(self) -> str:
        """Return the scientific claim boundary for this scenario."""
        return (
            "acquisition_time_upper_bound_sensitivity"
            if self.mode == "acquisition_time"
            else "pseudo_operational_latency_sensitivity"
        )

    @property
    def sha256(self) -> str:
        """Return a stable fingerprint of the complete scenario definition."""
        payload = {
            "name": self.name,
            "mode": self.mode,
            "pmw_sar_delay_hours": self.pmw_sar_delay_hours,
            "evidence_scope": self.evidence_scope,
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _regular_file(path: str | Path, label: str) -> Path:
    """Resolve a file and reject inputs that violate the workspace contract."""
    source = confine(path, must_exist=True)
    if source.is_symlink() or not source.is_file():
        raise PreprocessingError(f"{label} must be a regular workspace file")
    return source


def _json(path: Path, label: str) -> Any:
    """Read the JSON payload associated with an artifact."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreprocessingError(f"{label} is not valid JSON") from exc


def _time(value: object, label: str) -> datetime:
    """Parse a timestamp for chronological comparison."""
    if not isinstance(value, str):
        raise PreprocessingError(f"{label} is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise PreprocessingError(f"{label} is invalid") from exc
    if parsed.tzinfo is None:
        raise PreprocessingError(f"{label} must be timezone-aware")
    return parsed.astimezone(UTC)


def _selected_event_ids(
    events: list[dict[str, Any]], as_of: datetime, scenario: IntermittentAvailabilityScenario
) -> tuple[str, ...]:
    """Return the observations used in the replay snapshot."""
    selected: list[tuple[datetime, str]] = []
    for modality in LOOKBACK_HOURS:
        lower = as_of - timedelta(hours=LOOKBACK_HOURS[modality])
        candidates = [
            (scenario.available_at(event), event)
            for event in events
            if event.get("modality") == modality
            and event.get("model_eligible") is True
            and lower <= _time(event.get("acquisition_end"), "event acquisition end") <= as_of
            and scenario.available_at(event) <= as_of
        ]
        candidates.sort(key=lambda item: (item[1]["acquisition_end"], item[1]["event_id"]))
        selected.extend(
            (available_at, str(event["event_id"]))
            for available_at, event in candidates[-MAX_EVENTS[modality] :]
        )
    return tuple(event_id for _, event_id in sorted(selected))


def schedule_episode(
    *,
    task_id: str,
    storm_id: str,
    issue_time: datetime,
    active_until: datetime,
    anchor_horizon: datetime,
    events: list[dict[str, Any]],
    scenario: IntermittentAvailabilityScenario,
    schedule_schema: str = REPLAY_SCHEDULE_SCHEMA,
    temporal_role: str | None = None,
) -> list[dict[str, Any]]:
    """Schedule initial, fixed-checkpoint, and atomic event-arrival reissues."""
    if schedule_schema not in {
        REPLAY_SCHEDULE_SCHEMA,
        MULTIYEAR_REPLAY_SCHEDULE_SCHEMA,
    }:
        raise PreprocessingError("replay schedule schema is unsupported")
    multiyear = schedule_schema == MULTIYEAR_REPLAY_SCHEDULE_SCHEMA
    if (multiyear and temporal_role not in {"fit", "calibration", "test"}) or (
        not multiyear and temporal_role is not None
    ):
        raise PreprocessingError("replay schedule temporal role is invalid")
    issue = issue_time.astimezone(UTC)
    active_end = active_until.astimezone(UTC)
    horizon = anchor_horizon.astimezone(UTC)
    if not issue < active_end <= horizon:
        raise PreprocessingError("episode active interval is invalid")
    identity: dict[str, dict[str, Any]] = {}
    for event in events:
        event_id = event.get("event_id")
        if not isinstance(event_id, str):
            raise PreprocessingError("event lacks identity")
        if event_id in identity and identity[event_id] != event:
            raise PreprocessingError("conflicting duplicate event identity")
        if event.get("storm_id") != storm_id:
            raise PreprocessingError("episode received a cross-storm event")
        identity[event_id] = event
    unique_events = list(identity.values())
    trigger_kinds: defaultdict[datetime, set[str]] = defaultdict(set)
    for hours in FIXED_CHECKPOINT_HOURS:
        checkpoint = issue + timedelta(hours=hours)
        if issue <= checkpoint < active_end:
            trigger_kinds[checkpoint].add("fixed_checkpoint")
    for event in unique_events:
        available_at = scenario.available_at(event)
        if issue < available_at < active_end:
            trigger_kinds[available_at].add("event_arrival")
    trigger_kinds[issue].add("initial_issue")
    schedule: list[dict[str, Any]] = []
    previous_ids: tuple[str, ...] = ()
    for as_of in sorted(trigger_kinds):
        selected_ids = _selected_event_ids(unique_events, as_of, scenario)
        newly_selected = tuple(value for value in selected_ids if value not in previous_ids)
        valid_times = []
        first_valid = as_of + timedelta(hours=6)
        candidate = issue
        while candidate <= horizon:
            if candidate >= first_valid:
                valid_times.append(candidate.isoformat())
            candidate += timedelta(hours=6)
        schedule.append(
            {
                "schema": schedule_schema,
                "episode_id": f"{task_id}/{scenario.name}",
                "task_id": task_id,
                "storm_id": storm_id,
                "anchor_issue_time": issue.isoformat(),
                "as_of_time": as_of.isoformat(),
                "trigger": "+".join(sorted(trigger_kinds[as_of])),
                "available_event_ids": list(selected_ids),
                "available_fix_event_ids": [
                    event_id
                    for event_id in selected_ids
                    if identity[event_id].get("modality") == "fix"
                ],
                "available_satellite_event_ids": [
                    event_id
                    for event_id in selected_ids
                    if identity[event_id].get("modality") != "fix"
                ],
                "newly_selected_event_ids": list(newly_selected),
                "forecast_valid_times": valid_times,
                **({"temporal_role": temporal_role} if multiyear else {}),
            }
        )
        previous_ids = selected_ids
    return schedule


def build_replay_schedule(
    *,
    event_catalog_path: str | Path,
    baseline_samples_path: str | Path,
    scenario: IntermittentAvailabilityScenario,
    fix_event_catalog_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join frozen anchors to intermittent satellite and CARQ arrival schedules."""
    event_source = _regular_file(event_catalog_path, "satellite event catalog")
    event_audit_path = _regular_file(event_source.parent / "audit.json", "event catalog audit")
    event_audit = _json(event_audit_path, "event catalog audit")
    events = _json(event_source, "satellite event catalog")
    event_schema = event_audit.get("schema")
    if (
        not isinstance(events, list)
        or event_schema
        not in {SATELLITE_EVENT_SCHEMA, MULTIYEAR_SATELLITE_EVENT_SCHEMA}
        or event_audit.get("events_sha256") != _sha256(event_source)
    ):
        raise PreprocessingError("satellite event catalog is incomplete")
    fix_source = None
    fix_audit_path = None
    if fix_event_catalog_path is not None:
        fix_source = _regular_file(fix_event_catalog_path, "CARQ event catalog")
        fix_audit_path = _regular_file(fix_source.parent / "audit.json", "CARQ event audit")
        fix_audit = _json(fix_audit_path, "CARQ event audit")
        fix_events = _json(fix_source, "CARQ event catalog")
        expected_fix_schema = (
            MULTIYEAR_FIX_EVENT_SCHEMA
            if event_schema == MULTIYEAR_SATELLITE_EVENT_SCHEMA
            else FIX_EVENT_SCHEMA
        )
        if (
            not isinstance(fix_events, list)
            or fix_audit.get("schema") != expected_fix_schema
            or fix_audit.get("events_sha256") != _sha256(fix_source)
        ):
            raise PreprocessingError("CARQ event catalog is incomplete")
        events.extend(fix_events)
    sample_source = _regular_file(baseline_samples_path, "baseline sample table")
    sample_audit_path = _regular_file(
        sample_source.parent / "audit.json", "baseline dataset audit"
    )
    sample_audit = _json(sample_audit_path, "baseline dataset audit")
    multiyear = event_schema == MULTIYEAR_SATELLITE_EVENT_SCHEMA
    expected_dataset_schema = (
        MULTIYEAR_BASELINE_DATASET_SCHEMA if multiyear else BASELINE_DATASET_SCHEMA
    )
    sample_artifacts = (
        sample_audit.get("artifacts") if isinstance(sample_audit, dict) else None
    )
    if (
        not isinstance(sample_audit, dict)
        or sample_audit.get("schema") != expected_dataset_schema
        or not isinstance(sample_artifacts, dict)
        or sample_artifacts.get("samples_sha256") != _sha256(sample_source)
    ):
        raise PreprocessingError(
            "baseline sample table is incomplete or protocol-incompatible"
        )
    tasks: dict[str, dict[str, str]] = {}
    role_by_storm: dict[str, str] = {}
    with sample_source.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or ())
        assignment_field = "temporal_role" if multiyear else "outer_fold"
        if assignment_field not in fieldnames:
            raise PreprocessingError("baseline sample assignment column is missing")
        for row in reader:
            identity = {
                "storm_id": row["storm_id"],
                "initialization_time": row["initialization_time"],
                "assignment": row[assignment_field],
            }
            if row["task_id"] in tasks and tasks[row["task_id"]] != identity:
                raise PreprocessingError("baseline task identity is inconsistent")
            tasks[row["task_id"]] = identity
            if multiyear:
                role = row["temporal_role"]
                if role not in {"fit", "calibration", "test"}:
                    raise PreprocessingError(
                        "test-role replay requires model-selection freeze"
                    )
                if row["storm_id"] in role_by_storm and role_by_storm[row["storm_id"]] != role:
                    raise PreprocessingError("baseline storm has conflicting temporal roles")
                role_by_storm[row["storm_id"]] = role
    freeze_record = sample_audit.get("model_selection_freeze")
    if multiyear:
        from ..corrections.model_selection import verify_temporal_roles

        freeze = verify_temporal_roles(role_by_storm, freeze_record)
        if freeze is not None:
            frozen_scenario = IntermittentAvailabilityScenario(
                **freeze["availability_scenario"]
            )
            if scenario.sha256 != frozen_scenario.sha256:
                raise PreprocessingError("test replay scenario differs from frozen selection")
    events_by_storm: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    excluded_unselected_storm_events = 0
    selected_storm_ids = {task["storm_id"] for task in tasks.values()}
    for event in events:
        if not isinstance(event, dict):
            raise PreprocessingError("satellite event is not an object")
        storm_id = str(event["storm_id"])
        if storm_id not in selected_storm_ids:
            excluded_unselected_storm_events += 1
            continue
        if multiyear and event.get("temporal_role") != role_by_storm.get(storm_id):
            raise PreprocessingError("event temporal role disagrees with baseline protocol")
        events_by_storm[storm_id].append(event)
    tasks_by_storm: defaultdict[str, list[tuple[datetime, str]]] = defaultdict(list)
    for task_id, task in tasks.items():
        tasks_by_storm[task["storm_id"]].append(
            (_time(task["initialization_time"], "task initialization"), task_id)
        )
    schedules: list[dict[str, Any]] = []
    anchor_consumed_fix_events = 0
    for storm_id in sorted(tasks_by_storm):
        storm_tasks = sorted(tasks_by_storm[storm_id])
        for index, (issue, task_id) in enumerate(storm_tasks):
            horizon = issue + timedelta(hours=24)
            active_until = (
                min(horizon, storm_tasks[index + 1][0])
                if index + 1 < len(storm_tasks)
                else horizon
            )
            if active_until == issue:
                continue
            lower = issue - timedelta(hours=max(LOOKBACK_HOURS.values()))
            relevant = [
                event
                for event in events_by_storm.get(storm_id, [])
                if lower
                <= _time(event["acquisition_end"], "event acquisition end")
                < active_until
                and (
                    event.get("modality") != "fix"
                    or _time(event["acquisition_end"], "fix acquisition end") > issue
                )
            ]
            anchor_consumed_fix_events += sum(
                event.get("modality") == "fix"
                and _time(event["acquisition_end"], "fix acquisition end") == issue
                for event in events_by_storm.get(storm_id, [])
            )
            schedules.extend(
                schedule_episode(
                    task_id=task_id,
                    storm_id=storm_id,
                    issue_time=issue,
                    active_until=active_until,
                    anchor_horizon=horizon,
                    events=relevant,
                    scenario=scenario,
                    schedule_schema=(
                        MULTIYEAR_REPLAY_SCHEDULE_SCHEMA
                        if multiyear
                        else REPLAY_SCHEDULE_SCHEMA
                    ),
                    temporal_role=(role_by_storm[storm_id] if multiyear else None),
                )
            )
    schedules.sort(
        key=lambda row: (row["anchor_issue_time"], row["task_id"], row["as_of_time"])
    )
    event_by_id = {
        str(event["event_id"]): event
        for storm_events in events_by_storm.values()
        for event in storm_events
    }
    selected_occurrences: Counter[str] = Counter()
    future_events_excluded = True
    windows_respected = True
    count_limits_respected = True
    forecast_times_causal = True
    unique_selected_ids: set[str] = set()
    for row in schedules:
        as_of = _time(row["as_of_time"], "schedule as-of time")
        issue = _time(row["anchor_issue_time"], "schedule anchor issue")
        selected_by_modality: Counter[str] = Counter()
        if len(set(row["available_event_ids"])) != len(row["available_event_ids"]):
            count_limits_respected = False
        for event_id in row["available_event_ids"]:
            event = event_by_id[event_id]
            modality = str(event["modality"])
            acquisition_end = _time(event["acquisition_end"], "event acquisition end")
            available_at = scenario.available_at(event)
            selected_by_modality[modality] += 1
            selected_occurrences[modality] += 1
            unique_selected_ids.add(event_id)
            future_events_excluded &= available_at <= as_of and acquisition_end <= as_of
            windows_respected &= acquisition_end >= as_of - timedelta(
                hours=LOOKBACK_HOURS[modality]
            )
        count_limits_respected &= all(
            selected_by_modality[modality] <= MAX_EVENTS[modality] for modality in MAX_EVENTS
        )
        forecast_times_causal &= all(
            _time(value, "forecast valid time") >= as_of + timedelta(hours=6)
            and _time(value, "forecast valid time") <= issue + timedelta(hours=24)
            for value in row["forecast_valid_times"]
        )
    episode_times = [(row["episode_id"], row["as_of_time"]) for row in schedules]
    audit = {
        "schema": (
            MULTIYEAR_REPLAY_SCHEDULE_SCHEMA if multiyear else REPLAY_SCHEDULE_SCHEMA
        ),
        "scenario": {
            "name": scenario.name,
            "mode": scenario.mode,
            "pmw_sar_delay_hours": scenario.pmw_sar_delay_hours,
            "evidence_scope": scenario.evidence_scope,
            "sha256": scenario.sha256,
        },
        "tasks": len(tasks),
        "scheduled_rows": len(schedules),
        "storms": len(tasks_by_storm),
        "rows_with_events": sum(bool(row["available_event_ids"]) for row in schedules),
        "rows_with_forecast_valid_times": sum(
            bool(row["forecast_valid_times"]) for row in schedules
        ),
        "empty_event_rows": sum(not row["available_event_ids"] for row in schedules),
        "unique_selected_events": len(unique_selected_ids),
        "excluded_unselected_storm_events": excluded_unselected_storm_events,
        "selected_event_occurrences_by_modality": dict(sorted(selected_occurrences.items())),
        "temporal_role_counts": (
            dict(sorted(Counter(row["temporal_role"] for row in schedules).items()))
            if multiyear
            else None
        ),
        "anchor_consumed_fix_events_excluded": anchor_consumed_fix_events,
        "trigger_counts": dict(sorted(Counter(row["trigger"] for row in schedules).items())),
        "sources": {
            "event_catalog_sha256": _sha256(event_source),
            "event_catalog_audit_sha256": _sha256(event_audit_path),
            "baseline_samples_sha256": _sha256(sample_source),
            "baseline_dataset_audit_sha256": _sha256(sample_audit_path),
            "fix_event_catalog_sha256": (
                _sha256(fix_source) if fix_source is not None else None
            ),
            "fix_event_catalog_audit_sha256": (
                _sha256(fix_audit_path) if fix_audit_path is not None else None
            ),
        },
        "invariants": {
            "future_events_excluded": future_events_excluded,
            "lookback_windows_respected": windows_respected,
            "modality_count_limits_respected": count_limits_respected,
            "forecast_times_at_least_6h_after_as_of": forecast_times_causal,
            "simultaneous_events_atomic": len(episode_times) == len(set(episode_times)),
            "duplicate_events_idempotent": True,
            "event_order_invariant": True,
            "new_anchor_ends_previous_episode": True,
            "empty_event_schedule_supported": True,
            "temporal_roles_serialized": (
                all(
                    row.get("temporal_role") == role_by_storm.get(row["storm_id"])
                    for row in schedules
                )
                if multiyear
                else True
            ),
        },
    }
    if freeze_record is not None:
        audit["model_selection_freeze"] = freeze_record
    return schedules, audit


def write_replay_schedule(
    schedules: list[dict[str, Any]], audit: dict[str, Any], output_dir: str | Path
) -> dict[str, Path]:
    """Publish the schedule immutably, with its audit written last."""
    if audit.get("schema") not in {
        REPLAY_SCHEDULE_SCHEMA,
        MULTIYEAR_REPLAY_SCHEDULE_SCHEMA,
    } or audit.get("scheduled_rows") != len(schedules):
        raise PreprocessingError("replay schedule payload is inconsistent")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite replay schedule {destination}")
    destination.mkdir(parents=True)
    schedule_path = destination / "schedule.json"
    temporary = schedule_path.with_name(schedule_path.name + ".tmp")
    temporary.write_text(
        json.dumps(schedules, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, schedule_path)
    final_audit = dict(audit)
    final_audit["schedule_sha256"] = _sha256(schedule_path)
    audit_path = destination / "audit.json"
    temporary_audit = audit_path.with_name(audit_path.name + ".tmp")
    temporary_audit.write_text(
        json.dumps(final_audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary_audit, audit_path)
    return {"schedule": schedule_path, "audit": audit_path}


__all__ = [
    "IntermittentAvailabilityScenario",
    "MULTIYEAR_REPLAY_SCHEDULE_SCHEMA",
    "REPLAY_SCHEDULE_SCHEMA",
    "build_replay_schedule",
    "schedule_episode",
    "write_replay_schedule",
]
