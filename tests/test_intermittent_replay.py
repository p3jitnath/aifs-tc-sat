"""Causality tests for intermittent satellite replay schedules."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from aifs_tcint.updater.intermittent_replay import (
    MULTIYEAR_REPLAY_SCHEDULE_SCHEMA,
    IntermittentAvailabilityScenario,
    schedule_episode,
)

START = datetime(2023, 8, 1, tzinfo=UTC)
SCENARIO = IntermittentAvailabilityScenario("acquisition", "acquisition_time")


def _event(event_id: str, hours: float, modality: str = "geo") -> dict:
    """Construct an observation for the requested replay checkpoint."""
    acquisition = START + timedelta(hours=hours)
    return {
        "event_id": event_id,
        "storm_id": "AL012023",
        "modality": modality,
        "acquisition_end": acquisition.isoformat(),
        "product_created_at": acquisition.isoformat(),
        "model_eligible": True,
        "available_at": acquisition.isoformat(),
    }


def _schedule(events: list[dict]) -> list[dict]:
    """Prepare the schedule fixture."""
    return schedule_episode(
        task_id="2023-2023080100:AL012023",
        storm_id="AL012023",
        issue_time=START,
        active_until=START + timedelta(hours=6),
        anchor_horizon=START + timedelta(hours=24),
        events=events,
        scenario=SCENARIO,
    )


def test_future_event_injection_cannot_change_earlier_reissue():
    """Check future event injection cannot change earlier reissue."""
    baseline = _schedule([_event("geo-1", 1)])
    injected = _schedule([_event("geo-1", 1), _event("geo-future", 5)])

    assert baseline[0] == injected[0]
    assert baseline[1] == injected[1]


def test_event_order_and_duplicate_identity_are_idempotent():
    """Check event order and duplicate identity are idempotent."""
    first = _event("geo-1", 1)
    second = _event("pmw-1", 2, "pmw")

    ordered = _schedule([first, second])
    reordered = _schedule([second, first, first])

    assert ordered == reordered


def test_simultaneous_events_are_applied_atomically():
    """Check simultaneous events are applied atomically."""
    schedule = _schedule([_event("geo-1", 1), _event("pmw-1", 1, "pmw")])
    arrival = next(row for row in schedule if row["trigger"] == "event_arrival")

    assert set(arrival["newly_selected_event_ids"]) == {"geo-1", "pmw-1"}
    assert set(arrival["available_event_ids"]) == {"geo-1", "pmw-1"}


def test_modality_windows_limit_retained_events():
    """Check modality windows limit retained events."""
    events = [_event(f"geo-{index}", 0.1 * index) for index in range(1, 9)]

    schedule = _schedule(events)
    final = schedule[-1]

    assert len(final["available_event_ids"]) == 6
    assert final["available_event_ids"] == [f"geo-{index}" for index in range(3, 9)]


def test_fix_arrival_triggers_matched_reissue_and_is_kept_separate():
    """Check fix arrival triggers matched reissue and is kept separate."""
    schedule = _schedule([_event("fix-1", 2, "fix"), _event("geo-1", 2)])
    arrival = next(row for row in schedule if row["as_of_time"].startswith("2023-08-01T02"))

    assert arrival["available_fix_event_ids"] == ["fix-1"]
    assert arrival["available_satellite_event_ids"] == ["geo-1"]
    assert set(arrival["newly_selected_event_ids"]) == {"fix-1", "geo-1"}


def test_pseudo_operational_delay_does_not_delay_carq_assumption():
    """Check pseudo operational delay does not delay CARQ assumption."""
    scenario = IntermittentAvailabilityScenario(
        "pseudo-12h", "pseudo_operational", pmw_sar_delay_hours=12
    )
    schedule = schedule_episode(
        task_id="2023-2023080100:AL012023",
        storm_id="AL012023",
        issue_time=START,
        active_until=START + timedelta(hours=6),
        anchor_horizon=START + timedelta(hours=24),
        events=[_event("fix-1", 2, "fix"), _event("pmw-1", 2, "pmw")],
        scenario=scenario,
    )

    assert any(row["available_fix_event_ids"] == ["fix-1"] for row in schedule)
    assert all(not row["available_satellite_event_ids"] for row in schedule)


def test_multiyear_schedule_serializes_its_bound_temporal_role():
    """Check multiyear schedule serializes its bound temporal role."""
    schedule = schedule_episode(
        task_id="2016-2016070100:EP032016",
        storm_id="EP032016",
        issue_time=START,
        active_until=START + timedelta(hours=6),
        anchor_horizon=START + timedelta(hours=24),
        events=[],
        scenario=SCENARIO,
        schedule_schema=MULTIYEAR_REPLAY_SCHEDULE_SCHEMA,
        temporal_role="fit",
    )

    assert {row["temporal_role"] for row in schedule} == {"fit"}
