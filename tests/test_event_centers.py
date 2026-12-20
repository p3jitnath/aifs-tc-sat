"""Tests for causal satellite event-centre selection."""

from __future__ import annotations

import hashlib
import json

from aifs_tcint.observations.event_centers import _selected_ids


def test_selected_ids_exclude_fix_events_from_combined_schedule_field(confined_tmp):
    """Check selected IDs exclude fix events from combined schedule field."""
    schedule_path = confined_tmp / "schedule.json"
    schedule_path.write_text(
        json.dumps(
            [
                {
                    "available_event_ids": ["sat-1", "nhc-atcf-fix-1"],
                    "available_satellite_event_ids": ["sat-1"],
                    "available_fix_event_ids": ["nhc-atcf-fix-1"],
                },
                {
                    "available_event_ids": ["sat-1", "sat-2", "nhc-atcf-fix-2"],
                    "available_satellite_event_ids": ["sat-1", "sat-2"],
                    "available_fix_event_ids": ["nhc-atcf-fix-2"],
                },
            ]
        ),
        encoding="utf-8",
    )
    (confined_tmp / "audit.json").write_text(
        json.dumps(
            {
                "schema": "aifs_tcint.intermittent_replay_schedule_2023.v4",
                "schedule_sha256": hashlib.sha256(schedule_path.read_bytes()).hexdigest(),
            }
        ),
        encoding="utf-8",
    )

    assert _selected_ids(schedule_path) == {"sat-1", "sat-2"}
