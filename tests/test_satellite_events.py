"""Tests for content-verified satellite event construction."""

from __future__ import annotations

from datetime import UTC, datetime

import ijson
import pytest

from aifs_tcint.data.multiyear_splits import MULTIYEAR_SPLIT_SCHEMA
from aifs_tcint.data.preprocessing import PreprocessingError
from aifs_tcint.observations.satellite_events import (
    MULTIYEAR_SATELLITE_EVENT_SCHEMA,
    _content_times,
    _protocol_assignment,
    _selected_channels,
    _StrictJSONReader,
    write_satellite_event_catalog,
)


def test_geo_content_times_replace_provisional_filename_times():
    """Check GEO content times replace provisional filename times."""
    inspection = {
        "time_metadata": {
            "time_coverage_start": "2023-08-01T00:00:20.6Z",
            "time_coverage_end": "2023-08-01T00:09:52.9Z",
            "date_created": "2023-08-01T00:10:02.2Z",
        }
    }

    start, end, created, source = _content_times(inspection, {"modality": "geo"})

    assert start == datetime(2023, 8, 1, 0, 0, 20, 600000, tzinfo=UTC)
    assert end == datetime(2023, 8, 1, 0, 9, 52, 900000, tzinfo=UTC)
    assert created == datetime(2023, 8, 1, 0, 10, 2, 200000, tzinfo=UTC)
    assert source == "content_time_coverage"


def test_pmw_requires_all_four_canonical_channels_with_explicit_mapping():
    """Check PMW requires all four canonical channels with explicit mapping."""
    selection = {
        channel: {
            "available": True,
            "selected_field": field,
        }
        for channel, field in {
            "37H": "passive_microwave/S4/TB_36.5H",
            "37V": "passive_microwave/S4/TB_36.5V",
            "89H": "passive_microwave/S5/TB_A89.0H",
            "89V": "passive_microwave/S5/TB_A89.0V",
        }.items()
    }
    inspection = {
        "selected_channel_candidates": [
            details["selected_field"] for details in selection.values()
        ],
        "excluded_fields": {},
        "provenance": {"pmw_channel_selection": selection},
    }

    selected, eligible = _selected_channels(inspection, "pmw")

    assert len(selected) == 4
    assert eligible is True


def test_pmw_missing_channel_is_retained_as_ineligible_not_filled():
    """Check PMW missing channel is retained as ineligible not filled."""
    inspection = {
        "selected_channel_candidates": [],
        "excluded_fields": {},
        "provenance": {"pmw_channel_selection": {}},
    }

    selected, eligible = _selected_channels(inspection, "pmw")

    assert selected == []
    assert eligible is False


def test_streaming_reader_normalizes_only_legacy_nan_value_tokens(confined_tmp):
    """Check streaming reader normalizes only legacy nan value tokens."""
    source = confined_tmp / "legacy.json"
    source.write_bytes(b'[{"value": NaN, "text": "NaN"}]')
    with source.open("rb") as handle:
        rows = list(ijson.items(_StrictJSONReader(handle), "item"))

    assert rows == [{"value": None, "text": "NaN"}]


def test_multiyear_protocol_assigns_temporal_roles_without_test_selection():
    """Check multiyear protocol assigns temporal roles without test selection."""
    assignment = _protocol_assignment(
        {
            "schema": MULTIYEAR_SPLIT_SCHEMA,
            "causal_boundary": {
                "future_information_used": False,
                "target_values_used": False,
                "best_track_centers_used": False,
                "complete_storm_roles": True,
                "test_years_used_for_model_selection": False,
            },
            "rows": [
                {"storm_id": "AL012022", "season": 2022, "role": "fit"},
                {"storm_id": "AL012023", "season": 2023, "role": "calibration"},
                {"storm_id": "AL012024", "season": 2024, "role": "test"},
            ],
        }
    )

    assert assignment == {
        "assignments": {
            "AL012022": "fit",
            "AL012023": "calibration",
            "AL012024": "test",
        },
        "assignment_field": "temporal_role",
        "allowed_years": {2022, 2023, 2024},
        "event_schema": MULTIYEAR_SATELLITE_EVENT_SCHEMA,
        "legacy_2023": False,
    }


def test_multiyear_writer_rejects_unreconciled_candidates(confined_tmp):
    """Check multiyear writer rejects unreconciled candidates."""
    audit = {
        "schema": MULTIYEAR_SATELLITE_EVENT_SCHEMA,
        "events": 0,
        "reconciliation": {"all_candidates_reconcile": False},
    }

    with pytest.raises(PreprocessingError, match="do not reconcile"):
        write_satellite_event_catalog([], audit, confined_tmp / "events")


def test_multiyear_protocol_rejects_test_year_as_fit():
    """Check multiyear protocol rejects test year as fit."""
    with pytest.raises(PreprocessingError, match="malformed rows"):
        _protocol_assignment(
            {
                "schema": MULTIYEAR_SPLIT_SCHEMA,
                "causal_boundary": {
                    "future_information_used": False,
                    "target_values_used": False,
                    "best_track_centers_used": False,
                    "complete_storm_roles": True,
                    "test_years_used_for_model_selection": False,
                },
                "rows": [{"storm_id": "AL012024", "season": 2024, "role": "fit"}],
            }
        )
