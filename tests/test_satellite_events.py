"""Tests for content-verified satellite event construction."""

from __future__ import annotations

from datetime import UTC, datetime

import ijson

from aifs_tcint.observations.satellite_events import (
    _content_times,
    _selected_channels,
    _StrictJSONReader,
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
