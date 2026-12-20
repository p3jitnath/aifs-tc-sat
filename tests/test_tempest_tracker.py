"""Focused tests for the official TempestExtremes AIFS wrapper."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from netCDF4 import Dataset

from aifs_tcint.forecast.causal_track_association import CausalIssuePosition
from aifs_tcint.forecast.tempest_tracker import (
    StitchedTrackPoint,
    TempestTrackerError,
    associate_tracks_to_storms,
    build_connectivity,
    read_stitched_csv,
    select_aifs_track,
)


def _small_forecast(path):
    """Prepare the small forecast fixture."""
    with Dataset(path, "w") as dataset:
        dataset.createDimension("values", 4)
        latitude = dataset.createVariable("latitude", "f4", ("values",))
        longitude = dataset.createVariable("longitude", "f4", ("values",))
        latitude[:] = np.array([10.0, 10.0, 0.0, 0.0], dtype=np.float32)
        longitude[:] = np.array([0.0, 180.0, 0.0, 180.0], dtype=np.float32)


def _point(track_id, hour, lat=10.0, lon=20.0, wind=15.0):
    """Prepare the point fixture."""
    return StitchedTrackPoint(
        track_id=track_id,
        valid_time=datetime(2023, 1, 16, 12, tzinfo=UTC) + timedelta(hours=hour),
        lon=lon,
        lat=lat,
        msl=100000.0,
        wind=wind,
        z_850=15000.0,
    )


def test_reduced_gaussian_connectivity_is_symmetric_and_immutable(confined_tmp):
    """Check reduced gaussian connectivity is symmetric and immutable."""
    forecast = confined_tmp / "forecast.nc"
    connectivity = confined_tmp / "connectivity.txt"
    _small_forecast(forecast)

    path, grid = build_connectivity(forecast, connectivity)
    assert path == connectivity
    assert grid.size == 4
    lines = connectivity.read_text(encoding="utf-8").splitlines()
    assert lines[:2] == ["#TempestGridConnectivityFileV2.0", "1,4"]
    rows = [line.split(",") for line in lines[2:]]
    neighbors = {
        index: {int(value) - 1 for value in row[4:]} for index, row in enumerate(rows)
    }
    assert all(index not in values for index, values in neighbors.items())
    assert all(
        index in neighbors[neighbor]
        for index, values in neighbors.items()
        for neighbor in values
    )
    with pytest.raises(TempestTrackerError, match="overwrite"):
        build_connectivity(forecast, connectivity)


def test_stitched_csv_parser_and_aifs_only_selection(confined_tmp):
    """Check stitched CSV parser and AIFS only selection."""
    output = confined_tmp / "tracks.csv"
    rows = [
        "track_id,year,month,day,hour,minute,second,lon,lat,msl,wind,z_850",
        "3,2023,1,16,12,0,0,20,10,100000,15,15000",
        "3,2023,1,16,18,0,0,21,10,99900,16,15010",
        "3,2023,1,17,0,0,0,22,10,99800,17,15020",
    ]
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")

    points = read_stitched_csv(output)
    track_id, selected = select_aifs_track(
        points, issue_time=datetime(2023, 1, 16, 12, tzinfo=UTC)
    )
    assert track_id == "3"
    assert len(selected) == 3
    assert selected[-1].valid_time.hour == 0


def test_aifs_only_selection_rejects_tracks_without_issue_time():
    """Check AIFS only selection rejects tracks without issue time."""
    with pytest.raises(TempestTrackerError, match="no AIFS-only"):
        select_aifs_track(
            [_point("late", 6), _point("late", 12), _point("late", 18)],
            issue_time=datetime(2023, 1, 16, 12, tzinfo=UTC),
        )


def _issue_position(storm_id, lat=10.0, lon=20.0, hour=12):
    """Prepare the issue position fixture."""
    issue_time = datetime(2023, 1, 16, hour, tzinfo=UTC)
    return CausalIssuePosition(
        storm_id=storm_id,
        valid_time=issue_time,
        available_at=issue_time,
        lat=lat,
        lon=lon,
        source_uri="operational-fixes/raw/nhc/2023/aep082023.dat.gz",
        source_sha256="a" * 64,
        source_bytes=1,
        duplicate_rows=1,
    )


def test_issue_time_association_reports_forecast_validity_separately():
    """Check issue time association reports forecast validity separately."""
    storm_id = "EP082023"
    points = [_point("track-0", 0), _point("track-0", 6)]
    result = associate_tracks_to_storms(
        points,
        issue_time=datetime(2023, 1, 16, 12, tzinfo=UTC),
        storm_positions={storm_id: [_issue_position(storm_id)]},
    )

    association = result["storm_associations"][0]
    assert result["aggregate_status"] == "associated"
    assert association["association_valid"] is True
    assert association["status"] == "associated"
    assert association["forecast_valid"] is False
    assert association["forecast_invalid_reasons"] == ["shorter_than_minimum_duration"]


def test_issue_time_association_rejects_multiple_nearby_tracks():
    """Check issue time association rejects multiple nearby tracks."""
    storm_id = "EP082023"
    points = [
        _point("track-0", 0),
        _point("track-0", 6),
        _point("track-0", 12),
        _point("track-1", 0, lat=10.1, lon=20.1),
        _point("track-1", 6, lat=10.1, lon=20.1),
        _point("track-1", 12, lat=10.1, lon=20.1),
    ]
    result = associate_tracks_to_storms(
        points,
        issue_time=datetime(2023, 1, 16, 12, tzinfo=UTC),
        storm_positions={storm_id: [_issue_position(storm_id)]},
    )

    association = result["storm_associations"][0]
    assert association["status"] == "ambiguous_candidates"
    assert association["association_valid"] is False
    assert association["selected_track_id"] is None
    assert result["aggregate_status"] == "failed_closed"


def test_issue_time_association_rejects_shared_track_for_simultaneous_storms():
    """Check issue time association rejects shared track for simultaneous storms."""
    points = [_point("track-0", 0), _point("track-0", 6), _point("track-0", 12)]
    result = associate_tracks_to_storms(
        points,
        issue_time=datetime(2023, 1, 16, 12, tzinfo=UTC),
        storm_positions={
            "EP082023": [_issue_position("EP082023")],
            "AL012023": [_issue_position("AL012023")],
        },
    )

    assert result["simultaneous_storm_ambiguity"] is True
    assert result["aggregate_status"] == "failed_closed"
    assert all(
        association["status"] == "track_reuse_conflict"
        and association["association_valid"] is False
        and association["selected_track_id"] is None
        for association in result["storm_associations"]
    )


def test_issue_time_association_rejects_ambiguous_carq_positions():
    """Check issue time association rejects ambiguous CARQ positions."""
    storm_id = "EP082023"
    points = [_point("track-0", 0), _point("track-0", 6), _point("track-0", 12)]
    result = associate_tracks_to_storms(
        points,
        issue_time=datetime(2023, 1, 16, 12, tzinfo=UTC),
        storm_positions={
            storm_id: [_issue_position(storm_id), _issue_position(storm_id, lat=11.0)]
        },
    )

    association = result["storm_associations"][0]
    assert association["status"] == "ambiguous_causal_issue_position"
    assert association["association_valid"] is False
