"""Test time restrictions, physical coordinates and the observation-free control."""

from datetime import UTC, datetime

import numpy as np
import pytest
import torch

from aifs_tcint.fields.spatial_batches import IssuedForecasts
from aifs_tcint.fields.spatial_fixes import carq_structure
from aifs_tcint.fields.spatial_inputs import forecast_context
from aifs_tcint.fields.spatial_model import SpatialUNet, local_operators
from aifs_tcint.fields.spatial_observations import bins, eligible
from aifs_tcint.fields.spatial_updates import (
    Observations,
    align_image,
    difference,
    storm_position,
)


def test_control_excludes_observations_and_availability_flags():
    """Changing every nonforecast input must leave the control unchanged."""
    values = np.arange(654, dtype=float).reshape(2, 327)
    before = forecast_context(values)
    np.testing.assert_array_equal(before, values[:, :10])
    values[:, 10:] = np.nan
    np.testing.assert_array_equal(forecast_context(values), before)


def test_issue_selection_is_stable_across_unequal_repeat_counts():
    """Match both endpoints and independent quantiles on unsorted rows."""
    bank = IssuedForecasts.__new__(IssuedForecasts)
    bank.sample = torch.tensor([1, 0, 1, 0, 2, 1])
    bank.order = torch.argsort(bank.sample, stable=True)
    bank.count = torch.bincount(bank.sample)
    bank.start = bank.count.cumsum(0) - bank.count
    ids = torch.arange(3)
    assert bank.select(ids, 0.0).tolist() == [1, 0, 4]
    assert bank.select(ids, 0.999).tolist() == [3, 5, 4]
    assert bank.select(ids, torch.tensor([0.8, 0.4, 0.7])).tolist() == [3, 2, 4]


def test_control_runs_with_no_observation_bank_and_matches_zeroed_inputs():
    """Check that observations cannot influence a forecast-only forward pass."""
    bank = IssuedForecasts.__new__(IssuedForecasts)
    bank.sample = torch.tensor([1, 0, 1])
    bank.observations = bank.stencils = None
    bank.inputs = torch.randn(2, 1, 32, 32)
    bank.context = torch.randn(2, 2)
    model = SpatialUNet(
        1 + Observations.channels, 2 + Observations.features, width=8, depth=1
    ).eval()
    torch.nn.init.normal_(model.head[-1].weight)
    actual = bank.forward(model, torch.arange(3), "control")
    torch.testing.assert_close(actual[0], actual[2])
    assert not torch.allclose(actual[0], actual[1])
    with pytest.raises(ValueError, match="not loaded"):
        bank.forward(model, torch.arange(3), "observed")


def test_sensor_summary_and_maps_are_removed_together():
    """Remove both potential paths for image information when withholding sensors."""
    obs = Observations.__new__(Observations)
    obs.index = torch.tensor([1, 0, 1])
    obs.structure = torch.ones(2, 8, 32, 32)
    obs.satellite = torch.full((2, 26, 32, 32), 2.0)
    obs.fix = torch.ones(2, 48)
    obs.summary = torch.full((2, 34), 3.0)
    rows = torch.tensor([0, 2])
    for mode in ("fixes", "observed"):
        fields, meta = obs.inputs(rows, mode)
        assert fields.shape == (2, Observations.channels, 32, 32)
        assert meta.shape == (2, Observations.features)
        assert fields[:, :8].eq(1).all() and meta[:, :48].eq(1).all()
        assert fields[:, 8:].eq(2 if mode == "observed" else 0).all()
        assert meta[:, 48:].eq(3 if mode == "observed" else 0).all()


def test_sensor_chronology_requires_available_same_storm_measurements():
    """Exercise issuance boundaries and the preceding image interval."""
    time = "2021-06-10T"
    info = {"storm_id": "AL012021", "temporal_role": "fit"}
    events = {}
    for key, clock in enumerate(("00:00", "00:15", "00:30", "01:00")):
        stamp = time + clock + "Z"
        events[key] = dict(info, modality="geo", acquisition_end=stamp, available_at=stamp)
    snapshot = dict(info, as_of_time=time + "01:00Z", event_ids=[3, 0, 1, 2])
    assert eligible(snapshot, events) == {"geo": 3, "prior": 1}
    for field, value in (
        ("available_at", time + "01:01Z"),
        ("storm_id", "other"),
        ("acquisition_end", time + "01:20Z"),
        ("temporal_role", "test"),
    ):
        altered = {**events, 3: {**events[3], field: value}}
        with pytest.raises(ValueError, match="mismatched"):
            eligible(snapshot, altered)


def test_sensor_grid_wrap_and_pixel_quality():
    """Place accepted measurements north and east across the longitude seam."""
    keep, idx = bins(
        np.array([0, 0.3, -0.5, 3, 1]),
        np.array([179.9, -179.8, 179.5, 179.0, 179.0]),
        {"lat": 0, "lon": 179.9},
        np.array([1, 1, 1, 1, 0], bool),
    )
    np.testing.assert_array_equal(keep, [1, 1, 1, 0, 0])
    np.testing.assert_array_equal(idx, [12 * 24 + 12, 13 * 24 + 13, 10 * 24 + 10])


def test_carq_uses_zero_hour_structure_and_heading_only():
    """Ignore guidance and nonzero forecast hours while resolving wind radii."""
    row = (
        "AL,01,2021061000,01,CARQ,0,190N,450W,80,970,HU,34,NEQ,"
        "120,90,80,70,1010,200,20,95,10,L,0,XX,90,12"
    )
    records = carq_structure(
        [
            row.replace("CARQ,0", "CARQ,6").replace("80,970", "10,995"),
            row.replace("CARQ", "BEST"),
            row,
            row.replace("34,NEQ,120", "50,NEQ,60"),
        ]
    )
    assert len(records) == 1
    values = records[datetime(2021, 6, 10, tzinfo=UTC)]
    np.testing.assert_allclose(
        values[:10], [-45, 19, 80, 970, 1010, 200, 20, 12, 0, 120], atol=1e-10
    )
    assert values[13] == 60 and np.isnan(values[17])


def test_motion_compensation_crosses_seam_and_shifts_east_and_north():
    """Translate a synthetic cloud in geographic coordinates with a known velocity."""
    track = np.array(
        [[[179, 10], [-179, 12], [-177, 14], [-175, 16], [-173, 18]]] * 3, dtype=float
    )
    pos = storm_position(track, np.array([-9.0, 3.0, 24.0]))
    np.testing.assert_allclose(pos, [[177, 8], [180, 11], [-173, 18]])
    np.testing.assert_allclose(difference(np.array([[-179.5, 11.25]]), pos[1:2]), [[2, 1]])
    tile = torch.zeros(1, 1, 24, 24)
    tile[0, 0, 10, 11] = 1
    translated = align_image(tile, torch.tensor([[2, 1]]))
    assert translated[0, 0, 15, 17].item() == pytest.approx(1, abs=3e-6)
    assert translated.sum().item() == pytest.approx(1, abs=3e-6)


def test_local_operators_have_signed_derivatives_and_trainable_coefficients():
    """Check signs, normalization, constant preservation and coefficient gradients."""
    x = torch.arange(8.0)
    ramp = (x[None, :] + 2 * x[:, None]).expand(2, 28, 8, 8)
    scales = torch.full((1, 28, 1, 1), 2.0)
    ops = local_operators(ramp, scales)
    assert ops[:, 0, :, 3, 3].eq(-0.5).all()
    assert ops[:, 1, :, 3, 3].eq(-1).all()
    assert not local_operators(torch.ones_like(ramp), scales).any()
    model = SpatialUNet(3, 2, width=8, depth=1, operators=True)
    estimate = model(torch.randn(2, 3, 8, 8), torch.randn(2, 2), ops)
    assert estimate.eq(0).all()
    (estimate - 1).square().mean().backward()
    assert model.head[-1].weight.grad[28:].abs().sum() > 0


def test_training_images_cannot_overwrite_development_or_arrive_late():
    """Require a unique, time-eligible missing fit image centered on its fix."""
    import pandas as pd

    from aifs_tcint.fields.spatial_updates import training_images

    records = pd.DataFrame({"geo": [None, None, "original"]}, index=["a", "b", "c"])
    requests = pd.DataFrame(
        {
            "storm_temporal_role": ["fit", "calibration", "fit"],
            "as_of_time": ["2020-07-01T12:00:00Z"] * 3,
        }
    )
    archive = {
        "snapshot": ["a"],
        "acquired": ["2020-07-01T11:50:00Z"],
        "created": ["2020-07-01T11:51:00Z"],
        "center": np.array([[-71.0, 21.0]]),
        "image": np.ones((1, 8, 24, 24)),
    }
    point = np.array([[-71.0, 21.0]] * 3)
    assert training_images(archive, records, requests, point)[0].tolist() == [0]
    for alteration in (
        {"snapshot": ["b"]},
        {"snapshot": ["c"]},
        {"snapshot": ["a", "a"]},
        {"center": np.array([[-71.0, 21.1]])},
        {"created": ["2020-07-01T12:01:00Z"]},
    ):
        with pytest.raises(ValueError):
            training_images(archive | alteration, records, requests, point)


def test_vortex_displacement_is_shared_and_starts_at_zero():
    """Recover a pure eastward perturbation in every field from the shift head."""
    from aifs_tcint.fields.spatial_model import VortexFilter

    model = VortexFilter(3, 5, width=8, depth=1).eval()
    images = torch.randn(2, 3, 32, 32)
    meta = torch.randn(2, 5)
    operators = torch.randn(2, 4, 28, 32, 32)
    assert not model(images, meta, operators).any()
    with torch.no_grad():
        model.shift[-1].bias[0] = 1
    predicted = model(images, meta, operators)
    torch.testing.assert_close(predicted, operators[:, 0] * np.tanh(0.5))


def test_core_uses_the_forecast_grid_and_physical_distance():
    """One longitude degree spans a shorter distance at higher latitudes."""
    from aifs_tcint.fields.spatial_replay import core_mask

    centers = np.array([[-70, 0], [-70, 60]])
    region = core_mask(centers, "cpu")
    assert region.shape == (2, 1, 32, 32)
    assert region[1].sum() > region[0].sum()
    assert region[:, 0, 15:17, 15:17].all()
    assert not region[:, :, 0].any()
    assert not region[0, 0, 15, 22] and region[1, 0, 15, 22]


def test_environment_target_matching_is_fit_only():
    """Refuse to train on neighboring storms, missing cycles or calibration labels."""
    import pandas as pd

    from aifs_tcint.fields.spatial_wide import _pair_index

    tasks = pd.DataFrame(
        {
            "storm_id": ["a", "b"],
            "initialization_time": ["time", "other"],
            "temporal_role": ["fit", "calibration"],
        }
    )
    rows = pd.DataFrame({"storm_id": ["a"], "valid_time": ["time"], "temporal_role": ["fit"]})
    np.testing.assert_array_equal(_pair_index(tasks, rows), [0])
    with pytest.raises(ValueError, match="supervision"):
        _pair_index(tasks, rows.assign(storm_id="b"))
    with pytest.raises(ValueError, match="supervision"):
        _pair_index(tasks, rows.assign(storm_id="b", valid_time="other"))


def test_environment_crop_keeps_inputs_independent_of_truth_and_mask():
    """Perturbing supervision cannot change any cropped weather or observation plane."""
    from aifs_tcint.fields.spatial_wide import SIZE, WIDTH, Environment

    env = Environment.__new__(Environment)
    env.device = "cpu"
    env.lookup = torch.tensor([0, -1])
    env.rows = torch.zeros(1, SIZE, SIZE, WIDTH + 112 + 29)
    axis = torch.arange(32)
    env.grid = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), -1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(321)
        before = env.crop(torch.tensor([0]))
        env.rows[..., WIDTH + 112 :] = 1
        torch.manual_seed(321)
        after = env.crop(torch.tensor([0]))
    for first, last in zip(before[:3], after[:3], strict=True):
        torch.testing.assert_close(first, last)
    assert not before[3].any() and not before[4].any()
    assert after[3].eq(1).all() and after[4].all()
    with pytest.raises(ValueError, match="fit storms"):
        env.crop(torch.tensor([1]))


def test_recurrent_filter_stops_at_the_requested_lead():
    """Protect the recurrent state from later steps of the same AIFS forecast."""
    from aifs_tcint.fields.spatial_model import PathFilter

    model = PathFilter(36, 3, width=8, depth=1, dropout=0.0).eval()
    torch.nn.init.normal_(model.head[-1].weight)
    planes = torch.randn(2, 36, 32, 32)
    context = torch.randn(2, 3)
    operators = torch.randn(2, 4, 28, 32, 32)
    trajectory = torch.randn(2, 5, 57, 32, 32)
    step = torch.tensor([1, 4])
    issue = torch.tensor([0.3, 0.7])
    before = model(planes, context, operators, (trajectory, step, issue))
    trajectory[:, 2:] = torch.randn_like(trajectory[:, 2:])
    after = model(planes, context, operators, (trajectory, step, issue))
    torch.testing.assert_close(before[0], after[0])
    assert not torch.allclose(before[1], after[1])


def test_innovations_are_disabled_without_observations():
    """A no-data case must give the same control at all reissue times."""
    from aifs_tcint.fields.spatial_model import InnovationFilter

    model = InnovationFilter(36, 116, width=8, depth=1, dropout=0.0).eval()
    planes = torch.zeros(2, 36, 32, 32)
    trajectory = torch.randn(2, 5, 57, 32, 32)
    context = torch.zeros(2, 116)
    issue = torch.tensor([0.0, 3.0])
    update = model._observed(planes, context, trajectory, issue)
    assert not update.any()
    planes[1, -34 + 15] = 1
    changed = model._observed(planes, context, trajectory, issue)
    assert not changed[0].any() and changed[1].abs().sum() > 0


def test_delay_augmentation_respects_issue_age_storm_and_six_hour_minimum():
    """Select only measured reissues of fitting storms that precede verification."""
    import pandas as pd

    from aifs_tcint.fields.spatial_delays import delayed_pairs

    stamps = pd.date_range("2021-09-08", periods=6, freq="3h", tz="UTC")
    issues = pd.DataFrame(
        dict(
            storm_id=["a", "b", "a", "a", "a", "a"],
            as_of_time=stamps,
            anchor_lead_hours=12,
            lead_from_as_of_hours=[12, 9, 12, 9, 12, 9],
            storm_temporal_role=["fit"] * 5 + ["calibration"],
        )
    )
    forecasts = pd.DataFrame(
        dict(
            storm_id=["a", "a", "a", "b", "a"],
            temporal_role=["fit", "fit", "fit", "fit", "calibration"],
            initialization_time=stamps[0],
            valid_time=stamps[0] + pd.to_timedelta([6, 12, 18, 24, 24], unit="h"),
        )
    )
    anchors, sources, hours, choices = delayed_pairs(issues, forecasts)
    np.testing.assert_array_equal(anchors, [0, 0, 0])
    np.testing.assert_array_equal(sources, [2, 3, 4])
    np.testing.assert_array_equal(hours, [6, 9, 12])
    assert (choices[[0, 3, 4]] == -1).all()
    assert choices[1].tolist() == [6, -1, -1, -1, -1]
    assert choices[2].tolist() == [6, 7, 8, -1, -1]
