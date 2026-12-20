"""Check model pairing, validation-only calibration and matched spatial metrics."""

import numpy as np
import pandas as pd
import pytest
import torch

from aifs_tcint import paths
from aifs_tcint.fields import field_verify
from aifs_tcint.fields.field_data import OUTPUTS
from aifs_tcint.fields.field_replay import _netcdf
from aifs_tcint.fields.spatial.calibration import TERMS, basis, calibrate, moments
from aifs_tcint.fields.spatial.replay import core_mask, matched_config, physical_grid
from aifs_tcint.fields.spatial.scores import paired_reductions, sensitivity, summarize


def test_matching_excludes_different_seeds_or_architectures():
    """Disallow attributing changes in other model settings to observations."""
    control = {"mode": "control", "name": "a", "seed": 5, "width": 32}
    sensor = {**control, "mode": "observed", "name": "b", "supplement": "archive"}
    assert matched_config(control, sensor) == {"seed": 5, "width": 32}
    assert matched_config(control, sensor | {"evolution": True}) == {"seed": 5, "width": 32}
    with pytest.raises(ValueError, match="control"):
        matched_config(control | {"evolution": True}, sensor)
    with pytest.raises(ValueError, match="Unmatched"):
        matched_config(control, sensor | {"seed": 7})
    with pytest.raises(ValueError, match="Unmatched"):
        matched_config(control, sensor | {"width": 64})
    with pytest.raises(ValueError, match="control"):
        matched_config(sensor, control)


def test_moments_reconstruct_masked_squared_error():
    """Recover spatial MSE from the joint Gram matrix for arbitrary gains."""
    n = 3
    increment = torch.randn(n, 28, 32, 32)
    ops = torch.randn(n, 4, 28, 32, 32)
    step = torch.tensor([1, 2, 4])
    target = torch.randn_like(increment)
    mask = torch.rand(n, 1, 32, 32) > 0.2
    history = tuple(torch.randn_like(increment) for _ in range(3))
    terms = basis(increment, ops, step, history, torch.rand(n, 1, 32, 32))
    gram = moments(terms, target, mask)
    gains = torch.randn(28, len(TERMS))
    v = torch.cat([gains, -torch.ones(28, 1)], 1)
    expected = ((terms * gains[:, :, None, None]).sum(2) - target).square()
    expected = (expected * mask).sum((-2, -1)) / mask.sum((-2, -1))
    actual = torch.einsum("ci,bcij,cj->bc", v, gram, v)
    torch.testing.assert_close(actual, expected, rtol=1.0e-5, atol=1.0e-6)


def test_storm_holdout_recovers_shared_wind_gain_and_skips_missing_support():
    """Learn a common amplitude with no dependence on invalid pixels."""
    terms = torch.randn(6, 28, len(TERMS), 6, 6)
    target = terms[:, :, 0] * 1.3
    mask = torch.ones(6, 1, 6, 6, dtype=torch.bool)
    mask[0] = False
    gram = moments(terms, target, mask).numpy()
    assert np.isnan(gram[0]).all()
    gains, report = calibrate(gram[1:].astype(float))
    assert report["out_of_fold"] < report["uncalibrated"] * 0.01
    np.testing.assert_allclose(gains[:, 0], 1.3, atol=0.025)
    np.testing.assert_array_equal(gains[20], gains[21])
    with pytest.raises(ValueError, match="finite"):
        calibrate(gram)


def test_spatial_constraints_do_not_clamp_signed_winds():
    """Enforce the same moisture limits for both learned comparisons."""
    raw = torch.zeros(2, 28, 4, 4)
    delta = torch.full_like(raw, -1)
    delta[:, 25] = 1.0
    out = physical_grid(raw, delta, torch.tensor(2.0))
    assert out[:, [4, 9, 14, 19, 26]].eq(0).all()
    assert out[:, 25].eq(-2).all() and out[:, 20].eq(-2).all()
    assert not raw.any()


def test_bootstrap_preserves_pairs_and_takes_roots_after_averaging():
    """Compute percent reduction on mean errors with exactly paired storm draws."""
    values = np.array([[1.0, 0.25, 0.16], [9.0, 2.25, 1.44]])
    report = paired_reductions(values, True)
    assert report["raw"] == pytest.approx(np.sqrt(5))
    assert report["corrected_vs_control"]["reduction_pct"] == pytest.approx(20.0)
    np.testing.assert_allclose(report["corrected_vs_raw"]["ci95_pct"], [60, 60])
    assert report["corrected_vs_raw"]["improved_storms"] == 2


def test_summary_uses_common_verification_and_equal_cyclone_weights():
    """Prevent storms with frequent images from dominating the comparison."""
    frame = pd.DataFrame(
        {
            "snapshot_id": list("abcd"),
            "sample_id": [1, 1, 2, 3],
            "storm_id": list("aabc"),
            "ri_label": [1, 1, 0, 0],
        }
    )
    raw = np.repeat(np.array([2, 4, 7, np.nan])[:, None], 28, axis=1)
    archive = dict(
        raw=raw,
        control=raw * 0.8,
        corrected=raw * 0.7,
        core_raw=raw,
        core_control=raw * 0.8,
        core_corrected=raw * 0.7,
        channels=OUTPUTS,
        scales=np.ones(28),
        snapshot_id=frame.snapshot_id,
        sample_id=frame.sample_id,
    )
    report = summarize(frame, archive)["full_grid"]
    assert report["all"]["raw"] == 5
    assert report["all"]["storms"] == 2 and report["ri_all"]["storms"] == 1
    assert report["queries"] == 3 and report["forecasts"] == 2
    assert report["ri_all"]["raw"] == 3
    frame["sample_index"] = [0, 0, 1, 2]
    frame["lead_from_as_of_hours"] = [18, 12, 6, 10]
    mask = np.zeros((3, 1, 2, 5), dtype=bool)
    mask[0, :, :, :4] = True
    mask[1, :, :, :3] = True
    subsets = sensitivity(frame, archive, mask)
    assert subsets["lead_6_to_12h"]["queries"] == 2
    assert subsets["lead_above_12_to_24h"]["all"]["raw"] == 2
    assert subsets["overlap_at_least_80pct"]["forecasts"] == 1
    assert subsets["overlap_at_least_80pct"]["all"]["raw"] == 3
    archive["corrected"][1, 0] = np.nan
    with pytest.raises(ValueError, match="Unpaired"):
        summarize(frame, archive)


def test_exported_maps_reproduce_full_and_core_errors(tmp_path, monkeypatch):
    """Verify all variables independently and reject a changed core score."""
    monkeypatch.setattr(paths, "WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr(field_verify, "ROOT", tmp_path)
    out = tmp_path / "test"
    out.mkdir()
    frame = pd.DataFrame(
        dict(
            storm_id=["a", "b"],
            snapshot_id=["f", "g"],
            sample_id=["x", "y"],
            as_of_time=["before", "before"],
            valid_time=["after", "after"],
            sample_index=[0, 1],
            ri_label=[1, 0],
        )
    )
    frame.to_csv(out / "queries.csv", index=False)
    centers = np.array([[179.9, 10], [10, 48]])
    np.savez(out / "predictors.npz", centers=centers)
    np.savez(out / "verification.npz", mask=np.ones((2, 1, 32, 32), bool))
    raw = np.zeros((2, 28, 32, 32), np.float32)
    np.save(out / "analysis.npy", raw)
    np.save(out / "forecast.npy", raw)
    disk = core_mask(centers, "cpu").numpy()
    fields = raw + disk
    with _netcdf(out / "fields.nc", frame, centers) as archive:
        for j, var in enumerate(OUTPUTS):
            archive[var][:] = fields[:, j]
    saved = dict(
        channels=OUTPUTS,
        sample_id=frame.sample_id.to_numpy(dtype=str),
        snapshot_id=frame.snapshot_id.to_numpy(dtype=str),
        increment_sd=fields.std((2, 3), ddof=1),
        corrected=np.square(fields).mean((2, 3)),
        core_corrected=np.ones((2, 28)),
    )
    np.savez(out / "field_errors.npz", **saved)
    record = field_verify.verify("cpu", out)
    assert record["spatially_varying_maps"] == 56
    assert record["max_core_relative_error"] == 0
    assert record["extrema_mae"]["wind_ms"]["estimate"] == pytest.approx(np.sqrt(2))
    assert record["extrema_mae"]["ri_pressure_hpa"]["storms"] == 1
    saved["core_corrected"][0, 0] = 0
    np.savez(out / "field_errors.npz", **saved)
    with pytest.raises(AssertionError):
        field_verify.verify("cpu", out)


def test_refit_preserves_pairs_and_excludes_images_from_control():
    """Verify the replay recipe permits new weights only under the original settings."""
    from aifs_tcint.fields.spatial.__main__ import _check_schedule, training_options

    pair = dict(
        control=dict(name="ctrl", epoch=5, sha256="weights"),
        observed=dict(name="obs", epoch=3, sha256="fit"),
        supplement="geo",
        prior_abi="earlier",
        training=dict(
            seed=7,
            epochs=14,
            architecture=dict(width=64, depth=2, operators=True, dropout=0.1),
        ),
    )
    control = training_options(pair, "control")
    assert not control["prior_abi"] and not control["supplement"]
    assert "epoch" not in control and control["epochs"] == 14
    measured = training_options(pair, "observed")
    assert measured["prior_abi"] and measured["supplement"]
    refit = pair | {"control": dict(name="ctrl", epoch=4, sha256="new")}
    _check_schedule({"pairs": [refit]}, [pair])
    with pytest.raises(ValueError, match="schedule"):
        _check_schedule({"pairs": [refit]}, [pair | {"observed": dict(name="other")}])
    with pytest.raises(ValueError, match="archive"):
        _check_schedule({"pairs": [refit]}, [pair | {"supplement": "different"}])


def test_fresh_observations_must_revise_the_same_forecast():
    """Exclude elapsed time alone, disappeared scenes and unchanged issue identities."""
    from aifs_tcint.fields.spatial.scores import _revision_pairs

    frame = pd.DataFrame(
        dict(
            sample_id=list("abccba"),
            snapshot_id=list("123456"),
            storm_id=list("abddba"),
            valid_time=[1, 2, 3, 3, 2, 1],
            as_of_time=["2023-06-12T12:00Z"] * 3 + ["2023-06-12T09:00Z"] * 3,
        )
    )
    records = pd.DataFrame(
        dict(fix=["x"] * 6, geo=["new", None, "a", "a", "cloud", "old"], pmw=None, sar=None),
        index=frame.snapshot_id,
    )
    first, before, after = _revision_pairs(frame, records)
    np.testing.assert_array_equal(first, [5, 4, 3])
    np.testing.assert_array_equal(before, [5])
    np.testing.assert_array_equal(after, [0])
    frame.loc[5, "valid_time"] = 4
    with pytest.raises(ValueError, match="validity"):
        _revision_pairs(frame, records)


def test_coverage_counts_distinct_maps_repeated_issues_and_missing_storms():
    """Keep unmatched storms in the issuance count and prevent temporal overlap."""
    from aifs_tcint.fields.spatial.scores import coverage

    queries = pd.DataFrame(
        dict(
            storm_id=["a", "a", "a", "b"],
            task_id=["x", "x", "y", "z"],
            sample_index=[0, 0, 1, 2],
            sample_id=["first", "first", "second", "third"],
            storm_temporal_role=["fit"] * 4,
        )
    )
    mask = np.zeros((3, 1, 2, 2), dtype=bool)
    mask[0, 0, 0, 1] = True
    assert coverage(queries, mask)["fit"] == dict(
        issued_storms=2,
        issued_queries=4,
        cycles=3,
        storms=1,
        queries=2,
        forecasts=1,
        unmatched_storms=["b"],
    )
    queries.loc[0, "storm_temporal_role"] = "test"
    with pytest.raises(ValueError, match="multiple temporal"):
        coverage(queries, mask)


def test_cold_cloud_offset_is_directional_and_missing_scans_do_nothing():
    """Displace the forecast toward cold cloud only on the observation branch."""
    zeros = torch.zeros(2, 28, 32, 32)
    history = (zeros, zeros, zeros)
    ops = torch.zeros(2, 4, 28, 32, 32)
    ops[:, 0] = 1
    step = torch.ones(2)
    scans = torch.zeros(2, 1, 32, 32)
    scans[0, 0, 15:17, 18:20] = 1
    scans[1] = scans[0].flip(-1)
    before = basis(zeros, ops, step, history, None)
    missing = basis(zeros, ops, step, history, torch.zeros_like(scans))
    after = basis(zeros, ops, step, history, scans)
    torch.testing.assert_close(before, missing)
    torch.testing.assert_close(after[:, :, :-1], before[:, :, :-1])
    east, west = after[:, :, -1]
    torch.testing.assert_close(east, -west)
    assert east[0, 15, 15] > east[0, 0, 0] > 0


def test_control_calibration_never_reads_clouds_and_preserves_history_order():
    """Use forecast-only indices for the three AIFS history terms across reissues."""
    from types import SimpleNamespace

    from aifs_tcint.fields.spatial.replay import PairedEnsemble

    model = PairedEnsemble.__new__(PairedEnsemble)
    plane = torch.arange(2.0)[:, None, None, None].expand(-1, 28, 32, 32)
    model.bank = SimpleNamespace(
        sample=torch.tensor([1, 0, 1]),
        history={"lagged": plane + 2, "prior1": plane + 4, "background": plane},
        stencils=torch.ones(2, 4, 28, 32, 32),
    )
    model.tiles = SimpleNamespace(steps=torch.tensor([1, 4]))
    rows = torch.tensor([1, 2, 0])
    prediction = torch.zeros(3, 28, 32, 32)
    terms = model.terms(rows, "control", prediction)
    torch.testing.assert_close(terms[1], terms[2])
    assert terms[:, 0, 5:8, 0, 0].tolist() == [
        [0.0, 2.0, 4.0],
        [1.0, 3.0, 5.0],
        [1.0, 3.0, 5.0],
    ]
    assert not terms[:, :, -1].any()
    cloud = torch.zeros(3, 26, 32, 32)
    cloud[2, 5, 16:18, 20:22] = 1
    model.bank.observations = SimpleNamespace(index=torch.arange(3), satellite=cloud)
    observed = model.terms(rows, "observed", prediction)
    torch.testing.assert_close(observed[:, :, :-1], terms[:, :, :-1])
    assert observed[:, 0, -1, 15, 15].gt(0).tolist() == [False, True, False]


def test_extrema_use_only_the_intersection_with_the_analysis():
    """Prevent a peak outside common support from influencing the physical scores."""
    fields = torch.tensor([[[[3.0, 100.0]], [[4.0, 7.0]], [[99800.0, 92000.0]]]]).repeat(
        2, 1, 1, 1
    )
    mask = torch.tensor([[[[True, False]]], [[[False, False]]]])
    actual = field_verify.extrema(fields, mask)
    assert actual[0].tolist() == [5.0, 998.0]
    assert actual[1].isnan().all()
