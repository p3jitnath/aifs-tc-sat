"""Test spatial observation profiles and independent rapid-intensification alerts."""

import numpy as np
import pandas as pd
import pytest
import torch

from aifs_tcint.fields.spatial.risk import _loss, _normalize, cloud_profile, risk_scores


def test_cloud_profiles_exclude_missing_pixels_and_retain_asymmetry():
    """A rotated storm has the same radial means and first-harmonic amplitudes."""
    images = np.ones((3, 8, 24, 24), np.float32)
    images[0, 0, :, 12:] = 4.0
    images[1] = np.rot90(images[0], axes=(-2, -1))
    images[2, -1] = 0
    profile = cloud_profile(images)
    np.testing.assert_allclose(profile[0], profile[1], atol=1e-7)
    np.testing.assert_allclose(profile[0, ::14], 2.5)
    assert (profile[0, 7::14] > 0).all() and np.isnan(profile[2]).all()


def test_control_excludes_both_observation_groups():
    """A blank observation input never exposes the missing-value pattern."""
    inputs = [torch.randn(6, 2) for _ in range(3)]
    stats = [(torch.ones(2), torch.ones(2)) for _ in inputs]
    inputs[1][0] = float("nan")
    control = _normalize(inputs, stats, False)
    full = _normalize(inputs, stats, True)
    torch.testing.assert_close(control[0], full[0])
    assert not control[1].any() and not control[2].any()
    assert full[1].isfinite().all() and full[2].any()


def test_missing_outcome_has_no_effect_on_event_or_change_gradients():
    """Only intensity error remains when the exact 24-hour target is unavailable."""
    head = torch.ones(3, 10, requires_grad=True)
    targets = torch.zeros(3, 4)
    targets[0, 2:] = float("nan")
    targets[1, 2:] = torch.tensor([1.0, 35.0])
    _loss(head, targets).backward()
    assert head.grad.isfinite().all()
    assert head.grad[0, :2].abs().sum() > 0 and not head.grad[0, 2:].any()
    assert head.grad[1, 2] < 0 and head.grad[2, 2] > 0


def test_risk_scores_equalise_storm_weights_and_count_unique_events():
    """Keep repeated images for scoring and count a storm's positive time only once."""
    frame = pd.DataFrame(
        dict(
            storm_id=list("aabbc"),
            valid_time=[1, 1, 1, 2, 1],
            ri_label=[1, 1, 0, np.nan, 0],
            control=[0.1] * 5,
            observed=[0.5, 0.5, 0.1, 0.1, 0.3],
            previous=[0.1] * 5,
            updated=[0.5, 0.5, 0.1, 0.1, 0.3],
        )
    )
    report = risk_scores(frame, 0.2)
    assert report["times"] == 1 and report["positives"] == 2
    assert report["updated"]["precision"] == pytest.approx(0.5)
    assert report["updated"]["brier"] == pytest.approx((0.25 + 0.01 + 0.09) / 3)
    assert report["updated_vs_previous"]["improved"] == 1
    frame.loc[0, "updated"] = 1.1
    with pytest.raises(ValueError, match="probability"):
        risk_scores(frame, 0.2)


def test_cloud_history_dropout_preserves_current_profiles_and_inputs():
    """Withhold whole change profiles per example and keep the archive immutable."""
    from aifs_tcint.fields.spatial.risk import _sample_inputs

    values = [torch.ones(64, k) for k in (3, 4, 84)]
    index = torch.arange(64)
    xs = _sample_inputs(values, index, torch.Generator().manual_seed(7))
    assert all(x.eq(1).all() for x in values)
    assert all(x.eq(1).all() for x in xs[:-1])
    assert xs[-1][:, :42].eq(1).all()
    assert xs[-1][:, 42:].sum(1).unique().tolist() == [0, 42]


def test_paired_scans_require_the_same_snapshot_and_minimum_time_gap():
    """Discard missing, simultaneous and too-recent infrared comparisons."""
    from aifs_tcint.fields.spatial.updates import paired_scans

    now = pd.Timestamp("2020-07-04", tz="UTC")
    current = pd.Series([now] * 3, index=[0, 2, 3])
    acquired = now - pd.to_timedelta([45, 60, 44, 0], unit="min")
    keep = paired_scans(current, np.arange(4), acquired)
    np.testing.assert_array_equal(keep, [True, False, False, False])


def test_paired_precision_matches_explicit_storm_draws_including_ties():
    """Reproduce weighted AP when scores tie and some replicates lack RI."""
    from sklearn.metrics import average_precision_score

    from aifs_tcint.fields.spatial.risk import precision_intervals

    frame = pd.DataFrame(
        dict(
            storm_id=list("aaabbbc"),
            ri_label=[1, 0, 1, 0, 0, np.nan, 0],
            control=[0.8, 0.8, 0.2, 0.9, 0.2, 0.4, 0.3],
            observed=[0.6, 0.8, 0.9, 0.4, 0.8, 0.7, 0.1],
        )
    )
    frame["previous"] = frame["control"]
    frame["updated"] = frame["observed"]
    actual = precision_intervals(frame, 100)
    known = frame.dropna()
    codes = pd.factorize(known.storm_id, sort=True)[0]
    diff = []
    for row in np.random.default_rng(42).integers(0, 3, (100, 3)):
        if 0 not in row:
            continue
        weights = np.bincount(row, minlength=3)[codes] / np.bincount(codes)[codes]
        values = [
            average_precision_score(known.ri_label, known[k], sample_weight=weights)
            for k in ("observed", "control")
        ]
        diff.append(values[0] - values[1])
    assert actual["replicates"] == len(diff) < 100
    np.testing.assert_allclose(
        actual["updated_vs_previous"]["ci95"], np.quantile(diff, [0.025, 0.975])
    )
    assert actual["updated_vs_previous"] == actual["observed_vs_control"]
    with pytest.raises(ValueError, match="RI event"):
        precision_intervals(frame.assign(ri_label=0))
