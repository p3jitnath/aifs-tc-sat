"""Exercise storm weighting, paired learning and separation of fitting years."""

import numpy as np
import pandas as pd
import pytest
import torch

from aifs_tcint.fields.refresh.dataset import Forecasts
from aifs_tcint.fields.refresh.features import Predictors
from aifs_tcint.fields.refresh.network import Geometry
from aifs_tcint.fields.refresh.training import Recipe, robust_loss, storm_weights, train_member


def test_robust_loss_keeps_small_signals_and_limits_large_cases():
    """Near zero the map penalty is linear in MSE and has a finite gradient."""
    errors = torch.tensor([0.0, 1e-6, 1.0, 99.0], requires_grad=True)
    loss = robust_loss(errors, 0.55)
    assert torch.equal(errors, robust_loss(errors, 0))
    torch.testing.assert_close(loss[:2], errors[:2])
    assert loss[2] < loss[3] < errors[3]
    loss.sum().backward()
    assert torch.isfinite(errors.grad).all()
    assert errors.grad[0] == 1
    assert 0 < errors.grad[-1] < errors.grad[-2] < 1
    with pytest.raises(ValueError, match="nonnegative"):
        robust_loss(errors, -1)


def test_balance_is_partial_and_clipped():
    """Long tracks have less weight per forecast but retain their representation."""
    storms = pd.Series(["A"] * 4 + ["B"])
    ids = torch.arange(5)
    partial = storm_weights(storms, ids, 0.5)
    assert partial[4] == partial[0] * 2
    assert partial.mean() == pytest.approx(1)
    torch.testing.assert_close(storm_weights(storms, ids, 0), torch.ones(5))
    clipped = storm_weights(pd.Series(["A"] * 99 + ["B"]), torch.arange(100), 1)
    assert clipped.max() == 4 and clipped.min() >= 0.25


def _synthetic():
    """Build a small crop set for fast CPU optimisation."""
    torch.manual_seed(22)
    n = 8
    frame = pd.DataFrame(dict(storm_id=["A", "B"] * 4, storm_temporal_role="fit"))
    presence = pd.DataFrame(
        dict(fix=[True, False] * 4, wind=[False, True] * 4, infrared=True, previous=False)
    )
    maps = torch.randn(n, 48, 8, 8).bfloat16()
    predictors = Predictors(
        maps, (0, 2, 32), 40, torch.empty(n, 0), np.zeros((n, 2)), presence
    )
    raw = torch.rand(n, 28, 8, 8)
    forecasts = Forecasts(frame, raw, raw * 0.99, predictors)
    scales = torch.ones(1, 28, 1, 1)
    geometry = Geometry(raw, forecasts.control, scales, predictors)
    truth = raw * 1.05
    mask = torch.ones(n, 1, 8, 8, dtype=torch.bool)
    return geometry, forecasts, truth, mask, scales


def test_label_roles_block_fitting():
    """Optimisation must fail even when only one case comes from calibration."""
    inputs = _synthetic()
    inputs[1].frame.loc[2, "storm_temporal_role"] = "calibration"
    with pytest.raises(ValueError, match="fitting storms"):
        train_member(*inputs, Recipe(77, 3))


def test_empty_updates_and_seeded_training():
    """Exercise the entire training loss and confirm evaluation mode and repeatability."""
    inputs = _synthetic()
    recipe = Recipe(52, 3, "wavelet", 0.2, 0.015)
    first = train_member(*inputs, recipe, batch=4)
    second = train_member(*inputs, recipe, batch=4)
    assert not first.training and not any(p.requires_grad for p in first.parameters())
    torch.testing.assert_close(first.state_dict(), second.state_dict())
    assert first.head[-1].weight.abs().sum() > 0
    inputs[1].inputs.coverage.loc[:, :] = False
    with pytest.raises(ValueError, match="Missing all"):
        train_member(*inputs, recipe)


def test_training_only_weather_reconstruction():
    """Fit an intermediate error and export a model that needs no such labels."""
    inputs = _synthetic()
    recipe = Recipe(65, 3, auxiliary=0.45, block=3)
    with pytest.raises(ValueError, match="reconstruction labels"):
        train_member(*inputs, recipe)
    truth, mask = inputs[2:4]
    support = mask.clone()
    support[0] = False
    target = truth.bfloat16()
    trained = train_member(*inputs, recipe, batch=4, intermediate=(target, support))
    assert trained.auxiliary is None
    assert not any("auxiliary" in name for name in trained.state_dict())
    estimate = inputs[0].predict(trained, torch.arange(4), 1)
    assert estimate.shape == truth[:4].shape and torch.isfinite(estimate).all()
    changed = target.clone()
    changed[0] = 4
    other = train_member(*inputs, recipe, batch=4, intermediate=(changed, support))
    torch.testing.assert_close(trained.state_dict(), other.state_dict())


def test_reconstruction_rejects_other_years_and_clocks():
    """Require contemporaneous historical labels from the fitting period."""
    from aifs_tcint.fields.refresh.dataset import reconstruction

    frame = pd.DataFrame(dict(storm_temporal_role=["fit", "calibration"], remaining=[6, 6]))
    with pytest.raises(ValueError, match="fitting cases"):
        reconstruction(frame, torch.ones(28))
    with pytest.raises(ValueError, match="six hours"):
        reconstruction(frame.iloc[:1].assign(remaining=12), torch.ones(28))
