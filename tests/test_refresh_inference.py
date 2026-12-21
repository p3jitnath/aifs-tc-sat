"""Check paired forecast identities, observation masking and the freeze boundary."""

import numpy as np
import pandas as pd
import pytest
import torch

from aifs_tcint.fields.field_archive import digest
from aifs_tcint.fields.refresh import experiment, inference
from aifs_tcint.fields.refresh.dataset import Forecasts
from aifs_tcint.fields.refresh.features import Predictors, updated_profile
from aifs_tcint.fields.refresh.network import Adaptor
from aifs_tcint.fields.refresh.ranks import fit_ranks


def test_paired_terms_require_both_sensors_for_interaction():
    """A missing stream must contribute neither a main effect nor an interaction."""
    torch.manual_seed(112)
    initial, fix, image, joint = torch.randn(4, 3, 28, 4, 4)
    parts = inference.paired_terms(initial, joint, fix, image)
    torch.testing.assert_close(parts.sum(2), joint - initial)
    alone = inference.paired_terms(initial, fix, fix, initial)
    assert not torch.count_nonzero(alone[:, :, 1:])
    torch.testing.assert_close(alone[:, :, 0], fix - initial)


def _forecasts():
    """Include a missing case and single-source cases in one forecast batch."""
    torch.manual_seed(8)
    raw = torch.rand(4, 28, 32, 32)
    raw[:, 22] = 100000 + 50 * raw[:, 22]
    frame = pd.DataFrame(dict(anchor_lead_hours=[12, 18, 24, 24]))
    maps = torch.randn(4, 192, 32, 32)
    maps[0] = 0
    maps[1, :32] = 0
    maps[2, 32:] = 0
    inputs = Predictors(
        maps,
        (0, 2, 32),
        192,
        torch.randn(4, 8),
        np.zeros((4, 2)),
        pd.DataFrame(dict(wind=[False, True, False, True], infrared=False)),
    )
    mask = torch.ones_like(raw[:, :1], dtype=torch.bool)
    state = dict(
        scales=torch.ones(1, 28, 1, 1),
        ranks=fit_ranks(raw, inputs.initial, raw, mask),
        satellite_ranks=fit_ranks(
            raw, torch.cat([inputs.initial, updated_profile(inputs)], 1), raw * 1.1, mask
        ),
        wind_weight=0.6,
    )
    return Forecasts(frame, raw, raw.clone(), inputs), state


def test_replay_without_analysis_or_label_inputs(confined_tmp, monkeypatch):
    """Enforce identical postprocessing on all forecast arms with missing observations."""
    monkeypatch.setattr(inference, "OUT", confined_tmp)
    forecasts, state = _forecasts()
    model = Adaptor(192)
    torch.nn.init.normal_(model.head[-1].weight, std=0.01)
    path = confined_tmp / "models" / "scheduled" / "weights.pt"
    path.parent.mkdir(parents=True)
    torch.save(model.state_dict(), path)
    member = dict(file=path.name, sha256=digest(path), recipe=dict(blend=0.45))
    ensemble = dict(clock="scheduled", members=[member])
    common, terms = inference.changes(forecasts, state, ensemble, "scheduled", "development")
    spec = dict(method="shared", gains=[[1, 1, 1]], detail=np.full((28, 8), 0.05).tolist())
    result = inference.predictions(forecasts, common, terms, state, spec)
    for key in ("fixes", "satellite", "held"):
        assert torch.equal(result["fresh"][0], result[key][0])
    for k, key in enumerate(("satellite", "fixes"), start=1):
        assert torch.equal(result["fresh"][k], result[key][k])
    assert not torch.equal(result["fresh"][3], result["held"][3])
    assert (result["fresh"][:, 25] <= result["fresh"][:, 24]).all()
    assert (result["fresh"][:, [4, 9, 14, 19, 26]] >= 0).all()
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights"):
        inference.load_weights(ensemble, member, "cpu")


def test_replay_rejects_changed_calibration_or_reference(confined_tmp, monkeypatch):
    """Require the exact same model definition validated on development storms."""
    base = confined_tmp / "reference"
    lock = confined_tmp / "freeze.json"
    monkeypatch.setattr(experiment, "PRIMARY", base)
    monkeypatch.setattr(experiment, "FREEZE", lock)
    monkeypatch.setattr(experiment, "OUT", confined_tmp)
    experiment.write_record(base / "freeze.json", dict(model=1))
    reference = digest(base / "freeze.json")
    frozen = dict(ensemble=dict(reference_sha256=reference), initial_weight=0.2)
    experiment.write_record(lock, frozen)
    _, identity = experiment.frozen("development")
    with pytest.raises(FileNotFoundError):
        experiment.frozen("test")
    experiment.write_record(
        confined_tmp / "replay" / "development" / "scores.json", dict(freeze_sha256=identity)
    )
    assert experiment.frozen("test") == (frozen, identity)
    experiment.write_record(lock, dict(frozen, initial_weight=0.3))
    with pytest.raises(ValueError, match="same freeze"):
        experiment.frozen("test")
    experiment.write_record(base / "freeze.json", dict(model=2))
    with pytest.raises(ValueError, match="reference ensemble"):
        experiment.frozen("development")
