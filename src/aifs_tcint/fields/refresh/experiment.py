"""Fit on 2016–22, calibrate on 2023 and replay with the same locked settings."""

import json

import torch

from ...paths import confine
from ..field_archive import digest
from ..spatial.freshness import PRIMARY
from . import calibration, dataset, inference, probability
from .reference import OUT
from .training import Recipe, _checkpoint, train

FIT = OUT / "models" / "scheduled" / "fit.json"
FREEZE = OUT / "freeze.json"
MEMBERS = (
    Recipe(101, 46, single=0, auxiliary=0.45),
    Recipe(156, 46, "wavelet", 0.24, single=0.08, auxiliary=0.60, block=5),
    Recipe(
        41,
        52,
        "wavelet",
        0.28,
        balance=0.65,
        robust=0.28,
        single=0.03,
        auxiliary=0.30,
        block=4,
    ),
    Recipe(403, 51, "cosine", 0.26, robust=0.6, blend=0.55, single=0.04, auxiliary=0.50),
    Recipe(
        696, 46, "wavelet", 0.24, tail=0.012, blend=0.55, single=0.08, auxiliary=0.40, block=4
    ),
    Recipe(301, 54, balance=0.5, robust=0.35, single=0.10, auxiliary=0.65, block=5),
)


def write_record(path, record):
    """Publish a complete finite JSON record under the workspace.

    Parameters
    ----------
    path : pathlib.Path
        Output location relative to the project root.
    record : dict
        Experiment metadata and scores.
    """
    path = confine(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pending")
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def fit(device="cuda"):
    """Fit all ensemble members on the public six-hour schedule.

    Parameters
    ----------
    device : str, optional
        Training device.
    """
    record = train("scheduled", MEMBERS, history=False, device=device)
    record["reference_sha256"] = digest(confine(PRIMARY / "freeze.json"))
    write_record(FIT, record)
    fit_probability(device)


def fit_probability(device="cuda"):
    """Extend a completed field fit with the separate probability update.

    Parameters
    ----------
    device : str, optional
        Device for constructing forecast profiles. The small probability
        models train on the CPU.
    """
    record = json.loads(confine(FIT).read_text())
    forecasts, _, _, state = dataset.fitting("scheduled", device, False)
    stored = inference.load_weights(record, record["state"], device)
    torch.testing.assert_close(stored["scales"], state["scales"])
    weights = probability.fit(forecasts)
    record["probability"] = _checkpoint(confine(FIT.parent / "probability.pt"), weights)
    record["probability"].update(seeds=list(probability.SEEDS), weight=weights["weight"])
    write_record(FIT, record)
    print("RI update", record["probability"], flush=True)


def _verify_reference(ensemble):
    """Reject a different first-stage ensemble during calibration or replay."""
    if digest(confine(PRIMARY / "freeze.json")) != ensemble["reference_sha256"]:
        raise ValueError("The reference ensemble has changed")


def _inputs(period, clock, device, ensemble, mix):
    """Apply a common initial-only prediction before any observation response."""
    state = inference.load_weights(ensemble, ensemble["state"], device)
    forecasts, base = dataset.replay_inputs(period, clock, device, state)
    initial, terms = inference.changes(forecasts, state, ensemble, clock, period)
    return forecasts, torch.lerp(base, initial, mix), terms, state


@torch.inference_mode()
def _calibrate(clock, device, ensemble, mix):
    """Estimate observation responses using the calibration rows only."""
    period = "development"
    forecasts, base, terms, state = _inputs(period, clock, device, ensemble, mix)
    frame = forecasts.frame
    truth, mask = dataset.analysis(frame, period, device)
    spec = calibration.calibrate(frame, base, terms, truth, mask, state["scales"], width=7)
    spec["detail"] = calibration.detail_gains(frame, base, truth, mask, state["scales"])
    print(clock, spec["method"], spec["leave_one_storm_out_pct"], flush=True)
    return spec


def freeze(device="cuda"):
    """Lock the weights, response gains and verification comparison.

    Parameters
    ----------
    device : str, optional
        Inference device.

    Notes
    -----
    The initial-only network contributes one fifth of the forecast in both
    arms, based on 2023 held error. The other four fifths are split between
    the earlier AIFS-only and initial-observation forecasts. Nominal CARQ
    sensitivity uses exactly the public schedule's model and calibration.
    """
    ensemble = json.loads(confine(FIT).read_text())
    _verify_reference(ensemble)
    inference.load_weights(ensemble, ensemble["probability"], "cpu")
    mix = 0.20
    gains = {k: _calibrate(k, device, ensemble, mix) for k in ("archived", "scheduled")}
    record = dict(ensemble=ensemble, initial_weight=mix, calibration=gains)
    write_record(FREEZE, record)
    print("Freeze SHA-256", digest(confine(FREEZE)), flush=True)


def frozen(period):
    """Check the first-stage identity and the pre-test calibration record.

    Parameters
    ----------
    period : str
        Development or test.

    Returns
    -------
    tuple
        Frozen experiment definition and its checksum.
    """
    if period not in ("development", "test"):
        raise ValueError("Unknown evaluation period")
    path = confine(FREEZE, must_exist=True)
    record = json.loads(path.read_text())
    _verify_reference(record["ensemble"])
    identity = digest(path)
    if period == "test":
        audit = confine(OUT / "replay" / "development" / "scores.json", must_exist=True)
        if json.loads(audit.read_text())["freeze_sha256"] != identity:
            raise ValueError("Calibration and evaluation must use the same freeze")
    return record, identity


@torch.inference_mode()
def forecast(period, clock, record, device="cuda"):
    """Issue paired field predictions before consulting verification data.

    Parameters
    ----------
    period, clock : str
        Archive and information cutoff.
    record : dict
        Frozen ensemble and calibration.
    device : str, optional
        Inference device.

    Returns
    -------
    tuple
        Forecast inputs, predicted maps by arm, and fitting scales.
    """
    forecasts, base, terms, state = _inputs(
        period, clock, device, record["ensemble"], record["initial_weight"]
    )
    key = "archived" if clock == "archived" else "scheduled"
    fields = inference.predictions(forecasts, base, terms, state, record["calibration"][key])
    return forecasts, fields, state["scales"]
