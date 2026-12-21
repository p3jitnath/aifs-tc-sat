"""Stress-test late delivery of new observations on the six-hour schedule."""

import json
from datetime import datetime, timedelta

import numpy as np
import torch

from ...paths import confine
from ..field_archive import digest
from . import dataset, experiment, inference
from .features import _scene_indices, departures
from .reference import OUT
from .reports import operational
from .scenes import platform
from .scores import verify

MARGIN = timedelta(minutes=15)


def _ready(row, product, cutoff):
    """Require every member of a cached group to precede the delivery cutoff."""
    sat = platform(row.cycle, row.update_x)
    path = confine(OUT / product / f"g{sat}-{row.cycle:%Y%m%d%H}.npz")
    if not path.is_file():
        return False
    with np.load(path) as archive:
        times = np.atleast_1d(archive["created"])
        return bool(len(times)) and all(datetime.fromisoformat(t) <= cutoff for t in times)


def delayed_inputs(forecasts, period, margin=MARGIN):
    """Keep the reissue time fixed and admit updates ready before an earlier cutoff.

    Parameters
    ----------
    forecasts : Forecasts
        Scheduled reissues with current wind and infrared planes.
    period : str
        Archive used for the original reissues.
    margin : datetime.timedelta, optional
        Extra delivery time beyond the nominal dissemination margins for
        operational reports and beyond the GOES product creation time.

    Returns
    -------
    Forecasts
        Unchanged initial information and forecast geometry. Marine and
        aircraft reports fall back to the latest eligible fix. A late GOES
        product masks its entire group, including derived planes. This stress
        test does not replace missing imagery with an older scan.
    """
    frame, inputs = forecasts.frame, forecasts.inputs
    if margin < timedelta(0) or (frame.issued - margin <= frame.initial).any():
        raise ValueError("Delivery cutoff must follow the initial forecast")
    if inputs.boundary != 192:
        raise ValueError("Expected the frozen single-scan predictors")
    cutoff = frame.assign(issued=frame.issued - margin)
    fixes = operational(cutoff, period, "scheduled")
    updates, _, _ = departures(fixes, frame.anchor_lead_hours.to_numpy(), frame.age.to_numpy())
    maps = inputs.maps.clone()
    maps[:, :32] = torch.as_tensor(updates, device=maps.device, dtype=torch.float32)[
        :, :, None, None
    ]
    coverage = inputs.coverage.assign(fix=fixes.hours > 0, source=fixes.source)
    keys, issues = _scene_indices(frame, period, True)
    for product, column, block in (
        ("winds", "wind", slice(32, 172)),
        ("infrared", "infrared", slice(172, 188)),
    ):
        ready = np.array([_ready(r, product, r.issued - margin) for r in issues.itertuples()])
        available = ready[keys]
        coverage[column] &= available
        maps[torch.as_tensor(~available, device=maps.device), block] = 0
    return forecasts._replace(inputs=inputs._replace(maps=maps, coverage=coverage))


@torch.inference_mode()
def stress(period="test", device="cuda"):
    """Score the delayed inputs under the original six-hour model and calibration.

    Parameters
    ----------
    period : str, optional
        Replay archive containing the original comparison.
    device : str, optional
        Inference device.

    Returns
    -------
    dict
        Matched field errors with the additional delivery margin. The raw
        and held errors must reproduce the original per-forecast arrays.
    """
    record, identity = experiment.frozen(period)
    root = confine(OUT / "replay" / period, must_exist=True)
    primary = json.loads((root / "scores.json").read_text())
    path = root / "scheduled/errors.npz"
    if (
        identity != primary["freeze_sha256"]
        or digest(path) != primary["clocks"]["scheduled"]["audit_sha256"]
    ):
        raise ValueError("Missing or inconsistent scheduled comparison")
    ensemble = record["ensemble"]
    state = inference.load_weights(ensemble, ensemble["state"], device)
    forecasts, base = dataset.replay_inputs(period, "scheduled", device, state)
    delayed = delayed_inputs(forecasts, period)
    initial, terms = inference.changes(delayed, state, ensemble, "scheduled", period)
    baseline = torch.lerp(base, initial, record["initial_weight"])
    fields = inference.predictions(
        delayed, baseline, terms, state, record["calibration"]["scheduled"]
    )
    truth, mask = dataset.analysis(delayed.frame, period, device)
    scores, audit = verify(delayed, fields, truth, mask, state["scales"])
    with np.load(path) as expected:
        for key in ("sample_id", "issued", "scales", "raw", "held"):
            np.testing.assert_array_equal(audit[key], expected[key])
    return dict(
        freeze_sha256=identity,
        period=period,
        additional_delivery_minutes=int(MARGIN.total_seconds() / 60),
        coverage=scores["coverage"],
        full_grid=scores["full_grid"],
        ri_full_grid=scores["rapid_intensification"]["full_grid"],
    )


if __name__ == "__main__":
    summary = stress()
    experiment.write_record(OUT / "replay/test/latency.json", summary)
    print(summary)
