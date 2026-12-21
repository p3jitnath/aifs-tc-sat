"""Write the physical reissues and verify matched forecasts on each clock."""

import netCDF4 as nc
import numpy as np
import torch

from ...paths import confine
from ..field_archive import digest
from ..field_data import OUTPUTS
from ..field_replay import _netcdf
from . import inference, probability
from .dataset import analysis
from .experiment import forecast, frozen, write_record
from .reference import OUT
from .reports import CLOCKS
from .scores import verify


def export_maps(path, forecasts, fields, clock, arm, identity):
    """Write and read back all forecast cells, including unverified cases.

    Parameters
    ----------
    path : pathlib.Path
        Output NetCDF file within the project.
    forecasts : Forecasts
        Identifiers, locations and issue times for every original sample.
    fields : torch.Tensor
        Physical fields in the order of the AIFS export.
    clock, arm : str
        Timing experiment and observation condition.
    identity : str
        Checksum of the weights and calibration manifest.

    Returns
    -------
    str
        Checksum of the verified NetCDF file.
    """
    path = confine(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".pending.nc")
    frame = forecasts.frame.copy()
    issued = frame.initial if arm == "raw" else frame.issued
    frame["as_of_time"] = issued.map(lambda t: t.isoformat())
    if arm == "raw":
        frame["snapshot_id"] = frame.initial_snapshot
    elif clock != "archived":
        frame["snapshot_id"] = clock + "-" + frame.sample_id
    centers = forecasts.inputs.centres
    values = fields.cpu().numpy()
    with _netcdf(temporary, frame, centers) as output:
        output.observation_clock = clock
        output.forecast_arm = arm
        output.freeze_sha256 = identity
        start = output.createVariable("initial_time", str, ("query",))
        start[:] = frame.initial.map(lambda t: t.isoformat()).to_numpy(dtype=object)
        lead = output.createVariable("anchor_lead_hours", "i2", ("query",))
        lead[:] = frame.anchor_lead_hours.to_numpy()
        for i, name in enumerate(OUTPUTS):
            output[name][:] = values[:, i]
    with nc.Dataset(temporary, "r") as check:
        check.set_auto_mask(False)
        for key in ("sample_id", "storm_id", "snapshot_id", "as_of_time", "valid_time"):
            np.testing.assert_array_equal(check[key][:], frame[key].to_numpy())
        for i, name in enumerate(OUTPUTS):
            np.testing.assert_array_equal(check[name][:], values[:, i])
    temporary.replace(path)
    return digest(path)


@torch.inference_mode()
def replay(period, export=False, device="cuda"):
    """Run all clocks on the same original forecasts and verification cells.

    Parameters
    ----------
    period : str
        Development (2023 calibration) or test (2024–25 evaluation).
    export : bool, optional
        Store the raw run and the two non-nominal reissue comparisons.
        The nominal timing sensitivity is scored only.
    device : str, optional
        Inference device.

    Returns
    -------
    dict
        Performance and observation coverage for every timing experiment.
    """
    record, identity = frozen(period)
    root = confine(OUT / "replay" / period)
    report = dict(freeze_sha256=identity, period=period, clocks={}, exports={})
    ensemble = record["ensemble"]
    event = inference.load_weights(ensemble, ensemble["probability"], "cpu")
    reference = {}
    for clock in CLOCKS:
        directory = root / clock
        directory.mkdir(parents=True, exist_ok=True)
        forecasts, fields, scales = forecast(period, clock, record, device)
        if export and clock != "nominal":
            if clock == "archived":
                report["exports"]["raw.nc"] = export_maps(
                    root / "raw.nc", forecasts, fields["raw"], "initial", "raw", identity
                )
            for arm in ("held", "fresh"):
                report["exports"][f"{clock}/{arm}.nc"] = export_maps(
                    directory / f"{arm}.nc", forecasts, fields[arm], clock, arm, identity
                )
        probabilities = probability.predict(forecasts, period, event)
        table = directory / "probabilities.csv"
        probabilities.to_csv(table, index=False, float_format="%.17g")
        truth, mask = analysis(forecasts.frame, period, device)
        scores, audit = verify(forecasts, fields, truth, mask, scales)
        scores["ri_probability"] = probability.compare(
            probabilities, forecasts.frame, mask.any((1, 2, 3)).cpu().numpy()
        )
        scores["probabilities_sha256"] = digest(table)
        if clock == "archived":
            reference = {k: audit[k] for k in ("sample_id", "raw", "scales", "ri", "leads")}
        else:
            for key, values in reference.items():
                np.testing.assert_array_equal(audit[key], values)
        if clock == "scheduled":
            reference["held"] = audit["held"]
            reference["issued"] = audit["issued"]
        path = directory / "errors.npz"
        np.savez_compressed(path, **audit)
        scores["audit_sha256"] = digest(path)
        report["clocks"][clock] = scores
        print(period, clock, scores["full_grid"], flush=True)
        del fields, truth, mask, forecasts
    write_record(root / "scores.json", report)
    return report
