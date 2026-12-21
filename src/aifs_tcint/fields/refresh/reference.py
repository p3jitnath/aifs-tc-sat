"""Reconstruct the fixed AIFS-only control for a second-stage observation update."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ...paths import confine
from ..field_archive import digest
from ..field_replay import masked_errors
from ..spatial.freshness import PRIMARY, _replay_batches
from ..spatial.replay import PairedEnsemble, physical_grid
from ..spatial.updates import Observations
from .cases import update_cases

OUT = Path("outputs/field-v3")


def _observed(run, period, spec, folder):
    """Recover both earlier observed arms on the exact same update rows."""
    frame = update_cases(period)
    frame = frame[frame.storm_temporal_role.ne("fit")]
    indices = run.frame.index.get_indexer(frame.issue_row)
    order = np.argsort(indices)
    restore = np.argsort(order)
    weights = spec["calibration"]["observed"]["coefficients"]
    coefficients = torch.tensor(weights, device=run.tiles.raw.device)

    def forecast(positions):
        """Retain the batch shapes used in the archived numerical replay."""
        fields = []
        for part, count in _replay_batches(positions, len(run.rows)):
            rows = run.rows[torch.as_tensor(part, device=coefficients.device)]
            sample = run.bank.sample[rows]
            prediction = run._mean(rows, "observed")
            terms = run.terms(rows, "observed", prediction)
            delta = (terms * coefficients[None, :, :, None, None]).sum(2)
            grid = physical_grid(run.tiles.raw[sample], delta, run.tiles.scales)
            fields.append(grid[:count])
        return torch.cat(fields)

    for arm in ("fresh", "held", "scheduled"):
        if arm == "scheduled":
            age = frame.anchor_lead_hours.to_numpy() - 6
            result = run.tiles.raw.new_empty(len(frame), *run.tiles.raw.shape[1:])
            if not np.isin(age, [6, 12, 18]).all():
                raise ValueError("Unexpected remaining lead for the final update")
            for hours in (6, 12, 18):
                take = order[age[order] == hours]
                if not len(take):
                    continue
                run.bank.observations = Observations(
                    period,
                    run.tiles,
                    evolution=run.audit[0]["evolution"],
                    hold_initial=True,
                    fixed_age=hours,
                )
                result[torch.as_tensor(take, device=result.device)] = forecast(indices[take])
        else:
            if arm == "held":
                run.bank.observations = Observations(
                    period, run.tiles, evolution=run.audit[0]["evolution"], hold_initial=True
                )
            result = forecast(indices[order])[
                torch.as_tensor(restore, device=coefficients.device)
            ]
        if not torch.isfinite(result).all():
            raise ValueError("Invalid earlier reissue")
        if arm == "fresh":
            ids = run.bank.sample[run.rows[torch.as_tensor(indices, device=result.device)]]
            errors = masked_errors(result, run.labels.truth[ids], run.labels.mask[ids])
            with np.load(folder / "field_errors.npz") as original:
                np.testing.assert_allclose(
                    errors.cpu().numpy(), original["corrected"][indices], rtol=2e-5, atol=1e-18
                )
        path = confine(OUT / period / f"previous-{arm}.npy")
        temporary = path.with_suffix(".pending.npy")
        np.save(temporary, result.cpu().numpy())
        temporary.replace(path)
        print("Verified", period, arm, digest(path), flush=True)


@torch.inference_mode()
def reference(period: str, device: str = "cuda") -> None:
    """Cache a single issue-independent control per AIFS forecast.

    Parameters
    ----------
    period : str
        Development includes 2016–2022 fitting and 2023 calibration storms.
        Test contains the 2024–2025 retrospective evaluation.
    device : str, optional
        PyTorch device supporting the archived models.

    Notes
    -----
    Feature construction has no access to verifying analyses. After inference
    the reconstructed control must reproduce the earlier per-field errors.
    """
    if period not in ("development", "test"):
        raise ValueError("Unknown period")
    folder = confine(PRIMARY / period, must_exist=True)
    output = confine(OUT / period)
    output.mkdir(parents=True, exist_ok=True)
    source = confine(PRIMARY / "freeze.json", must_exist=True)
    score = json.loads((folder / "scores.json").read_text())
    if (
        digest(source) != score["freeze_sha256"]
        or digest(folder / "field_errors.npz") != score["errors_sha256"]
    ):
        raise ValueError("Unexpected frozen archive")
    spec = json.loads(source.read_text())
    run = PairedEnsemble(period, spec["pairs"], device)
    if run.audit != spec["pairs"]:
        raise ValueError("The reference network differs from the frozen weights")
    coefficients = torch.tensor(spec["calibration"]["control"]["coefficients"], device=device)
    output_fields = torch.empty_like(run.tiles.raw)
    evaluated = torch.unique(run.bank.sample[run.rows])
    fitting = torch.where(run.tiles.fit)[0]
    if len(fitting) + len(evaluated) != len(output_fields):
        raise ValueError("Unexpected number of forecasts in the archive")
    for ids in (fitting, evaluated):
        if not len(ids):
            continue
        print("Control forecasts", len(ids), flush=True)
        for batch in ids.split(192):
            rows = run.bank.select(batch, 0.0)
            prediction = run._mean(rows, "control")
            terms = run.terms(rows, "control", prediction)
            residual = (terms * coefficients[None, :, :, None, None]).sum(2)
            output_fields[batch] = physical_grid(
                run.tiles.raw[batch], residual, run.tiles.scales
            )
    if not torch.isfinite(output_fields).all():
        raise ValueError("Non-finite control")
    errors = masked_errors(output_fields, run.labels.truth, run.labels.mask).cpu().numpy()
    with np.load(folder / "field_errors.npz") as original:
        for key in ("snapshot_id", "sample_id"):
            np.testing.assert_array_equal(run.frame[key], original[key])
        indices = run.bank.sample[run.rows].cpu().numpy()
        np.testing.assert_allclose(errors[indices], original["control"], rtol=2e-5, atol=1e-18)
    path = output / "control.npy"
    temporary = path.with_suffix(".pending.npy")
    np.save(temporary, output_fields.cpu().numpy())
    temporary.replace(path)
    print("Verified", period, digest(path), flush=True)
    _observed(run, period, spec, folder)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=("development", "test"))
    reference(parser.parse_args().period)
