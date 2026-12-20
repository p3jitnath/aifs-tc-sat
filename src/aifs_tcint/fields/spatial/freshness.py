"""Measure the contribution of new observations at a fixed reissue time.

Replay the frozen spatial model twice at the final issue of each forecast
that received new evidence. The reference receives only the initial fix and
imagery. Both runs age their available observations to the same issue time.
This retrospective diagnostic does not refit any weights or calibration.
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch

from ...paths import confine
from ..field_archive import digest
from ..field_replay import masked_errors
from .archive import SPATIAL
from .replay import PairedEnsemble, physical_grid
from .scores import _revision_pairs, paired_reductions
from .updates import Observations

PRIMARY = SPATIAL / "replay" / "paired"


def _replay_batches(positions, total):
    """Preserve the batch widths of the original bfloat16 convolution kernels."""
    if (np.diff(positions) <= 0).any() or (positions < 0).any() or (positions >= total).any():
        raise ValueError("Expected unique sorted indices within the replay")
    width = 192
    cutoff = total - total % width
    split = np.searchsorted(positions, cutoff)
    for part, size in ((positions[:split], width), (positions[split:], total - cutoff)):
        if not len(part):
            continue
        for start in range(0, len(part), size):
            selected = part[start : start + size]
            yield np.resize(selected, size), len(selected)


def _measure(run, positions, coefficients):
    """Score the same queries using the active snapshot bank in both correction stages."""
    weight = torch.tensor(coefficients, device=run.tiles.raw.device)
    errors = {"full_grid": [], "core_150km": []}
    for indices, count in _replay_batches(positions, len(run.rows)):
        batch = run.rows[torch.as_tensor(indices, device=weight.device)]
        sample = run.bank.sample[batch]
        delta = run._mean(batch, "observed")
        terms = run.terms(batch, "observed", delta)
        grid = physical_grid(
            run.tiles.raw[sample],
            (terms * weight[None, :, :, None, None]).sum(2),
            run.tiles.scales,
        )
        mask = run.labels.mask[sample]
        for key, valid in (("full_grid", mask), ("core_150km", mask & run.core[sample])):
            mse = masked_errors(grid, run.labels.truth[sample], valid)
            errors[key].append(mse[:count].cpu().numpy())
    return {k: np.concatenate(parts) for k, parts in errors.items()}


def _summarize(frame, raw, held, fresh, scales, unchanged):
    """Average matched reissues within storms before resampling whole cyclones."""
    values = np.stack([raw, held, fresh], axis=1).astype(float) / scales**2
    scored = np.isfinite(values).all((1, 2))
    missing = np.isnan(values).all((1, 2))
    if not (scored | missing).all():
        raise ValueError("Mismatched verification coverage")
    groups = {
        "all": scored,
        "unchanged_fix": scored & unchanged,
        "ri": scored & frame.ri_label.eq(1).to_numpy(),
    }
    report = {}
    for group, keep in groups.items():
        if not keep.any():
            continue
        result = {"forecasts": int(keep.sum())}
        for name, channels in (("all_fields", slice(None)), ("surface", slice(20, 23))):
            metric = values[keep, :, channels].mean(2)
            storm = frame.storm_id.to_numpy()[keep]
            means = pd.DataFrame(metric).groupby(storm).mean().to_numpy()
            pair = paired_reductions(means)
            result[name] = dict(
                storms=len(means),
                raw=pair["raw"],
                held=pair["control"],
                fresh=pair["corrected"],
                fresh_vs_held=pair["corrected_vs_control"],
            )
        report[group] = result
    return report


@torch.inference_mode()
def compare_updates(period: str, device: str = "cuda") -> dict:
    """Hold forecast, lead, initial conditions, weights and verification cells fixed.

    Parameters
    ----------
    period : str
        Development selects 2023 calibration cyclones. Test selects 2024–2025.
    device : str, optional
        Torch device for the frozen ensemble.

    Returns
    -------
    dict
        Normalised MSE and paired cyclone intervals on common support.
        Positive reductions favour incorporating the new observations.
    """
    if period not in ("development", "test"):
        raise ValueError("Unknown forecast period")
    folder = confine(PRIMARY / period, must_exist=True)
    source = confine(PRIMARY / "freeze.json", must_exist=True)
    spec = json.loads(source.read_text())
    score = json.loads((folder / "scores.json").read_text())
    if score["freeze_sha256"] != digest(source) or score["errors_sha256"] != digest(
        folder / "field_errors.npz"
    ):
        raise ValueError("Primary replay changed")
    run = PairedEnsemble(period, spec["pairs"], device)
    if run.audit != spec["pairs"]:
        raise ValueError("Unexpected spatial models")
    frame = run.frame.reset_index(drop=True)
    records = pd.read_csv(run.tiles.path / "observed/snapshots.csv", index_col="snapshot_id")
    _, before, after = _revision_pairs(frame, records)
    order = np.argsort(after)
    before, after = before[order], after[order]
    first = frame.iloc[before]
    last = frame.iloc[after]
    if not first.anchor_lead_hours.eq(first.lead_from_as_of_hours).all():
        raise ValueError("First issue was not the initial AIFS cycle")
    np.testing.assert_array_equal(first.sample_index, last.sample_index)
    rows = run.rows[torch.as_tensor(after, device=device)]
    coeff = spec["calibration"]["observed"]["coefficients"]
    fresh = _measure(run, after, coeff)
    original = run.bank.observations
    older = Observations(
        period, run.tiles, evolution=run.audit[0]["evolution"], hold_initial=True
    )
    start = run.rows[torch.as_tensor(before, device=device)]
    for a, b in zip(
        original.inputs(start, "observed"), older.inputs(start, "observed"), strict=True
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    unchanged = records.fix.loc[last.snapshot_id].isna().to_numpy()
    stable = torch.tensor(unchanged, device=device)
    for attr in ("fix", "structure"):
        a = getattr(original, attr)[original.index[rows]][stable]
        b = getattr(older, attr)[older.index[rows]][stable]
        torch.testing.assert_close(a, b, rtol=0, atol=1e-6)
    run.bank.observations = older
    held = _measure(run, after, coeff)
    result = dict(
        period=period,
        freeze_sha256=score["freeze_sha256"],
        errors_sha256=score["errors_sha256"],
        candidates=len(last),
    )
    with np.load(folder / "field_errors.npz") as saved:
        for k in ("sample_id", "snapshot_id"):
            np.testing.assert_array_equal(saved[k], frame[k])
        for name, prefix in (("full_grid", ""), ("core_150km", "core_")):
            expected = saved[prefix + "corrected"][after]
            np.testing.assert_allclose(fresh[name], expected, rtol=2e-5, atol=1e-18)
            result[name] = _summarize(
                last,
                saved[prefix + "raw"][after],
                held[name],
                fresh[name],
                saved["scales"].astype(float),
                unchanged,
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=("development", "test"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    scores = compare_updates(args.period, args.device)
    path = confine(PRIMARY / args.period / "observation-updates.json")
    path.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    print(scores["full_grid"]["all"], flush=True)
