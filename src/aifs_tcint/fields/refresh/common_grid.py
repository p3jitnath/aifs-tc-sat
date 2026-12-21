"""Score concurrent forecasts from three AIFS cycles on the same analysis cells."""

import netCDF4 as nc
import numpy as np
import pandas as pd
import torch

from ...paths import confine
from ..field_archive import ROOT, digest, inventory
from ..field_data import OUTPUTS, align
from .reference import OUT
from .scores import ARMS

LEADS = (12, 18, 24)
KEYS = ["storm_id", "valid_time"]


def _triplets(cases):
    """Keep only complete, unique cyclone and valid-time triples in increasing lead order."""
    if cases.duplicated(KEYS + ["lead"]).any() or not cases.lead.isin(LEADS).all():
        raise ValueError("Expected unique 12, 18 and 24 hour forecasts")
    selected = cases.groupby(KEYS).lead.transform("size") == len(LEADS)
    if not selected.any():
        raise ValueError("No complete forecast triples")
    return cases[selected].sort_values(KEYS + ["lead"])


def _analysis(rows):
    """Resolve one shared zero-hour patch and three forecast offsets per triple."""
    samples, _ = inventory("test")
    tasks = samples.drop_duplicates("task_id")
    cycles = pd.MultiIndex.from_frame(tasks[["storm_id", "initialization_time"]])
    ids = pd.Index(samples.sample_id).get_indexer(rows.sample_id)
    if ids.min() < 0:
        raise ValueError("Unrecognised AIFS sample")
    forecasts = samples.iloc[ids]
    np.testing.assert_array_equal(forecasts.storm_id, rows.storm_id)
    np.testing.assert_array_equal(forecasts.lead_hours, rows.lead)
    references = cycles.get_indexer(pd.MultiIndex.from_frame(forecasts[KEYS])).reshape(-1, 3)
    if references.min() < 0 or (references != references[:, :1]).any():
        raise ValueError("Different analysis cycles in a triple")
    source = np.load(confine(ROOT / "test/initial.npy"), mmap_mode="r")
    target = torch.from_numpy(source[references[:, 0], : len(OUTPUTS)])
    with np.load(confine(ROOT / "test/verification.npz")) as bank:
        offsets = torch.from_numpy(bank["offset"][ids])
    return target, offsets


def _errors(forecasts, target, offsets, scales):
    """Reverse the usual interpolation to score all three leads on one physical grid."""
    projected, mask = align(forecasts, -offsets)
    shared = mask.unflatten(0, (-1, 3)).all(1)
    cells = shared.sum((1, 2, 3))
    if (cells == 0).any():
        raise ValueError("No common analysis cells")
    columns = []
    for i in range(3):
        squared = (projected[i::3].double() - target.double()).square()
        mse = (squared * shared).sum((-2, -1)) / cells[:, None]
        columns.append((mse / scales.square()).mean(1).numpy())
    return np.stack(columns, 1), float(shared.double().mean())


def _paired(means):
    """Keep cyclone resamples identical for lead effects and newer run comparisons."""
    n = len(means)
    draws = np.random.default_rng(42).integers(0, n, size=(10000, n))

    def compare(before, after):
        """Return the point reduction followed by its bootstrap replicates."""
        ref, new = means[before].to_numpy(), means[after].to_numpy()
        return 100 * (
            1 - np.r_[new.mean(), new[draws].mean(1)] / np.r_[ref.mean(), ref[draws].mean(1)]
        )

    def report(changes):
        """Use the same percentile convention as the main matched score."""
        return dict(
            estimate=float(changes[0]), ci95=np.quantile(changes[1:], [0.025, 0.975]).tolist()
        )

    gains = {h: compare(f"held{h}", f"fresh{h}") for h in LEADS}
    return dict(
        storms=n,
        mse=means.mean().to_dict(),
        fresh_vs_held_pct={str(h): report(gains[h]) for h in LEADS},
        all_leads_pct=report(compare("held", "fresh")),
        difference_24_minus_12_pp=report(gains[24] - gains[12]),
        fresh24_vs_raw_pct={str(h): report(compare(f"raw{h}", "fresh24")) for h in (12, 18)},
    )


def common_grid(record):
    """Compare three forecasts issued six hours before the same valid time.

    Parameters
    ----------
    record : dict
        Frozen replay scores with the checksums of the exported NetCDF files.

    Returns
    -------
    dict
        Equal-cyclone estimates on complete triplets. Fields are bilinearly
        sampled onto the shared part of the later analysis. The newer AIFS
        runs are retrospective references with unknown delivery times.
    """
    root = OUT / "replay/test"
    schedule = record["clocks"]["scheduled"]
    path = confine(root / "scheduled/errors.npz")
    if digest(path) != schedule["audit_sha256"]:
        raise ValueError("Changed scheduled errors")
    with np.load(path) as bank:
        frame = pd.DataFrame(
            dict(
                sample_id=bank["sample_id"],
                storm_id=bank["storm_id"],
                lead=bank["leads"],
                issued=bank["issued"],
            )
        )
        matched = np.isfinite(bank["raw"]).all(1)
        scales = torch.as_tensor(bank["scales"])
    raw_path = confine(root / "raw.nc")
    with nc.Dataset(raw_path) as forecast:
        np.testing.assert_array_equal(forecast["sample_id"][:], frame.sample_id)
        frame["valid_time"] = pd.to_datetime(forecast["valid_time"][:], utc=True)
    age = frame.valid_time - pd.to_datetime(frame.issued, utc=True)
    if not age.eq(pd.Timedelta(hours=6)).all():
        raise ValueError("Different reissue times in the scheduled replay")
    rows = _triplets(frame[matched])
    target, offsets = _analysis(rows)
    columns = {}
    for arm in ARMS:
        filename = "raw.nc" if arm == "raw" else f"scheduled/{arm}.nc"
        path = confine(root / filename)
        if digest(path) != record["exports"][filename]:
            raise ValueError("Unverified field export")
        with nc.Dataset(path) as ds:
            ds.set_auto_mask(False)
            np.testing.assert_array_equal(ds["sample_id"][:], frame.sample_id)
            fields = torch.from_numpy(
                np.stack([ds[k][:][rows.index] for k in OUTPUTS], axis=1)
            )
        losses, coverage = _errors(fields, target, offsets, scales)
        columns[arm] = losses.mean(1)
        columns.update({f"{arm}{h}": losses[:, i] for i, h in enumerate(LEADS)})
    means = pd.DataFrame(columns).groupby(rows.storm_id.to_numpy()[::3]).mean()
    return dict(
        scope="Post hoc. Complete three-lead sets on common zero-hour grid cells. "
        "Newer raw AIFS cycles have unknown actual delivery times.",
        valid_times=len(rows) // 3,
        mean_coverage=coverage,
        **_paired(means),
    )
