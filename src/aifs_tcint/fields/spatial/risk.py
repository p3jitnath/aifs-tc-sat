"""Estimate rapid intensification from the forecast environment and observed cloud pattern."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from ...paths import confine
from ..field_archive import ROOT, digest
from ..field_scores import alert_scores, compare, match
from ..field_training import ordered_logits
from .archive import SPATIAL
from .inputs import forecast_context
from .observations import episode_inputs
from .updates import paired_scans, training_images

RISK = SPATIAL / "risk"
SEEDS = (7, 42, 87)
EPOCHS = 18
THRESHOLD = 0.2
WEIGHT = 0.25
HISTORY_DROPOUT = 0.5


def cloud_profile(images: np.ndarray) -> np.ndarray:
    """Measure mean cloud structure and first-harmonic amplitude in three rings.

    Parameters
    ----------
    images : numpy.ndarray
        Seven infrared features and a coverage mask in 24 by 24 fix-centred crops.

    Returns
    -------
    numpy.ndarray
        Radial profiles with missing values for rings with fewer than five pixels.
    """
    xy = np.arange(24) - 11.5
    x, y = np.meshgrid(xy, xy)
    radius = np.hypot(x, y)
    features = []
    for ring in (radius < 3, (radius >= 3) & (radius < 6), (radius >= 6) & (radius < 11)):
        values = images[:, :, ring].astype(np.float32)
        valid = values[:, 7:8] > 0.05
        count = valid.sum(2).clip(1)
        mean = (values[:, :7] * valid).sum(2) / count
        delta = (values[:, :7] - mean[:, :, None]) * valid
        asymmetry = (
            np.hypot((delta * (x / radius)[ring]).sum(2), (delta * (y / radius)[ring]).sum(2))
            / count
        )
        block = np.concatenate([mean, asymmetry], 1)
        block[count[:, 0] < 5] = np.nan
        features.append(block)
    return np.concatenate(features, 1).astype(np.float32)


def _predictors(period):
    """Join AIFS trajectory statistics, operational fixes and issue-time cloud profiles."""
    root = confine(ROOT / period, must_exist=True)
    bank = confine(SPATIAL / period / "observed", must_exist=True)
    _, _, q = episode_inputs(period)
    with np.load(root / "predictors.npz") as archive:
        cycle = archive["initial_index"][q.sample_index]
        context = archive["context"].astype(np.float32)
    path = np.load(root / "trajectory.npy")[cycle]
    step = (q.anchor_lead_hours.to_numpy() / 6).astype(int)
    current = path[np.arange(len(q)), step]
    dynamics = np.column_stack(
        [
            path[:, 0],
            path.mean(1),
            current,
            path[:, -1] - path[:, 0],
            path[:, -1] - path[:, 2],
            path[:, -1] - current,
            forecast_context(context),
        ]
    )
    records = pd.read_csv(bank / "snapshots.csv").set_index("snapshot_id")
    snap = records.index.get_indexer(q.snapshot_id)
    if np.min(snap) < 0:
        raise ValueError("Missing reissue snapshot")
    with np.load(bank / "fixes.npz") as archive:
        np.testing.assert_array_equal(archive["snapshot"], records.index)
        latest = archive["latest"]
    structure = np.column_stack(
        [context[:, 10:16], context[:, 96:111], context[:, 309:], latest[snap, 2:]]
    ).astype(np.float32)
    with np.load(bank / "geo.npz") as archive:
        stats = cloud_profile(archive["images"])
        keys = pd.Index(archive["events"])
    frames = []
    for sensor in ("geo", "prior"):
        lookup = keys.get_indexer(records[sensor])
        features = stats[lookup].copy()
        features[lookup < 0] = np.nan
        if period == "development":
            requests = (
                q.drop_duplicates("snapshot_id").set_index("snapshot_id").loc[records.index]
            )
            source = "abi.npz" if sensor == "geo" else "prior-abi.npz"
            with np.load(bank / source) as archive:
                index, acquired, _, images = training_images(
                    archive, records, requests, latest[:, :2]
                )
            if sensor == "geo":
                recent = pd.Series(acquired, index=index)
            else:
                keep = paired_scans(recent, index, acquired)
                index, images = index[keep], images[keep]
                if (lookup[index] >= 0).any():
                    raise ValueError("Existing satellite image would be replaced")
            features[index] = cloud_profile(images)
        frames.append(features)
    satellite = np.column_stack([frames[0], frames[0] - frames[1]])[snap]
    return q, (dynamics, structure, satellite)


class _RiskModel(nn.Module):
    """Encode fields, fixes and cloud structure separately before predicting wind change."""

    def __init__(self, dimensions):
        """Use the same architecture with and without the observation groups."""
        super().__init__()
        self.proj = nn.ModuleList(
            nn.Sequential(
                nn.Linear(size, 96, bias=False), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.3)
            )
            for size in dimensions
        )
        self.tower = nn.Sequential(
            nn.Linear(96 * len(dimensions), 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(96, 96),
            nn.SiLU(),
            nn.Linear(96, 10),
        )

    def forward(self, groups):
        """Predict intensity residuals, the RI logit, wind change and ordinal gaps."""
        states = [layer(x) for layer, x in zip(self.proj, groups, strict=True)]
        return self.tower(torch.cat(states, 1))


def _normalize(groups, stats, observed):
    """Apply training moments and zero both observation groups for the control."""
    inputs = []
    for i, (x, (mean, sd)) in enumerate(zip(groups, stats, strict=True)):
        scaled = ((x - mean) / sd).nan_to_num().clamp(-4, 4)
        inputs.append(scaled if i == 0 or observed else torch.zeros_like(scaled))
    return inputs


def _loss(head, y):
    """Supervise the 30 kt event and adjacent thresholds only for known outcomes."""
    mask = y[:, 2].isfinite()
    truth = y[:, 2].nan_to_num()
    event = F.binary_cross_entropy_with_logits(head[:, 2], truth, reduction="none")
    thresholds = torch.arange(-10, 51, 10, device=head.device)
    label = (y[:, 3:4] >= thresholds).float()
    ordinal = F.binary_cross_entropy_with_logits(ordered_logits(head), label, reduction="none")
    delta = F.smooth_l1_loss(head[:, 3], y[:, 3].nan_to_num() / 25, reduction="none")
    strength = F.smooth_l1_loss(head[:, :2], y[:, :2], beta=0.5, reduction="none").mean(1)
    cost = event * (1 + truth) + (ordinal * (1 + label)).mean(1) + delta
    return (cost * mask + 1.5 * strength * (1 + truth)).mean()


def _probability(model, groups):
    """Undo the twofold positive training weight on the RI logit."""
    return (model(groups)[:, 2] - np.log(2)).sigmoid()


def _sample_inputs(features, index, draw):
    """Randomly withhold cloud changes while retaining the latest image at training."""
    batch = [x[index] for x in features]
    profile, change = batch[-1].chunk(2, dim=1)
    keep = torch.rand(len(index), 1, device=index.device, generator=draw) >= HISTORY_DROPOUT
    batch[-1] = torch.cat([profile, change * keep], 1)
    return batch


def _fit(seed, features, targets, sampling, validation, path):
    """Select a checkpoint by cyclone-weighted 2023 Brier score."""
    device = targets.device
    order, count, start = sampling
    val, weights = validation
    torch.manual_seed(seed)
    model = _RiskModel([x.shape[1] for x in features]).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.002, weight_decay=0.05, fused=targets.is_cuda
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=0.00015)
    draw = torch.Generator(device=device).manual_seed(seed + 1100)
    best = float("inf")
    retained = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        choice = order[start + (count * torch.rand(len(count), device=device)).long()]
        for idx in choice[torch.randperm(len(choice), device=device)].split(256):
            opt.zero_grad(set_to_none=True)
            loss = _loss(model(_sample_inputs(features, idx, draw)), targets[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            p = _probability(model, [x[val] for x in features])
            score = ((p - targets[val, 2]).square() * weights).sum().item()
        if score < best:
            best = score
            retained = dict(epoch=epoch, brier=score)
            torch.save(model.state_dict(), path)
    if retained is None:
        raise ValueError("No finite risk checkpoint")
    return dict(**retained, sha256=digest(path))


def fit_risk(device: str) -> dict:
    """Train and freeze two matched probability models per random seed.

    Parameters
    ----------
    device : str
        Torch device for training and validation.

    Returns
    -------
    dict
        Selected epochs, weight digests and the frozen combination rule.
    """
    folder = confine(RISK)
    folder.mkdir(exist_ok=False, parents=True)
    q, raw = _predictors("development")
    groups = [torch.as_tensor(x, device=device) for x in raw]
    fit = q.storm_temporal_role.eq("fit")
    if q.groupby("storm_id").storm_temporal_role.nunique().max() != 1:
        raise ValueError("A storm crossed temporal roles")
    index = q[fit].groupby("sample_id", sort=False).groups
    order = torch.tensor(np.concatenate(list(index.values())), device=device)
    count = torch.tensor([len(rows) for rows in index.values()], device=device)
    sampling = order, count, count.cumsum(0) - count
    stats = []
    for values in groups:
        selected = values[torch.as_tensor(fit.to_numpy(copy=True), device=device)]
        mean = torch.nanmean(selected, 0)
        sd = torch.nanmean((selected - mean).square(), 0).sqrt().clamp_min(1e-4)
        stats.append((mean, sd))
    torch.save(stats, folder / "stats.pt")
    labels = np.flatnonzero(q.storm_temporal_role.eq("calibration") & q.ri_label.notna())
    codes = pd.factorize(q.storm_id.iloc[labels])[0]
    weights = 1 / np.bincount(codes)[codes]
    validation = (
        torch.tensor(labels, device=device),
        torch.tensor(weights / weights.sum(), device=device),
    )
    with np.load(confine(ROOT / "development/verification.npz")) as archive:
        y = np.column_stack([archive["targets"], archive["delta"]]).astype(np.float32)
    # The final ten trajectory columns are the AIFS-only context. Its wind
    # and pressure are the common training reference for both arms.
    baseline = raw[0][:, -10:][:, 1:3]
    y[:, :2] = (y[:, :2] - baseline) / [15, 10]
    if not np.isfinite(y[fit, :2]).all():
        raise ValueError("Missing cyclone intensity during training")
    targets = torch.as_tensor(y, device=device)
    observed = confine(SPATIAL / "development/observed", must_exist=True)
    record = dict(
        stats=digest(folder / "stats.pt"),
        weight=WEIGHT,
        threshold=THRESHOLD,
        history_dropout=HISTORY_DROPOUT,
        images={key: digest(observed / key) for key in ("abi.npz", "prior-abi.npz")},
    )
    for arm in ("control", "observed"):
        inputs = _normalize(groups, stats, arm == "observed")
        record[arm] = {}
        for seed in SEEDS:
            path = folder / f"{arm}{seed}.pt"
            info = _fit(seed, inputs, targets, sampling, validation, path)
            record[arm][str(seed)] = info
            print(arm, seed, info["epoch"], info["brier"], flush=True)
    (folder / "freeze.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return record


def _previous(q, period):
    """Restore the original three-way probability using the same reissue identities."""
    if period == "test":
        return match(q, pd.read_csv(confine(ROOT / "scores/forecasts.csv")))["ri"].to_numpy()
    values = []
    for family in ("path", "focus"):
        folder = ROOT / "replay" / "development" / family
        values.append(
            match(q, pd.read_csv(confine(folder / "predictions.csv")))["ri"].to_numpy()
        )
    prior = Path("outputs/correction-replay/2023-validation-convex-seed42-v1/predictions.csv")
    values.append(match(q, pd.read_csv(confine(prior)))["full_ri_probability"].to_numpy())
    return np.mean(values, axis=0)


def _average_precisions(storm, events, probability, multiplicity):
    """Evaluate tied thresholds exactly by grouping on positive-event scores."""
    # Only a threshold containing a positive example changes recall. Each
    # negative first contributes at the next positive threshold below it.
    scores = -probability
    thresholds = np.unique(scores[events])
    index = thresholds.searchsorted(scores)
    count = np.bincount(storm)
    hits = np.zeros((len(count), len(thresholds) + 1))
    total = np.zeros_like(hits)
    np.add.at(total, (storm, index), 1 / count[storm])
    np.add.at(hits, (storm[events], index[events]), 1 / count[storm[events]])
    denominator = total[:, :-1].cumsum(1)
    result = []
    for start in range(0, len(multiplicity), 128):
        weights = multiplicity[start : start + 128]
        delta = weights @ hits[:, :-1]
        mass = weights @ denominator
        precision = np.divide(delta.cumsum(1), mass, out=np.zeros_like(delta), where=mass > 0)
        result.append((precision * delta).sum(1) / delta.sum(1))
    return np.concatenate(result)


def precision_intervals(frame: pd.DataFrame, draws: int = 10000) -> dict:
    """Estimate paired uncertainty in RI average precision by resampling storms.

    Parameters
    ----------
    frame : pandas.DataFrame
        Verified forecast probabilities, storm identifiers and optional RI labels.
    draws : int, optional
        Number of whole-cyclone bootstrap replicates.

    Returns
    -------
    dict
        Changes in cyclone-weighted average precision and paired 95% intervals.
        Replicates with no positive events have undefined average precision and
        are excluded from both arms of each comparison.
    """
    known = frame[frame.ri_label.notna()]
    storm, names = pd.factorize(known.storm_id, sort=True)
    events = known.ri_label.to_numpy() == 1
    if not events.any():
        raise ValueError("At least one RI event is required")
    n = len(names)
    indices = np.random.default_rng(42).integers(0, n, (draws, n))
    copies = np.zeros((draws, n))
    np.add.at(copies, (np.arange(draws)[:, None], indices), 1)
    keep = copies[:, np.unique(storm[events])].sum(1) > 0
    if not keep.any():
        raise ValueError("No sampled cyclone has an RI event")
    copies = np.vstack((np.ones(n), copies[keep]))
    report = {"storms": n, "replicates": int(keep.sum())}
    for new, old in (("updated", "previous"), ("observed", "control")):
        a, b = (
            _average_precisions(storm, events, known[key].to_numpy(), copies)
            for key in (new, old)
        )
        diff = a - b
        report[new + "_vs_" + old] = dict(
            estimate=a[0],
            reference=b[0],
            difference=diff[0],
            ci95=np.quantile(diff[1:], [0.025, 0.975]).tolist(),
        )
    return report


def risk_scores(frame: pd.DataFrame, threshold: float) -> dict:
    """Compare the RI extension, previous probability and matched standalone models.

    Parameters
    ----------
    frame : pandas.DataFrame
        Complete original issue list, optional RI outcomes and four probability columns.
    threshold : float
        Decision threshold for operational alerts.

    Returns
    -------
    dict
        Storm-weighted scores, reissue counts and paired Brier differences.
    """
    storms, y = frame.storm_id, frame.ri_label
    summary = dict(
        labelled=int(y.notna().sum()),
        positives=int(y.eq(1).sum()),
        times=len(frame[y.eq(1)].drop_duplicates(["storm_id", "valid_time"])),
        positive_storms=storms[y.eq(1)].nunique(),
        threshold=threshold,
    )
    losses = {}
    for key in ("control", "observed", "previous", "updated"):
        p = frame[key]
        errors = (p - y) ** 2
        losses[key] = errors.groupby(storms).mean().to_frame("brier")
        summary[key] = dict(
            brier=losses[key].brier.mean(), **alert_scores(storms, y, p, threshold)
        )
    for a, b in (("updated", "previous"), ("observed", "control")):
        summary[a + "_vs_" + b] = compare(losses[a], losses[b])["brier"]
    return summary


@torch.inference_mode()
def replay_risk(period: str, device: str, spec: dict) -> dict:
    """Score the locked RI models on one original calibration or test schedule.

    Parameters
    ----------
    period : str
        Development or test inventory.
    device : str
        Torch inference device.
    spec : dict
        Checkpoint identities and mixture weight selected before test.

    Returns
    -------
    dict
        Paired RI metrics and forecast digest.
    """
    root = confine(RISK, must_exist=True)
    if spec != json.loads((root / "freeze.json").read_text()):
        raise ValueError("Changed RI checkpoint schedule")

    def load(path, expected):
        """Require the exact frozen weights before reading any tensor."""
        if digest(path) != expected:
            raise ValueError("Changed RI weights")
        return torch.load(path, map_location=device, weights_only=True)

    stats = load(root / "stats.pt", spec["stats"])
    q, raw = _predictors(period)
    role = "calibration" if period == "development" else "test"
    keep = q.storm_temporal_role.eq(role).to_numpy()
    frame = q[keep].reset_index(drop=True)
    groups = [torch.as_tensor(x[keep], device=device) for x in raw]
    for arm in ("control", "observed"):
        inputs = _normalize(groups, stats, arm == "observed")
        model = _RiskModel([x.size(1) for x in inputs]).to(device).eval()
        values = []
        for seed, record in spec[arm].items():
            model.load_state_dict(load(root / f"{arm}{seed}.pt", record["sha256"]))
            values.append(_probability(model, inputs).cpu().numpy())
        frame[arm] = np.mean(values, axis=0)
    frame["previous"] = _previous(frame, period)
    weight = spec["weight"]
    frame["updated"] = (1 - weight) * frame.previous + weight * frame.observed.astype(float)
    report = risk_scores(frame, spec["threshold"])
    folder = root / period
    folder.mkdir(exist_ok=False)
    table = folder / "probabilities.csv"
    frame.to_csv(table, index=False, float_format="%.17g")
    report["forecasts_sha256"] = digest(table)
    report["freeze_sha256"] = digest(root / "freeze.json")
    (folder / "scores.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(period, json.dumps(report["updated_vs_previous"]), flush=True)
    return report


def verify_risk(period: str = "test") -> None:
    """Check saved probabilities against the original identities and scores.

    Parameters
    ----------
    period : str, optional
        Development or test inventory.

    Raises
    ------
    ValueError
        If the schedule, saved probabilities or reported statistics have changed.
    """
    root = confine(RISK, must_exist=True)
    report = json.loads((root / period / "scores.json").read_text())
    path = root / period / "probabilities.csv"
    if report["forecasts_sha256"] != digest(path) or report["freeze_sha256"] != digest(
        root / "freeze.json"
    ):
        raise ValueError("Changed RI replay or recipe")
    frame = pd.read_csv(path, float_precision="round_trip")
    original = pd.read_csv(confine(ROOT / period / "queries.csv"))
    role = "calibration" if period == "development" else "test"
    original = original[original.storm_temporal_role.eq(role)].reset_index(drop=True)
    frame = match(original, frame)
    previous = _previous(original, period)
    np.testing.assert_array_equal(previous, frame.previous)
    np.testing.assert_allclose(
        previous * (1 - WEIGHT) + frame.observed * WEIGHT,
        frame.updated,
        rtol=0,
        atol=1e-15,
    )
    scores = risk_scores(frame, THRESHOLD)
    if any(report[k] != v for k, v in scores.items()):
        raise ValueError("RI report differs from saved forecasts")
