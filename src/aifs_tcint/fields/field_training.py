"""Train joint spatial corrections and RI predictions using development storms only."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from ..paths import confine
from .field_archive import ROOT
from .field_data import OUTPUTS
from .field_model import FieldAdapter


class Fields:
    """Store the analysis and forecast banks separately from the issue-time inputs.

    Parameters
    ----------
    period : str
        Prepared development or test partition.
    device : str
        Torch device for the field banks and query batches.
    """

    def __init__(self, period: str, device: str):
        """Load arrays and index reissues without expanding the field bank."""
        path = confine(ROOT / period, must_exist=True)
        self.frame = pd.read_csv(path / "queries.csv")
        self.device = device
        self.sample = torch.as_tensor(
            self.frame.sample_index.to_numpy(copy=True), device=device
        )
        for key in ("forecast", "initial", "analysis"):
            setattr(self, key, torch.from_numpy(np.load(path / f"{key}.npy")).to(device))
        for name in ("predictors", "verification"):
            with np.load(path / f"{name}.npz") as source:
                for key in source.files:
                    arr = torch.as_tensor(source[key], device=device)
                    setattr(self, key, arr.float() if arr.is_floating_point() else arr)

    def add_trajectory(self, period: str) -> None:
        """Append environmental summaries known at forecast initialization.

        Parameters
        ----------
        period : str
            Partition whose forecast trajectories match the field bank.
        """
        series = torch.as_tensor(
            np.load(confine(ROOT / period / "trajectory.npy")), device=self.device
        )
        if len(series) != len(self.initial) or self.context.shape[1] != 327:
            raise ValueError("Trajectory inventory or feature schema mismatch")
        path = torch.cat(
            [
                series[:, 0],
                series.mean(1),
                series[:, -1] - series[:, 0],
                series[:, -1] - series[:, 2],
            ],
            1,
        )
        self.context = torch.cat([self.context, path[self.initial_index[self.sample]]], dim=1)

    def inputs(self, rows, features):
        """Select only forecast, initialization and context tensors.

        Parameters
        ----------
        rows : torch.Tensor
            Query row indices.
        features : torch.Tensor
            Normalized feature matrix with one row per issue and valid time.

        Returns
        -------
        tuple
            Raw forecast, initialization and causal context mini-batch.
        """
        ids = self.sample[rows]
        return self.forecast[ids], self.initial[self.initial_index[ids]], features[rows]


def normalize(values, stats):
    """Standardize finite context entries and retain the missingness pattern.

    Parameters
    ----------
    values : torch.Tensor
        Full query feature matrix.
    stats : dict
        Column indices, means and scales learned on the fit set.

    Returns
    -------
    torch.Tensor
        Clipped standardized features with appended validity flags.
    """
    selected = values[:, stats["columns"]]
    scaled = (selected - stats["mean"]) / stats["std"]
    return torch.cat([scaled.nan_to_num().clamp(-4, 4), torch.isnan(scaled).float()], dim=1)


@torch.no_grad()
def initialize(
    bank: Fields,
    train: torch.Tensor,
    transport: bool,
    satellite: bool,
    ordered: bool = False,
    multiscale: bool = False,
):
    """Estimate normalization and error scales from fitting forecasts.

    Parameters
    ----------
    bank : Fields
        Prepared development data.
    train : torch.Tensor
        Fitting rows with no calibration or test queries.
    transport, satellite : bool
        Enable advection and the satellite summaries, respectively.
    ordered : bool, optional
        Supervise ordered thresholds for the 24-hour increment.
    multiscale : bool, optional
        Include the two local averaging operators.

    Returns
    -------
    tuple
        Initialized adaptor, context statistics and normalized predictor matrix.
    """
    columns = torch.arange(bank.context.shape[1], device=bank.device)
    if not satellite:
        columns = columns[(columns < 111) | (columns >= 309)]
    values = bank.context[train][:, columns]
    mean = torch.nanmean(values, dim=0).nan_to_num()
    std = torch.nanmean((values - mean).square(), dim=0).sqrt().nan_to_num().clamp_min(1e-5)
    stats = {"columns": columns, "mean": mean, "std": std}
    context = normalize(bank.context, stats)
    model = FieldAdapter(context.shape[1], transport, ordered, multiscale).to(
        bank.device, memory_format=torch.channels_last
    )
    ids = bank.sample[train].unique()
    f = bank.forecast[ids]
    scale, center = torch.std_mean(f, dim=(0, 2, 3), keepdim=True)
    model.center.copy_(center)
    model.scale.copy_(scale.clamp_min(1e-9))
    error = f[:, : len(OUTPUTS)] - bank.analysis[ids]
    mask = bank.mask[ids]
    rms = ((error.square() * mask).sum((0, 2, 3), keepdim=True) / mask.sum()).sqrt()
    model.errors.copy_(rms.clamp_min(1e-10))
    return model, stats, context


def ordered_logits(head: torch.Tensor) -> torch.Tensor:
    """Build decreasing exceedance logits around the 30 kt event.

    Parameters
    ----------
    head : torch.Tensor
        Predicted residuals, RI logit, increment and six unconstrained gaps.

    Returns
    -------
    torch.Tensor
        Exceedance logits for thresholds from -10 through 50 kt every 10 kt.
    """
    gaps = F.softplus(head[:, 4:])
    anchor = head[:, 2:3]
    below = anchor + gaps[:, :4].cumsum(1).flip(1)
    above = anchor - gaps[:, 4:].cumsum(1)
    return torch.cat([below, anchor, above], 1)


def loss_terms(bank, rows, outputs, model, ri_weight, intensity_weight=1.5):
    """Compute masked spatial and scalar objectives for one training batch.

    Parameters
    ----------
    bank : Fields
        Separate forecast and verification archives.
    rows : torch.Tensor
        Indices sampled from fitting cyclones.
    outputs : tuple
        Model field, intensity diagnostics and displacement.
    model : FieldAdapter
        Network holding the training-only error scales.
    ri_weight : float
        Relative cost assigned to RI-positive labels during training.
    intensity_weight : float, optional
        Weight on wind and pressure errors for RI-positive cases.

    Returns
    -------
    torch.Tensor
        Field, alignment, intensity, RI and wind-change losses.
    """
    grid, head, shift = outputs
    ids = bank.sample[rows]
    valid = bank.mask[ids]
    mse = ((grid - bank.analysis[ids]) / model.errors).square() * valid
    spatial = mse.sum((0, 2, 3)) / valid.sum().clamp_min(1)
    field = 0.6 * spatial.mean() + 0.4 * spatial[20:23].mean()
    displacement = bank.offset[ids]
    paired = valid.flatten(1).any(1)
    track = F.smooth_l1_loss(shift, displacement.nan_to_num(), reduction="none")
    alignment = (track.mean(1) * paired).sum() / paired.sum().clamp_min(1)
    observed = bank.targets[rows]
    residual = (observed[:, :2] - bank.persistence[rows]) / head.new_tensor([15.0, 10.0])
    intensity = F.smooth_l1_loss(head[:, :2], residual, beta=0.35, reduction="none")
    label = observed[:, 2]
    present = label.isfinite()
    label = label.nan_to_num()
    bce = F.binary_cross_entropy_with_logits(head[:, 2], label, reduction="none")
    weight = present * (1 + (ri_weight - 1) * label)
    ri = (bce * weight).sum() / weight.sum().clamp_min(1)
    if head.shape[1] > 4:
        thresholds = torch.arange(-10, 51, 10, device=head.device)
        exceeds = (bank.delta[rows, None] >= thresholds).float()
        ordinal = F.binary_cross_entropy_with_logits(
            ordered_logits(head), exceeds, reduction="none"
        )
        multiplier = present[:, None] * (1 + (ri_weight - 1) * exceeds)
        ri = 0.5 * ri + 0.5 * (ordinal * multiplier).sum() / multiplier.sum().clamp_min(1)
    delta = F.smooth_l1_loss(head[:, 3], bank.delta[rows].nan_to_num() / 25, reduction="none")
    change = (delta * present).sum() / present.sum().clamp_min(1)
    return torch.stack(
        (
            field,
            alignment,
            (intensity.mean(1) * (1 + (intensity_weight - 1) * label)).mean(),
            ri,
            change,
        )
    )


def diagnostics(head, persistence, ri_weight):
    """Decode the intensity head and invert the training class weights.

    Parameters
    ----------
    head : torch.Tensor
        Four neural outputs per reissue.
    persistence : torch.Tensor
        Last available operational wind (kt) and pressure (hPa).
    ri_weight : float
        Positive class weight in the log loss.

    Returns
    -------
    torch.Tensor
        Wind, pressure, probability and future wind increment (kt).
    """
    scalar = persistence + head[:, :2] * head.new_tensor([15.0, 10.0])
    prob = (head[:, 2] - np.log(ri_weight)).sigmoid()
    return torch.column_stack((scalar, prob, head[:, 3] * 25))


@torch.no_grad()
def _validate(model, bank, context, rows, ri_weight):
    """Compute storm-balanced calibration scores for choosing the training epoch."""
    model.eval()
    parts = []
    for group in rows.split(384):
        raw, initial, features = bank.inputs(group, context)
        grid, head, _ = model(raw, initial, features)
        scalar = diagnostics(head, bank.persistence[group], ri_weight)
        truth = bank.targets[group]
        errors = (scalar[:, :2] - truth[:, :2]).abs()
        brier = (scalar[:, 2] - truth[:, 2]).square()
        ri_error = errors[:, 0].masked_fill(truth[:, 2] != 1, float("nan"))
        ids = bank.sample[group]
        mask = bank.mask[ids]
        grid_errors = []
        for field in (raw[:, : len(OUTPUTS)], grid):
            diff = ((field - bank.analysis[ids]) / model.errors).square() * mask
            mse = diff.sum((2, 3)) / mask.sum((2, 3))
            grid_errors.extend([mse.mean(1), mse[:, 20:23].mean(1)])
        parts.append(torch.column_stack((errors, brier, ri_error, *grid_errors)))
    scores = pd.DataFrame(torch.cat(parts).cpu().numpy())
    metrics = (
        scores.groupby(bank.frame.storm_id.to_numpy(copy=True)[rows.cpu().numpy()])
        .mean()
        .mean()
    )
    wind, pressure, brier, ri_wind, raw, raw_surface, all_fields, surface = metrics
    return dict(
        wind=float(wind),
        pressure=float(pressure),
        brier=float(brier),
        ri_wind=float(ri_wind),
        field=float(all_fields / raw),
        surface=float(surface / raw_surface),
    )


def train(
    name: str,
    seed: int,
    epochs: int,
    ri_weight: float,
    transport: bool,
    satellite: bool,
    device: str,
    trajectory: bool = False,
    ordered: bool = False,
    intensity_weight: float = 1.5,
    multiscale: bool = False,
) -> None:
    """Fit the adaptor and save the minimum validation-loss checkpoint.

    Parameters
    ----------
    name : str
        Run directory under outputs/field-v1/models.
    seed : int
        Random seed for sample selection and parameter initialization.
    epochs : int
        Number of complete passes over unique fit forecasts.
    ri_weight : float
        Relative loss multiplier for an RI event.
    transport, satellite : bool
        Enable translation and satellite observations, respectively.
    device : str
        PyTorch device for training.
    trajectory, ordered : bool, optional
        Use five-step predictors and ordered wind-change supervision.
    intensity_weight : float, optional
        Extra emphasis on intensity during positive events.
    multiscale : bool, optional
        Include local filters and increase the emphasis on spatial losses.
    """
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(seed)
    bank = Fields("development", device)
    if trajectory:
        bank.add_trajectory("development")
    roles = bank.frame.storm_temporal_role
    if (
        set(roles) != {"fit", "calibration"}
        or bank.frame.groupby("storm_id").storm_temporal_role.nunique().max() != 1
    ):
        raise ValueError("Expected storm-disjoint training and calibration cohorts")
    fit = bank.frame[roles == "fit"]
    valid = bank.frame[roles == "calibration"]
    # Each valid forecast gets one draw per pass regardless of the satellite cadence.
    group = fit.groupby("sample_id", sort=False).indices
    order = fit.index.to_numpy(copy=True)[np.concatenate(list(group.values()))]
    size = np.fromiter(map(len, group.values()), int)
    starts = np.cumsum(size) - size
    validation = valid.groupby("sample_id", sort=False).sample(n=1, random_state=42)
    rows = torch.as_tensor(validation.index.to_numpy(copy=True), device=device)
    model, stats, context = initialize(
        bank,
        torch.as_tensor(fit.index.to_numpy(copy=True), device=device),
        transport,
        satellite,
        ordered,
        multiscale,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.002, weight_decay=0.015, fused=device.startswith("cuda")
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00015)
    out = confine(ROOT / "models" / name)
    out.mkdir(parents=True, exist_ok=False)
    config = dict(
        seed=seed,
        epochs=epochs,
        ri_weight=ri_weight,
        transport=transport,
        satellite=satellite,
        trajectory=trajectory,
        ordered=ordered,
        intensity_weight=intensity_weight,
        multiscale=multiscale,
    )
    print(name, config, len(fit), len(valid), flush=True)
    best, history = float("inf"), []
    weights = torch.tensor([4 if multiscale else 1, 0.12, 0.75, 0.75, 0.25], device=device)
    for epoch in range(1, epochs + 1):
        model.train()
        choice = order[starts + rng.integers(size)]
        training = torch.as_tensor(rng.permutation(choice), device=device)
        for batch in training.split(256):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.startswith("cuda")
            ):
                output = model(*bank.inputs(batch, context))
            terms = loss_terms(bank, batch, output, model, ri_weight, intensity_weight)
            loss = torch.dot(terms, weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        metrics = _validate(model, bank, context, rows, ri_weight)
        criterion = (
            0.3 * metrics["brier"] / 0.06
            + 0.2 * metrics["ri_wind"] / 10
            + 0.15 * metrics["wind"] / 8
            + 0.1 * metrics["pressure"] / 5
            + 0.1 * metrics["field"]
            + 0.15 * metrics["surface"]
        )
        if multiscale:
            criterion = 0.25 * criterion + 0.75 * (
                0.4 * metrics["field"] + 0.6 * metrics["surface"]
            )
        history.append(dict(epoch=epoch, criterion=criterion, **metrics))
        print(
            epoch,
            " ".join(f"{k}={v:.5f}" for k, v in history[-1].items() if k != "epoch"),
            flush=True,
        )
        if criterion < best:
            best = criterion
            torch.save(
                dict(state=model.state_dict(), stats=stats, epoch=epoch, config=config),
                out / "best.pt",
            )
        (out / "validation.json").write_text(
            json.dumps(history, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--ri-weight", type=float, default=3.0)
    parser.add_argument("--no-transport", action="store_true")
    parser.add_argument("--no-satellite", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--trajectory", action="store_true")
    parser.add_argument("--ordered", action="store_true")
    parser.add_argument("--intensity-weight", type=float, default=1.5)
    parser.add_argument("--multiscale", action="store_true")
    args = parser.parse_args()
    train(
        args.name,
        args.seed,
        args.epochs,
        args.ri_weight,
        not args.no_transport,
        not args.no_satellite,
        args.device,
        args.trajectory,
        args.ordered,
        args.intensity_weight,
        args.multiscale,
    )
