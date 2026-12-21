"""Fit paired field updates with observation dropout and storm weighting."""

import copy
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from ...paths import confine
from ..field_archive import digest
from ..spatial.replay import physical_grid
from .dataset import fitting, reconstruction
from .losses import FieldLoss
from .network import Adaptor, Geometry
from .reference import OUT
from .reports import CLOCKS


@dataclass(frozen=True)
class Recipe:
    """Specify the loss, lead mix and data augmentation of one member.

    Parameters
    ----------
    seed, epochs : int
        Random seed and passes through the fitting data.
    objective : str
        Spatial loss from FieldLoss.
    detail, tail : float
        Weights for structure and wind/pressure rank losses.
    balance : float
        Inverse storm-size exponent for weighting training examples.
    robust : float
        Charbonnier scale squared for the per-example loss. Zero disables it.
    blend : float
        Weight of raw AIFS in the training reference.
    single : float
        Probability of suppressing either individual observation type.
    auxiliary : float
        Weight of the training-only reconstruction at the observation time.
    block : int
        One-based index of the residual block used for reconstruction.
    """

    seed: int
    epochs: int
    objective: str = "mse"
    detail: float = 0.0
    tail: float = 0.0
    balance: float = 0.45
    robust: float = 0.55
    blend: float = 0.45
    single: float = 0.06
    auxiliary: float = 0.0
    block: int = 3


def storm_weights(storm_ids, active, exponent):
    """Balance long and short tracks without amplifying isolated examples.

    Parameters
    ----------
    storm_ids : pandas.Series
        Identifier of the storm in each fitting forecast.
    active : torch.Tensor
        Indices with at least one fresh measurement.
    exponent : float
        Power applied to inverse forecast counts.

    Returns
    -------
    torch.Tensor
        Positive weights, approximately unit mean before clipping.
    """
    counts = storm_ids.groupby(storm_ids).transform("size")
    size = torch.tensor(counts.to_numpy(), device=active.device, dtype=torch.float32)
    weight = size.pow(-exponent)
    return (weight / weight[active].mean()).clamp(0.25, 4)


def robust_loss(errors, scale):
    """Apply a Charbonnier penalty to the square root of the map loss.

    Parameters
    ----------
    errors : torch.Tensor
        Nonnegative loss per example.
    scale : float
        Squared transition scale. At zero the original loss is retained.

    Returns
    -------
    torch.Tensor
        Losses with bounded influence from unusually large forecast errors.

    Notes
    -----
    This uses the fixed Charbonnier member of the family described by
    Barron (CVPR 2019, https://arxiv.org/abs/1701.03077). Applying it to
    the entire map avoids suppressing sharp individual wind gradients.
    """
    if scale < 0:
        raise ValueError("Robust scale must be nonnegative")
    if scale == 0:
        return errors
    return 2 * errors / (torch.sqrt(1 + errors / scale) + 1)


def _flags(indices, single):
    """Give the same network held cases and partially missing measurements."""
    u = torch.rand(len(indices), 1, 1, 1, device=indices.device)
    held = 0.24 - single / 2
    fixes = u >= held + single
    satellite = (u >= held) & ((u < held + single) | (u >= held + 2 * single))
    return fixes, satellite


def train_member(inputs, forecasts, truth, mask, scales, recipe, batch=96, intermediate=None):
    """Train one model and average its weights over recent optimisation steps.

    Parameters
    ----------
    inputs : Geometry
        Forecast fields and observations in the same order as the labels.
    forecasts : Forecasts
        Fitting-only raw and control fields and storm metadata.
    truth, mask : torch.Tensor
        Fitting analyses on the common analysis footprint.
    scales : torch.Tensor
        Raw fitting RMS error for each of the 28 output variables.
    recipe : Recipe
        Hyperparameters fixed before evaluation.
    batch : int, optional
        Training examples per step.
    intermediate : tuple, optional
        Fitting-only weather errors at the observation time and their spatial
        support. Required when the reconstruction weight is positive.

    Returns
    -------
    Adaptor
        Network ready for paired inference.
    """
    if not forecasts.frame.storm_temporal_role.eq("fit").all():
        raise ValueError("Only fitting storms may enter optimisation")
    device = forecasts.raw.device
    torch.manual_seed(recipe.seed)
    rng = np.random.default_rng(recipe.seed)
    active = forecasts.inputs.coverage[["fix", "wind", "infrared", "previous"]].any(axis=1)
    ids = torch.tensor(np.flatnonzero(active), device=device)
    if not len(ids):
        raise ValueError("Missing all new observations")
    weights = storm_weights(forecasts.frame.storm_id, ids, recipe.balance)
    if recipe.auxiliary and intermediate is None:
        raise ValueError("Missing reconstruction labels")
    block = recipe.block if recipe.auxiliary else None
    model = Adaptor(inputs.maps.size(1), reconstruct_at=block).to(
        device, memory_format=torch.channels_last
    )
    average = copy.deepcopy(model).requires_grad_(False)
    criterion = FieldLoss(scales, recipe.objective, recipe.detail, recipe.tail).to(device)
    rate = 0.003
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=rate, fused=device.type == "cuda", weight_decay=0.04
    )
    steps = len(ids.split(batch))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimiser, rate, epochs=recipe.epochs, steps_per_epoch=steps, pct_start=0.145
    )
    baseline = recipe.blend * forecasts.raw + (1 - recipe.blend) * forecasts.control
    for _ in range(recipe.epochs):
        shuffle = ids[torch.randperm(len(ids), device=device)]
        for rows in shuffle.split(batch):
            optimiser.zero_grad(set_to_none=True)
            flags = _flags(rows, recipe.single)
            turns = int(rng.integers(4))
            change = inputs.predict(model, rows, turns, *flags)
            if recipe.auxiliary:
                change, estimated = change
            fields = physical_grid(baseline[rows], change / scales, scales)
            errors = criterion(fields, truth[rows], mask[rows])
            loss = (robust_loss(errors, recipe.robust) * weights[rows]).mean()
            if recipe.auxiliary:
                target, support = intermediate
                squared = (estimated - target[rows]).square() * support[rows]
                count = support[rows].sum((1, 2, 3)).clamp_min(1)
                earlier = squared.sum((1, 2, 3)) / (28 * count)
                aux = robust_loss(earlier, recipe.robust) * weights[rows]
                loss = loss + recipe.auxiliary * aux.mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            scheduler.step()
            with torch.no_grad():
                torch._foreach_lerp_(
                    list(average.parameters()), list(model.parameters()), 0.045
                )
    for shadow, current in zip(average.buffers(), model.buffers(), strict=True):
        shadow.copy_(current)
    if not all(torch.isfinite(p).all() for p in average.parameters()):
        raise ValueError("Non-finite update network")
    average.auxiliary = None
    return average.eval()


def _checkpoint(path, payload):
    """Record only complete files and return an identity for the freeze manifest."""
    tmp = path.with_suffix(".pending")
    torch.save(payload, tmp)
    tmp.replace(path)
    return dict(file=path.name, sha256=digest(path))


def train(clock, recipes, history=False, device="cuda"):
    """Store fitting-only normalisation and member parameters for one clock.

    Parameters
    ----------
    clock : str
        One of the registered operational timing rules.
    recipes : sequence of Recipe
        Ensemble members and their loss functions.
    history : bool, optional
        Include an earlier GOES infrared scene.
    device : str, optional
        Training device.

    Returns
    -------
    dict
        Checksums of the input statistics and fitted checkpoints.
    """
    if clock not in CLOCKS or not recipes:
        raise ValueError("Expected a timing rule and at least one model")
    root = confine(OUT / "models" / clock)
    root.mkdir(exist_ok=True, parents=True)
    forecasts, truth, mask, state = fitting(clock, device, history)
    frame = forecasts.frame
    inputs = Geometry(forecasts.raw, forecasts.control, state["scales"], forecasts.inputs)
    used = forecasts.inputs.coverage[["fix", "wind", "infrared", "previous"]].any(axis=1)
    counts = dict(
        matched=len(frame),
        storms=int(frame.storm_id.nunique()),
        updated=int(used.sum()),
        updated_storms=int(frame.storm_id[used].nunique()),
    )
    intermediate = None
    if any(r.auxiliary for r in recipes):
        intermediate = reconstruction(frame, state["scales"])
        supported = intermediate[1].any((1, 2, 3)).cpu().numpy()
        counts["reconstruction"] = int((used & supported).sum())
        counts["reconstruction_storms"] = int(frame.storm_id[used & supported].nunique())
    counts["ri_forecasts"] = int((used & frame.ri_label.eq(1)).sum())
    counts["ri_storms"] = int(frame.storm_id[used & frame.ri_label.eq(1)].nunique())
    print(clock, counts, flush=True)
    stats = _checkpoint(root / "state.pt", state)
    members = []
    for i, recipe in enumerate(recipes):
        started = time.monotonic()
        model = train_member(
            inputs, forecasts, truth, mask, state["scales"], recipe, intermediate=intermediate
        )
        identity = _checkpoint(root / f"member-{i}.pt", model.state_dict())
        members.append(dict(**identity, recipe=asdict(recipe)))
        print(clock, i, recipe, round(time.monotonic() - started, 2), flush=True)
    return dict(clock=clock, training=counts, state=stats, members=members)
