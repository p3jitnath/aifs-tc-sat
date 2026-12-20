"""Fit spatial residual networks on 2016–2022 storms and select on 2023 only."""

from __future__ import annotations

import argparse
import copy
import json
import time

import torch

from ..paths import confine
from .spatial_archive import SPATIAL
from .spatial_inputs import ForecastTiles, Verification
from .spatial_model import SpatialUNet

DEFAULT = ("state", "texture", "start", "earlier", "background", "previous", "lagged", "end")


def _forward(model, inputs, context, rows):
    """Accumulate signed residuals in float32 after low-precision convolutions."""
    planes = inputs[rows].contiguous(memory_format=torch.channels_last)
    if planes.is_cuda:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return model(planes.bfloat16(), context[rows])
    return model(planes.float(), context[rows])


@torch.no_grad()
def predict(model, inputs, context, rows, batch=192):
    """Predict residuals in row order and without access to supervision.

    Parameters
    ----------
    model : torch.nn.Module
        Spatial correction network.
    inputs, context : torch.Tensor
        Spatial planes and scalar features in forecast order.
    rows : torch.Tensor
        Indices of forecasts to process.
    batch : int, optional
        Maximum number of forecasts per pass.

    Returns
    -------
    torch.Tensor
        Normalized increments in the requested order.
    """
    model.eval()
    return torch.cat([_forward(model, inputs, context, idx) for idx in rows.split(batch)])


def train(
    name: str,
    seed: int,
    epochs: int,
    families: tuple[str, ...] = DEFAULT,
    width: int = 64,
    depth: int = 3,
    dropout: float = 0.1,
    batch: int = 128,
    lr: float = 0.002,
    device: str = "cuda",
) -> None:
    """Optimize a field model with a moving average of the trainable parameters.

    Parameters
    ----------
    name : str
        Unique name for the local checkpoint and calibration history.
    seed : int
        Pseudorandom initialization and sampling seed.
    epochs : int
        Maximum training epochs.
    families : tuple of str, optional
        Ordered groups of input planes.
    width, depth : int, optional
        Network width and number of bottleneck blocks.
    dropout : float, optional
        Probability of dropping a hidden feature map.
    batch : int, optional
        Forecasts per gradient update.
    lr : float, optional
        Peak learning rate of the cosine schedule.
    device : str, optional
        Torch device.
    """
    out = confine(SPATIAL / "models" / name)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    tiles = ForecastTiles("development", device)
    labels = Verification(tiles)
    inputs = tiles.features(families)
    tiles.planes.clear()
    print(
        "input",
        inputs.shape,
        "fit",
        len(labels.train),
        "validation",
        len(labels.valid),
        "raw",
        labels.reference.mean().item(),
        flush=True,
    )
    architecture = dict(
        channels=inputs.size(1),
        context=tiles.context.size(1),
        width=width,
        depth=depth,
        dropout=dropout,
    )
    config = dict(
        name=name,
        seed=seed,
        epochs=epochs,
        families=families,
        batch=batch,
        lr=lr,
        architecture=architecture,
    )
    (out / "settings.json").write_text(json.dumps(config, indent=2) + "\n")
    model = SpatialUNet(**architecture).to(device, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.025, fused=inputs.is_cuda
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        lr,
        epochs=epochs,
        steps_per_epoch=len(labels.train.split(batch)),
        pct_start=0.1,
        div_factor=5,
        final_div_factor=10,
    )
    tracked, live = list(ema.parameters()), list(model.parameters())
    best = float("inf")
    step = 0
    for epoch in range(1, epochs + 1):
        start = time.monotonic()
        order = labels.train[torch.randperm(len(labels.train), device=device)]
        losses = []
        for idx in order.split(batch):
            optimizer.zero_grad(set_to_none=True)
            residual = _forward(model, inputs, tiles.context, idx)
            mask = labels.mask[idx]
            error = (residual - labels.target[idx]).square()
            loss = ((error * mask).sum((2, 3)) / mask.sum((2, 3))).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(live, 1.0)
            optimizer.step()
            schedule.step()
            losses.append(loss.detach())
            step += 1
            with torch.no_grad():
                torch._foreach_lerp_(tracked, live, max(0.015, 2 / (step + 1)))
        estimated = predict(ema, inputs, tiles.context, labels.valid)
        metrics = labels.score(estimated)
        score = metrics.mean().item()
        reduction = 100 * (1 - score / labels.reference.mean().item())
        surface = 100 * (1 - metrics[20:23].sum() / labels.reference[20:23].sum()).item()
        record = dict(
            epoch=epoch,
            seconds=round(time.monotonic() - start, 2),
            train=torch.stack(losses).mean().item(),
            calibration=score,
            reduction=reduction,
            surface=surface,
            channel=metrics.tolist(),
        )
        with (out / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        print(
            f"{epoch:3}  {record['seconds']:5.1f}s  fit {record['train']:.5f}  "
            f"cal {score:.6f}  all {reduction:6.2f}%  surface {surface:6.2f}%",
            flush=True,
        )
        if score < best:
            best = score
            checkpoint = dict(
                config=config,
                epoch=epoch,
                calibration=score,
                stats=tiles.stats,
                state=ema.state_dict(),
            )
            torch.save(checkpoint, out / "pending.pt")
            (out / "pending.pt").replace(out / "best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--families", nargs="+", default=DEFAULT)
    train(**vars(parser.parse_args()))
