"""Fit spatial residual networks on 2016–2022 storms and select on 2023 only."""

from __future__ import annotations

import argparse
import copy
import json
import time

import torch

from ..paths import confine
from .spatial_archive import SPATIAL
from .spatial_batches import IssuedForecasts
from .spatial_inputs import ForecastTiles, Verification
from .spatial_model import ARCHITECTURES

DEFAULT = ("state", "texture", "start", "earlier", "background", "previous", "lagged", "end")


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
    mode: str = "observed",
    operators: bool = True,
    network: str = "multiscale",
    rotate: bool = False,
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
    mode : str, optional
        Control for forecast-only training, fixes for CARQ, or observed
        for both fixes and satellite images.
    operators : bool, optional
        Estimate local movement and smoothing in addition to residuals.
    network : str, optional
        Use multiscale features or a short-range convolutional filter.
    rotate : bool, optional
        Rotate each training batch and unrotate outputs before computing errors.
    """
    out = confine(SPATIAL / "models" / name)
    out.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    tiles = ForecastTiles("development", device)
    labels = Verification(tiles)
    bank = IssuedForecasts(
        tiles, "development", families, operators, observed=mode != "control"
    )
    print(
        "input",
        bank.inputs.shape,
        "fit",
        len(labels.train),
        "validation",
        len(labels.valid),
        "raw",
        labels.reference.mean().item(),
        flush=True,
    )
    architecture = dict(
        channels=bank.channels,
        context=bank.features,
        operators=operators,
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
        network=network,
        rotate=rotate,
        mode=mode,
    )
    (out / "settings.json").write_text(json.dumps(config, indent=2) + "\n")
    model = ARCHITECTURES[network](**architecture).to(
        device, memory_format=torch.channels_last
    )
    ema = copy.deepcopy(model).requires_grad_(False)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=0.025, fused=bank.inputs.is_cuda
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
            rows = bank.select(idx, torch.rand(len(idx), device=device))
            residual = bank.forward(model, rows, mode, step % 4 if rotate else 0)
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
        for averaged, current in zip(ema.buffers(), model.buffers(), strict=True):
            averaged.copy_(current)
        metrics = bank.validation(ema, labels, mode)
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
    parser.add_argument("--rotate", action="store_true")
    parser.add_argument("--network", choices=ARCHITECTURES, default="multiscale")
    parser.add_argument("--families", nargs="+", default=DEFAULT)
    parser.add_argument("--mode", choices=("control", "fixes", "observed"), default="observed")
    parser.add_argument("--operators", action=argparse.BooleanOptionalAction, default=True)
    train(**vars(parser.parse_args()))
