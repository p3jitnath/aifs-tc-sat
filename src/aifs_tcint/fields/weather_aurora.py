"""Generate complementary global weather forecasts on the frozen AIFS inputs.

The optional Aurora 0.25 degree pretrained model and its static fields are
published by Microsoft at https://huggingface.co/microsoft/aurora. Both input
states are the archived ERA5 grids that initialized AIFS. Track geometry comes
solely from the AIFS forecast, including when multiple storms share a cycle.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import torch

from ..paths import confine
from .field_archive import digest
from .spatial_archive import SPATIAL
from .weather_inputs import ATMOSPHERE, LEVELS, SURFACE, cache_forecasts

CHECKPOINT = "64e6c62a7043498292a6462e8c3a08171300bc166cba6b2b557021c4b684a4c9"
STATIC = "e382103f6b24bcf1f996cc0af217c71ff2fc66507a5221e1300b5017581bd318"
MODEL_ROOT = Path("downloads/aurora")


def _static(device: str) -> dict:
    """Load only the published, digest-pinned static grids."""
    path = confine(MODEL_ROOT / "aurora-0.25-static.pickle", must_exist=True)
    if digest(path) != STATIC:
        raise ValueError("Unrecognized fixed grid")
    with path.open("rb") as stream:
        values = pickle.load(stream)
    return {k: torch.as_tensor(v[:720], device=device) for k, v in values.items()}


def _network(device: str):
    """Load the selected global ERA5 checkpoint with strict key matching."""
    from aurora import AuroraPretrained

    path = confine(MODEL_ROOT / AuroraPretrained.default_checkpoint_name, must_exist=True)
    if digest(path) != CHECKPOINT:
        raise ValueError("Unexpected pretrained weights")
    with torch.device(device):
        model = AuroraPretrained(autocast=True)
    model.load_checkpoint_local(str(path))
    return model.eval()


def _batch(fields, grid, static, stamp):
    """Organize surface variables and 13-level columns in native Aurora order."""
    from aurora import Batch, Metadata

    surface = {key: fields[None, :, i] for i, key in enumerate(SURFACE)}
    upper = fields[:, len(SURFACE) :].unflatten(1, (len(ATMOSPHERE), len(LEVELS)))
    air = {key: upper[None, :, i] for i, key in enumerate(ATMOSPHERE)}
    metadata = Metadata(grid.lat, grid.lon, (stamp,), LEVELS)
    return Batch(surface, static, air, metadata)


def _planes(prediction):
    """Return forecasts ordered identically to the two input states."""
    return torch.cat(
        [
            *(prediction.surf_vars[k][0, -1, None] for k in SURFACE),
            *(prediction.atmos_vars[k][0, -1] for k in ATMOSPHERE),
        ]
    )


def _build(grid, device):
    """Instantiate the model on one grid and reuse it for every forecast origin."""
    from aurora import rollout

    torch.set_float32_matmul_precision("high")
    static = _static(device)
    model = _network(device)

    def predict(native, stamp):
        """Advance the two input states for four six-hour steps."""
        batch = _batch(grid.regrid(native), grid, static, stamp)
        for prediction in rollout(model, batch, steps=4):
            yield _planes(prediction)

    return predict


def forecast(role: str, device: str = "cuda") -> None:
    """Run global forecasts and cache only the crops needed by the adaptor.

    Parameters
    ----------
    role : str
        Fit, calibration or test storms.
    device : str, optional
        Torch device for the frozen global weather model.
    """
    cache_forecasts(role, SPATIAL / "aurora6", CHECKPOINT, 720, device, _build)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="+", choices=("fit", "calibration", "test"))
    args = parser.parse_args()
    for role in args.roles:
        forecast(role)
