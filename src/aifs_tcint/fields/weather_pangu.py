"""Run Pangu-Weather on the current AIFS initialization for research comparison.

Use the official six-hour and 24-hour ONNX models and the lead-time routing
described at https://github.com/198808xc/Pangu-Weather. The weights stay local.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from ..paths import confine
from .field_archive import digest
from .spatial_archive import SPATIAL
from .weather_inputs import LEVELS, VARIABLES, cache_forecasts

WEIGHTS = {
    6: "8a4c022a7dd65fdc235757ba907574bc9a1fc0223a2ea4a4800961a52f475e97",
    24: "613a5c140a1399abcaffb4dbce32af373a1f5f56c515704f5be61925bb9fdcfd",
}
CHECKPOINT = "+".join(WEIGHTS.values())
ORDER = [
    VARIABLES.index(f"{var}_{p}")
    for var in ("z", "q", "t", "u", "v")
    for p in reversed(LEVELS)
] + [VARIABLES.index(name) for name in ("msl", "10u", "10v", "2t")]
INVERSE = np.argsort(ORDER).tolist()


def _session(hours: int):
    """Load a pinned ONNX model and require GPU inference."""
    import onnxruntime as ort

    path = confine(Path("downloads/pangu") / f"pangu_weather_{hours}.onnx", must_exist=True)
    if digest(path) != WEIGHTS[hours]:
        raise ValueError("Unexpected ONNX checkpoint")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.enable_mem_pattern = False
    provider = (
        "CUDAExecutionProvider",
        dict(
            device_id=0,
            gpu_mem_limit=39 * 1024**3,
            cudnn_conv_algo_search="HEURISTIC",
            arena_extend_strategy="kSameAsRequested",
        ),
    )
    session = ort.InferenceSession(str(path), sess_options=options, providers=[provider])
    if session.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA execution provider unavailable")
    return session


def _step(session, fields: torch.Tensor) -> torch.Tensor:
    """Bind contiguous atmospheric and surface views directly to GPU memory."""
    if fields.shape != (69, 721, 1440) or not fields.is_contiguous():
        raise ValueError("Pangu expects 65 upper-air and four surface channels")
    if fields.dtype != torch.float32 or fields.device != torch.device("cuda:0"):
        raise ValueError("Pangu requires float32 on the selected CUDA device")
    forecast = torch.empty_like(fields)
    binding = session.io_binding()
    for bind, name, planes in (
        (binding.bind_input, "input", fields),
        (binding.bind_output, "output", forecast),
    ):
        bind(name, "cuda", 0, np.float32, (5, 13, 721, 1440), planes.data_ptr())
        bind(name + "_surface", "cuda", 0, np.float32, (4, 721, 1440), planes[65:].data_ptr())
    torch.cuda.synchronize()
    session.run_with_iobinding(binding)
    binding.synchronize_outputs()
    return forecast


def _build(grid, device):
    """Use three six-hour steps and a direct forecast for the final 24-hour map."""
    short = _session(6)
    daily = _session(24)

    def predict(native, stamp):
        """Map one initial state to four successive forecasts in canonical channel order."""
        initial = grid.regrid(native[-1])[ORDER].contiguous()
        fields = initial
        for _ in range(3):
            fields = _step(short, fields)
            yield fields[INVERSE]
        yield _step(daily, initial)[INVERSE]

    return predict


def forecast(role: str) -> None:
    """Prepare Pangu-Weather inputs for spatial correction.

    Parameters
    ----------
    role : str
        Fit, calibration or test storm set.
    """
    cache_forecasts(role, SPATIAL / "pangu", CHECKPOINT, 721, "cuda", _build)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roles", nargs="+", choices=("fit", "calibration", "test"))
    args = parser.parse_args()
    for role in args.roles:
        forecast(role)
