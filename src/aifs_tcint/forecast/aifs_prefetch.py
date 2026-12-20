"""Warm an attempt's ERA5 cache with the pinned Anemoi input preparation path.

Run this file with the pinned inference interpreter, not the project interpreter.
The caller supplies the same Earthkit environment used for forecast inference.
No forecast output or GPU model is created.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path


def prepare_inputs(config_path: Path) -> dict:
    """Retrieve and validate the complete initial tensor using Anemoi.

    Parameters
    ----------
    config_path : Path
        Forecast configuration within this repository. Its Earthkit cache must
        be configured by the calling process before importing Anemoi.

    Returns
    -------
    dict
        Input timestamp, tensor shape and digest, and elapsed preparation time.
    """
    from anemoi.inference.config import load_config
    from anemoi.inference.runners import create_runner

    root = Path(__file__).resolve().parents[3]
    config_path = config_path.resolve(strict=True)
    config_path.relative_to(root)
    started = time.monotonic()
    config = load_config(str(config_path), [], defaults=None)
    runner = create_runner(config)
    input_state = runner.create_input().create_input_state(date=config.date)
    runner.constant_forcings_inputs = runner.checkpoint.constant_forcings_inputs(
        runner, input_state
    )
    runner.dynamic_forcings_inputs = runner.checkpoint.dynamic_forcings_inputs(
        runner, input_state
    )
    tensor = runner.prepare_input_tensor(input_state)
    return {
        "date": input_state["date"].isoformat(),
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype),
        "tensor_sha256": hashlib.sha256(memoryview(tensor).cast("B")).hexdigest(),
        "duration_seconds": round(time.monotonic() - started, 3),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(prepare_inputs(arguments.config), sort_keys=True))
