"""Run the field experiment with the audited local multiyear inputs.

Run the stages in order on a fresh workspace. The preparation stage requires
the baseline inventories, AIFS NetCDFs, CARQ decks, matched correction
features and IBTrACS targets. Scoring also requires both scalar replay archives.
The verify stage can be repeated against existing forecasts.
"""

import argparse
import json

from ..paths import confine
from .field_archive import ROOT, digest, extract
from .field_data import prepare
from .field_path import prepare_path
from .field_replay import replay
from .field_scores import RECIPE, evaluate
from .field_training import train
from .field_verify import verify


def run(stage: str, device: str, workers: int) -> None:
    """Run one research stage without selecting on future storm outcomes.

    Parameters
    ----------
    stage : str
        Prepare, train, calibrate, test or verify.
    device : str
        PyTorch execution device.
    workers : int
        Number of parallel archive readers during extraction.
    """
    spec = json.loads(confine(RECIPE, must_exist=True).read_text())
    manifest = confine(ROOT / "frozen.json")
    if stage == "prepare":
        for period in ("development", "test"):
            extract(period, workers)
            prepare(period, device)
            prepare_path(period, device)
    elif stage == "train":
        for family, options in spec["systems"].items():
            for seed in spec["seeds"]:
                train(
                    f"{family}{seed}",
                    seed,
                    spec["epochs"],
                    spec["ri_weight"],
                    device=device,
                    **spec["common"],
                    **options,
                )
    elif stage == "calibrate":
        if manifest.exists():
            raise FileExistsError("The development run is already frozen")
        for family, names in spec["ensembles"].items():
            replay("development", family, list(names), device, calibrate=family == "maps")
            folder = confine(ROOT / "replay/development" / family, must_exist=True)
            spec["ensembles"][family] = json.loads((folder / "audit.json").read_text())
        spec["grid_coefficients_sha256"] = digest(
            confine(ROOT / "replay/development/maps/gains.npy")
        )
        with manifest.open("x") as stream:
            json.dump(spec, stream, indent=2)
    else:
        recipe = manifest if manifest.is_file() else RECIPE
        if stage == "test":
            frozen = json.loads(confine(recipe, must_exist=True).read_text())
            for family, members in frozen["ensembles"].items():
                for name, metadata in members.items():
                    if (
                        digest(confine(ROOT / "models" / name / "best.pt"))
                        != metadata["sha256"]
                    ):
                        raise ValueError(f"Checkpoint changed after calibration: {name}")
                replay(
                    "test",
                    family,
                    list(members),
                    device,
                    export=family == "maps",
                    calibrate=family == "maps",
                )
        evaluate(recipe)
        print(verify(device))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "calibrate", "test", "verify"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.stage, args.device, args.workers)
