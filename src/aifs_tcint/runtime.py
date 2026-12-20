"""Deterministic runtime helpers: seeds, run metadata, and logging.

Phase 0 provides the minimal scaffolding that later phases reuse so that every run is
reproducible and self-describing. Nothing here performs scientific computation.
"""

from __future__ import annotations

import json
import logging
import random
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from . import __version__
from .paths import artifact_dir, confine

DEFAULT_SEED = 20260804


def set_deterministic(seed: int = DEFAULT_SEED) -> int:
    """Seed Python's RNG and return the seed used.

    NumPy/torch seeding is added when those dependencies are imported by later phases;
    seeding only ``random`` here keeps Phase 0 import-light and side-effect-free at
    import time.
    """
    random.seed(seed)
    return seed


@dataclass
class RunMetadata:
    """Self-describing record for a single CLI invocation."""

    run_id: str
    command: str
    args: list[str]
    package_version: str = __version__
    python_version: str = field(default_factory=lambda: sys.version.split()[0])
    seed: int = DEFAULT_SEED
    start_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    workspace_root: str = field(default_factory=lambda: str(confine(".")))
    extra: dict = field(default_factory=dict)

    def to_json(self) -> str:
        """Serialize run metadata as indented JSON."""
        return json.dumps(asdict(self), indent=2, sort_keys=True)


def new_run(
    command: str, args: list[str] | None = None, seed: int = DEFAULT_SEED
) -> RunMetadata:
    """Create a RunMetadata with a timestamped run id.

    The run id is UTC to microsecond resolution so that two invocations in the same
    second rarely collide. ``write_run_metadata`` makes the final uniqueness guarantee
    by atomically allocating a run directory: on collision it appends a numeric suffix
    (``-2``, ``-3``, ...) rather than overwriting, so concurrent writers cannot clobber
    one another.
    """
    now = datetime.now(UTC)
    run_id = now.strftime("%Y%m%dT%H%M%S") + f"{now.microsecond:06d}Z"
    set_deterministic(seed)
    return RunMetadata(run_id=run_id, command=command, args=list(args or []), seed=seed)


def write_run_metadata(meta: RunMetadata, *, subdir: str = "runs") -> Path:
    """Persist run metadata under ``outputs/<subdir>/<run_id>/metadata.json``.

    The run directory is allocated atomically: ``mkdir(exist_ok=False)`` is the
    filesystem-level claim, so concurrent writers racing on the same ``run_id`` each get
    a distinct directory and cannot overwrite one another (the previous exists-check +
    ``mkdir(exist_ok=True)`` was a TOCTOU race). If the requested name is already taken,
    a numeric suffix (``-2``, ``-3``, ...) is appended until a free name is claimed.

    The allocated directory name is written back into ``meta.run_id`` so the persisted
    record matches the directory it lives in. Callers that need the final identity should
    read ``meta.run_id`` (or the returned path's parent) after this call.
    """
    base = artifact_dir("outputs") / subdir
    allocated = _allocate_run_dir(base, meta.run_id)
    meta.run_id = allocated.name
    path = allocated / "metadata.json"
    path.write_text(meta.to_json(), encoding="utf-8")
    return path


def _allocate_run_dir(base: Path, run_id: str) -> Path:
    """Atomically claim a unique run directory under ``base``.

    ``mkdir(exist_ok=False)`` is atomic on POSIX filesystems, so it is the claim
    primitive: the process that creates the directory owns it. A writer that loses the
    claim for one name retries with a suffixed name instead of overwriting the winner's
    directory. This closes the time-of-check-to-time-of-use window that the previous
    ``exists()`` + ``mkdir(exist_ok=True)`` sequence left open.
    """
    candidate = base / run_id
    suffix = 2
    while True:
        try:
            candidate.mkdir(parents=True, exist_ok=False)
            return candidate
        except FileExistsError:
            candidate = base / f"{run_id}-{suffix}"
            suffix += 1


def configure_logging(
    name: str = "aifs_tcint", *, level: int = logging.INFO
) -> logging.Logger:
    """Configure a logger that writes to ``logs/`` and stderr.

    Safe to call once per process; repeat calls return the configured logger without
    adding duplicate handlers.
    """
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")

    log_dir = artifact_dir("logs")
    log_path = log_dir / f"{name}.log"
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(fmt)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)
    return logger
