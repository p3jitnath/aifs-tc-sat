"""Confine run inputs and outputs to the project workspace."""

from __future__ import annotations

import os
from pathlib import Path

# Editable installs use the checkout. A separate data workspace can be selected at launch.
WORKSPACE_ROOT = Path(os.environ.get("AIFS_TCINT_ROOT", Path(__file__).resolve().parents[2]))
WORKSPACE_ROOT = WORKSPACE_ROOT.resolve()

# Writable artifact subdirectories the project may create under the root.
_ARTIFACT_SUBDIRS: dict[str, Path] = {
    "outputs": WORKSPACE_ROOT / "outputs",
    "logs": WORKSPACE_ROOT / "logs",
    "configs": WORKSPACE_ROOT / "configs",
    "weights": WORKSPACE_ROOT / "weights",
    "ncar-wrf": WORKSPACE_ROOT / "ncar-wrf",
}

# Read-only data root inside the workspace (raw products and existing manifests).
DATA_ROOT = WORKSPACE_ROOT / "data"


class PathConfinementError(RuntimeError):
    """Raised when a path would escape the permitted workspace root."""


def workspace_root() -> Path:
    """Return the resolved workspace root."""
    return WORKSPACE_ROOT


def data_root() -> Path:
    """Return the in-workspace read-only data root."""
    return DATA_ROOT


def artifact_dir(name: str) -> Path:
    """Return a writable artifact directory, creating it if necessary."""
    if name not in _ARTIFACT_SUBDIRS:
        raise KeyError(f"unknown artifact directory: {name!r}")
    path = _ARTIFACT_SUBDIRS[name]
    path.mkdir(parents=True, exist_ok=True)
    return path


def confine(path: str | Path, *, must_exist: bool = False) -> Path:
    """Resolve ``path`` and assert it stays inside the workspace root.

    Relative paths are interpreted relative to the workspace root. Symlinks and ``..``
    segments are resolved so that escapes are detected. ``must_exist`` adds an existence
    check but does not change confinement behaviour.
    """
    p = Path(path)
    if not p.is_absolute():
        p = WORKSPACE_ROOT / p
    resolved = p.resolve(strict=False)
    try:
        resolved.relative_to(WORKSPACE_ROOT)
    except ValueError as exc:
        raise PathConfinementError(
            f"path {path!r} resolves to {resolved}, outside workspace root {WORKSPACE_ROOT}"
        ) from exc
    if must_exist and not resolved.exists():
        raise FileNotFoundError(resolved)
    return resolved
