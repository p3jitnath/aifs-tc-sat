"""Shared pytest fixtures.

``confined_tmp`` provides a temporary directory that resolves inside the workspace root.
pytest's built-in ``tmp_path`` lives under the system temp dir (outside the workspace), so
it trips ``aifs_tcint.paths.confine``. Tests that exercise write boundaries which confine
(e.g. ``manifest.write_manifest``) need a temp dir that is genuinely inside the workspace
without weakening confinement. The fixture creates a unique subdirectory under the
writable ``outputs/`` tree and removes only that directory on teardown.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from uuid import uuid4

import pytest

from aifs_tcint.paths import workspace_root


@pytest.fixture
def confined_tmp() -> Path:
    """Yield a unique workspace directory and remove it after the test."""
    d = workspace_root() / "outputs" / "test-tmp" / uuid4().hex
    d.mkdir(parents=True, exist_ok=True)
    yield d
    shutil.rmtree(d, ignore_errors=True)
