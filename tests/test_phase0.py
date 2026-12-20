"""Phase 0 exit-gate tests: import smoke, path confinement, determinism, run metadata."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

import aifs_tcint
from aifs_tcint import paths, runtime


def test_package_imports_and_has_version():
    """Check package imports and has version."""
    assert isinstance(aifs_tcint.__version__, str)
    assert aifs_tcint.__version__


def test_workspace_root_is_expected_path():
    """Check workspace root is expected path."""
    expected = Path(os.environ.get("AIFS_TCINT_ROOT", Path(__file__).resolve().parents[1]))
    assert paths.workspace_root() == expected.resolve()
    assert paths.data_root() == paths.workspace_root() / "data"


def test_confine_accepts_in_workspace_relative_path():
    """Check confine accepts in workspace relative path."""
    resolved = paths.confine("outputs")
    assert resolved == paths.workspace_root() / "outputs"
    assert paths.workspace_root() in resolved.parents or resolved == paths.workspace_root()


def test_confine_accepts_in_workspace_absolute_path():
    """Check confine accepts in workspace absolute path."""
    target = paths.workspace_root() / "logs" / "x.log"
    assert paths.confine(target) == target


@pytest.mark.parametrize(
    "escapee",
    [
        "/tmp/outside.txt",
        "../sibling/file.txt",
    ],
)
def test_confine_rejects_outside_workspace(escapee):
    """Check confine rejects outside workspace."""
    with pytest.raises(paths.PathConfinementError):
        paths.confine(escapee)


def test_confine_resolves_dotdot_to_detect_escape():
    # A path that textually starts under the root but traverses out must be rejected.
    """Check confine resolves dotdot to detect escape."""
    escapee = paths.workspace_root() / "outputs" / ".." / ".." / ".." / "outside"
    with pytest.raises(paths.PathConfinementError):
        paths.confine(escapee)


def test_artifact_dir_creates_and_confines(tmp_path, monkeypatch):
    # Ensure artifact_dir returns a path under the root and creates it.
    """Check artifact dir creates and confines."""
    d = paths.artifact_dir("outputs")
    assert d.is_dir()
    assert d == paths.workspace_root() / "outputs"


def test_set_deterministic_is_reproducible():
    """Check set deterministic is reproducible."""
    import random

    runtime.set_deterministic(123)
    a = random.random()
    runtime.set_deterministic(123)
    b = random.random()
    assert a == b


def test_run_metadata_persists_inside_workspace():
    """Check run metadata persists inside workspace."""
    meta = runtime.new_run("audit-causality", ["--seed", "1"], seed=1)
    assert meta.command == "audit-causality"
    path = runtime.write_run_metadata(meta)
    assert path.is_file()
    # Persisted metadata must live inside the workspace root.
    assert paths.workspace_root() in path.resolve().parents
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["command"] == "audit-causality"
    assert data["seed"] == 1


def test_write_run_metadata_never_overwrites_existing():
    # Same run_id written twice must not clobber the first metadata file (collision guard).
    """Check write run metadata never overwrites existing."""
    meta = runtime.new_run("audit-causality", [], seed=1)
    requested = meta.run_id
    first = runtime.write_run_metadata(meta)
    # First write claims the requested name; persisted run_id matches the directory.
    assert first.parent.name == requested
    assert json.loads(first.read_text(encoding="utf-8"))["run_id"] == requested
    # Second write collides -> atomically allocates a suffixed directory and updates
    # meta.run_id so the persisted record matches its directory.
    again = runtime.write_run_metadata(meta)
    assert again != first
    assert first.is_file() and again.is_file()
    assert again.parent.name == meta.run_id
    assert json.loads(again.read_text(encoding="utf-8"))["run_id"] == meta.run_id
    assert again.parent.name != first.parent.name


def test_write_run_metadata_concurrent_writers_do_not_clobber(monkeypatch, tmp_path):
    # Concurrent writers racing on the same run_id each claim a distinct directory.
    # Atomicity relies on mkdir(exist_ok=False) as the claim primitive; the assertions are
    # deterministic: regardless of scheduling, every writer gets a unique directory with
    # intact metadata, and no two writers share a directory.
    """Check write run metadata concurrent writers do not clobber."""
    import threading

    out = tmp_path / "outputs"

    def fake_artifact_dir(name: str) -> Path:
        """Simulate artifact dir without external services."""
        out.mkdir(parents=True, exist_ok=True)
        return out

    monkeypatch.setattr(runtime, "artifact_dir", fake_artifact_dir)

    shared_run_id = "20240901T120000000000Z"
    n_writers = 8
    barrier = threading.Barrier(n_writers)
    results: list[Path] = []
    errors: list[BaseException] = []

    def writer() -> None:
        """Prepare the writer fixture."""
        try:
            barrier.wait()
            meta = runtime.RunMetadata(run_id=shared_run_id, command="t", args=[])
            results.append(runtime.write_run_metadata(meta, subdir="concurrency"))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer) for _ in range(n_writers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    assert len(results) == n_writers
    # Every writer claimed a distinct directory.
    dirs = {p.parent for p in results}
    assert len(dirs) == n_writers
    # Each metadata file is intact and its run_id matches its directory.
    for p in results:
        data = json.loads(p.read_text(encoding="utf-8"))
        assert data["run_id"] == p.parent.name
        assert data["run_id"].startswith(shared_run_id)
    # The base name is claimed by exactly one writer; the rest are suffixed. mkdir(
    # exist_ok=False) is the atomic claim, so on a fresh base directory exactly one writer
    # wins the unsuffixed name regardless of scheduling.
    base_count = sum(1 for p in results if p.parent.name == shared_run_id)
    assert base_count == 1
