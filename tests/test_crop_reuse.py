"""Tests for verified reuse of immutable satellite crop artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from aifs_tcint.data.preprocessing import PreprocessingError
from aifs_tcint.observations.satellite_crops import CROP_WORKLIST_SCHEMA, SATELLITE_CROP_SCHEMA
from aifs_tcint.updater.updater_episodes import _load_crop_events


def _write_crop(root: Path, payload: bytes, *, event_id: str = "event-1") -> None:
    """Write crop for the test case."""
    directory = root / "geo" / event_id
    directory.mkdir(parents=True)
    crop_path = directory / "crop.npz"
    crop_path.write_bytes(payload)
    manifest = {
        "schema": SATELLITE_CROP_SCHEMA,
        "event_id": event_id,
        "contract_sha256": "contract-1",
        "artifact_sha256": hashlib.sha256(payload).hexdigest(),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def _write_worklist(path: Path) -> None:
    """Write worklist for the test case."""
    payload = {
        "schema": CROP_WORKLIST_SCHEMA,
        "tasks": [
            {
                "event_id": "event-1",
                "modality": "geo",
                "contract_sha256": "contract-1",
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_load_crop_events_uses_verified_fallback_root(confined_tmp: Path) -> None:
    """Check load crop events uses verified fallback root."""
    worklist = confined_tmp / "worklist.json"
    primary = confined_tmp / "primary"
    fallback = confined_tmp / "fallback"
    primary.mkdir()
    fallback.mkdir()
    _write_worklist(worklist)
    _write_crop(fallback, b"verified-crop")

    events, exclusions, source = _load_crop_events(
        worklist_path=worklist,
        crop_root=primary,
        additional_crop_roots=(fallback,),
    )

    assert source == worklist
    assert exclusions == {}
    assert events["event-1"]["artifact_sha256"] == hashlib.sha256(
        b"verified-crop"
    ).hexdigest()


def test_load_crop_events_rejects_conflicting_roots(confined_tmp: Path) -> None:
    """Check load crop events rejects conflicting roots."""
    worklist = confined_tmp / "worklist.json"
    primary = confined_tmp / "primary"
    fallback = confined_tmp / "fallback"
    primary.mkdir()
    fallback.mkdir()
    _write_worklist(worklist)
    _write_crop(primary, b"first-crop")
    _write_crop(fallback, b"different-crop")

    with pytest.raises(PreprocessingError, match="crop roots conflict"):
        _load_crop_events(
            worklist_path=worklist,
            crop_root=primary,
            additional_crop_roots=(fallback,),
        )
