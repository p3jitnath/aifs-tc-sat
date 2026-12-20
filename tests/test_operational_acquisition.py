"""Tests for the dataset-wide operational-fix inventory and downloader."""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path
from urllib.error import URLError

import pytest

import aifs_tcint.fixes.operational_acquisition as acquisition
from aifs_tcint.fixes.operational_acquisition import (
    OperationalAcquisitionError,
    build_inventory,
    download_sources,
    load_manifest,
    write_manifest,
)
from aifs_tcint.paths import workspace_root


def _write_splits(path: Path, season: int = 2099) -> None:
    """Write splits for the test case."""
    rows = [
        (f"AL01{season}", season, "NA"),
        (f"EP01{season}", season, "EP"),
        (f"CP01{season}", season, "EP"),
        (f"WP01{season}", season, "WP"),
        (f"IO01{season}", season, "NI"),
        (f"SH01{season}", season, "SI"),
        (f"IBTRACS:{season}001N00001", season, "SP"),
    ]
    path.write_text(
        "storm_id,season,basin\n"
        + "\n".join(f"{storm},{season},{basin}" for storm, season, basin in rows)
        + "\n",
        encoding="utf-8",
    )


def test_inventory_covers_agency_families_and_excludes_target_only_ids(confined_tmp):
    """Check inventory covers agency families and excludes target only IDs."""
    splits = confined_tmp / "splits.csv"
    _write_splits(splits)
    manifest = build_inventory(splits, expected_years=(2099,))

    assert manifest["scope"]["storm_count"] == 7
    assert manifest["scope"]["agency_identifier_storm_count"] == 6
    assert manifest["scope"]["authority_counts"] == {
        "JTWC": 3,
        "NHC": 3,
        "target-only-excluded": 1,
    }
    sources = {source["expected_storm_id"]: source for source in manifest["sources"]}
    assert sources["AL012099"]["url"] == (
        "https://ftp.nhc.noaa.gov/atcf/archive/2099/aal012099.dat.gz"
    )
    assert sources["CP012099"]["authority"] == "NOAA/NWS/NHC"
    assert sources["WP012099"]["status"] == "access_request_required"
    assert sources["WP012099"]["url"] == acquisition.JTWC_A_DECK_REQUEST_URI
    assert sources["WP012099"]["substitution_forbidden"] is True
    assert sources["IBTRACS:2099001N00001"]["status"] == "excluded_no_agency_identifier"
    assert all(source["bytes"] is None for source in manifest["sources"])

    path, sidecar = write_manifest(
        manifest, confined_tmp / "dataset_acquisition_manifest.json"
    )
    assert path.exists()
    assert sidecar.exists()
    assert not list(confined_tmp.glob("*.tmp"))
    loaded = load_manifest(path)
    assert (
        loaded["availability_contract"]["best_track_or_ibtracs_substitution_allowed"] is False
    )


class _Response:
    """Prepare the response fixture."""

    def __init__(self, payload: bytes, status: int):
        """Initialize the instance with its configured inputs."""
        self.payload = payload
        self.status = status
        self.offset = 0

    def getcode(self):
        """Return the simulated HTTP response status."""
        return self.status

    def read(self, size: int = -1) -> bytes:
        """Return bytes supplied by the simulated HTTP response."""
        if size < 0:
            size = len(self.payload) - self.offset
        chunk = self.payload[self.offset : self.offset + size]
        self.offset += len(chunk)
        return chunk

    def __enter__(self):
        """Return the response object for the simulated request."""
        return self

    def __exit__(self, *_args):
        """Finish the simulated request without suppressing exceptions."""
        return False


def test_download_resumes_part_and_atomically_records_provenance(monkeypatch, confined_tmp):
    """Check download resumes part and atomically records provenance."""
    splits = confined_tmp / "splits.csv"
    _write_splits(splits)
    manifest = build_inventory(splits, expected_years=(2099,))
    source = next(
        source for source in manifest["sources"] if source["expected_storm_id"] == "AL012099"
    )
    local = confined_tmp / "raw" / "aal012099.dat.gz"
    source["local_path"] = local.relative_to(workspace_root()).as_posix()
    manifest_path, _sidecar = write_manifest(
        manifest, confined_tmp / "dataset_acquisition_manifest.json"
    )

    payload = gzip.compress(b"EPHEMERAL ATCF TEST\n")
    partial = local.with_name(local.name + ".part")
    partial.parent.mkdir(parents=True)
    split_at = max(1, len(payload) // 2)
    partial.write_bytes(payload[:split_at])
    monkeypatch.setattr(
        acquisition,
        "urlopen",
        lambda _request, timeout: _Response(payload[split_at:], 206),
    )

    stats = download_sources(manifest_path, limit=1)
    assert stats["downloaded"] == 1
    assert local.read_bytes() == payload
    assert not partial.exists()
    loaded = load_manifest(manifest_path)
    downloaded = next(
        item for item in loaded["sources"] if item["source_id"] == source["source_id"]
    )
    assert downloaded["status"] == "downloaded"
    assert downloaded["bytes"] == len(payload)
    assert downloaded["sha256"] == hashlib.sha256(payload).hexdigest()
    assert downloaded["retrieved_at_utc"]
    assert downloaded["retrieval_timestamp_source"]


def test_failed_download_keeps_resumable_partial_and_no_final_file(monkeypatch, confined_tmp):
    """Check failed download keeps resumable partial and no final file."""
    splits = confined_tmp / "splits.csv"
    _write_splits(splits)
    manifest = build_inventory(splits, expected_years=(2099,))
    source = next(
        source for source in manifest["sources"] if source["expected_storm_id"] == "AL012099"
    )
    local = confined_tmp / "raw" / "aal012099.dat.gz"
    source["local_path"] = local.relative_to(workspace_root()).as_posix()
    manifest_path, _sidecar = write_manifest(
        manifest, confined_tmp / "dataset_acquisition_manifest.json"
    )
    partial = local.with_name(local.name + ".part")
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"partial")
    monkeypatch.setattr(
        acquisition,
        "urlopen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(URLError("offline")),
    )

    stats = download_sources(manifest_path, limit=1)
    assert stats["failed"] == 1
    assert partial.read_bytes() == b"partial"
    assert not local.exists()
    loaded = load_manifest(manifest_path)
    failed = next(
        item for item in loaded["sources"] if item["source_id"] == source["source_id"]
    )
    assert failed["status"] == "failed"
    assert failed["bytes"] is None
    assert failed["sha256"] is None
    assert failed["partial_bytes"] == len(b"partial")


def test_manifest_rejects_duplicate_completed_content(confined_tmp):
    """Check manifest rejects duplicate completed content."""
    splits = confined_tmp / "splits.csv"
    _write_splits(splits)
    manifest = build_inventory(splits, expected_years=(2099,))
    payload = gzip.compress(b"same bytes")
    digest = hashlib.sha256(payload).hexdigest()
    for index, source in enumerate(manifest["sources"][:2]):
        local = confined_tmp / f"raw-{index}.dat.gz"
        local.write_bytes(payload)
        source.update(
            {
                "local_path": local.relative_to(workspace_root()).as_posix(),
                "status": "downloaded",
                "bytes": len(payload),
                "sha256": digest,
                "retrieved_at_utc": "2026-08-09T00:00:00Z",
                "retrieval_timestamp_source": "test",
            }
        )
    path, _sidecar = write_manifest(
        manifest, confined_tmp / "dataset_acquisition_manifest.json"
    )
    with pytest.raises(OperationalAcquisitionError, match="duplicate downloaded content"):
        load_manifest(path)


def test_manifest_rejects_symlinked_manifest_path(confined_tmp):
    """Check manifest rejects symlinked manifest path."""
    splits = confined_tmp / "splits.csv"
    _write_splits(splits)
    manifest = build_inventory(splits, expected_years=(2099,))
    path, _sidecar = write_manifest(
        manifest, confined_tmp / "dataset_acquisition_manifest.json"
    )
    link = confined_tmp / "manifest-link.json"
    link.symlink_to(path.name)
    with pytest.raises(OperationalAcquisitionError, match="symlink"):
        load_manifest(link)
