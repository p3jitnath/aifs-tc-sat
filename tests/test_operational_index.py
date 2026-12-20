"""Tests for the fail-closed dataset-wide NHC operational-fix index."""

from __future__ import annotations

import gzip
import hashlib
import shutil
from pathlib import Path

import pytest

from aifs_tcint.fixes.operational_acquisition import build_inventory, write_manifest
from aifs_tcint.fixes.operational_fixes import OperationalFixError
from aifs_tcint.fixes.operational_index import (
    build_nhc_operational_fix_index,
    load_nhc_operational_fix_index,
    write_nhc_operational_fix_index,
)
from aifs_tcint.paths import workspace_root


def _make_manifest(confined_tmp: Path) -> tuple[Path, Path]:
    """Make manifest for the test case."""
    season = 2099
    splits = confined_tmp / "splits.csv"
    splits.write_text(
        "storm_id,season,basin\nAL012099,2099,NA\nEP012099,2099,EP\nCP012099,2099,EP\n",
        encoding="utf-8",
    )
    manifest = build_inventory(splits, expected_years=(season,))
    raw_dir = workspace_root() / "data/operational-fixes/raw/nhc/2099"
    raw_dir.mkdir(parents=True, exist_ok=True)
    line = "{basin}, 01, 2099010112, 01, CARQ, 0, 120N, 1500W, 40, 1000\n"
    for source in manifest["sources"]:
        if source["expected_storm_id"] == "CP012099":
            source.update(
                {
                    "status": "not_found_at_authoritative_uri",
                    "http_status": 404,
                }
            )
            continue
        payload = gzip.compress(
            (line.format(basin=source["agency_basin"])).encode("ascii")
            + (line.format(basin=source["agency_basin"])).encode("ascii")
        )
        path = workspace_root() / source["local_path"]
        path.write_bytes(payload)
        source.update(
            {
                "status": "downloaded",
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "retrieved_at_utc": "2099-01-01T00:00:00Z",
                "retrieval_timestamp_source": "test",
            }
        )
    manifest_path, _sidecar = write_manifest(
        manifest, confined_tmp / "dataset_acquisition_manifest.json"
    )
    return manifest_path, raw_dir


def test_index_revalidates_sources_deduplicates_carq_and_reloads_atomically(confined_tmp):
    """Check index revalidates sources deduplicates CARQ and reloads atomically."""
    manifest_path, raw_dir = _make_manifest(confined_tmp)
    try:
        result = build_nhc_operational_fix_index(manifest_path)
        assert len(result.sources) == 2
        assert result.audit["source_coverage"]["explicit_gap_storm_ids"] == ["CP012099"]
        assert result.audit["totals"]["carq_tau0_candidate_rows"] == 4
        assert result.audit["totals"]["carq_tau0_fixes"] == 2
        assert result.audit["totals"]["duplicate_carq_tau0_rows_removed"] == 2
        output = confined_tmp / "index"
        paths = write_nhc_operational_fix_index(result, output)
        loaded = load_nhc_operational_fix_index(output)
        assert loaded.fixes_payload() == result.fixes_payload()
        assert paths["audit"].exists()
        with pytest.raises(OperationalFixError, match="overwrite"):
            write_nhc_operational_fix_index(result, output)
    finally:
        shutil.rmtree(raw_dir, ignore_errors=True)


def test_index_rejects_manifest_path_tampering(confined_tmp):
    """Check index rejects manifest path tampering."""
    manifest_path, raw_dir = _make_manifest(confined_tmp)
    try:
        text = manifest_path.read_text(encoding="utf-8")
        text = text.replace(
            "data/operational-fixes/raw/nhc/2099/aal012099.dat.gz",
            "outputs/elsewhere/aep012099.dat.gz",
        )
        manifest_path.write_text(text, encoding="utf-8")
        with pytest.raises(OperationalFixError, match="sidecar"):
            build_nhc_operational_fix_index(manifest_path)
    finally:
        shutil.rmtree(raw_dir, ignore_errors=True)
