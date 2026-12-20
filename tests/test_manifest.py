"""Tests for the Phase 1 canonical manifest indexer (aifs_tcint.observations.manifest).

Parser unit tests use synthetic paths so they do not depend on the real data. One
integration test reconciles manifest counts against the real toy dataset (the Phase 1
exit-gate criterion "manifest counts reconcile with source files").
"""

from __future__ import annotations

import csv
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from aifs_tcint.observations import manifest
from aifs_tcint.observations.manifest import (
    EXCLUSION_COLUMNS,
    LEAKAGE_COLUMNS,
    OBSERVATION_COLUMNS,
    ExclusionRecord,
    IndexerConfig,
    build_manifest,
    write_manifest,
)
from aifs_tcint.paths import PathConfinementError, data_root
from aifs_tcint.schema import Modality, ObservationRecord

TOY_ROOT = data_root() / "toy-dataset"


def _touch(root: Path, rel: str, name: str) -> Path:
    """Prepare the touch fixture."""
    p = root / rel / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.touch()
    return p


class TestGeoParser:
    """Exercise GEO parser behavior."""

    def test_parses_filename_into_record(self, tmp_path):
        """Check parses filename into record."""
        root = tmp_path
        p = _touch(
            root,
            "goes-east/AL182023",
            "20230928060020_AL182023_[+15.622deg_-44.510deg]_512_patch.nc",
        )
        rec = manifest._geo_record(p, root)
        assert isinstance(rec, ObservationRecord)
        assert rec.modality is Modality.GEO
        assert rec.storm_id == "AL182023"
        assert rec.sensor == "ABI"
        assert rec.product == "CMI"
        assert rec.processing_level == "L2"
        assert rec.acquisition_start == datetime(2023, 9, 28, 6, 0, 20, tzinfo=UTC)
        assert rec.acquisition_end == rec.acquisition_start
        assert rec.center_lat == pytest.approx(15.622)
        assert rec.center_lon == pytest.approx(-44.510)
        assert rec.center_source == "filename_unknown"
        assert rec.is_center_causal is False  # A4: not claimed causal
        assert rec.height == 512 and rec.width == 512
        assert rec.channels == [f"C{i:02d}" for i in range(1, 17)]
        expected_uri = (
            "goes-east/AL182023/20230928060020_AL182023_[+15.622deg_-44.510deg]_512_patch.nc"
        )
        assert rec.uri == expected_uri
        # available_at is None: the filename timestamp is unverified, so it must not be
        # consumable by select_available as a causal availability bound.
        assert rec.available_at is None

    def test_unparseable_filename_excluded(self, tmp_path):
        """Check unparseable filename excluded."""
        p = _touch(tmp_path, "goes-east/AL182023", "not_a_geo_file.nc")
        result = manifest._geo_record(p, tmp_path)
        assert isinstance(result, ExclusionRecord)
        assert result.reason == "unparseable_filename"
        assert result.modality == "geo"

    def test_surrounding_filename_whitespace_is_audited(self, tmp_path):
        """Check surrounding filename whitespace is audited."""
        p = _touch(
            tmp_path,
            "himawari/WP022022",
            " 20220414100000_WP022022_[+22.246deg_+138.889deg]_512_patch.nc",
        )
        rec = manifest._geo_record(p, tmp_path)
        assert isinstance(rec, ObservationRecord)
        assert rec.source == "Himawari_AHI"
        assert rec.provenance["filename_whitespace_normalized"] is True
        assert rec.uri.startswith("himawari/WP022022/ ")


class TestPmwParser:
    """Exercise PMW parser behavior."""

    def test_parses_overpass_into_record(self, tmp_path):
        """Check parses overpass into record."""
        p = _touch(
            tmp_path,
            "tc-primed/AL182023",
            "TCPRIMED_v01r01-final_AL182023_AMSR2_GCOMW1_060451_20230928161932.nc",
        )
        rec = manifest._pmw_record(p, tmp_path)
        assert isinstance(rec, ObservationRecord)
        assert rec.modality is Modality.PMW
        assert rec.storm_id == "AL182023"
        assert rec.sensor == "AMSR2"
        assert rec.source == "AMSR2_GCOMW1"
        assert rec.product == "TC-PRIMED"
        assert rec.processing_level == "final"
        assert rec.acquisition_end == datetime(2023, 9, 28, 16, 19, 32, tzinfo=UTC)
        assert rec.center_source == "filename_unknown"
        assert rec.is_center_causal is False
        assert rec.available_at is None

    def test_preliminary_processing_level(self, tmp_path):
        """Check preliminary processing level."""
        p = _touch(
            tmp_path,
            "tc-primed/AL012025",
            "TCPRIMED_v01r01-preliminary_AL012025_AMSR2_GCOMW1_069655_20250621171242.nc",
        )
        rec = manifest._pmw_record(p, tmp_path)
        assert isinstance(rec, ObservationRecord)
        assert rec.processing_level == "preliminary"

    def test_env_file_excluded_not_overpass(self, tmp_path):
        """Check env file excluded not overpass."""
        p = _touch(
            tmp_path,
            "tc-primed/AL012024",
            "TCPRIMED_v01r01-final_AL012024_env_s20240617180000_e20240620120000.nc",
        )
        result = manifest._pmw_record(p, tmp_path)
        assert isinstance(result, ExclusionRecord)
        assert result.reason == "env_file_not_overpass"
        assert result.modality == "pmw"


class TestSarParser:
    """Exercise SAR parser behavior."""

    def test_parses_start_end_into_record(self, tmp_path):
        """Check parses start end into record."""
        p = _touch(
            tmp_path,
            "cyclobs/l2-sar-ovw/AL182023",
            "rcm1-sclnd-owi-cm-20230930t214011-20230930t214127-00003-xxxxx_ll_gd.nc",
        )
        rec = manifest._sar_record(p, tmp_path)
        assert isinstance(rec, ObservationRecord)
        assert rec.modality is Modality.SAR
        assert rec.storm_id == "AL182023"  # from parent directory
        assert rec.sensor == "RCM1"
        assert rec.product == "owi-cm"
        assert rec.acquisition_start == datetime(2023, 9, 30, 21, 40, 11, tzinfo=UTC)
        assert rec.acquisition_end == datetime(2023, 9, 30, 21, 41, 27, tzinfo=UTC)
        assert rec.center_source == "filename_unknown"
        assert rec.is_center_causal is False
        assert rec.available_at is None

    def test_sentinel1_sensor_parsed(self, tmp_path):
        """Check sentinel1 sensor parsed."""
        p = _touch(
            tmp_path,
            "cyclobs/l2-sar-ovw/AL112025",
            "s1a-ew-owi-cm-20251009t082903-20251009t083108-000003-07A799_ll_gd.nc",
        )
        rec = manifest._sar_record(p, tmp_path)
        assert isinstance(rec, ObservationRecord)
        assert rec.sensor == "S1A"
        assert rec.acquisition_end == datetime(2025, 10, 9, 8, 31, 8, tzinfo=UTC)


class TestColumnContract:
    """Exercise column contract behavior."""

    def test_observation_columns_match_to_dict_keys(self):
        # A sample record's to_dict keys must equal the canonical column list (no drift).
        """Check observation columns match to dict keys."""
        row = ObservationRecord(
            observation_id="x",
            storm_id="AL012024",
            modality=Modality.GEO,
            source="s",
            sensor="s",
            product="s",
            processing_level="L2",
            acquisition_start=datetime(2024, 1, 1, tzinfo=UTC),
            acquisition_end=datetime(2024, 1, 1, 1, tzinfo=UTC),
            uri="u",
            center_lat=0.0,
            center_lon=0.0,
            center_source="filename_unknown",
        ).to_dict()
        assert list(row.keys()) == OBSERVATION_COLUMNS

    def test_no_leakage_columns_in_schema(self):
        """Check no leakage columns in schema."""
        assert not (LEAKAGE_COLUMNS & set(OBSERVATION_COLUMNS))
        assert not (LEAKAGE_COLUMNS & set(EXCLUSION_COLUMNS))


requires_toy_data = pytest.mark.skipif(
    not TOY_ROOT.is_dir(),
    reason="requires the local toy satellite dataset",
)


class TestBuildManifest:
    """Exercise build manifest behavior."""

    def _config(self, tmp_path) -> IndexerConfig:
        """Prepare the config fixture."""
        return IndexerConfig(
            data_root=TOY_ROOT,
            modalities=("geo", "pmw", "sar"),
            output_dir=tmp_path / "out",
        )

    @requires_toy_data
    def test_counts_reconcile_with_source_files(self, tmp_path):
        """Check counts reconcile with source files."""
        result = build_manifest(self._config(tmp_path), run_id="test")
        # Source file counts per modality dir.
        geo_files = list((TOY_ROOT / "goes-east").rglob("*.nc"))
        pmw_files = list((TOY_ROOT / "tc-primed").rglob("*.nc"))
        sar_files = list((TOY_ROOT / "cyclobs/l2-sar-ovw").rglob("*.nc"))
        total_source = len(geo_files) + len(pmw_files) + len(sar_files)
        # Every source file is either an observation or a recorded exclusion.
        assert len(result.observations) + len(result.exclusions) == total_source
        # By-modality reconciliation.
        by_mod = {r.modality.value: 0 for r in result.observations}
        for r in result.observations:
            by_mod[r.modality.value] += 1
        assert by_mod["geo"] == len(geo_files)  # no geo exclusions expected
        assert by_mod["sar"] == len(sar_files)  # no sar exclusions expected
        assert by_mod["pmw"] == len(pmw_files) - len(
            [e for e in result.exclusions if e.modality == "pmw"]
        )

    @requires_toy_data
    def test_no_record_claims_causal_centering(self, tmp_path):
        """Check no record claims causal centering."""
        result = build_manifest(self._config(tmp_path), run_id="test")
        assert result.observations  # non-empty
        assert all(r.center_source == "filename_unknown" for r in result.observations)
        assert all(not r.is_center_causal for r in result.observations)
        assert result.audit["center_audit"]["causal_centers"] == 0
        assert result.audit["center_audit"]["causal_centering_claim"] == "none"

    @requires_toy_data
    def test_available_at_is_none_for_provisional_records(self, tmp_path):
        """Check available at is none for provisional records."""
        result = build_manifest(self._config(tmp_path), run_id="test")
        for r in result.observations:
            assert r.available_at is None
        assert result.audit["totals"]["available_at_set"] == 0
        assert result.audit["availability_basis"] == "undetermined"

    @requires_toy_data
    def test_select_available_returns_no_provisional_records(self, tmp_path):
        # The whole point of available_at=None: select_available cannot consume unverified
        # filename timestamps. Every provisional record is excluded until a verified
        # AvailabilityScenario assigns availability.
        """Check select available returns no provisional records."""
        from aifs_tcint.schema import select_available

        result = build_manifest(self._config(tmp_path), run_id="test")
        as_of = max(r.acquisition_end for r in result.observations)
        assert select_available(result.observations, as_of) == []

    @requires_toy_data
    def test_observation_ids_unique(self, tmp_path):
        """Check observation IDs unique."""
        result = build_manifest(self._config(tmp_path), run_id="test")
        ids = [r.observation_id for r in result.observations]
        assert len(ids) == len(set(ids))

    @requires_toy_data
    def test_build_is_deterministic(self, tmp_path):
        """Check build is deterministic."""
        a = build_manifest(self._config(tmp_path), run_id="a")
        b = build_manifest(self._config(tmp_path), run_id="b")
        assert [r.uri for r in a.observations] == [r.uri for r in b.observations]
        assert [r.observation_id for r in a.observations] == [
            r.observation_id for r in b.observations
        ]

    @requires_toy_data
    def test_exclusions_have_recorded_reasons(self, tmp_path):
        """Check exclusions have recorded reasons."""
        result = build_manifest(self._config(tmp_path), run_id="test")
        assert result.exclusions  # the toy set has PMW env files
        assert all(e.reason for e in result.exclusions)
        reasons = result.audit["exclusions_by_reason"]
        assert reasons.get("env_file_not_overpass", 0) > 0
        assert sum(reasons.values()) == len(result.exclusions)

    @requires_toy_data
    def test_audit_lists_not_implemented_and_quarantine(self, tmp_path):
        """Check audit lists not implemented and quarantine."""
        result = build_manifest(self._config(tmp_path), run_id="test")
        assert "paired-dataset-preprocessed" in result.audit["quarantined_dirs_not_scanned"]
        assert result.audit["not_implemented"]  # explicit honesty about scope

    def test_full_source_trees_and_derived_exclusion_reconcile(self, confined_tmp):
        """Check full source trees and derived exclusion reconcile."""
        root = confined_tmp
        _touch(
            root,
            "goes-east/AL012024",
            "20240617180021_AL012024_[+19.911deg_-92.700deg]_512_patch.nc",
        )
        _touch(
            root,
            "goes-west/AL012024",
            "20240617180021_AL012024_[+19.911deg_-92.700deg]_512_patch.nc",
        )
        _touch(
            root,
            "himawari/AL012024",
            "20240617180021_AL012024_[+19.911deg_-92.700deg]_512_patch.nc",
        )
        _touch(
            root,
            "tc-primed/AL012024",
            "TCPRIMED_v01r01-final_AL012024_AMSR2_GCOMW1_064283_20240617194428.nc",
        )
        _touch(
            root,
            "cyclobs/l2-sar-ovw/AL012024",
            "rcm1-sclnd-owi-cm-20240620t004603-20240620t004719-00003-xxxxx_ll_gd.nc",
        )
        _touch(
            root,
            "cyclobs/l2-sar-fix/AL012024",
            "derived.nc",
        )

        result = build_manifest(
            IndexerConfig(
                data_root=root,
                output_dir=root / "out",
                include_derived_exclusions=True,
            ),
            run_id="full",
        )

        assert {r.source for r in result.observations if r.modality is Modality.GEO} == {
            "GOES-East_ABI",
            "GOES-West_ABI",
            "Himawari_AHI",
        }
        assert len(result.observations) == 5
        assert len(result.exclusions) == 1
        assert result.exclusions[0].reason == manifest.DERIVED_PRODUCT_EXCLUSION_REASON
        assert result.audit["source_reconciliation_totals"]["all_records_reconcile"] is True
        assert result.audit["source_reconciliation_totals"]["source_files"] == 6


class TestWriteManifest:
    """Exercise write manifest behavior."""

    @requires_toy_data
    def test_writes_three_files_atomically_with_audit_last(self, confined_tmp):
        """Check writes three files atomically with audit last."""
        config = IndexerConfig(
            data_root=TOY_ROOT, modalities=("sar",), output_dir=confined_tmp / "out"
        )
        result = build_manifest(config, run_id="sar-only")
        paths = write_manifest(result)
        assert paths["observations"].is_file()
        assert paths["exclusions"].is_file()
        assert paths["audit_txt"].is_file()
        assert paths["audit"].is_file()
        assert paths["audit_txt"].read_text(encoding="utf-8").endswith("AUDIT_COMPLETE\n")
        # No .tmp leftovers after atomic replace.
        assert not list(confined_tmp.glob("**/*.tmp"))

    @requires_toy_data
    def test_writes_rejects_outside_workspace(self, tmp_path):
        # Confinement is enforced at the write boundary, not just the CLI: a tmp_path
        # outside the workspace must be rejected without weakening the guard.
        """Check writes rejects outside workspace."""
        config = IndexerConfig(
            data_root=TOY_ROOT, modalities=("sar",), output_dir=tmp_path / "out"
        )
        result = build_manifest(config, run_id="escape")
        with pytest.raises(PathConfinementError):
            write_manifest(result)

    @requires_toy_data
    def test_observations_csv_has_no_leakage_columns(self, confined_tmp):
        """Check observations CSV has no leakage columns."""
        config = IndexerConfig(
            data_root=TOY_ROOT, modalities=("geo",), output_dir=confined_tmp / "out"
        )
        result = build_manifest(config, run_id="geo")
        paths = write_manifest(result)
        with paths["observations"].open(encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            header = set(reader.fieldnames or [])
        assert not (LEAKAGE_COLUMNS & header)
        assert "center_source" in header and "is_center_causal" in header

    @requires_toy_data
    def test_manifest_round_trips_through_schema(self, confined_tmp):
        """Check manifest round trips through schema."""
        config = IndexerConfig(
            data_root=TOY_ROOT, modalities=("sar",), output_dir=confined_tmp / "out"
        )
        result = build_manifest(config, run_id="rt")
        paths = write_manifest(result)
        with paths["observations"].open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        assert rows
        restored = [ObservationRecord.from_dict(row) for row in rows]
        assert [r.observation_id for r in restored] == [
            r.observation_id for r in result.observations
        ]
        assert all(r.center_source == "filename_unknown" for r in restored)
        assert all(r.available_at is None for r in restored)

    @requires_toy_data
    def test_audit_json_marks_completion(self, confined_tmp):
        """Check audit JSON marks completion."""
        config = IndexerConfig(
            data_root=TOY_ROOT, modalities=("sar",), output_dir=confined_tmp / "out"
        )
        result = build_manifest(config, run_id="comp")
        paths = write_manifest(result)
        audit = json.loads(paths["audit"].read_text(encoding="utf-8"))
        assert audit["totals"]["observations"] == len(result.observations)
        assert audit["totals"]["exclusions"] == len(result.exclusions)


class TestBuildManifestCli:
    """Exercise build manifest CLI behavior."""

    @requires_toy_data
    def test_cli_build_manifest_returns_zero_and_writes_run(self, capsys):
        """Check CLI build manifest returns zero and writes run."""
        from aifs_tcint.cli import main

        rc = main(["build-manifest", "--seed", "424242", "--modalities", "sar"])
        assert rc == 0
        out = capsys.readouterr().out
        assert "manifest:" in out
        assert "causal_centering_claim: none" in out
        # The printed directory must exist and contain the four run files.
        run_dir = Path(out.splitlines()[0].split("manifest:")[1].strip())
        assert run_dir.is_dir()
        for name in ("observations.csv", "exclusions.csv", "audit.json", "metadata.json"):
            assert (run_dir / name).is_file()
        meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
        # Persisted run_id must match the directory it lives in (understandable identity).
        assert meta["run_id"] == run_dir.name
        assert meta["command"] == "build-manifest"
        assert meta["seed"] == 424242

    @pytest.mark.skipif(
        not Path("downloads/aifs-single-1.0/aifs-single-mse-1.0.ckpt").is_file(),
        reason="requires the official AIFS-Single checkpoint",
    )
    def test_cli_generate_hindcasts_writes_non_anchor_preflight(self, capsys, confined_tmp):
        """Check CLI generate hindcasts writes non anchor preflight."""
        import yaml

        from aifs_tcint.cli import main

        config = yaml.safe_load(
            Path("configs/aifs_single_2023_pilot.yaml").read_text(encoding="utf-8")
        )
        config["output"]["netcdf"]["path"] = (
            f"outputs/test-tmp/{confined_tmp.name}/aifs_forecast.nc"
        )
        config_path = confined_tmp / "pilot.yaml"
        config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

        rc = main(["generate-hindcasts", "--seed", "1", "--config", str(config_path)])
        assert rc == 0
        out = capsys.readouterr().out
        assert "aifs_pilot_preflight:" in out
        assert "anchor_publishable: false" in out
        preflight = Path(out.splitlines()[0].split("aifs_pilot_preflight:")[1].strip())
        assert preflight.is_file()
        payload = json.loads(preflight.read_text(encoding="utf-8"))
        assert payload["output"]["track_extraction"].startswith("pending")
