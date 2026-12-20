"""Focused tests for the bounded Phase 1 modality-by-split audit."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import pytest

from aifs_tcint.data.splits import COUNTS_COLUMNS, FOLDS, ROLES, SPLITS_COLUMNS
from aifs_tcint.evaluation import modality_audit
from aifs_tcint.observations.manifest import EXCLUSION_COLUMNS, OBSERVATION_COLUMNS


def _manifest_row(
    storm_id: str,
    modality: str,
    observation_id: str,
    *,
    product_created: str = "",
    available_at: str = "",
    acquisition_time_verified: bool = False,
    product_created_time_verified: bool = False,
) -> dict[str, str]:
    """Prepare the manifest row fixture."""
    row = {column: "" for column in OBSERVATION_COLUMNS}
    row.update(
        {
            "observation_id": observation_id,
            "storm_id": storm_id,
            "modality": modality,
            "product_created": product_created,
            "available_at": available_at,
            "provenance": json.dumps(
                {
                    "acquisition_time_verified": acquisition_time_verified,
                    "product_created_time_verified": product_created_time_verified,
                }
            ),
        }
    )
    return row


def _write_manifest(
    root: Path,
    rows: list[dict[str, str]],
    *,
    complete: bool = True,
    marker_totals: dict[str, int] | None = None,
) -> Path:
    """Write manifest for the test case."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "observations.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=OBSERVATION_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    with (root / "exclusions.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=EXCLUSION_COLUMNS)
        writer.writeheader()

    by_modality = {
        modality: {
            "observations": sum(row["modality"] == modality for row in rows),
            "exclusions": 0,
        }
        for modality in modality_audit.MODALITIES
    }
    totals = {
        "observations": len(rows),
        "exclusions": 0,
        "storms": len({row["storm_id"] for row in rows}),
    }
    if marker_totals is not None:
        totals.update(marker_totals)
    if complete:
        (root / "audit.json").write_text(
            json.dumps(
                {
                    "product": modality_audit.MANIFEST_PRODUCT,
                    "run_id": "manifest-test",
                    "totals": totals,
                    "by_modality": by_modality,
                }
            ),
            encoding="utf-8",
        )
    return root


def _split_row(
    storm_id: str,
    *,
    sid: str | None = None,
    season: int = 2023,
    fold: str = "2023",
    role: str = "test",
    basin: str = "NA",
    name: str = "TEST",
) -> dict[str, str]:
    """Prepare the split row fixture."""
    return {
        "sid": sid or f"sid-{storm_id}",
        "storm_id": storm_id,
        "identifier_source": "USA_ATCF_ID",
        "season": str(season),
        "basin": basin,
        "name": name,
        "fold": fold,
        "role": role,
    }


def _write_splits(root: Path, rows: list[dict[str, str]], *, complete: bool = True) -> Path:
    """Write splits for the test case."""
    root.mkdir(parents=True, exist_ok=True)
    with (root / "splits.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SPLITS_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    counts = {
        (fold.name, role): sum(
            row["fold"] == fold.name and row["role"] == role for row in rows
        )
        for fold in FOLDS
        for role in ROLES
    }
    with (root / "counts.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=COUNTS_COLUMNS)
        writer.writeheader()
        for (fold, role), count in counts.items():
            writer.writerow({"fold": fold, "role": role, "count": count})
    if complete:
        (root / "audit.txt").write_text(
            "completed split audit\nAUDIT_COMPLETE\n", encoding="utf-8"
        )
    return root


def _build(
    root: Path,
    manifest_rows: list[dict[str, str]],
    split_rows: list[dict[str, str]],
) -> modality_audit.ModalityAuditResult:
    """Prepare the build fixture."""
    manifest_dir = _write_manifest(root / "manifest", manifest_rows)
    splits_dir = _write_splits(root / "splits", split_rows)
    return modality_audit.build_modality_audit(manifest_dir, splits_dir, run_id="audit-test")


class TestCoverage:
    """Exercise coverage behavior."""

    def test_year_modality_grid_includes_zero_cells_and_availability(self, confined_tmp):
        """Check year modality grid includes zero cells and availability."""
        result = _build(
            confined_tmp,
            [
                _manifest_row(
                    "AL012022",
                    "geo",
                    "obs-1",
                    product_created="2022-01-01T00:05:00+00:00",
                    available_at="2022-01-01T00:06:00+00:00",
                    acquisition_time_verified=True,
                    product_created_time_verified=True,
                ),
                _manifest_row("AL022022", "sar", "obs-2"),
                _manifest_row("AL012023", "pmw", "obs-3"),
            ],
            [
                _split_row("AL012022", season=2022, role="calibration"),
                _split_row("AL022022", season=2022, role="calibration"),
                _split_row("AL012023"),
            ],
        )

        cells = {
            (row["year"], row["modality"]): row
            for row in result.audit["year_by_modality"]
        }
        assert len(cells) == 6
        assert cells[("2022", "pmw")]["observations"] == 0
        assert cells[("2022", "geo")]["product_created_set"] == 1
        assert cells[("2022", "geo")]["available_at_set"] == 1
        assert cells[("2022", "geo")]["acquisition_time_verified"] == 1
        assert cells[("2022", "geo")]["product_created_time_verified"] == 1
        assert cells[("2022", "sar")]["available_at_set"] == 0
        assert result.audit["reconciliation"][
            "invariant_manifest_rows_by_year_modality_holds"
        ] is True

    def test_zero_cells_and_distinct_storm_counts(self, confined_tmp):
        """Check zero cells and distinct storm counts."""
        result = _build(
            confined_tmp,
            [
                _manifest_row("STORM1", "geo", "obs-1"),
                _manifest_row("STORM1", "geo", "obs-2"),
            ],
            [_split_row("STORM1")],
        )

        assert len(result.audit["coverage"]) == 27
        cells = {
            (row["fold"], row["role"], row["modality"]): row
            for row in result.audit["coverage"]
        }
        assert cells[("2023", "test", "geo")]["observations"] == 2
        assert cells[("2023", "test", "geo")]["storms"] == 1
        assert cells[("2023", "test", "pmw")]["observations"] == 0
        assert cells[("2023", "test", "sar")]["storms"] == 0
        assert all(
            result.audit["reconciliation"][key] is True
            for key in result.audit["reconciliation"]
            if key.endswith("_holds") or key == "all_invariants_hold"
        )
        assert result.audit_text.rstrip().endswith("AUDIT_COMPLETE")

    def test_unmatched_manifest_and_split_storm_ids_are_recorded(self, confined_tmp):
        """Check unmatched manifest and split storm IDs are recorded."""
        result = _build(
            confined_tmp,
            [
                _manifest_row("MATCHED", "geo", "obs-1"),
                _manifest_row("MANIFEST_ONLY", "sar", "obs-2"),
            ],
            [
                _split_row("MATCHED"),
                _split_row("SPLIT_ONLY", sid="different-sid"),
            ],
        )

        assert result.audit["unmatched"] == {
            "manifest_storm_ids_not_in_splits": ["MANIFEST_ONLY"],
            "split_storm_ids_without_observations": ["SPLIT_ONLY"],
        }
        assert result.audit["totals"]["matched_manifest_storms"] == 1
        assert result.audit["totals"]["joined_rows"] == 1

    def test_literal_na_basin_is_not_treated_as_missing(self, confined_tmp):
        """Check literal na basin is not treated as missing."""
        result = _build(
            confined_tmp,
            [_manifest_row("STORM1", "geo", "obs-1")],
            [_split_row("STORM1", basin="NA")],
        )

        assert result.audit["provenance"]["split_basin_values"] == ["NA"]

    def test_join_does_not_invent_sid_aliases(self, confined_tmp):
        """Check join does not invent SID aliases."""
        result = _build(
            confined_tmp,
            [_manifest_row("CANONICAL-ID", "geo", "obs-1")],
            [_split_row("IBTRACS:raw-sid", sid="raw-sid")],
        )

        assert result.audit["totals"]["matched_manifest_storms"] == 0
        assert result.audit["unmatched"]["manifest_storm_ids_not_in_splits"] == [
            "CANONICAL-ID"
        ]

    def test_build_is_deterministic_and_does_not_modify_inputs(self, confined_tmp):
        """Check build is deterministic and does not modify inputs."""
        manifest_rows = [_manifest_row("STORM1", "pmw", "obs-1")]
        split_rows = [_split_row("STORM1")]
        manifest_dir = _write_manifest(confined_tmp / "manifest", manifest_rows)
        splits_dir = _write_splits(confined_tmp / "splits", split_rows)
        before = {
            path: path.read_bytes()
            for path in (
                manifest_dir / "observations.csv",
                manifest_dir / "exclusions.csv",
                manifest_dir / "audit.json",
                splits_dir / "splits.csv",
                splits_dir / "counts.csv",
                splits_dir / "audit.txt",
            )
        }

        first = modality_audit.build_modality_audit(
            manifest_dir, splits_dir, run_id="same-run"
        )
        second = modality_audit.build_modality_audit(
            manifest_dir, splits_dir, run_id="same-run"
        )

        assert first.audit == second.audit
        assert first.audit_text == second.audit_text
        assert {path: path.read_bytes() for path in before} == before


class TestInputValidation:
    """Exercise input validation behavior."""

    @pytest.mark.parametrize(
        ("kind", "message"),
        [
            ("manifest", "manifest completion marker"),
            ("splits", "missing splits completion marker"),
        ],
    )
    def test_incomplete_inputs_are_rejected(self, confined_tmp, kind, message):
        """Check incomplete inputs are rejected."""
        manifest_dir = _write_manifest(
            confined_tmp / "manifest",
            [_manifest_row("STORM1", "geo", "obs-1")],
            complete=kind != "manifest",
        )
        splits_dir = _write_splits(
            confined_tmp / "splits",
            [_split_row("STORM1")],
            complete=kind != "splits",
        )
        with pytest.raises(modality_audit.ModalityAuditError, match=message):
            modality_audit.build_modality_audit(manifest_dir, splits_dir)

    def test_required_manifest_columns_are_checked(self, confined_tmp):
        """Check required manifest columns are checked."""
        manifest_dir = _write_manifest(
            confined_tmp / "manifest",
            [_manifest_row("STORM1", "geo", "obs-1")],
        )
        (manifest_dir / "observations.csv").write_text(
            "observation_id,storm_id\nobs-1,STORM1\n", encoding="utf-8"
        )
        splits_dir = _write_splits(confined_tmp / "splits", [_split_row("STORM1")])
        with pytest.raises(modality_audit.ModalityAuditError, match="columns"):
            modality_audit.build_modality_audit(manifest_dir, splits_dir)

    def test_manifest_marker_reconciliation_is_checked(self, confined_tmp):
        """Check manifest marker reconciliation is checked."""
        manifest_dir = _write_manifest(
            confined_tmp / "manifest",
            [_manifest_row("STORM1", "geo", "obs-1")],
            marker_totals={"observations": 2},
        )
        splits_dir = _write_splits(confined_tmp / "splits", [_split_row("STORM1")])
        with pytest.raises(modality_audit.ModalityAuditError, match="reconciliation"):
            modality_audit.build_modality_audit(manifest_dir, splits_dir)

    @pytest.mark.parametrize("conflict_kind", ["duplicate", "conflicting"])
    def test_duplicate_or_conflicting_split_keys_are_rejected(
        self, confined_tmp, conflict_kind
    ):
        """Check duplicate or conflicting split keys are rejected."""
        first = _split_row("STORM1")
        second = dict(first)
        if conflict_kind == "conflicting":
            second["name"] = "DIFFERENT"
        manifest_dir = _write_manifest(
            confined_tmp / "manifest",
            [_manifest_row("STORM1", "geo", "obs-1")],
        )
        splits_dir = _write_splits(confined_tmp / "splits", [first, second])
        with pytest.raises(
            modality_audit.ModalityAuditError, match=f"{conflict_kind} split key"
        ):
            modality_audit.build_modality_audit(manifest_dir, splits_dir)

    def test_conflicting_canonical_fields_across_folds_are_rejected(self, confined_tmp):
        """Check conflicting canonical fields across folds are rejected."""
        first = _split_row("STORM1")
        second = _split_row(
            "STORM1", season=2023, fold="2024", role="calibration", name="DIFFERENT"
        )
        manifest_dir = _write_manifest(
            confined_tmp / "manifest",
            [_manifest_row("STORM1", "geo", "obs-1")],
        )
        splits_dir = _write_splits(confined_tmp / "splits", [first, second])
        with pytest.raises(
            modality_audit.ModalityAuditError, match="conflicting canonical fields"
        ):
            modality_audit.build_modality_audit(manifest_dir, splits_dir)

    def test_unknown_fold_and_role_are_rejected(self, confined_tmp):
        """Check unknown fold and role are rejected."""
        manifest_dir = _write_manifest(
            confined_tmp / "manifest",
            [_manifest_row("STORM1", "geo", "obs-1")],
        )
        bad_row = _split_row("STORM1", fold="2030", role="test")
        splits_dir = _write_splits(confined_tmp / "splits", [bad_row])
        with pytest.raises(modality_audit.ModalityAuditError, match="unsupported folds"):
            modality_audit.build_modality_audit(manifest_dir, splits_dir)


class TestWrites:
    """Exercise writes behavior."""

    def test_writes_are_confined_atomic_and_marker_is_last(self, confined_tmp, monkeypatch):
        """Check writes are confined atomic and marker is last."""
        result = _build(
            confined_tmp,
            [_manifest_row("STORM1", "geo", "obs-1")],
            [_split_row("STORM1")],
        )
        output = confined_tmp / "audit-output"
        replace_destinations: list[str] = []
        real_replace = modality_audit.os.replace

        def record_replace(source, destination):
            """Prepare the record replace fixture."""
            replace_destinations.append(Path(destination).name)
            real_replace(source, destination)

        monkeypatch.setattr(modality_audit.os, "replace", record_replace)
        paths = modality_audit.write_modality_audit(result, output)

        assert paths["audit_txt"].is_file()
        assert paths["audit"].is_file()
        assert replace_destinations == ["audit.txt", "audit.json"]
        assert not list(output.glob("*.tmp"))
        assert paths["audit"].resolve().is_relative_to(confined_tmp.resolve())
        assert (
            paths["audit_txt"].read_text(encoding="utf-8").rstrip().endswith("AUDIT_COMPLETE")
        )

    def test_write_rejects_failed_invariants_before_creating_output(self, confined_tmp):
        """Check write rejects failed invariants before creating output."""
        result = _build(
            confined_tmp,
            [_manifest_row("STORM1", "geo", "obs-1")],
            [_split_row("STORM1")],
        )
        result.audit["reconciliation"]["all_invariants_hold"] = False
        output = confined_tmp / "should-not-exist"
        with pytest.raises(ValueError, match="invariants"):
            modality_audit.write_modality_audit(result, output)
        assert not output.exists()


class TestCli:
    """Exercise CLI behavior."""

    def test_cli_tool_writes_audit_artifact(self, confined_tmp, capsys):
        """Check CLI tool writes audit artifact."""
        from aifs_tcint.cli import main

        manifest_dir = _write_manifest(
            confined_tmp / "manifest",
            [_manifest_row("STORM1", "geo", "obs-1")],
        )
        splits_dir = _write_splits(confined_tmp / "splits", [_split_row("STORM1")])
        rc = main(
            [
                "audit-modality-splits",
                "--manifest",
                str(manifest_dir),
                "--splits",
                str(splits_dir),
            ]
        )
        output = capsys.readouterr().out
        assert rc == 0
        assert "modality_audit:" in output
        run_dir = Path(output.splitlines()[0].split("modality_audit:")[1].strip())
        assert (run_dir / "audit.txt").is_file()
        assert (run_dir / "audit.json").is_file()
        shutil.rmtree(run_dir)
