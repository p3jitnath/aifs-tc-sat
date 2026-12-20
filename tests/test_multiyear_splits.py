"""Tests for the fixed complete-storm multiyear split protocol."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aifs_tcint.cli import build_parser
from aifs_tcint.data.multiyear_splits import (
    STUDY_YEARS,
    build_multiyear_split_protocol,
    write_multiyear_split_protocol,
)
from aifs_tcint.data.preprocessing import PreprocessingError
from aifs_tcint.forecast.aifs_bulk import (
    MULTIYEAR_INVENTORY_PRODUCT,
    MULTIYEAR_INVENTORY_SCHEMA,
)


def _inventory(path: Path, season: int, storm_id: str) -> Path:
    """Prepare the inventory fixture."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "product": MULTIYEAR_INVENTORY_PRODUCT,
        "schema": MULTIYEAR_INVENTORY_SCHEMA,
        "scope": {"season": season},
        "causal_boundary": {
            "future_information_used": False,
            "target_values_used": False,
            "best_track_centers_used": False,
            "fields_after_atcf_tau_parsed": False,
            "selection_is_date_only": True,
        },
        "cycles": [
            {
                "initialization_id": f"{season}-{season}010100",
                "cycle_time": f"{season}-01-01T00:00:00+00:00",
                "storm_ids": [storm_id],
                "source_refs": [{"storm_id": storm_id}],
            }
        ],
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _inventories(root: Path) -> dict[int, Path]:
    """Prepare the inventories fixture."""
    return {
        year: _inventory(root / str(year) / "inventory.json", year, f"AL01{year}")
        for year in STUDY_YEARS
    }


def test_fixed_roles_preserve_2024_and_2025_as_test(confined_tmp):
    """Check fixed roles preserve 2024 and 2025 as test."""
    protocol = build_multiyear_split_protocol(_inventories(confined_tmp / "inventories"))

    roles = {row["season"]: row["role"] for row in protocol["rows"]}
    assert {roles[year] for year in range(2016, 2023)} == {"fit"}
    assert roles[2023] == "calibration"
    assert roles[2024] == roles[2025] == "test"
    assert protocol["counts"] == {
        "initialization_cycles": 10,
        "storms": 10,
        "storms_by_role": {"fit": 7, "calibration": 1, "test": 2},
    }
    assert protocol["causal_boundary"]["target_values_used"] is False
    assert protocol["causal_boundary"]["test_years_used_for_model_selection"] is False


def test_cli_parser_accepts_multiyear_split_arguments():
    """Check CLI parser accepts multiyear split arguments."""
    args = build_parser().parse_args(
        [
            "build-multiyear-splits",
            "--seed",
            "42",
            "--inventory-root",
            "outputs/aifs-bulk",
            "--output",
            "outputs/splits/fixed",
        ]
    )

    assert args.command == "build-multiyear-splits"
    assert args.seed == 42


def test_split_protocol_rejects_storm_season_mismatch(confined_tmp):
    """Check split protocol rejects storm season mismatch."""
    paths = _inventories(confined_tmp / "inventories")
    _inventory(paths[2020], 2020, "AL012021")

    with pytest.raises(PreprocessingError, match="disagrees with season 2020"):
        build_multiyear_split_protocol(paths)


def test_split_protocol_is_immutable(confined_tmp):
    """Check split protocol is immutable."""
    protocol = build_multiyear_split_protocol(_inventories(confined_tmp / "inventories"))
    output = confined_tmp / "splits"

    paths = write_multiyear_split_protocol(protocol, output)

    assert json.loads(paths["protocol"].read_text(encoding="utf-8")) == protocol
    assert paths["audit"].read_text(encoding="utf-8").splitlines()[-1] == "AUDIT_COMPLETE"
    with pytest.raises(PreprocessingError, match="refusing to overwrite"):
        write_multiyear_split_protocol(protocol, output)
