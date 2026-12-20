"""Fixed complete-storm roles for the 2016--2025 multiyear study."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..forecast.aifs_bulk import load_cycle_inventory
from ..paths import confine, workspace_root
from .preprocessing import PreprocessingError

MULTIYEAR_SPLIT_SCHEMA = "aifs_tcint.multiyear_storm_split.v1"
STUDY_YEARS = tuple(range(2016, 2026))
FIT_YEARS = frozenset(range(2016, 2023))
CALIBRATION_YEARS = frozenset({2023})
TEST_YEARS = frozenset({2024, 2025})
_STORM_ID = re.compile(r"^(?P<basin>AL|CP|EP)\d{2}(?P<season>\d{4})$")


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _role(season: int) -> str:
    """Assign the storm to a cohort using its year."""
    if season in FIT_YEARS:
        return "fit"
    if season in CALIBRATION_YEARS:
        return "calibration"
    if season in TEST_YEARS:
        return "test"
    raise PreprocessingError(f"season {season} is outside the multiyear protocol")


def build_multiyear_split_protocol(
    inventory_paths: Mapping[int, str | Path],
) -> dict[str, Any]:
    """Build fixed temporal roles from immutable date-only cycle inventories.

    Parameters
    ----------
    inventory_paths
        Mapping containing exactly one validated inventory for every study year.

    Returns
    -------
    dict
        Reconciled split protocol with one row per forecastable complete storm.

    Raises
    ------
    PreprocessingError
        If years, storm identities, or inventory seasons disagree.
    """
    if set(inventory_paths) != set(STUDY_YEARS):
        raise PreprocessingError("multiyear splits require inventories for 2016--2025")

    rows: list[dict[str, Any]] = []
    inventories = []
    seen_storms: set[str] = set()
    for season in STUDY_YEARS:
        source = confine(inventory_paths[season], must_exist=True)
        if source.is_symlink() or not source.is_file():
            raise PreprocessingError(f"{season} inventory must be a regular workspace file")
        inventory = load_cycle_inventory(source)
        scope = inventory.get("scope")
        if not isinstance(scope, dict) or scope.get("season") != season:
            raise PreprocessingError(f"{season} inventory scope disagrees with its year")
        storms = sorted(
            {
                storm_id
                for cycle in inventory["cycles"]
                for storm_id in cycle["storm_ids"]
            }
        )
        for storm_id in storms:
            match = _STORM_ID.fullmatch(storm_id)
            if match is None or int(match.group("season")) != season:
                raise PreprocessingError(
                    f"storm identity {storm_id!r} disagrees with season {season}"
                )
            if storm_id in seen_storms:
                raise PreprocessingError(f"storm {storm_id!r} appears in multiple years")
            seen_storms.add(storm_id)
            rows.append(
                {
                    "storm_id": storm_id,
                    "season": season,
                    "basin": match.group("basin"),
                    "role": _role(season),
                }
            )
        inventories.append(
            {
                "season": season,
                "uri": source.relative_to(workspace_root()).as_posix(),
                "sha256": _sha256(source),
                "initialization_cycles": len(inventory["cycles"]),
                "storms": len(storms),
            }
        )

    rows.sort(key=lambda row: (row["season"], row["storm_id"]))
    role_counts = {
        role: sum(row["role"] == role for row in rows)
        for role in ("fit", "calibration", "test")
    }
    return {
        "product": "fixed_multiyear_complete_storm_split",
        "schema": MULTIYEAR_SPLIT_SCHEMA,
        "role_rule": {
            "fit_years": sorted(FIT_YEARS),
            "calibration_years": sorted(CALIBRATION_YEARS),
            "test_years": sorted(TEST_YEARS),
        },
        "inventories": inventories,
        "rows": rows,
        "counts": {
            "initialization_cycles": sum(
                row["initialization_cycles"] for row in inventories
            ),
            "storms": len(rows),
            "storms_by_role": role_counts,
        },
        "causal_boundary": {
            "future_information_used": False,
            "target_values_used": False,
            "best_track_centers_used": False,
            "complete_storm_roles": True,
            "test_years_used_for_model_selection": False,
        },
    }


def write_multiyear_split_protocol(
    protocol: Mapping[str, Any], output_dir: str | Path
) -> dict[str, Path]:
    """Publish a validated split protocol immutably with its audit marker last.

    Parameters
    ----------
    protocol
        Payload returned by :func:`build_multiyear_split_protocol`.
    output_dir
        New workspace directory for ``protocol.json`` and ``audit.txt``.

    Returns
    -------
    dict[str, pathlib.Path]
        Paths to the protocol and final audit marker.
    """
    if protocol.get("schema") != MULTIYEAR_SPLIT_SCHEMA:
        raise PreprocessingError("multiyear split protocol schema is unsupported")
    boundary = protocol.get("causal_boundary")
    if not isinstance(boundary, dict) or any(
        boundary.get(key) is not False
        for key in (
            "future_information_used",
            "target_values_used",
            "best_track_centers_used",
            "test_years_used_for_model_selection",
        )
    ):
        raise PreprocessingError("multiyear split protocol violates its causal boundary")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite split protocol {destination}")
    destination.mkdir(parents=True)
    protocol_path = destination / "protocol.json"
    temporary = protocol_path.with_name(protocol_path.name + ".tmp")
    temporary.write_text(
        json.dumps(dict(protocol), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, protocol_path)
    counts = protocol["counts"]
    audit_path = destination / "audit.txt"
    audit_path.write_text(
        "\n".join(
            [
                "AIFS-TCINT fixed multiyear complete-storm split",
                f"initialization_cycles: {counts['initialization_cycles']}",
                f"storms: {counts['storms']}",
                f"fit_storms: {counts['storms_by_role']['fit']}",
                f"calibration_storms: {counts['storms_by_role']['calibration']}",
                f"test_storms: {counts['storms_by_role']['test']}",
                "target_values_used: false",
                "test_years_used_for_model_selection: false",
                "AUDIT_COMPLETE",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return {"protocol": protocol_path, "audit": audit_path}


__all__ = [
    "CALIBRATION_YEARS",
    "FIT_YEARS",
    "MULTIYEAR_SPLIT_SCHEMA",
    "STUDY_YEARS",
    "TEST_YEARS",
    "build_multiyear_split_protocol",
    "write_multiyear_split_protocol",
]
