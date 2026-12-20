"""Diagnostics for frozen 2023 clean-room baseline OOF predictions."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..data.preprocessing import PreprocessingError
from ..data.splits_2023 import FOLD_SCHEMA
from ..paths import confine, workspace_root
from .baseline_models import BASELINE_RUN_SCHEMA

BASELINE_EVALUATION_SCHEMA = "aifs_tcint.clean_room_baseline_evaluation_2023.v1"
SYSTEMS = ("raw_aifs", "gbm", "cnn", "blend")


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _regular_file(path: str | Path, label: str) -> Path:
    """Resolve a file and reject inputs that violate the workspace contract."""
    source = confine(path, must_exist=True)
    if source.is_symlink() or not source.is_file():
        raise PreprocessingError(f"{label} must be a regular workspace file")
    return source


def _json(path: Path, label: str) -> dict[str, Any]:
    """Read the JSON payload associated with an artifact."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreprocessingError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise PreprocessingError(f"{label} is not a JSON object")
    return payload


def _metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute forecast errors on the selected verification rows."""
    output: dict[str, Any] = {
        "samples": len(rows),
        "storms": len({r["storm_id"] for r in rows}),
    }
    for target, observed_column, unit in (
        ("wind", "observed_wind_kt", "kt"),
        ("pressure", "observed_pressure_hpa", "hPa"),
    ):
        system_metrics: dict[str, Any] = {}
        for system in SYSTEMS:
            prediction_column = f"{system}_{target}_{'kt' if target == 'wind' else 'hpa'}"
            by_storm: dict[str, list[float]] = {}
            for row in rows:
                error = float(row[prediction_column]) - float(row[observed_column])
                by_storm.setdefault(str(row["storm_id"]), []).append(error)
            storm_mae = [float(np.mean(np.abs(values))) for values in by_storm.values()]
            storm_bias = [float(np.mean(values)) for values in by_storm.values()]
            system_metrics[system] = {
                "storm_balanced_mae": float(np.mean(storm_mae)),
                "storm_balanced_bias": float(np.mean(storm_bias)),
                "unit": unit,
            }
        raw_mae = system_metrics["raw_aifs"]["storm_balanced_mae"]
        for system in SYSTEMS[1:]:
            system_metrics[system]["mae_improvement_vs_raw_aifs"] = (
                raw_mae - system_metrics[system]["storm_balanced_mae"]
            )
        output[target] = system_metrics
    return output


def build_baseline_diagnostics(
    *, prediction_path: str | Path, fold_protocol_path: str | Path
) -> dict[str, Any]:
    """Build all-case, 6–24 h, lead, and basin diagnostics without refitting."""
    predictions_source = _regular_file(prediction_path, "baseline OOF predictions")
    run_audit_path = _regular_file(predictions_source.parent / "audit.json", "baseline audit")
    run_audit = _json(run_audit_path, "baseline audit")
    if (
        run_audit.get("schema") != BASELINE_RUN_SCHEMA
        or run_audit.get("complete") is not True
        or run_audit.get("predictions_sha256") != _sha256(predictions_source)
    ):
        raise PreprocessingError("baseline prediction artifact is not complete")
    protocol_source = _regular_file(fold_protocol_path, "2023 fold protocol")
    protocol = _json(protocol_source, "2023 fold protocol")
    if protocol.get("schema") != FOLD_SCHEMA:
        raise PreprocessingError("2023 fold protocol schema is not supported")
    basin_by_storm = {
        row["storm_id"]: row["basin"]
        for row in protocol.get("rows", [])
        if isinstance(row, dict) and isinstance(row.get("storm_id"), str)
    }
    with predictions_source.open(encoding="utf-8", newline="") as handle:
        rows: list[dict[str, Any]] = list(csv.DictReader(handle))
    if len(rows) != run_audit.get("rows") or len({row["sample_id"] for row in rows}) != len(
        rows
    ):
        raise PreprocessingError("baseline OOF predictions do not reconcile")
    for row in rows:
        if row["storm_id"] not in basin_by_storm:
            raise PreprocessingError("baseline prediction storm is absent from fold protocol")
        row["basin"] = basin_by_storm[row["storm_id"]]
        row["lead_hours"] = float(row["lead_hours"])

    def subsets(
        values: list[object], selector: Callable[[dict[str, Any], object], bool]
    ) -> dict[str, Any]:
        """Compute separate scores for each group selected from the forecast rows."""
        return {
            str(value): _metrics([row for row in rows if selector(row, value)])
            for value in values
        }

    leads = sorted({float(row["lead_hours"]) for row in rows})
    basins = sorted({str(row["basin"]) for row in rows})
    return {
        "schema": BASELINE_EVALUATION_SCHEMA,
        "year": 2023,
        "scope": "retrospective_2023_storm_disjoint_out_of_fold_proof_of_concept",
        "all_leads": _metrics(rows),
        "lead_6_to_24_hours": _metrics(
            [row for row in rows if 6.0 <= float(row["lead_hours"]) <= 24.0]
        ),
        "by_lead_hours": subsets(leads, lambda row, value: float(row["lead_hours"]) == value),
        "by_basin": subsets(basins, lambda row, value: row["basin"] == value),
        "sources": {
            "predictions_uri": predictions_source.relative_to(workspace_root()).as_posix(),
            "predictions_sha256": _sha256(predictions_source),
            "run_audit_sha256": _sha256(run_audit_path),
            "fold_protocol_sha256": _sha256(protocol_source),
        },
        "limitations": {
            "bootstrap_intervals_included": False,
            "maximum_available_lead_hours": max(leads),
            "external_test_claim": False,
        },
    }


def write_baseline_diagnostics(payload: dict[str, Any], output_dir: str | Path) -> Path:
    """Publish one immutable diagnostic JSON."""
    if payload.get("schema") != BASELINE_EVALUATION_SCHEMA:
        raise PreprocessingError("baseline evaluation schema is not supported")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite baseline evaluation {destination}")
    destination.mkdir(parents=True)
    path = destination / "diagnostics.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)
    return path


__all__ = [
    "BASELINE_EVALUATION_SCHEMA",
    "build_baseline_diagnostics",
    "write_baseline_diagnostics",
]
