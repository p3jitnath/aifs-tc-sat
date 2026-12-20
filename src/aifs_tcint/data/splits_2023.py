"""Fixed complete-storm folds for the scoped 2023 proof-of-concept."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from collections import Counter, defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..forecast.forecast_patches import PATCH_WORKLIST_SCHEMA
from ..paths import confine, workspace_root
from .preprocessing import PreprocessingError

FOLD_SCHEMA = "aifs_tcint.storm_folds_2023.v2"
FOLD_COLUMNS = ("storm_id", "outer_fold", "basin", "ri_occurrence", "patch_tasks")


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _regular_file(path: str | Path, label: str) -> Path:
    """Resolve a file and reject inputs that violate the workspace contract."""
    source = confine(path, must_exist=True)
    if source.is_symlink() or not source.is_file():
        raise PreprocessingError(f"{label} must be a regular workspace file")
    return source


def _load_json(path: Path, label: str) -> dict[str, Any]:
    """Load JSON."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PreprocessingError(f"{label} is not valid JSON") from exc
    if not isinstance(payload, dict):
        raise PreprocessingError(f"{label} is not a JSON object")
    return payload


def _storm_metadata(split_path: Path, eligible: set[str]) -> dict[str, dict[str, str]]:
    """Collect per-cyclone attributes required for stratification."""
    with split_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"storm_id", "season", "basin"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise PreprocessingError("split CSV lacks 2023 storm identity columns")
        rows = [
            row for row in reader if row["storm_id"] in eligible and row["season"] == "2023"
        ]
    by_storm: dict[str, dict[str, str]] = {}
    for row in rows:
        storm_id = row["storm_id"]
        identity = {"basin": row["basin"]}
        if storm_id in by_storm and by_storm[storm_id] != identity:
            raise PreprocessingError(f"split CSV has conflicting identity for {storm_id}")
        by_storm[storm_id] = identity
    missing = sorted(eligible - set(by_storm))
    if missing:
        raise PreprocessingError(
            f"eligible storms are absent from 2023 split identities: {missing}"
        )
    return by_storm


def _storm_ri(target_path: Path, eligible: set[str]) -> dict[str, bool]:
    """Determine whether the cyclone contributes an RI case."""
    seen: set[str] = set()
    positive: set[str] = set()
    with target_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"storm_id", "season", "ri_label"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise PreprocessingError("target CSV lacks 2023 storm RI columns")
        for row in reader:
            storm_id = row["storm_id"]
            if storm_id not in eligible or row["season"] != "2023":
                continue
            seen.add(storm_id)
            if row["ri_label"] == "1":
                positive.add(storm_id)
            elif row["ri_label"] not in {"", "0"}:
                raise PreprocessingError(f"target CSV has invalid RI label for {storm_id}")
    missing = sorted(eligible - seen)
    if missing:
        raise PreprocessingError(f"eligible storms have no 2023 target rows: {missing}")
    return {storm_id: storm_id in positive for storm_id in eligible}


def _assignment_order(seed: int, stratum: tuple[str, bool], storm_id: str) -> str:
    """Order storms deterministically before allocating the outer folds."""
    text = f"{seed}:{stratum[0]}:{int(stratum[1])}:{storm_id}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_2023_storm_folds(
    *,
    worklist_path: str | Path,
    split_csv: str | Path,
    target_csv: str | Path,
    seed: int = 20260804,
    fold_count: int = 5,
) -> dict[str, Any]:
    """Assign eligible 2023 storms to balanced deterministic outer folds."""
    if type(seed) is not int or type(fold_count) is not int or fold_count < 2:
        raise PreprocessingError("2023 fold seed/count is invalid")
    worklist_source = _regular_file(worklist_path, "forecast-patch worklist")
    split_source = _regular_file(split_csv, "split CSV")
    target_source = _regular_file(target_csv, "target CSV")
    worklist = _load_json(worklist_source, "forecast-patch worklist")
    if worklist.get("schema") != PATCH_WORKLIST_SCHEMA:
        raise PreprocessingError("forecast-patch worklist schema is not supported")
    tasks = worklist.get("tasks")
    if not isinstance(tasks, list) or not tasks:
        raise PreprocessingError("forecast-patch worklist has no tasks")
    task_counts: Counter[str] = Counter()
    for task in tasks:
        if not isinstance(task, dict) or not isinstance(task.get("storm_id"), str):
            raise PreprocessingError("forecast-patch worklist contains a malformed task")
        task_counts[task["storm_id"]] += 1
    eligible = set(task_counts)
    metadata = _storm_metadata(split_source, eligible)
    ri_occurrence = _storm_ri(target_source, eligible)

    strata: defaultdict[tuple[str, bool], list[str]] = defaultdict(list)
    for storm_id in eligible:
        strata[(metadata[storm_id]["basin"], ri_occurrence[storm_id])].append(storm_id)
    total_by_fold = Counter({fold: 0 for fold in range(fold_count)})
    stratum_by_fold: defaultdict[tuple[str, bool], Counter[int]] = defaultdict(Counter)
    assignment: dict[str, int] = {}
    for stratum in sorted(strata):
        ordered = sorted(
            strata[stratum], key=lambda storm_id: _assignment_order(seed, stratum, storm_id)
        )
        for storm_id in ordered:
            fold = min(
                range(fold_count),
                key=lambda candidate: (
                    stratum_by_fold[stratum][candidate],
                    total_by_fold[candidate],
                    candidate,
                ),
            )
            assignment[storm_id] = fold
            stratum_by_fold[stratum][fold] += 1
            total_by_fold[fold] += 1

    rows = [
        {
            "storm_id": storm_id,
            "outer_fold": assignment[storm_id],
            "basin": metadata[storm_id]["basin"],
            "ri_occurrence": ri_occurrence[storm_id],
            "patch_tasks": task_counts[storm_id],
        }
        for storm_id in sorted(eligible)
    ]
    protocols = [
        {
            "outer_test_fold": outer_fold,
            "validation_calibration_fold": (outer_fold + 1) % fold_count,
            "fit_folds": [
                fold
                for fold in range(fold_count)
                if fold not in {outer_fold, (outer_fold + 1) % fold_count}
            ],
        }
        for outer_fold in range(fold_count)
    ]
    return {
        "schema": FOLD_SCHEMA,
        "year": 2023,
        "seed": seed,
        "fold_count": fold_count,
        "stratification": ["basin", "storm_level_ri_occurrence"],
        "rows": rows,
        "outer_protocols": protocols,
        "counts": {
            "storms": len(rows),
            "patch_tasks": sum(task_counts.values()),
            "ri_positive_storms": sum(ri_occurrence.values()),
            "ri_nonpositive_storms": len(rows) - sum(ri_occurrence.values()),
            "storms_by_fold": {str(fold): total_by_fold[fold] for fold in range(fold_count)},
            "storms_by_basin": dict(sorted(Counter(row["basin"] for row in rows).items())),
        },
        "sources": {
            "worklist": {
                "uri": worklist_source.relative_to(workspace_root()).as_posix(),
                "sha256": _sha256(worklist_source),
            },
            "split_csv": {
                "uri": split_source.relative_to(workspace_root()).as_posix(),
                "sha256": _sha256(split_source),
            },
            "target_csv": {
                "uri": target_source.relative_to(workspace_root()).as_posix(),
                "sha256": _sha256(target_source),
                "role": "stratification_and_verification_only",
            },
        },
        "leakage_boundary": {
            "complete_storms_indivisible": True,
            "target_values_used_as_predictors": False,
            "ri_used_only_for_storm_level_stratification": True,
            "external_test_claim": False,
        },
    }


def _atomic_write(path: Path, content: str) -> None:
    """Publish the completed split file through an atomic rename."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(content, encoding="utf-8")
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def write_2023_storm_folds(
    payload: Mapping[str, Any], output_dir: str | Path
) -> dict[str, Path]:
    """Publish CSV, machine protocol, and human audit with the audit marker last."""
    if payload.get("schema") != FOLD_SCHEMA:
        raise PreprocessingError("2023 storm-fold schema is not supported")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite 2023 storm folds {destination}")
    destination.mkdir(parents=True)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=FOLD_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(payload["rows"])
    folds_path = destination / "folds.csv"
    protocol_path = destination / "protocol.json"
    audit_path = destination / "audit.txt"
    _atomic_write(folds_path, stream.getvalue())
    _atomic_write(protocol_path, json.dumps(dict(payload), indent=2, sort_keys=True) + "\n")
    counts = payload["counts"]
    audit = "\n".join(
        [
            "AIFS-TCINT 2023 storm-disjoint out-of-fold protocol",
            f"storms: {counts['storms']}",
            f"patch_tasks: {counts['patch_tasks']}",
            f"ri_positive_storms: {counts['ri_positive_storms']}",
            f"ri_nonpositive_storms: {counts['ri_nonpositive_storms']}",
            f"storms_by_fold: {json.dumps(counts['storms_by_fold'], sort_keys=True)}",
            f"storms_by_basin: {json.dumps(counts['storms_by_basin'], sort_keys=True)}",
            "complete_storms_indivisible: true",
            "external_test_claim: false",
            "AUDIT_COMPLETE",
            "",
        ]
    )
    _atomic_write(audit_path, audit)
    return {"folds": folds_path, "protocol": protocol_path, "audit": audit_path}


__all__ = ["FOLD_COLUMNS", "FOLD_SCHEMA", "build_2023_storm_folds", "write_2023_storm_folds"]
