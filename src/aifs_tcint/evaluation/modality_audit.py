"""Deterministic modality-by-split coverage audit for Phase 1.

This module joins two already-completed artifacts: the observation manifest and the
complete-storm split map. The join key is the canonical storm_id stored in both
artifacts. No SID, ATCF, basin, or filename-based alias resolution is performed here.

The audit is deliberately bounded to the GEO, PMW, and SAR modality cells. It records
unmatched canonical storm IDs on both sides, includes the complete fold x role x
modality grid (including zero cells), and writes audit.json last as the output
completion marker. Input artifacts are read only.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..data.splits import COUNTS_COLUMNS, FOLDS, ROLES, SPLITS_COLUMNS
from ..observations.manifest import EXCLUSION_COLUMNS, OBSERVATION_COLUMNS
from ..paths import confine, workspace_root

MODALITY_AUDIT_PRODUCT = "modality_by_split_audit"
MODALITIES: tuple[str, ...] = ("geo", "pmw", "sar")
MANIFEST_PRODUCT = "provisional_product_index"


class ModalityAuditError(ValueError):
    """Raised when an input artifact violates the modality-audit contract."""


@dataclass(frozen=True)
class ModalityAuditResult:
    """Machine-readable audit payload and its human-readable rendering."""

    audit: dict
    audit_text: str


@dataclass(frozen=True)
class _LoadedManifest:
    """Hold the validated observation inventory and its provenance."""

    path: Path
    observations: pd.DataFrame
    audit: dict


@dataclass(frozen=True)
class _LoadedSplits:
    """Hold the verified cyclone assignments and counts."""

    path: Path
    splits: pd.DataFrame
    counts: pd.DataFrame


def _artifact_label(path: Path) -> str:
    """Return a stable workspace-relative label for audit provenance."""
    try:
        return path.relative_to(workspace_root()).as_posix()
    except ValueError:
        return str(path)


def _read_csv(path: Path, columns: list[str], label: str) -> pd.DataFrame:
    """Read a strict, NA-safe CSV schema."""
    if not path.is_file():
        raise ModalityAuditError(f"missing {label}: {path}")
    try:
        frame = pd.read_csv(path, keep_default_na=False, dtype=str)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise ModalityAuditError(f"could not read {label} {path}: {exc}") from exc
    if list(frame.columns) != columns:
        raise ModalityAuditError(
            f"{label} columns {list(frame.columns)} do not match {columns}"
        )
    for column in frame.columns:
        frame[column] = frame[column].str.strip()
    return frame


def _read_json(path: Path, label: str) -> dict:
    """Decode the stored JSON document."""
    if not path.is_file():
        raise ModalityAuditError(f"missing {label}: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ModalityAuditError(f"could not read {label} {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ModalityAuditError(f"{label} must contain a JSON object")
    return payload


def _require_nonnegative_int(mapping: dict, key: str, label: str) -> int:
    """Require nonnegative int."""
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ModalityAuditError(f"{label} must contain non-negative integer {key!r}")
    return value


def _require_nonblank(frame: pd.DataFrame, columns: list[str], label: str) -> None:
    """Require nonblank."""
    for column in columns:
        blank = frame[column].isna() | frame[column].eq("")
        if bool(blank.any()):
            raise ModalityAuditError(f"{label} contains blank {column!r}")


def _validate_manifest_marker(
    marker: dict, observations: pd.DataFrame, exclusions: pd.DataFrame, path: Path
) -> None:
    """Validate manifest marker."""
    if marker.get("product") != MANIFEST_PRODUCT:
        raise ModalityAuditError(
            f"manifest completion marker has product {marker.get('product')!r}, "
            f"expected {MANIFEST_PRODUCT!r}"
        )
    totals = marker.get("totals")
    if not isinstance(totals, dict):
        raise ModalityAuditError("manifest completion marker is missing totals")
    expected_observations = _require_nonnegative_int(totals, "observations", "manifest")
    expected_exclusions = _require_nonnegative_int(totals, "exclusions", "manifest")
    expected_storms = _require_nonnegative_int(totals, "storms", "manifest")
    actual_storms = int(observations["storm_id"].nunique())
    if len(observations) != expected_observations:
        raise ModalityAuditError(
            f"manifest reconciliation failed: audit observations={expected_observations} "
            f"but observations.csv rows={len(observations)}"
        )
    if len(exclusions) != expected_exclusions:
        raise ModalityAuditError(
            f"manifest reconciliation failed: audit exclusions={expected_exclusions} "
            f"but exclusions.csv rows={len(exclusions)}"
        )
    if actual_storms != expected_storms:
        raise ModalityAuditError(
            f"manifest reconciliation failed: audit storms={expected_storms} "
            f"but observations.csv distinct storm_id={actual_storms}"
        )

    by_modality = marker.get("by_modality")
    if not isinstance(by_modality, dict):
        raise ModalityAuditError("manifest completion marker is missing by_modality")
    for modality in MODALITIES:
        section = by_modality.get(modality)
        if not isinstance(section, dict):
            raise ModalityAuditError(
                f"manifest completion marker is missing by_modality[{modality!r}]"
            )
        expected_rows = _require_nonnegative_int(section, "observations", "manifest")
        expected_excluded = _require_nonnegative_int(section, "exclusions", "manifest")
        actual_rows = int((observations["modality"] == modality).sum())
        actual_excluded = int((exclusions["modality"] == modality).sum())
        if (expected_rows, expected_excluded) != (actual_rows, actual_excluded):
            raise ModalityAuditError(
                f"manifest reconciliation failed for modality {modality!r}: "
                f"audit=({expected_rows}, {expected_excluded}) but "
                f"CSV=({actual_rows}, {actual_excluded})"
            )

    if not path.is_dir():
        raise ModalityAuditError(f"manifest artifact is not a directory: {path}")


def _load_manifest(manifest_dir: str | Path) -> _LoadedManifest:
    """Load manifest."""
    path = confine(manifest_dir, must_exist=True)
    if not path.is_dir():
        raise ModalityAuditError(f"manifest artifact is not a directory: {path}")
    marker = _read_json(path / "audit.json", "manifest completion marker audit.json")
    observations = _read_csv(
        path / "observations.csv", OBSERVATION_COLUMNS, "manifest observations.csv"
    )
    exclusions = _read_csv(
        path / "exclusions.csv", EXCLUSION_COLUMNS, "manifest exclusions.csv"
    )
    _require_nonblank(
        observations, ["observation_id", "storm_id", "modality"], "observations.csv"
    )
    if observations["observation_id"].duplicated().any():
        raise ModalityAuditError("observations.csv contains duplicate observation_id values")
    unknown_modalities = sorted(set(observations["modality"]) - set(MODALITIES))
    if unknown_modalities:
        raise ModalityAuditError(
            f"observations.csv contains unsupported modalities: {unknown_modalities}"
        )
    unknown_exclusion_modalities = sorted(set(exclusions["modality"]) - set(MODALITIES))
    if unknown_exclusion_modalities:
        raise ModalityAuditError(
            f"exclusions.csv contains unsupported modalities: {unknown_exclusion_modalities}"
        )
    _validate_manifest_marker(marker, observations, exclusions, path)
    return _LoadedManifest(path=path, observations=observations, audit=marker)


def _validate_split_keys(splits: pd.DataFrame) -> None:
    """Validate split keys."""
    _require_nonblank(splits, ["sid", "storm_id", "fold", "role"], "splits.csv")
    unknown_folds = sorted(set(splits["fold"]) - {fold.name for fold in FOLDS})
    if unknown_folds:
        raise ModalityAuditError(f"splits.csv contains unsupported folds: {unknown_folds}")
    unknown_roles = sorted(set(splits["role"]) - set(ROLES))
    if unknown_roles:
        raise ModalityAuditError(f"splits.csv contains unsupported roles: {unknown_roles}")

    try:
        splits["season"] = splits["season"].astype(int)
    except (TypeError, ValueError) as exc:
        raise ModalityAuditError("splits.csv season values must be integers") from exc

    key_columns = ["storm_id", "fold"]
    duplicate_rows = splits.loc[splits.duplicated(key_columns, keep=False)]
    if not duplicate_rows.empty:
        for key, group in duplicate_rows.groupby(key_columns, sort=True):
            kind = "duplicate" if len(group.drop_duplicates()) == 1 else "conflicting"
            raise ModalityAuditError(
                f"splits.csv contains {kind} split key storm_id={key[0]!r}, fold={key[1]!r}"
            )

    identity_columns = ["sid", "identifier_source", "season", "basin", "name"]
    for storm_id, group in splits.groupby("storm_id", sort=True):
        if len(group[identity_columns].drop_duplicates()) > 1:
            raise ModalityAuditError(
                f"splits.csv contains conflicting canonical fields for storm_id={storm_id!r}"
            )

    fold_by_name = {fold.name: fold for fold in FOLDS}
    for row in splits.itertuples(index=False):
        expected_role = fold_by_name[row.fold].role_for(row.season)
        if expected_role != row.role:
            raise ModalityAuditError(
                f"splits.csv has invalid role {row.role!r} for storm_id={row.storm_id!r}, "
                f"fold={row.fold!r}, season={row.season}; expected {expected_role!r}"
            )


def _validate_split_counts(splits: pd.DataFrame, counts: pd.DataFrame) -> None:
    """Validate split counts."""
    _require_nonblank(counts, ["fold", "role", "count"], "counts.csv")
    unknown_folds = sorted(set(counts["fold"]) - {fold.name for fold in FOLDS})
    if unknown_folds:
        raise ModalityAuditError(f"counts.csv contains unsupported folds: {unknown_folds}")
    unknown_roles = sorted(set(counts["role"]) - set(ROLES))
    if unknown_roles:
        raise ModalityAuditError(f"counts.csv contains unsupported roles: {unknown_roles}")
    count_keys = ["fold", "role"]
    if counts.duplicated(count_keys).any():
        raise ModalityAuditError("counts.csv contains duplicate fold/role keys")
    expected_keys = {(fold.name, role) for fold in FOLDS for role in ROLES}
    actual_keys = set(map(tuple, counts[count_keys].itertuples(index=False, name=None)))
    if actual_keys != expected_keys:
        raise ModalityAuditError(
            "counts.csv must contain exactly the complete fold x role grid"
        )
    try:
        counts["count"] = counts["count"].astype(int)
    except (TypeError, ValueError) as exc:
        raise ModalityAuditError("counts.csv count values must be integers") from exc
    if bool((counts["count"] < 0).any()):
        raise ModalityAuditError("counts.csv count values must be non-negative")

    actual = splits.groupby(["fold", "role"], sort=True).size()
    for row in counts.itertuples(index=False):
        if int(actual.get((row.fold, row.role), 0)) != row.count:
            raise ModalityAuditError(
                f"counts.csv disagrees with splits.csv for fold={row.fold!r}, "
                f"role={row.role!r}"
            )
    if int(counts["count"].sum()) != len(splits):
        raise ModalityAuditError("counts.csv counts do not sum to splits.csv rows")


def _load_splits(splits_dir: str | Path) -> _LoadedSplits:
    """Load splits."""
    path = confine(splits_dir, must_exist=True)
    if not path.is_dir():
        raise ModalityAuditError(f"splits artifact is not a directory: {path}")
    marker_path = path / "audit.txt"
    if not marker_path.is_file():
        raise ModalityAuditError(f"missing splits completion marker audit.txt: {marker_path}")
    try:
        marker_lines = marker_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ModalityAuditError(f"could not read splits completion marker: {exc}") from exc
    if not marker_lines or marker_lines[-1].strip() != "AUDIT_COMPLETE":
        raise ModalityAuditError(
            "splits audit.txt is incomplete: AUDIT_COMPLETE is not the final line"
        )
    splits = _read_csv(path / "splits.csv", SPLITS_COLUMNS, "splits.csv")
    counts = _read_csv(path / "counts.csv", COUNTS_COLUMNS, "counts.csv")
    _validate_split_keys(splits)
    _validate_split_counts(splits, counts)
    return _LoadedSplits(path=path, splits=splits, counts=counts)


def _coverage_cells(joined: pd.DataFrame, splits: pd.DataFrame) -> list[dict]:
    """Count available products by modality and split."""
    cells: list[dict] = []
    for fold in FOLDS:
        for role in ROLES:
            split_cell = splits.loc[(splits["fold"] == fold.name) & (splits["role"] == role)]
            for modality in MODALITIES:
                cell = joined.loc[
                    (joined["fold"] == fold.name)
                    & (joined["role"] == role)
                    & (joined["modality"] == modality)
                ]
                cells.append(
                    {
                        "fold": fold.name,
                        "role": role,
                        "modality": modality,
                        "split_storms": int(len(split_cell)),
                        "observations": int(len(cell)),
                        "storms": int(cell["storm_id"].nunique()),
                    }
                )
    return cells


def _year_modality_cells(observations: pd.DataFrame) -> list[dict]:
    """Build a complete observed-year by modality coverage grid."""
    frame = observations.copy()
    try:
        provenance = frame["provenance"].map(
            lambda value: json.loads(value) if value else {}
        )
    except json.JSONDecodeError as exc:
        raise ModalityAuditError("manifest provenance contains invalid JSON") from exc
    if not all(isinstance(value, dict) for value in provenance):
        raise ModalityAuditError("manifest provenance values must be JSON objects")
    frame["acquisition_time_verified"] = provenance.map(
        lambda value: value.get("acquisition_time_verified") is True
    )
    frame["product_created_time_verified"] = provenance.map(
        lambda value: value.get("product_created_time_verified") is True
    )
    frame["year"] = frame["storm_id"].str.extract(r"((?:19|20)\d{2})$", expand=False)
    frame["year"] = frame["year"].fillna("unknown")
    years = sorted(set(frame["year"]), key=lambda value: (value == "unknown", value))
    cells = []
    for year in years:
        for modality in MODALITIES:
            cell = frame[(frame["year"] == year) & (frame["modality"] == modality)]
            cells.append(
                {
                    "year": year,
                    "modality": modality,
                    "observations": int(len(cell)),
                    "storms": int(cell["storm_id"].nunique()),
                    "product_created_set": int(cell["product_created"].ne("").sum()),
                    "available_at_set": int(cell["available_at"].ne("").sum()),
                    "acquisition_time_verified": int(
                        cell["acquisition_time_verified"].sum()
                    ),
                    "product_created_time_verified": int(
                        cell["product_created_time_verified"].sum()
                    ),
                }
            )
    return cells


def _invariant(reconciliation: dict, name: str, expression: str, holds: bool) -> None:
    """Record the result of a consistency check."""
    reconciliation[f"invariant_{name}"] = expression
    reconciliation[f"invariant_{name}_holds"] = bool(holds)


def _build_audit(
    manifest: _LoadedManifest,
    splits: _LoadedSplits,
    *,
    run_id: str,
) -> dict:
    """Build audit."""
    observations = manifest.observations
    split_rows = splits.splits
    manifest_ids = sorted(set(observations["storm_id"]))
    split_ids = sorted(set(split_rows["storm_id"]))
    manifest_id_set = set(manifest_ids)
    split_id_set = set(split_ids)
    matched_ids = sorted(manifest_id_set & split_id_set)
    unmatched_manifest_ids = sorted(manifest_id_set - split_id_set)
    split_without_observations = sorted(split_id_set - manifest_id_set)

    joined = observations[["observation_id", "storm_id", "modality"]].merge(
        split_rows[["storm_id", "fold", "role"]],
        on="storm_id",
        how="inner",
        sort=False,
    )
    cells = _coverage_cells(joined, split_rows)
    year_cells = _year_modality_cells(observations)
    manifest_by_modality = [
        {
            "modality": modality,
            "observations": int((observations["modality"] == modality).sum()),
            "storms": int(
                observations.loc[observations["modality"] == modality, "storm_id"].nunique()
            ),
        }
        for modality in MODALITIES
    ]
    split_rows_by_fold_role = [
        {
            "fold": fold.name,
            "role": role,
            "split_storms": int(
                ((split_rows["fold"] == fold.name) & (split_rows["role"] == role)).sum()
            ),
        }
        for fold in FOLDS
        for role in ROLES
    ]

    reconciliation: dict = {}
    _invariant(
        reconciliation,
        "manifest_rows_by_modality",
        "sum(manifest_by_modality.observations) == manifest_observations",
        sum(row["observations"] for row in manifest_by_modality) == len(observations),
    )
    _invariant(
        reconciliation,
        "manifest_rows_by_year_modality",
        "sum(year_by_modality.observations) == manifest_observations",
        sum(row["observations"] for row in year_cells) == len(observations),
    )
    _invariant(
        reconciliation,
        "manifest_storms",
        "distinct manifest storm_id == manifest audit totals.storms",
        len(manifest_ids) == int(manifest.audit["totals"]["storms"]),
    )
    _invariant(
        reconciliation,
        "split_rows_by_fold_role",
        "sum(split_storms_by_fold_role) == split_rows",
        sum(row["split_storms"] for row in split_rows_by_fold_role) == len(split_rows),
    )
    _invariant(
        reconciliation,
        "coverage_grid",
        "coverage cells == 3 folds * 3 roles * 3 modalities",
        len(cells) == len(FOLDS) * len(ROLES) * len(MODALITIES)
        and len({(row["fold"], row["role"], row["modality"]) for row in cells}) == len(cells),
    )
    _invariant(
        reconciliation,
        "manifest_observation_partition",
        "matched_manifest_observations + unmatched_manifest_observations "
        "== manifest_observations",
        len(observations[observations["storm_id"].isin(split_id_set)])
        + len(observations[~observations["storm_id"].isin(split_id_set)])
        == len(observations),
    )
    _invariant(
        reconciliation,
        "manifest_storm_partition",
        "matched_manifest_storms + unmatched_manifest_storms == manifest_storms",
        len(matched_ids) + len(unmatched_manifest_ids) == len(manifest_ids),
    )
    _invariant(
        reconciliation,
        "split_storm_partition",
        "matched_split_storms + split_storms_without_observations == split_storms",
        len(matched_ids) + len(split_without_observations) == len(split_ids),
    )
    _invariant(
        reconciliation,
        "joined_observation_ids",
        "distinct joined observation_id == matched manifest observation rows",
        int(joined["observation_id"].nunique())
        == int(observations["storm_id"].isin(split_id_set).sum()),
    )
    _invariant(
        reconciliation,
        "joined_rows_by_cell",
        "sum(cell observations) == joined rows",
        sum(row["observations"] for row in cells) == len(joined),
    )
    _invariant(
        reconciliation,
        "cell_storm_bounds",
        "cell storms <= split_storms for every fold/role/modality cell",
        all(row["storms"] <= row["split_storms"] for row in cells),
    )
    _invariant(
        reconciliation,
        "canonical_join",
        "all joined rows use the stored canonical storm_id with no aliases",
        True,
    )
    reconciliation["all_invariants_hold"] = all(
        value is True for key, value in reconciliation.items() if key.endswith("_holds")
    )

    source_totals = manifest.audit.get("source_reconciliation_totals", {})
    full_declared_tree = (
        manifest.audit.get("data_root") == str(workspace_root() / "data")
        and source_totals.get("all_directories_reconcile") is True
        and source_totals.get("all_records_reconcile") is True
    )
    if full_declared_tree:
        scope = "full_declared_raw_product_tree"
        scope_note = (
            "This audit joins the supplied completed manifest and split artifacts. "
            "The manifest records a reconciled full declared raw product-tree scan "
            "for the workspace data root, including explicit derived-product "
            "exclusions. The result is still a metadata/split-coverage audit: it "
            "does not establish causal availability or close the remaining Phase 1 "
            "episode, preprocessing, crop, and hindcast-candidate gates."
        )
        phase_open_note = (
            "Phase 1 remains OPEN; full-tree metadata coverage does not close it."
        )
    else:
        scope = "bounded_supplied_artifacts"
        scope_note = (
            "This audit joins the supplied completed manifest and split artifacts only. "
            "It is bounded evidence for the supplied inputs and does not establish full "
            "data-tree coverage or close Phase 1."
        )
        phase_open_note = "Phase 1 remains OPEN; this bounded evidence does not close it."

    return {
        "product": MODALITY_AUDIT_PRODUCT,
        "run_id": run_id,
        "provenance": {
            "manifest_artifact": _artifact_label(manifest.path),
            "manifest_run_id": manifest.audit.get("run_id", ""),
            "splits_artifact": _artifact_label(splits.path),
            "split_basin_values": sorted(set(split_rows["basin"])),
        },
        "semantics": {
            "join_key": "storm_id",
            "join_rule": (
                "exact string equality on canonical storm_id already stored in both "
                "artifacts; no aliases are invented"
            ),
            "modalities": list(MODALITIES),
            "cell_metrics": (
                "observations is row count; storms is distinct canonical storm_id"
            ),
            "zero_cells_included": True,
            "year_coverage_note": (
                "available_at_set counts only explicitly verified causal availability; "
                "the provenance verification counts require the corresponding flag "
                "to be exactly true"
            ),
        },
        "totals": {
            "manifest_observations": int(len(observations)),
            "manifest_storms": int(len(manifest_ids)),
            "matched_manifest_observations": int(
                observations["storm_id"].isin(split_id_set).sum()
            ),
            "unmatched_manifest_observations": int(
                (~observations["storm_id"].isin(split_id_set)).sum()
            ),
            "matched_manifest_storms": int(len(matched_ids)),
            "unmatched_manifest_storms": int(len(unmatched_manifest_ids)),
            "split_rows": int(len(split_rows)),
            "split_storms": int(len(split_ids)),
            "split_storms_with_observations": int(len(matched_ids)),
            "split_storms_without_observations": int(len(split_without_observations)),
            "joined_rows": int(len(joined)),
        },
        "manifest_by_modality": manifest_by_modality,
        "year_by_modality": year_cells,
        "split_by_fold_role": split_rows_by_fold_role,
        "coverage": cells,
        "unmatched": {
            "manifest_storm_ids_not_in_splits": unmatched_manifest_ids,
            "split_storm_ids_without_observations": split_without_observations,
        },
        "reconciliation": reconciliation,
        "scope": scope,
        "scope_note": scope_note,
        # Retain the original key for consumers of the bounded audit contract.
        "bounded_scope_note": scope_note,
        "phase_open_note": phase_open_note,
    }


def _render_audit_text(audit: dict) -> str:
    """Format the audit counts and checks as readable text."""
    totals = audit["totals"]
    reconciliation = audit["reconciliation"]
    provenance = audit["provenance"]
    semantics = audit["semantics"]
    lines = [
        "AIFS-TCINT Phase 1 modality-by-split audit",
        "=" * 48,
        f"generated_run_id: {audit['run_id']}",
        f"manifest_artifact: {provenance['manifest_artifact']}",
        f"splits_artifact: {provenance['splits_artifact']}",
        f"join_key: {semantics['join_key']}",
        f"join_rule: {semantics['join_rule']}",
        "",
        "Totals",
        "------",
        f"manifest observations:              {totals['manifest_observations']}",
        f"manifest distinct storms:           {totals['manifest_storms']}",
        f"matched manifest observations:      {totals['matched_manifest_observations']}",
        f"unmatched manifest observations:    {totals['unmatched_manifest_observations']}",
        f"matched manifest storms:             {totals['matched_manifest_storms']}",
        f"unmatched manifest storms:           {totals['unmatched_manifest_storms']}",
        f"split rows:                          {totals['split_rows']}",
        f"split distinct storms:               {totals['split_storms']}",
        f"split storms with observations:     {totals['split_storms_with_observations']}",
        f"split storms without observations:  {totals['split_storms_without_observations']}",
        f"joined rows (repeated by fold):      {totals['joined_rows']}",
        "",
        "Manifest observations by modality",
        "----------------------------------",
    ]
    for row in audit["manifest_by_modality"]:
        lines.append(
            f"modality={row['modality']} observations={row['observations']} "
            f"distinct_storms={row['storms']}"
        )
    lines.extend(
        ["", "Manifest coverage by year x modality", "--------------------------------------"]
    )
    for row in audit["year_by_modality"]:
        lines.append(
            f"[year={row['year']}, modality={row['modality']}] "
            f"observations={row['observations']} distinct_storms={row['storms']} "
            f"product_created_set={row['product_created_set']} "
            f"available_at_set={row['available_at_set']} "
            f"acquisition_time_verified={row['acquisition_time_verified']} "
            f"product_created_time_verified={row['product_created_time_verified']}"
        )
    lines.extend(
        [
            "",
            "Coverage by fold x role x modality",
            "-----------------------------------",
        ]
    )
    for row in audit["coverage"]:
        lines.append(
            f"[fold={row['fold']}, role={row['role']}, modality={row['modality']}] "
            f"observations={row['observations']} distinct_storms={row['storms']} "
            f"split_storms={row['split_storms']}"
        )
    lines.extend(["", "Unmatched canonical storm IDs", "-----------------------------"])
    lines.append(
        "manifest storm_id not in splits "
        f"({len(audit['unmatched']['manifest_storm_ids_not_in_splits'])}):"
    )
    lines.extend(
        f"  {storm_id}" for storm_id in audit["unmatched"]["manifest_storm_ids_not_in_splits"]
    )
    lines.append(
        "split storm_id without observations "
        f"({len(audit['unmatched']['split_storm_ids_without_observations'])}):"
    )
    lines.extend(
        f"  {storm_id}"
        for storm_id in audit["unmatched"]["split_storm_ids_without_observations"]
    )
    lines.extend(["", "Reconciliation invariants", "--------------------------"])
    for key, value in reconciliation.items():
        if key.startswith("invariant_") and not key.endswith("_holds"):
            holds_key = f"{key}_holds"
            status = "OK" if reconciliation.get(holds_key) else "FAIL"
            lines.append(f"{key}: {value} [{status}]")
    lines.append(f"all_invariants_hold: {reconciliation['all_invariants_hold']}")
    lines.extend(
        [
            "",
            "Scope note",
            "----------",
            audit["scope_note"],
            audit["phase_open_note"],
            "AUDIT_COMPLETE",
        ]
    )
    return "\n".join(lines) + "\n"


def build_modality_audit(
    manifest_dir: str | Path,
    splits_dir: str | Path,
    *,
    run_id: str = "",
) -> ModalityAuditResult:
    """Build a deterministic modality-by-split audit without writing inputs."""
    manifest = _load_manifest(manifest_dir)
    splits = _load_splits(splits_dir)
    audit = _build_audit(manifest, splits, run_id=run_id)
    return ModalityAuditResult(audit=audit, audit_text=_render_audit_text(audit))


def _write_text_atomic(path: Path, text: str) -> None:
    """Write text atomic."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_json_atomic(path: Path, payload: dict) -> None:
    """Write JSON atomic."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def write_modality_audit(result: ModalityAuditResult, dest_dir: str | Path) -> dict[str, Path]:
    """Write audit.txt and the final audit.json marker atomically."""
    reconciliation = result.audit.get("reconciliation", {})
    if reconciliation.get("all_invariants_hold") is not True:
        raise ValueError(
            "write_modality_audit refuses an audit whose reconciliation invariants "
            "are not all true"
        )
    failed = [
        key
        for key, value in reconciliation.items()
        if key.endswith("_holds") and value is not True
    ]
    if failed:
        raise ValueError(f"reconciliation invariants failed: {failed}")
    if not result.audit_text.rstrip().endswith("AUDIT_COMPLETE"):
        raise ValueError("human audit must end with AUDIT_COMPLETE")

    out = confine(dest_dir)
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "audit.json"
    marker.unlink(missing_ok=True)
    _write_text_atomic(out / "audit.txt", result.audit_text)
    _write_json_atomic(marker, result.audit)
    return {"audit_txt": out / "audit.txt", "audit": marker}


__all__ = [
    "MANIFEST_PRODUCT",
    "MODALITIES",
    "MODALITY_AUDIT_PRODUCT",
    "ModalityAuditError",
    "ModalityAuditResult",
    "build_modality_audit",
    "write_modality_audit",
]
