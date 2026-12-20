"""Tests for the scoped 2023 complete-storm out-of-fold protocol."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from aifs_tcint.data.preprocessing import PreprocessingError
from aifs_tcint.data.splits_2023 import build_2023_storm_folds, write_2023_storm_folds

WORKLIST = Path("outputs/expansion/2023-omitted-cyclones-v1/unified-worklist-v1.json")
SPLITS = Path("outputs/splits/20260808T165232Z/splits.csv")
TARGETS = Path("outputs/targets/20260808T194138506339Z/targets.csv")


@pytest.mark.skipif(
    not all(path.is_file() for path in (WORKLIST, SPLITS, TARGETS)),
    reason="bounded 2023 evidence artifacts are absent",
)
def test_real_2023_folds_are_deterministic_balanced_and_storm_disjoint(confined_tmp):
    """Check real 2023 folds are deterministic balanced and storm disjoint."""
    first = build_2023_storm_folds(
        worklist_path=WORKLIST,
        split_csv=SPLITS,
        target_csv=TARGETS,
    )
    second = build_2023_storm_folds(
        worklist_path=WORKLIST,
        split_csv=SPLITS,
        target_csv=TARGETS,
    )

    assert first == second
    assert first["counts"]["storms"] == 30
    assert first["counts"]["patch_tasks"] == 236
    assert first["counts"]["ri_positive_storms"] == 15
    fold_sizes = list(first["counts"]["storms_by_fold"].values())
    assert max(fold_sizes) - min(fold_sizes) <= 1
    assert len({row["storm_id"] for row in first["rows"]}) == 30
    for protocol in first["outer_protocols"]:
        roles = {
            protocol["outer_test_fold"],
            protocol["validation_calibration_fold"],
            *protocol["fit_folds"],
        }
        assert roles == set(range(5))
        assert len(protocol["fit_folds"]) == 3

    paths = write_2023_storm_folds(first, confined_tmp / "folds-2023")
    with paths["folds"].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 30
    assert json.loads(paths["protocol"].read_text(encoding="utf-8")) == first
    assert paths["audit"].read_text(encoding="utf-8").splitlines()[-1] == "AUDIT_COMPLETE"
    with pytest.raises(PreprocessingError, match="refusing to overwrite"):
        write_2023_storm_folds(first, confined_tmp / "folds-2023")
