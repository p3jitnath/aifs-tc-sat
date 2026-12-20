"""Integrity tests for the canonical unified 2023 accuracy report."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

EVALUATION = Path("outputs/updater-evaluation/2023-unified-seed42-v1")
FULL_MODELS = Path("outputs/updater-models/2023-unified-full-seed42-v1")
FIX_MODELS = Path("outputs/updater-models/2023-unified-fix-only-seed42-v1")

requires_archive = pytest.mark.skipif(
    not EVALUATION.is_dir(),
    reason="requires the original model audits and evaluation archive",
)


@requires_archive
def test_accuracy_report_is_content_addressed_and_uses_seed_42() -> None:
    """Check accuracy report is content addressed and uses seed 42."""
    diagnostics_path = EVALUATION / "diagnostics.json"
    diagnostics = json.loads(diagnostics_path.read_text())

    assert diagnostics["rows"] == 30_909
    assert diagnostics["storms"] == 30
    assert hashlib.sha256(diagnostics_path.read_bytes()).hexdigest() == (
        "5b1ef8a86aba19a71420c59889884bccc2b898833b93788744f62cc01e03b080"
    )
    for model_root, system in ((FULL_MODELS, "full"), (FIX_MODELS, "fix_only")):
        model_audit = json.loads((model_root / "audit.json").read_text())
        assert model_audit["seed"] == 42
        assert model_audit["system"] == system
        assert model_audit["complete"] is True
        assert model_audit["completed_folds"] == [0, 1, 2, 3, 4]


@requires_archive
def test_accuracy_report_preserves_metric_specific_conclusions() -> None:
    """Check accuracy report preserves metric specific conclusions."""
    diagnostics = json.loads((EVALUATION / "diagnostics.json").read_text())
    intervals = diagnostics["paired_bootstrap"]

    assert intervals["wind_mae"]["ci_95"][1] < 0.0
    assert intervals["pressure_mae"]["ci_95"][0] < 0.0 < intervals[
        "pressure_mae"
    ]["ci_95"][1]
    assert intervals["brier"]["ci_95"][0] < 0.0 < intervals["brier"]["ci_95"][1]
    assert intervals["ri_positive_wind_mae"]["ci_95"][0] < 0.0 < intervals[
        "ri_positive_wind_mae"
    ]["ci_95"][1]


def test_every_reported_estimate_from_released_storm_scores() -> None:
    """Rebuild the published bootstrap intervals without the forecast archive."""
    script = Path(__file__).resolve().parents[1] / "workshop" / "reproduce.py"
    subprocess.run([sys.executable, str(script)], check=True)
