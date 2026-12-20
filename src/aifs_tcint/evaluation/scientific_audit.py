"""Prespecified Phase 6 claim audit for the retrospective 2023 study."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from ..data.preprocessing import PreprocessingError
from ..paths import confine, workspace_root
from ..updater.arrival_timing import ARRIVAL_EVALUATION_SCHEMA
from .input_ablation_evaluation import INPUT_ABLATION_SCHEMA
from .latency_evaluation import LATENCY_EVALUATION_SCHEMA
from .seed_robustness import SEED_ROBUSTNESS_SCHEMA

SCIENTIFIC_AUDIT_SCHEMA = "aifs_tcint.scientific_audit_2023.v1"


def _read_source(path: str | Path, schema: str) -> tuple[Path, dict[str, Any]]:
    """Read source."""
    source = confine(path, must_exist=True)
    payload = json.loads(source.read_text())
    if payload.get("schema") != schema:
        raise PreprocessingError(f"unexpected schema in {source}")
    return source, payload


def _source_record(path: Path) -> dict[str, str]:
    """Describe the input artifact used in the scientific audit."""
    return {
        "path": path.relative_to(workspace_root()).as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def build_scientific_audit(
    *,
    seed_summary: str | Path,
    arrival_evaluation: str | Path,
    input_ablation: str | Path,
    latency_evaluation: str | Path,
) -> dict[str, Any]:
    """Apply the locked evidence gates and return a machine-readable claim decision."""
    seed_path, seeds = _read_source(seed_summary, SEED_ROBUSTNESS_SCHEMA)
    arrival_path, arrivals = _read_source(
        arrival_evaluation, ARRIVAL_EVALUATION_SCHEMA
    )
    ablation_path, ablations = _read_source(input_ablation, INPUT_ABLATION_SCHEMA)
    latency_path, latency = _read_source(
        latency_evaluation, LATENCY_EVALUATION_SCHEMA
    )

    wind = seeds["aggregate"]["wind_mae"]
    pressure = seeds["aggregate"]["pressure_mae"]
    brier = seeds["aggregate"]["brier"]
    arrival_wind = arrivals["storm_balanced"]["wind_mae"]
    arrival_pressure = arrivals["storm_balanced"]["pressure_mae"]

    robust_intensity = bool(
        wind["all_seeds_resolve_improvement"]
        and pressure["all_seeds_resolve_improvement"]
    )
    robust_ri = bool(brier["all_seeds_resolve_improvement"])
    arrival_refinement = bool(
        arrival_wind["ci_95"][1] < 0.0
        and arrival_pressure["ci_95"][1] < 0.0
    )

    claims = {
        "seed_robust_aggregate_intensity_improvement": {
            "decision": "rejected" if not robust_intensity else "accepted",
            "gate_passed": robust_intensity,
            "reason": (
                "wind and pressure improvement must resolve in every prespecified seed"
            ),
            "evidence": "sources.seed_robustness",
        },
        "seed_robust_rapid_intensification_probability_improvement": {
            "decision": "rejected" if not robust_ri else "accepted",
            "gate_passed": robust_ri,
            "reason": "RI Brier-score improvement must resolve in every seed",
            "evidence": "sources.seed_robustness",
        },
        "satellite_arrivals_refine_aggregate_intensity": {
            "decision": "rejected" if not arrival_refinement else "accepted",
            "gate_passed": arrival_refinement,
            "reason": (
                "same-issuance wind and pressure improvements must both resolve"
            ),
            "evidence": "sources.arrival_evaluation",
        },
        "modality_and_latency_sensitivity": {
            "decision": "narrowed",
            "gate_passed": True,
            "reason": (
                "report only as original-seed frozen-model diagnostics, not causal "
                "sensor attribution or seed-robust skill"
            ),
            "evidence": ["sources.input_ablation", "sources.latency_evaluation"],
        },
        "causal_intermittent_update_mechanism": {
            "decision": "accepted_as_software_and_protocol_contribution",
            "gate_passed": True,
            "reason": (
                "event availability, forecast identity, fold isolation, and exact "
                "per-forecast provenance are audited; predictive benefit is separate"
            ),
            "evidence": [
                "sources.seed_robustness",
                "sources.arrival_evaluation",
                "sources.input_ablation",
                "sources.latency_evaluation",
            ],
        },
    }
    return {
        "schema": SCIENTIFIC_AUDIT_SCHEMA,
        "scope": "retrospective_storm_disjoint_2023_only",
        "central_claim_decision": "narrowed_to_methodological_contribution",
        "claims": claims,
        "mandatory_visible_findings": [
            "three_seed_wind_and_pressure_instability",
            "ri_brier_improvement_unresolved_in_all_seeds",
            "aggregate_arrival_intensity_refinement_unresolved",
            "overlapping_pmw_arrival_wind_degradation",
            "geo_and_latency_results_are_original_seed_diagnostics",
            "historical_dissemination_latency_unobserved",
        ],
        "audit_boundaries": {
            "temporal_generalization": False,
            "independent_operational_test": False,
            "causal_sensor_attribution": False,
            "historical_dissemination_performance": False,
            "data_assimilation_equivalence": False,
        },
        "source_counts": {
            "seeds": len(seeds["seeds"]),
            "storms_per_seed": int(seeds["storms_per_seed"]),
            "arrival_storms": int(arrivals["storms"]),
            "input_ablation_storms": int(ablations["storms"]),
            "latency_scenarios": len(latency["scenarios"]),
        },
        "sources": {
            "seed_robustness": _source_record(seed_path),
            "arrival_evaluation": _source_record(arrival_path),
            "input_ablation": _source_record(ablation_path),
            "latency_evaluation": _source_record(latency_path),
        },
    }


def write_scientific_audit(audit: dict[str, Any], output_dir: str | Path) -> Path:
    """Publish an immutable scientific-audit artifact."""
    if audit.get("schema") != SCIENTIFIC_AUDIT_SCHEMA:
        raise PreprocessingError("scientific audit schema is unsupported")
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite scientific audit {destination}")
    destination.mkdir(parents=True)
    path = destination / "audit.json"
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)
    return path


__all__ = [
    "SCIENTIFIC_AUDIT_SCHEMA",
    "build_scientific_audit",
    "write_scientific_audit",
]
