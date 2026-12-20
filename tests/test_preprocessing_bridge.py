"""Adversarial and bounded-real tests for the split/temporal fit bridge."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from aifs_tcint.data.preprocessing_bridge import (
    BridgeError,
    NumericFeatureInput,
    build_preprocessing_bridge,
    load_completed_splits,
    load_feature_input,
    load_preprocessing_bridge,
    write_preprocessing_bridge,
)
from aifs_tcint.evaluation.temporal_audit import (
    audit_temporal_samples,
    load_sample_selection,
    write_temporal_audit,
)
from aifs_tcint.paths import PathConfinementError
from aifs_tcint.schema import AvailabilityScenario

SPLITS_DIR = Path("outputs/splits/20260808T165232Z")
TEMPORAL_DIR = Path("outputs/temporal-audits/20260808T234956412513Z")
SCENARIO = AvailabilityScenario(name="acquisition_time", rule="acquisition_time")


def _copy_artifact(source: Path, destination: Path) -> Path:
    """Copy artifact for the test case."""
    shutil.copytree(source, destination)
    return destination


def _feature_input(bridge_result, *, role: str = "fit") -> NumericFeatureInput:
    """Prepare the feature input fixture."""
    row = bridge_result.observations[0]
    return NumericFeatureInput(
        source="bounded-real-numeric-test-table",
        feature_names=("feature_a", "feature_b"),
        rows=(
            {
                "observation_id": row["observation_id"],
                "storm_id": row["storm_id"],
                "fold": row["fold"],
                "role": role,
                "scenario_name": row["scenario_name"],
                "scenario_rule": row["scenario_rule"],
                "scenario_delay_hours": row["scenario_delay_hours"],
                "features": {"feature_a": 2.0, "feature_b": 10.0},
            },
        ),
    )


requires_splits = pytest.mark.skipif(
    not SPLITS_DIR.is_dir(),
    reason="requires the archived storm splits and temporal audit",
)


@requires_splits
def test_real_completed_artifacts_join_without_array_or_normalization_claims():
    """Check real completed artifacts join without array or normalization claims."""
    result = build_preprocessing_bridge(
        TEMPORAL_DIR,
        SPLITS_DIR,
        scenario=SCENARIO,
        fold="2025",
        run_id="fixed-run",
    )
    assert len(result.observations) == 6
    assert result.standardizer is None
    assert {row["fold"] for row in result.observations} == {"2025"}
    assert {row["role"] for row in result.observations} == {"fit"}
    assert {row["scenario_name"] for row in result.observations} == {"acquisition_time"}
    assert all(
        row["feature_input_boundary"] == "metadata_only_no_field_array_extraction"
        for row in result.observations
    )
    assert result.audit["feature_boundary"]["pixels_emitted"] is False
    assert result.audit["feature_boundary"]["normalization_computed"] is False


@requires_splits
def test_cross_fold_roles_are_not_collapsed_into_one_global_role():
    """Check cross fold roles are not collapsed into one global role."""
    result = build_preprocessing_bridge(
        TEMPORAL_DIR,
        SPLITS_DIR,
        scenario=SCENARIO,
        fold="2023",
        run_id="fixed-run",
    )
    # AL172017 is fit in 2023, while EP082023 is test and WP022022 is calibration.
    assert {row["storm_id"] for row in result.observations} == {"AL172017"}
    assert result.audit["exclusions"]["by_reason"] == {
        "non_selected_role": 5,
    }
    assert result.audit["totals"]["unmatched_observations"] == 0
    assert result.audit["totals"]["selection_excluded_observations"] == 5


@requires_splits
def test_zero_output_is_explicit_when_no_verified_observation_is_in_selected_fit_role(
    confined_tmp,
):
    """Check zero output is explicit when no verified observation is in selected fit role."""
    samples = load_sample_selection("configs/temporal_audit_samples.json", "data")
    ep_sample = tuple(sample for sample in samples if sample.label == "goes-west-abi")
    temporal_result = audit_temporal_samples(ep_sample, "data", run_id="zero-run")
    temporal_dir = write_temporal_audit(temporal_result, confined_tmp / "temporal")[
        "audit"
    ].parent

    result = build_preprocessing_bridge(
        temporal_dir,
        SPLITS_DIR,
        scenario=SCENARIO,
        fold="2023",
        run_id="fixed-run",
    )
    assert result.observations == ()
    assert result.audit["totals"]["resolved_observations"] == 0
    assert result.audit["exclusions"]["by_reason"] == {"non_selected_role": 1}
    assert result.audit["totals"]["zero_output_reason"] == "no_selected_fit_observations"
    assert result.standardizer is None


@requires_splits
def test_explicit_real_numeric_rows_use_existing_standardizer():
    """Check explicit real numeric rows use existing standardizer."""
    metadata_only = build_preprocessing_bridge(
        TEMPORAL_DIR,
        SPLITS_DIR,
        scenario=SCENARIO,
        fold="2025",
        run_id="fixed-run",
    )
    first = metadata_only.observations[0]
    second = metadata_only.observations[1]
    feature_input = NumericFeatureInput(
        source="bounded-real-numeric-test-table",
        feature_names=("feature_a", "feature_b"),
        rows=(
            {
                "observation_id": first["observation_id"],
                "storm_id": first["storm_id"],
                "fold": "2025",
                "role": "fit",
                "scenario_name": "acquisition_time",
                "scenario_rule": "acquisition_time",
                "scenario_delay_hours": 0.0,
                "features": {"feature_a": 2.0, "feature_b": 10.0},
            },
            {
                "observation_id": second["observation_id"],
                "storm_id": second["storm_id"],
                "fold": "2025",
                "role": "fit",
                "scenario_name": "acquisition_time",
                "scenario_rule": "acquisition_time",
                "scenario_delay_hours": 0.0,
                "features": {"feature_a": 4.0, "feature_b": 14.0},
            },
        ),
    )
    result = build_preprocessing_bridge(
        TEMPORAL_DIR,
        SPLITS_DIR,
        scenario=SCENARIO,
        fold="2025",
        feature_input=feature_input,
        run_id="fixed-run",
    )
    assert result.standardizer is not None
    assert result.standardizer.means == (3.0, 12.0)
    assert result.standardizer.scales == (1.0, 2.0)
    assert result.standardizer.fit_rows == 2
    assert result.audit["feature_boundary"]["normalization_computed"] is True


@requires_splits
def test_non_fit_feature_row_is_rejected_not_filtered():
    """Check non fit feature row is rejected not filtered."""
    metadata_only = build_preprocessing_bridge(
        TEMPORAL_DIR,
        SPLITS_DIR,
        scenario=SCENARIO,
        fold="2025",
        run_id="fixed-run",
    )
    with pytest.raises(BridgeError, match="non-fit role"):
        build_preprocessing_bridge(
            TEMPORAL_DIR,
            SPLITS_DIR,
            scenario=SCENARIO,
            fold="2025",
            feature_input=_feature_input(metadata_only, role="test"),
            run_id="fixed-run",
        )


@pytest.mark.parametrize(
    "feature_name",
    [
        "target_wind_kt",
        "targetWind",
        "best_track_lat",
        "ibtracs_wind",
        "usaWind",
        "riLabel",
        "latitude_deg",
        "stormIntensity",
    ],
)
@requires_splits
def test_target_and_best_track_feature_names_are_rejected(feature_name):
    """Check target and best track feature names are rejected."""
    metadata_only = build_preprocessing_bridge(
        TEMPORAL_DIR,
        SPLITS_DIR,
        scenario=SCENARIO,
        fold="2025",
        run_id="fixed-run",
    )
    row = metadata_only.observations[0]
    feature_input = NumericFeatureInput(
        source="bounded-real-numeric-test-table",
        feature_names=(feature_name,),
        rows=(
            {
                "observation_id": row["observation_id"],
                "storm_id": row["storm_id"],
                "fold": "2025",
                "role": "fit",
                "scenario_name": "acquisition_time",
                "scenario_rule": "acquisition_time",
                "scenario_delay_hours": 0.0,
                "features": {feature_name: 1.0},
            },
        ),
    )
    with pytest.raises(BridgeError, match="target/best-track"):
        build_preprocessing_bridge(
            TEMPORAL_DIR,
            SPLITS_DIR,
            scenario=SCENARIO,
            fold="2025",
            feature_input=feature_input,
            run_id="fixed-run",
        )


@requires_splits
def test_test_storm_injection_does_not_enter_a_fit_fold():
    """Check test storm injection does not enter a fit fold."""
    result = build_preprocessing_bridge(
        TEMPORAL_DIR,
        SPLITS_DIR,
        scenario=SCENARIO,
        fold="2023",
        run_id="fixed-run",
    )
    assert {row["storm_id"] for row in result.observations} == {"AL172017"}
    assert "EP082023" not in {row["storm_id"] for row in result.observations}
    assert result.audit["totals"]["verified_observations"] == 6
    assert result.audit["totals"]["resolved_observations"] == 1


@requires_splits
def test_duplicate_split_membership_is_rejected(confined_tmp):
    """Check duplicate split membership is rejected."""
    split_dir = _copy_artifact(SPLITS_DIR, confined_tmp / "duplicate-splits")
    splits_path = split_dir / "splits.csv"
    original = splits_path.read_text(encoding="utf-8")
    first_row = original.splitlines()[1]
    splits_path.write_text(original + first_row + "\n", encoding="utf-8")
    with pytest.raises(BridgeError, match="duplicate membership"):
        load_completed_splits(split_dir)


@requires_splits
def test_conflicting_split_membership_is_rejected(confined_tmp):
    """Check conflicting split membership is rejected."""
    split_dir = _copy_artifact(SPLITS_DIR, confined_tmp / "conflicting-splits")
    splits_path = split_dir / "splits.csv"
    lines = splits_path.read_text(encoding="utf-8").splitlines()
    fields = lines[1].split(",")
    fields[-1] = "calibration"
    lines.append(",".join(fields))
    splits_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(BridgeError, match="conflicting membership"):
        load_completed_splits(split_dir)


@requires_splits
def test_incomplete_or_tampered_temporal_artifact_is_rejected(confined_tmp):
    """Check incomplete or tampered temporal artifact is rejected."""
    temporal_dir = _copy_artifact(TEMPORAL_DIR, confined_tmp / "tampered-temporal")
    payload_path = temporal_dir / "verified_observations.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    payload[0]["storm_id"] = "TEST_ONLY_TAMPER"
    payload_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BridgeError, match="incomplete or invalid"):
        build_preprocessing_bridge(
            temporal_dir,
            SPLITS_DIR,
            scenario=SCENARIO,
            fold="2025",
            run_id="fixed-run",
        )

    incomplete = confined_tmp / "incomplete-temporal"
    incomplete.mkdir()
    shutil.copy(TEMPORAL_DIR / "verified_observations.json", incomplete)
    with pytest.raises(BridgeError, match="incomplete or invalid"):
        build_preprocessing_bridge(
            incomplete,
            SPLITS_DIR,
            scenario=SCENARIO,
            fold="2025",
            run_id="fixed-run",
        )


def test_feature_input_loader_requires_explicit_real_rows_and_scalar_values(confined_tmp):
    """Check feature input loader requires explicit real rows and scalar values."""
    feature_path = confined_tmp / "features.json"
    feature_path.write_text(
        json.dumps(
            {
                "schema": "aifs_tcint.real_numeric_feature_rows.v1",
                "source": "real-feature-table",
                "synthetic": False,
                "feature_names": ["feature_a"],
                "rows": [],
            }
        ),
        encoding="utf-8",
    )
    loaded = load_feature_input(feature_path)
    assert loaded.source == "real-feature-table"
    assert loaded.rows == ()

    payload = json.loads(feature_path.read_text(encoding="utf-8"))
    payload["synthetic"] = True
    feature_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BridgeError, match="synthetic=false"):
        load_feature_input(feature_path)

    payload["synthetic"] = False
    payload["feature_names"] = ["target_wind_kt"]
    payload["rows"] = [{"features": {"target_wind_kt": 1.0}}]
    feature_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BridgeError, match="target/best-track"):
        load_feature_input(feature_path)

    payload["feature_names"] = ["feature_a"]
    payload["rows"] = []
    payload["ignored_metadata"] = {"targetWind": 1.0}
    feature_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(BridgeError, match="top-level fields"):
        load_feature_input(feature_path)


@requires_splits
def test_incomplete_split_artifact_and_outside_path_are_rejected(confined_tmp, tmp_path):
    """Check incomplete split artifact and outside path are rejected."""
    split_dir = _copy_artifact(SPLITS_DIR, confined_tmp / "incomplete-splits")
    (split_dir / "audit.txt").unlink()
    with pytest.raises(BridgeError, match="completion marker"):
        load_completed_splits(split_dir)
    with pytest.raises(PathConfinementError):
        load_completed_splits(tmp_path)


@requires_splits
def test_split_completion_marker_is_bound_to_the_split_tables(confined_tmp):
    """Check split completion marker is bound to the split tables."""
    split_dir = _copy_artifact(SPLITS_DIR, confined_tmp / "tampered-split-audit")
    audit_path = split_dir / "audit.txt"
    audit = audit_path.read_text(encoding="utf-8").replace("count=659", "count=658")
    audit_path.write_text(audit, encoding="utf-8")
    with pytest.raises(BridgeError, match="fold/role counts"):
        load_completed_splits(split_dir)


@requires_splits
def test_bridge_loader_rechecks_upstream_fingerprints(confined_tmp):
    """Check bridge loader rechecks upstream fingerprints."""
    split_dir = _copy_artifact(SPLITS_DIR, confined_tmp / "upstream-splits")
    temporal_dir = _copy_artifact(TEMPORAL_DIR, confined_tmp / "upstream-temporal")
    result = build_preprocessing_bridge(
        temporal_dir,
        split_dir,
        scenario=SCENARIO,
        fold="2025",
        run_id="fixed-run",
    )
    paths = write_preprocessing_bridge(result, confined_tmp / "bridge-with-upstream")
    audit_path = split_dir / "audit.txt"
    audit_path.write_text(
        audit_path.read_text(encoding="utf-8").replace("count=659", "count=658"),
        encoding="utf-8",
    )
    with pytest.raises(BridgeError, match="upstream artifact"):
        load_preprocessing_bridge(paths["audit"].parent)


@requires_splits
def test_bridge_loader_rejects_fabricated_payload_even_with_new_hash(confined_tmp):
    """Check bridge loader rejects fabricated payload even with new hash."""
    result = build_preprocessing_bridge(
        TEMPORAL_DIR,
        SPLITS_DIR,
        scenario=SCENARIO,
        fold="2025",
        run_id="fixed-run",
    )
    paths = write_preprocessing_bridge(result, confined_tmp / "fabricated-bridge")
    observations_path = paths["observations"]
    observations_path.write_text(
        json.dumps([{"observation_id": "fabricated"}]), encoding="utf-8"
    )
    marker_path = paths["audit"]
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker["totals"]["resolved_observations"] = 1
    payload = observations_path.read_bytes()
    marker["artifact_contract"]["files"]["observations.json"] = {
        "bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    marker_path.write_text(json.dumps(marker), encoding="utf-8")
    with pytest.raises(BridgeError, match="current upstream"):
        load_preprocessing_bridge(paths["audit"].parent)


@requires_splits
def test_normalized_bridge_artifact_reloads_with_fit_identity(confined_tmp):
    """Check normalized bridge artifact reloads with fit identity."""
    metadata_only = build_preprocessing_bridge(
        TEMPORAL_DIR,
        SPLITS_DIR,
        scenario=SCENARIO,
        fold="2025",
        run_id="fixed-run",
    )
    result = build_preprocessing_bridge(
        TEMPORAL_DIR,
        SPLITS_DIR,
        scenario=SCENARIO,
        fold="2025",
        feature_input=_feature_input(metadata_only),
        run_id="fixed-run",
    )
    paths = write_preprocessing_bridge(result, confined_tmp / "normalized-bridge")
    loaded = load_preprocessing_bridge(paths["audit"].parent)
    assert loaded["preprocessor"]["normalization_computed"] is True
    assert loaded["preprocessor"]["standardizer"]["fit_rows"] == 1


@requires_splits
def test_feature_rows_carry_scenario_provenance_and_reject_missing_fields():
    """Check feature rows carry scenario provenance and reject missing fields."""
    metadata_only = build_preprocessing_bridge(
        TEMPORAL_DIR,
        SPLITS_DIR,
        scenario=SCENARIO,
        fold="2025",
        run_id="fixed-run",
    )
    row = dict(_feature_input(metadata_only).rows[0])
    row.pop("scenario_rule")
    with pytest.raises(BridgeError, match="metadata schema"):
        build_preprocessing_bridge(
            TEMPORAL_DIR,
            SPLITS_DIR,
            scenario=SCENARIO,
            fold="2025",
            feature_input=NumericFeatureInput(
                source="bounded-real-numeric-test-table",
                feature_names=("feature_a", "feature_b"),
                rows=(row,),
            ),
            run_id="fixed-run",
        )

    forged = dict(_feature_input(metadata_only).rows[0])
    forged["scenario_rule"] = "pseudo_operational_pmw_sar"
    forged["scenario_delay_hours"] = 3.0
    with pytest.raises(BridgeError, match="scenario provenance"):
        build_preprocessing_bridge(
            TEMPORAL_DIR,
            SPLITS_DIR,
            scenario=SCENARIO,
            fold="2025",
            feature_input=NumericFeatureInput(
                source="bounded-real-numeric-test-table",
                feature_names=("feature_a", "feature_b"),
                rows=(forged,),
            ),
            run_id="fixed-run",
        )


@requires_splits
def test_invalid_delay_and_modality_scenario_are_rejected():
    """Check invalid delay and modality scenario are rejected."""
    with pytest.raises(BridgeError, match="does not use delay_hours"):
        build_preprocessing_bridge(
            TEMPORAL_DIR,
            SPLITS_DIR,
            scenario=AvailabilityScenario(
                name="invalid-acquisition-delay",
                rule="acquisition_time",
                delay_hours=3.0,
            ),
            fold="2025",
            run_id="fixed-run",
        )
    with pytest.raises(BridgeError, match="scenario cannot resolve"):
        build_preprocessing_bridge(
            TEMPORAL_DIR,
            SPLITS_DIR,
            scenario=AvailabilityScenario(name="geo-only", rule="pseudo_operational_geo"),
            fold="2025",
            run_id="fixed-run",
        )


@requires_splits
def test_writer_refuses_partial_or_symlink_destinations(confined_tmp):
    """Check writer refuses partial or symlink destinations."""
    result = build_preprocessing_bridge(
        TEMPORAL_DIR,
        SPLITS_DIR,
        scenario=SCENARIO,
        fold="2025",
        run_id="fixed-run",
    )
    partial = confined_tmp / "partial-bridge"
    partial.mkdir()
    (partial / "observations.json").write_text("partial", encoding="utf-8")
    with pytest.raises(BridgeError, match="existing bridge files"):
        write_preprocessing_bridge(result, partial)

    link = confined_tmp / "split-link"
    link.symlink_to(SPLITS_DIR, target_is_directory=True)
    with pytest.raises(BridgeError, match="must not be a symlink"):
        load_completed_splits(link)


@requires_splits
def test_bridge_artifact_is_confined_deterministic_and_tamper_checked(confined_tmp, tmp_path):
    """Check bridge artifact is confined deterministic and tamper checked."""
    result_a = build_preprocessing_bridge(
        TEMPORAL_DIR,
        SPLITS_DIR,
        scenario=SCENARIO,
        fold="2025",
        run_id="fixed-run",
    )
    result_b = build_preprocessing_bridge(
        TEMPORAL_DIR,
        SPLITS_DIR,
        scenario=SCENARIO,
        fold="2025",
        run_id="fixed-run",
    )
    assert result_a.observations == result_b.observations
    assert result_a.audit == result_b.audit
    assert result_a.audit_text == result_b.audit_text

    paths = write_preprocessing_bridge(result_a, confined_tmp / "bridge")
    loaded = load_preprocessing_bridge(paths["audit"].parent)
    assert len(loaded["observations"]) == 6
    assert loaded["audit_text"].endswith("AUDIT_COMPLETE\n")
    assert not list(paths["audit"].parent.glob("*.tmp"))
    with pytest.raises(PathConfinementError):
        write_preprocessing_bridge(result_a, tmp_path / "outside")

    observations = json.loads(paths["observations"].read_text(encoding="utf-8"))
    observations[0]["available_at"] = "2099-01-01T00:00:00+00:00"
    paths["observations"].write_text(json.dumps(observations), encoding="utf-8")
    with pytest.raises(BridgeError, match="integrity check failed"):
        load_preprocessing_bridge(paths["audit"].parent)
