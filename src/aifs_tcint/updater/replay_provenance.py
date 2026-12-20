"""Per-forecast provenance for the matched 2023 updater replay."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from ..data.preprocessing import PreprocessingError
from ..paths import confine

REPLAY_PROVENANCE_SCHEMA = "aifs_tcint.updater_replay_provenance_2023.v1"
PROVENANCE_COLUMNS = (
    "snapshot_id",
    "sample_id",
    "outer_fold",
    "event_ids_json",
    "event_set_sha256",
    "episode_audit_sha256",
    "fix_model_sha256",
    "full_model_sha256",
    "normalization_sha256",
    "fix_inference_config_sha256",
    "full_inference_config_sha256",
)


def _sha256(path: Path) -> str:
    """Compute the SHA-256 digest used to identify the input artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_sha256(payload: Any) -> str:
    """Compute the digest of the canonical provenance representation."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def build_replay_provenance(
    *,
    episode_dir: str | Path,
    replay_dir: str | Path,
    fix_model_dir: str | Path,
    full_model_dir: str | Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join each saved prediction to its exact event set and frozen inference inputs."""
    episode_root = confine(episode_dir, must_exist=True)
    replay_root = confine(replay_dir, must_exist=True)
    fix_root = confine(fix_model_dir, must_exist=True)
    full_root = confine(full_model_dir, must_exist=True)

    episode_audit_path = episode_root / "audit.json"
    replay_audit_path = replay_root / "audit.json"
    replay_audit = json.loads(replay_audit_path.read_text())
    episode_audit_sha256 = _sha256(episode_audit_path)
    if replay_audit.get("sources", {}).get("episode_audit_sha256") != episode_audit_sha256:
        raise PreprocessingError("replay and episode provenance disagree")
    replay_sources = replay_audit.get("sources", {})
    sources_match = (
        replay_audit.get("predictions_sha256") == _sha256(replay_root / "predictions.csv")
        and replay_sources.get("fix_model_audit_sha256") == _sha256(fix_root / "audit.json")
        and replay_sources.get("full_model_audit_sha256") == _sha256(full_root / "audit.json")
    )
    if not sources_match:
        raise PreprocessingError("replay source artifacts do not match the requested inputs")

    snapshots: dict[str, dict[str, Any]] = {}
    with (episode_root / "snapshots.jsonl").open() as stream:
        for line in stream:
            snapshot = json.loads(line)
            snapshots[snapshot["snapshot_id"]] = snapshot
    events = json.loads((episode_root / "events.json").read_text())

    fold_inputs: dict[int, dict[str, str]] = {}
    for fold in range(5):
        fix_audit_path = fix_root / f"fold-{fold}" / "audit.json"
        full_audit_path = full_root / f"fold-{fold}" / "audit.json"
        fix_audit = json.loads(fix_audit_path.read_text())
        full_audit = json.loads(full_audit_path.read_text())
        if fix_audit["normalization_sha256"] != full_audit["normalization_sha256"]:
            raise PreprocessingError(f"fold {fold} normalization artifacts disagree")
        calibration = replay_audit["calibrations"][str(fold)]
        if (
            fix_audit.get("episode_audit_sha256") != episode_audit_sha256
            or full_audit.get("episode_audit_sha256") != episode_audit_sha256
            or calibration.get("fix_model_sha256") != fix_audit.get("model_sha256")
            or calibration.get("full_model_sha256") != full_audit.get("model_sha256")
        ):
            raise PreprocessingError(f"fold {fold} replay/model provenance disagrees")
        fix_config = {
            "fold_audit_sha256": _sha256(fix_audit_path),
            "model_sha256": fix_audit["model_sha256"],
            "normalization_sha256": fix_audit["normalization_sha256"],
            "calibration": calibration["fix_only"],
            "validation_fold": calibration["validation_fold"],
        }
        full_config = {
            "fold_audit_sha256": _sha256(full_audit_path),
            "model_sha256": full_audit["model_sha256"],
            "normalization_sha256": full_audit["normalization_sha256"],
            "calibration": calibration["full"],
            "validation_fold": calibration["validation_fold"],
        }
        fold_inputs[fold] = {
            "fix_model_sha256": fix_audit["model_sha256"],
            "full_model_sha256": full_audit["model_sha256"],
            "normalization_sha256": fix_audit["normalization_sha256"],
            "fix_inference_config_sha256": _canonical_sha256(fix_config),
            "full_inference_config_sha256": _canonical_sha256(full_config),
        }

    rows: list[dict[str, Any]] = []
    identities: set[tuple[str, str, int]] = set()
    counts_match = True
    with (replay_root / "predictions.csv").open(newline="") as stream:
        for prediction in csv.DictReader(stream):
            snapshot = snapshots.get(prediction["snapshot_id"])
            if snapshot is None:
                raise PreprocessingError(f"unknown snapshot {prediction['snapshot_id']}")
            event_ids = snapshot["event_ids"]
            modality_counts = Counter(events[event_id]["modality"] for event_id in event_ids)
            counts_match &= all(
                modality_counts[modality] == int(prediction[f"{modality}_event_count"])
                for modality in ("fix", "geo", "pmw", "sar")
            )
            fold = int(prediction["outer_fold"])
            identity = (prediction["snapshot_id"], prediction["sample_id"], fold)
            identities.add(identity)
            event_ids_json = json.dumps(event_ids, separators=(",", ":"))
            rows.append(
                {
                    "snapshot_id": identity[0],
                    "sample_id": identity[1],
                    "outer_fold": fold,
                    "event_ids_json": event_ids_json,
                    "event_set_sha256": hashlib.sha256(event_ids_json.encode()).hexdigest(),
                    "episode_audit_sha256": episode_audit_sha256,
                    **fold_inputs[fold],
                }
            )

    prediction_rows = int(replay_audit["rows"])
    audit = {
        "schema": REPLAY_PROVENANCE_SCHEMA,
        "rows": len(rows),
        "sources": {
            "episode_audit_sha256": episode_audit_sha256,
            "replay_audit_sha256": _sha256(replay_audit_path),
            "predictions_sha256": _sha256(replay_root / "predictions.csv"),
            "fix_model_audit_sha256": _sha256(fix_root / "audit.json"),
            "full_model_audit_sha256": _sha256(full_root / "audit.json"),
        },
        "invariants": {
            "one_provenance_row_per_prediction": len(rows) == prediction_rows,
            "unique_prediction_identity": len(identities) == len(rows),
            "event_counts_match_replay": counts_match,
            "all_five_outer_folds_present": {row["outer_fold"] for row in rows}
            == set(range(5)),
        },
    }
    if not all(audit["invariants"].values()):
        raise PreprocessingError("replay provenance invariants failed")
    return rows, audit


def write_replay_provenance(
    rows: list[dict[str, Any]], audit: dict[str, Any], output_dir: str | Path
) -> dict[str, Path]:
    """Publish a new immutable replay-provenance sidecar."""
    destination = confine(output_dir)
    if destination.exists() or destination.is_symlink():
        raise PreprocessingError(f"refusing to overwrite replay provenance {destination}")
    destination.mkdir(parents=True)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=PROVENANCE_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    provenance_path = destination / "provenance.csv"
    temporary = provenance_path.with_name(provenance_path.name + ".tmp")
    temporary.write_text(stream.getvalue())
    os.replace(temporary, provenance_path)
    final_audit = dict(audit)
    final_audit["provenance_sha256"] = _sha256(provenance_path)
    audit_path = destination / "audit.json"
    temporary_audit = audit_path.with_name(audit_path.name + ".tmp")
    temporary_audit.write_text(json.dumps(final_audit, indent=2, sort_keys=True) + "\n")
    os.replace(temporary_audit, audit_path)
    return {"provenance": provenance_path, "audit": audit_path}


__all__ = [
    "PROVENANCE_COLUMNS",
    "REPLAY_PROVENANCE_SCHEMA",
    "build_replay_provenance",
    "write_replay_provenance",
]
