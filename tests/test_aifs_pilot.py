"""Adversarial tests for the bounded one-initialization AIFS pilot surface."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from aifs_tcint.forecast.aifs_pilot import (
    AIFSPilotError,
    AIFSPilotPreparation,
    write_pilot_preflight,
    write_pilot_provenance,
)


def _config_payload(checkpoint: str) -> dict:
    """Prepare the config payload fixture."""
    return {
        "checkpoint": checkpoint,
        "date": "2023-01-16T12:00",
        "lead_time": 24,
        "device": "cuda",
        "input": {
            "cds": {
                "dataset": {
                    "levtype": {
                        "pl": "reanalysis-era5-pressure-levels",
                        "sfc": "reanalysis-era5-single-levels",
                    }
                },
                "product_type": "reanalysis",
            }
        },
        "output": {
            "netcdf": {
                "path": "outputs/aifs-pilots/test/aifs_forecast.nc",
                "output_frequency": "6h",
                "write_initial_state": True,
            }
        },
    }


def test_pilot_rejects_target_fields_before_accessing_checkpoint(confined_tmp):
    """Check pilot rejects target fields before accessing checkpoint."""
    import yaml

    config = _config_payload("/tmp/not-a-checkpoint.ckpt")
    config["target_fields_used"] = False
    path = confined_tmp / "forged.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    from aifs_tcint.forecast.aifs_pilot import prepare_aifs_pilot

    with pytest.raises(AIFSPilotError, match="forbidden field"):
        prepare_aifs_pilot(path)


def test_pilot_rejects_checkpoint_outside_workspace(confined_tmp):
    """Check pilot rejects checkpoint outside workspace."""
    import yaml

    path = confined_tmp / "outside.yaml"
    path.write_text(
        yaml.safe_dump(_config_payload("/tmp/not-a-checkpoint.ckpt")), encoding="utf-8"
    )

    from aifs_tcint.forecast.aifs_pilot import prepare_aifs_pilot

    with pytest.raises(AIFSPilotError, match="checkpoint is not confined"):
        prepare_aifs_pilot(path)


def test_preflight_is_immutable_and_not_an_anchor(confined_tmp):
    """Check preflight is immutable and not an anchor."""
    preparation = AIFSPilotPreparation(
        config_path=confined_tmp / "config.yaml",
        checkpoint_path=confined_tmp / "checkpoint.ckpt",
        output_path=confined_tmp / "forecast.nc",
        initialization_time=datetime(2023, 1, 16, 12, tzinfo=UTC),
        lead_time_hours=24,
        checkpoint_bytes=994084883,
        checkpoint_sha256="1fed399c097c0127d5bbe074f4f8bbc123759736145d990699c215ff07543ccd",
        config_sha256="a" * 64,
        selection_evidence_sha256="b" * 64,
    )
    artifact = write_pilot_preflight(preparation, confined_tmp / "preflight")
    payload = artifact.read_text(encoding="utf-8")
    assert "track_extraction" in payload
    assert "no anchor is publishable" in payload

    with pytest.raises(AIFSPilotError, match="overwrite"):
        write_pilot_preflight(preparation, artifact)


def test_pilot_rejects_symlinked_preflight_destination(confined_tmp):
    """Check pilot rejects symlinked preflight destination."""
    preparation = AIFSPilotPreparation(
        config_path=confined_tmp / "config.yaml",
        checkpoint_path=confined_tmp / "checkpoint.ckpt",
        output_path=confined_tmp / "forecast.nc",
        initialization_time=datetime(2023, 1, 16, 12, tzinfo=UTC),
        lead_time_hours=24,
        checkpoint_bytes=1,
        checkpoint_sha256="a" * 64,
        config_sha256="b" * 64,
        selection_evidence_sha256="c" * 64,
    )
    target = confined_tmp / "preflight.json"
    link_target = confined_tmp / "link.json"
    link_target.symlink_to(target)

    with pytest.raises(AIFSPilotError, match="symlink"):
        write_pilot_preflight(preparation, link_target)


def test_pilot_provenance_hashes_forecast_and_keeps_anchor_blocked(confined_tmp):
    """Check pilot provenance hashes forecast and keeps anchor blocked."""
    from netCDF4 import Dataset

    output = confined_tmp / "forecast.nc"
    with Dataset(output, "w") as dataset:
        dataset.createDimension("time", 2)
        dataset.createDimension("values", 1)
        for name in ("msl", "u_850", "v_850", "z_850"):
            dataset.createVariable(name, "f4", ("time", "values"))
        dataset.createVariable("time", "i8", ("time",))
    preparation = AIFSPilotPreparation(
        config_path=confined_tmp / "config.yaml",
        checkpoint_path=confined_tmp / "checkpoint.ckpt",
        output_path=output,
        initialization_time=datetime(2023, 1, 16, 12, tzinfo=UTC),
        lead_time_hours=24,
        checkpoint_bytes=1,
        checkpoint_sha256="a" * 64,
        config_sha256="b" * 64,
        selection_evidence_sha256="c" * 64,
    )

    artifact = write_pilot_provenance(preparation, output, confined_tmp / "provenance.json")
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert payload["output"]["time_steps"] == 2
    assert payload["output"]["tracking_variables"] == ["msl", "u_850", "v_850", "z_850"]
    assert len(payload["output"]["sha256"]) == 64
    assert payload["tracker"]["status"] == "blocked"
    assert payload["anchor"]["publishable"] is False
