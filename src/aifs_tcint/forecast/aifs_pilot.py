"""Fail-closed preparation and execution for the one-initialization AIFS pilot.

This module only connects the official AIFS checkpoint to Anemoi's documented CDS
input route. It never derives a storm center, target, or anchor context. A forecast
output remains a raw hindcast until an independently pinned AIFS-only tracker has
produced and verified a track.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

import yaml

from ..paths import PathConfinementError, confine, workspace_root

OFFICIAL_CHECKPOINT_URI = (
    "https://huggingface.co/ecmwf/aifs-single-1.0/resolve/"
    "a74bed41f6cfa4605c54ed53ea6893c15baf3120/"
    "aifs-single-mse-1.0.ckpt?download=true"
)
OFFICIAL_CHECKPOINT_REVISION = "a74bed41f6cfa4605c54ed53ea6893c15baf3120"
OFFICIAL_CHECKPOINT_BYTES = 994084883
OFFICIAL_CHECKPOINT_SHA256 = "1fed399c097c0127d5bbe074f4f8bbc123759736145d990699c215ff07543ccd"
SELECTION_EVIDENCE_URI = "outputs/operational-fixes/nhc-index-v2/fixes.json"
SELECTION_EVIDENCE_SHA256 = "e8c0d66d4aa07ea4767656268ae6655c9c6009d40a5b9c551495dcd44d3ed42a"
PILOT_PRODUCT = "aifs_tcint.aifs_single_pilot_preflight"
PILOT_SCHEMA = "aifs_tcint.aifs_single_pilot_preflight.v1"
_EXPECTED_DATASETS = {
    "levtype": {
        "pl": "reanalysis-era5-pressure-levels",
        "sfc": "reanalysis-era5-single-levels",
    }
}
_EXPECTED_OUTPUT_VARIABLES = ("msl", "u_850", "v_850", "z_850")
_TRACKER_COMMANDS = ("DetectNodes", "StitchNodes")
_FORBIDDEN_TOKENS = (
    "best_track",
    "besttrack",
    "ibtrac",
    "target",
    "storm_id",
    "storm_center",
)


class AIFSPilotError(ValueError):
    """Raised when the pilot cannot run without weakening its evidence boundary."""


@dataclass(frozen=True)
class AIFSPilotPreparation:
    """Verified inputs and outputs for one AIFS-Single pilot."""

    config_path: Path
    checkpoint_path: Path
    output_path: Path
    initialization_time: datetime
    lead_time_hours: int
    checkpoint_bytes: int
    checkpoint_sha256: str
    config_sha256: str
    selection_evidence_sha256: str

    def command(self, executable: str) -> tuple[str, ...]:
        """Return the exact Anemoi command after executable validation."""
        return (executable, "run", str(self.config_path))


def _regular_file(path: str | Path, *, must_exist: bool, label: str) -> Path:
    """Resolve a file and reject inputs that violate the workspace contract."""
    raw = Path(path)
    if raw.is_symlink():
        raise AIFSPilotError(f"{label} must not be a symlink")
    try:
        resolved = confine(raw, must_exist=must_exist)
    except (FileNotFoundError, OSError, PathConfinementError, ValueError) as exc:
        raise AIFSPilotError(f"{label} is not confined or unavailable") from exc
    if resolved.is_symlink() or (must_exist and not resolved.is_file()):
        raise AIFSPilotError(f"{label} must be a regular file")
    return resolved


def _sha256_file(path: Path) -> str:
    """Compute a file digest without changing its contents."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _reject_forbidden_values(value: object) -> None:
    """Reject forbidden values."""
    if isinstance(value, dict):
        for key, nested in value.items():
            lowered = str(key).lower()
            if any(token in lowered for token in _FORBIDDEN_TOKENS):
                raise AIFSPilotError(f"pilot config contains forbidden field: {key!r}")
            _reject_forbidden_values(nested)
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _reject_forbidden_values(nested)
    elif isinstance(value, str):
        lowered = value.lower()
        if any(token in lowered for token in _FORBIDDEN_TOKENS):
            raise AIFSPilotError("pilot config contains a forbidden causal field")


def _parse_initialization_time(value: object) -> datetime:
    """Parse initialization time."""
    if not isinstance(value, str):
        raise AIFSPilotError("pilot date must be an ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        raise AIFSPilotError("pilot date is not ISO-8601") from exc
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _load_config(path: str | Path) -> tuple[Path, dict[str, Any]]:
    """Load config."""
    config_path = _regular_file(path, must_exist=True, label="pilot config")
    try:
        payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise AIFSPilotError(f"could not read pilot config: {exc}") from exc
    if not isinstance(payload, dict):
        raise AIFSPilotError("pilot config must be a YAML object")
    _reject_forbidden_values(payload)
    return config_path, payload


def _verify_checkpoint(path: Path) -> tuple[int, str]:
    """Verify checkpoint."""
    if path.stat().st_size != OFFICIAL_CHECKPOINT_BYTES:
        raise AIFSPilotError("checkpoint size does not match the pinned official file")
    actual_sha256 = _sha256_file(path)
    if actual_sha256 != OFFICIAL_CHECKPOINT_SHA256:
        raise AIFSPilotError("checkpoint SHA-256 does not match the pinned official file")
    return OFFICIAL_CHECKPOINT_BYTES, actual_sha256


def prepare_aifs_pilot(config_path: str | Path) -> AIFSPilotPreparation:
    """Validate the pinned config, checkpoint, ERA5 route, and output path."""
    config_path, payload = _load_config(config_path)
    allowed = {"checkpoint", "date", "lead_time", "device", "input", "output"}
    if set(payload) != allowed:
        raise AIFSPilotError(f"pilot config fields must be exactly {sorted(allowed)}")

    checkpoint_value = payload.get("checkpoint")
    if not isinstance(checkpoint_value, str):
        raise AIFSPilotError("pilot checkpoint must be a path string")
    checkpoint_path = _regular_file(
        checkpoint_value, must_exist=True, label="pilot checkpoint"
    )
    expected_checkpoint = workspace_root() / (
        "downloads/aifs-single-1.0/aifs-single-mse-1.0.ckpt"
    )
    if checkpoint_path != expected_checkpoint:
        raise AIFSPilotError("pilot checkpoint is not the pinned local official artifact")
    checkpoint_bytes, checkpoint_sha256 = _verify_checkpoint(checkpoint_path)

    initialization_time = _parse_initialization_time(payload.get("date"))
    if initialization_time.year != 2023:
        raise AIFSPilotError("the controlled pilot date must be in 2023")
    lead_time = payload.get("lead_time")
    if type(lead_time) is not int or lead_time != 24:
        raise AIFSPilotError("the controlled pilot lead_time must be exactly 24 hours")
    if payload.get("device") != "cuda":
        raise AIFSPilotError("the controlled pilot must request a CUDA device")

    input_config = payload.get("input")
    if not isinstance(input_config, dict) or set(input_config) != {"cds"}:
        raise AIFSPilotError("pilot input must use only the CDS source")
    cds_config = input_config["cds"]
    if (
        not isinstance(cds_config, dict)
        or cds_config.get("dataset") != _EXPECTED_DATASETS
        or cds_config.get("product_type") != "reanalysis"
        or set(cds_config) != {"dataset", "product_type"}
    ):
        raise AIFSPilotError("pilot CDS input is not the declared ERA5 reanalysis route")

    output_config = payload.get("output")
    if (
        not isinstance(output_config, dict)
        or set(output_config) != {"netcdf"}
        or not isinstance(output_config["netcdf"], dict)
    ):
        raise AIFSPilotError("pilot output must be a NetCDF output")
    netcdf = output_config["netcdf"]
    if set(netcdf) != {"path", "output_frequency", "write_initial_state"}:
        raise AIFSPilotError("pilot NetCDF output fields are incomplete or unexpected")
    if netcdf.get("output_frequency") not in {6, "6h"}:
        raise AIFSPilotError("pilot output frequency must be 6 hours")
    if netcdf.get("write_initial_state") is not True:
        raise AIFSPilotError("pilot output must include the initial state")
    output_value = netcdf.get("path")
    if not isinstance(output_value, str):
        raise AIFSPilotError("pilot output path must be a string")
    output_path = confine(output_value, must_exist=False)
    if output_path.exists() or output_path.is_symlink():
        raise AIFSPilotError("pilot output already exists; refusing to overwrite it")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    evidence_path = _regular_file(
        SELECTION_EVIDENCE_URI, must_exist=True, label="selection evidence"
    )
    evidence_sha256 = _sha256_file(evidence_path)
    if evidence_sha256 != SELECTION_EVIDENCE_SHA256:
        raise AIFSPilotError("initialization-date selection evidence has changed")
    return AIFSPilotPreparation(
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        output_path=output_path,
        initialization_time=initialization_time,
        lead_time_hours=lead_time,
        checkpoint_bytes=checkpoint_bytes,
        checkpoint_sha256=checkpoint_sha256,
        config_sha256=_sha256_file(config_path),
        selection_evidence_sha256=evidence_sha256,
    )


def _anemoi_executable() -> str:
    """Locate the Anemoi inference executable."""
    executable = shutil.which("anemoi-inference")
    if executable is None:
        raise AIFSPilotError("anemoi-inference is not installed in the workspace runtime")
    resolved = Path(executable).resolve()
    try:
        resolved.relative_to(workspace_root())
    except ValueError as exc:
        raise AIFSPilotError("anemoi-inference executable is outside the workspace") from exc
    return str(resolved)


def _cds_environment() -> dict[str, str]:
    """Load CDS credentials into a child environment without logging their values."""
    environment = os.environ.copy()
    configured_url = environment.get("CDSAPI_URL")
    configured_key = environment.get("CDSAPI_KEY")
    if not configured_url or not configured_key:
        credential_path = _regular_file(
            ".cdsapi", must_exist=True, label="CDS credential file"
        )
        if credential_path.stat().st_mode & 0o077:
            raise AIFSPilotError("CDS credential file must not be group/world readable")
        try:
            lines = credential_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            raise AIFSPilotError("could not read CDS credential file") from exc
        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith(("CDSAPI_URL=", "CDSAPI_KEY=")):
                name, _, value = stripped.partition("=")
            elif stripped.startswith(("url:", "key:")):
                name, _, value = stripped.partition(":")
                name = {"url": "CDSAPI_URL", "key": "CDSAPI_KEY"}[name.strip()]
            else:
                raise AIFSPilotError("CDS credential file has an unsupported entry")
            if not value.strip():
                raise AIFSPilotError("CDS credential file has an empty entry")
            environment[name] = value.strip()
        configured_url = environment.get("CDSAPI_URL")
        configured_key = environment.get("CDSAPI_KEY")
    if not configured_url or not configured_key:
        raise AIFSPilotError("CDS URL and key are required for pilot execution")
    if configured_url.rstrip("/") != "https://cds.climate.copernicus.eu/api":
        raise AIFSPilotError("CDS endpoint is not the official CDS API")
    return environment


def write_pilot_preflight(preparation: AIFSPilotPreparation, destination: str | Path) -> Path:
    """Write an immutable, non-anchor preflight record for the verified pilot."""
    raw_destination = Path(destination)
    if raw_destination.is_symlink():
        raise AIFSPilotError("preflight destination must not be a symlink")
    destination_path = confine(raw_destination, must_exist=False)
    if destination_path.exists() and destination_path.is_dir():
        destination_path = destination_path / "preflight.json"
    elif destination_path.suffix != ".json":
        destination_path = destination_path / "preflight.json"
    destination_path = confine(destination_path, must_exist=False)
    if destination_path.exists() or destination_path.is_symlink():
        raise AIFSPilotError("refusing to overwrite pilot preflight")
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "product": PILOT_PRODUCT,
        "schema": PILOT_SCHEMA,
        "checkpoint": {
            "source_uri": OFFICIAL_CHECKPOINT_URI,
            "revision": OFFICIAL_CHECKPOINT_REVISION,
            "local_uri": preparation.checkpoint_path.relative_to(workspace_root()).as_posix(),
            "bytes": preparation.checkpoint_bytes,
            "sha256": preparation.checkpoint_sha256,
        },
        "initialization": {
            "time": preparation.initialization_time.isoformat(),
            "lead_time_hours": preparation.lead_time_hours,
            "selection_evidence_uri": SELECTION_EVIDENCE_URI,
            "selection_evidence_sha256": preparation.selection_evidence_sha256,
            "selection_evidence_role": (
                "date selection only; no center, target, or track value"
            ),
        },
        "input": {
            "source": "cds",
            "datasets": dict(_EXPECTED_DATASETS),
            "product_type": "reanalysis",
            "required_states": ["t-6h", "t0"],
            "data_boundary": "retrospective_era5_hindcast",
        },
        "output": {
            "local_uri": preparation.output_path.relative_to(workspace_root()).as_posix(),
            "config_sha256": preparation.config_sha256,
            "tracking_variables": list(_EXPECTED_OUTPUT_VARIABLES),
            "track_extraction": "pending; no anchor is publishable",
        },
        "causal_guards": {
            "operational_availability_claim": False,
            "best_track_used": False,
            "ibtracs_used": False,
            "target_fields_used": False,
        },
    }
    temporary_fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination_path.name}.", dir=destination_path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(temporary_fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination_path


def _forecast_evidence(path: Path) -> dict[str, object]:
    """Verify and fingerprint the real NetCDF output without reading field values."""
    try:
        from netCDF4 import Dataset

        with Dataset(path, "r") as dataset:
            variable_names = set(dataset.variables)
            missing = sorted(set(_EXPECTED_OUTPUT_VARIABLES) - variable_names)
            if missing:
                raise AIFSPilotError(
                    f"forecast is missing tracking variables: {', '.join(missing)}"
                )
            if "time" not in dataset.dimensions:
                raise AIFSPilotError("forecast is missing its time dimension")
            time_steps = len(dataset.dimensions["time"])
    except AIFSPilotError:
        raise
    except (ImportError, OSError, RuntimeError) as exc:
        raise AIFSPilotError("could not inspect the real forecast NetCDF") from exc
    return {
        "bytes": path.stat().st_size,
        "sha256": _sha256_file(path),
        "time_steps": time_steps,
        "variable_count": len(variable_names),
        "tracking_variables": list(_EXPECTED_OUTPUT_VARIABLES),
    }


def _runtime_provenance() -> dict[str, object]:
    """Identify the software and configuration used by the forecast process."""
    versions: dict[str, str | None] = {}
    for distribution in (
        "anemoi-inference",
        "anemoi-models",
        "anemoi-utils",
        "torch",
        "flash-attn",
    ):
        try:
            versions[distribution] = package_version(distribution)
        except PackageNotFoundError:
            versions[distribution] = None
    return {
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "packages": versions,
    }


def write_pilot_provenance(
    preparation: AIFSPilotPreparation,
    output_path: str | Path,
    destination: str | Path,
) -> Path:
    """Persist a hash-bound, non-anchor record for one real forecast output."""
    output = _regular_file(output_path, must_exist=True, label="pilot forecast")
    evidence = _forecast_evidence(output)
    raw_destination = Path(destination)
    if raw_destination.is_symlink():
        raise AIFSPilotError("provenance destination must not be a symlink")
    destination_path = confine(raw_destination, must_exist=False)
    if destination_path.exists() and destination_path.is_dir():
        destination_path = destination_path / "provenance.json"
    elif destination_path.suffix != ".json":
        destination_path = destination_path / "provenance.json"
    destination_path = confine(destination_path, must_exist=False)
    if destination_path.exists() or destination_path.is_symlink():
        raise AIFSPilotError("refusing to overwrite pilot provenance")
    tracker_commands = {command: shutil.which(command) for command in _TRACKER_COMMANDS}
    payload = {
        "product": "aifs_tcint.aifs_single_pilot_output",
        "schema": "aifs_tcint.aifs_single_pilot_output.v1",
        "checkpoint": {
            "source_uri": OFFICIAL_CHECKPOINT_URI,
            "revision": OFFICIAL_CHECKPOINT_REVISION,
            "local_uri": preparation.checkpoint_path.relative_to(workspace_root()).as_posix(),
            "bytes": preparation.checkpoint_bytes,
            "sha256": preparation.checkpoint_sha256,
        },
        "initialization": {
            "time": preparation.initialization_time.isoformat(),
            "lead_time_hours": preparation.lead_time_hours,
            "selection_evidence_uri": SELECTION_EVIDENCE_URI,
            "selection_evidence_sha256": preparation.selection_evidence_sha256,
            "selection_evidence_role": (
                "date selection only; no center, target, or track value"
            ),
        },
        "input": {
            "source": "cds",
            "datasets": dict(_EXPECTED_DATASETS),
            "product_type": "reanalysis",
            "required_states": ["t-6h", "t0"],
            "data_boundary": "retrospective_era5_hindcast",
        },
        "output": {
            "local_uri": output.relative_to(workspace_root()).as_posix(),
            "config_sha256": preparation.config_sha256,
            **evidence,
        },
        "runtime": _runtime_provenance(),
        "tracker": {
            "status": "blocked",
            "commands": tracker_commands,
            "reason": "no pinned AIFS-only tracker executable is available",
        },
        "anchor": {
            "publishable": False,
            "reason": "AIFS-only track extraction and tracker provenance are pending",
        },
        "causal_guards": {
            "operational_availability_claim": False,
            "best_track_used": False,
            "ibtracs_used": False,
            "target_fields_used": False,
        },
    }
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination_path.name}.", dir=destination_path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(temporary_fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, destination_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination_path


def execute_aifs_pilot(config_path: str | Path) -> Path:
    """Run Anemoi only after all local pilot checks pass and return raw output."""
    preparation = prepare_aifs_pilot(config_path)
    executable = _anemoi_executable()
    completed = subprocess.run(
        preparation.command(executable),
        cwd=workspace_root(),
        env=_cds_environment(),
        check=False,
    )
    if completed.returncode != 0:
        raise AIFSPilotError(f"anemoi-inference failed with exit code {completed.returncode}")
    if not preparation.output_path.is_file() or preparation.output_path.is_symlink():
        raise AIFSPilotError("Anemoi completed without a regular forecast output")
    return preparation.output_path


__all__ = [
    "AIFSPilotError",
    "AIFSPilotPreparation",
    "OFFICIAL_CHECKPOINT_BYTES",
    "OFFICIAL_CHECKPOINT_REVISION",
    "OFFICIAL_CHECKPOINT_SHA256",
    "OFFICIAL_CHECKPOINT_URI",
    "PILOT_PRODUCT",
    "PILOT_SCHEMA",
    "execute_aifs_pilot",
    "prepare_aifs_pilot",
    "write_pilot_provenance",
    "write_pilot_preflight",
]
