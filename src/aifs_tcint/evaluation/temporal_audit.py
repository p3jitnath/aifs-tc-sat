"""Bounded temporal provenance audit for explicitly selected raw products.

The provisional manifest parses filename times but does not establish that they are
acquisition times. This module joins a small, explicit sample to metadata read directly
from each NetCDF file and promotes a timestamp only when the product semantics provide
an independent check. It never reads or rewrites the completed full-tree inspection
artifact and never claims a causal storm center.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from ..observations.inspect_nc import InspectionError, infer_modality, inspect_file
from ..observations.manifest import ExclusionRecord, parse_product_file
from ..paths import PathConfinementError, confine, workspace_root
from ..schema import Modality, ObservationRecord

TEMPORAL_AUDIT_PRODUCT = "temporal_provenance_audit"
TEMPORAL_STATUSES = frozenset({"exact", "bounded", "inconsistent", "missing", "unverifiable"})
_DERIVED_SAR_PREFIX = "cyclobs/l2-sar-fix/"
_ARTIFACT_SCHEMA = "temporal_provenance_audit.v1"
_ARTIFACT_FILES = ("records.json", "verified_observations.json", "audit.txt")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GOES_GEO_SOURCES = frozenset({"GOES-East_ABI", "GOES-West_ABI"})


class TemporalAuditError(ValueError):
    """Raised when a temporal-audit input or evidence contract is invalid."""


@dataclass(frozen=True)
class TemporalSample:
    """One explicitly selected raw product in a bounded audit sample."""

    uri: str
    modality: Modality
    label: str

    def __post_init__(self) -> None:
        """Validate the bounded temporal sample after initialization."""
        if not self.uri or Path(self.uri).is_absolute() or "\\" in self.uri:
            raise TemporalAuditError("sample uri must be a non-empty relative POSIX path")
        if not self.label:
            raise TemporalAuditError("sample label must be non-empty")
        if not isinstance(self.modality, Modality):
            object.__setattr__(self, "modality", Modality(self.modality))
        if self.modality is Modality.FIX:
            raise TemporalAuditError("temporal sample modalities must be GEO, PMW, or SAR")

    def to_dict(self) -> dict[str, str]:
        """Serialize the temporal sample."""
        return {"label": self.label, "modality": self.modality.value, "uri": self.uri}


@dataclass(frozen=True)
class TemporalDecision:
    """Evidence decision for one parsed filename and one NetCDF inspection."""

    acquisition_status: str
    acquisition_start: datetime | None
    acquisition_end: datetime | None
    creation_status: str
    product_created: datetime | None
    evidence: dict[str, Any]
    reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate temporal evidence bounds after initialization."""
        if self.acquisition_status not in TEMPORAL_STATUSES:
            raise TemporalAuditError(f"unknown acquisition status {self.acquisition_status!r}")
        if self.creation_status not in TEMPORAL_STATUSES:
            raise TemporalAuditError(f"unknown creation status {self.creation_status!r}")
        if (self.acquisition_start is None) != (self.acquisition_end is None):
            raise TemporalAuditError("acquisition bounds must be both present or both absent")
        if (
            self.acquisition_start is not None
            and self.acquisition_end is not None
            and self.acquisition_end < self.acquisition_start
        ):
            raise TemporalAuditError("acquisition_end precedes acquisition_start")


@dataclass(frozen=True)
class TemporalAuditRecord:
    """Audited sample row, including either a verified record or an exclusion."""

    sample: TemporalSample
    product: str
    acquisition_status: str
    creation_status: str
    acquisition_start: datetime | None
    acquisition_end: datetime | None
    product_created: datetime | None
    acquisition_time_verified: bool
    exclusion_reasons: tuple[str, ...]
    evidence: dict[str, Any]
    verified_observation: ObservationRecord | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the audited sample record."""
        return {
            "sample": self.sample.to_dict(),
            "product": self.product,
            "acquisition_status": self.acquisition_status,
            "creation_status": self.creation_status,
            "acquisition_start": _iso(self.acquisition_start),
            "acquisition_end": _iso(self.acquisition_end),
            "product_created": _iso(self.product_created),
            "acquisition_time_verified": self.acquisition_time_verified,
            "exclusion_reasons": list(self.exclusion_reasons),
            "evidence": self.evidence,
            "verified_observation": (
                self.verified_observation.to_dict()
                if self.verified_observation is not None
                else None
            ),
        }


@dataclass(frozen=True)
class TemporalAuditResult:
    """Deterministic temporal decisions and their machine/human audit renderings."""

    records: tuple[TemporalAuditRecord, ...]
    audit: dict[str, Any]
    audit_text: str

    @property
    def verified_observations(self) -> tuple[ObservationRecord, ...]:
        """Return only records safe to pass to ``resolve_availability``."""
        return tuple(
            record.verified_observation
            for record in self.records
            if record.verified_observation is not None
        )


def _audit_data_root(value: str) -> Path:
    """Resolve the standard data directory when an archived checkout has moved."""
    path = Path(value)
    if (
        path.is_absolute()
        and path.parts[-2:] == ("aifs-tcint", "data")
        and ".." not in path.parts
    ):
        path = Path("data")
    return confine(path, must_exist=True)


def load_verified_observations(path: str | Path) -> tuple[ObservationRecord, ...]:
    """Load only the completed audit's verified records for causal replay.

    The sibling ``audit.json`` is required as the completion marker. This loader is the
    narrow handoff into :func:`resolve_availability`/snapshot construction; it refuses
    rows whose audit flag, status, or availability field is inconsistent.
    """
    records_path = confine(path, must_exist=True)
    if records_path.name != "verified_observations.json":
        raise TemporalAuditError("verified record path must be verified_observations.json")
    artifact_dir = records_path.parent
    marker_path = artifact_dir / "audit.json"
    all_records_path = artifact_dir / "records.json"
    audit_text_path = artifact_dir / "audit.txt"
    try:
        marker_bytes = marker_path.read_bytes()
        payload_bytes = records_path.read_bytes()
        all_records_bytes = all_records_path.read_bytes()
        audit_text = audit_text_path.read_text(encoding="utf-8")
        marker = json.loads(marker_bytes)
        payload = json.loads(payload_bytes)
        all_records = json.loads(all_records_bytes)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TemporalAuditError(f"could not read completed temporal audit: {exc}") from exc
    if not isinstance(marker, dict):
        raise TemporalAuditError("temporal audit completion marker must be an object")
    if marker.get("product") != TEMPORAL_AUDIT_PRODUCT:
        raise TemporalAuditError("sibling audit.json is not a temporal provenance audit")
    if marker.get("all_invariants_hold") is not True:
        raise TemporalAuditError("temporal audit completion marker reports failed invariants")
    _validate_artifact_contract(
        marker,
        {
            "records.json": all_records_bytes,
            "verified_observations.json": payload_bytes,
            "audit.txt": audit_text.encode("utf-8"),
        },
    )
    if not audit_text.endswith("AUDIT_COMPLETE\n"):
        raise TemporalAuditError("temporal audit human audit is missing AUDIT_COMPLETE")
    if not isinstance(payload, list):
        raise TemporalAuditError("verified_observations.json must contain a JSON list")
    if not isinstance(all_records, list):
        raise TemporalAuditError("records.json must contain a JSON list")
    totals = marker.get("totals")
    if not isinstance(totals, dict):
        raise TemporalAuditError("temporal audit completion marker has no totals object")
    if totals.get("samples") != len(all_records):
        raise TemporalAuditError("records.json count does not match audit total samples")
    if totals.get("verified_observations") != len(payload):
        raise TemporalAuditError("verified record count does not match audit total")
    if totals.get("excluded_samples") != len(all_records) - len(payload):
        raise TemporalAuditError("excluded sample count does not match artifact rows")
    if not _no_leakage(payload):
        raise TemporalAuditError("verified observations contain forbidden leakage fields")
    if not _no_leakage(all_records):
        raise TemporalAuditError("temporal audit records contain forbidden leakage fields")

    data_root_value = marker.get("data_root")
    try:
        root = _audit_data_root(data_root_value)
    except (PathConfinementError, FileNotFoundError, TypeError) as exc:
        raise TemporalAuditError(
            "temporal audit data_root is invalid or outside workspace"
        ) from exc
    selection = marker.get("selection")
    if not isinstance(selection, dict) or selection.get("sample_count") != len(all_records):
        raise TemporalAuditError("temporal audit selection does not match records.json")
    selected_samples = selection.get("samples")
    if not isinstance(selected_samples, list):
        raise TemporalAuditError("temporal audit selection has no samples list")

    records: list[ObservationRecord] = []
    nested_verified: list[dict[str, Any]] = []
    sample_rows: list[dict[str, Any]] = []
    for row in all_records:
        if not isinstance(row, dict):
            raise TemporalAuditError("temporal audit records must be objects")
        sample = row.get("sample")
        if not isinstance(sample, dict):
            raise TemporalAuditError("temporal audit record has no sample object")
        uri = sample.get("uri")
        modality = sample.get("modality")
        if not isinstance(uri, str) or not isinstance(modality, str):
            raise TemporalAuditError("temporal audit sample has invalid uri or modality")
        try:
            _confine_data_path(root, uri, must_exist=False)
            sample_modality = Modality(modality)
        except (PathConfinementError, ValueError) as exc:
            raise TemporalAuditError("temporal audit sample escapes data_root") from exc
        if sample_modality is Modality.FIX:
            raise TemporalAuditError("temporal audit records cannot contain FIX samples")
        verified_flag = row.get("acquisition_time_verified") is True
        nested = row.get("verified_observation")
        if verified_flag:
            if not isinstance(nested, dict):
                raise TemporalAuditError("verified audit row has no nested observation")
            if nested.get("uri") != uri or nested.get("modality") != modality:
                raise TemporalAuditError("verified observation disagrees with sample identity")
            nested_verified.append(nested)
        elif nested is not None:
            raise TemporalAuditError("excluded audit row contains a verified observation")
        sample_rows.append(sample)

    if sample_rows != selected_samples:
        raise TemporalAuditError("temporal audit selection disagrees with records.json")
    if nested_verified != payload:
        raise TemporalAuditError("verified observations disagree with records.json")

    for row in payload:
        if not isinstance(row, dict):
            raise TemporalAuditError("verified observation rows must be objects")
        try:
            record = ObservationRecord.from_dict(row)
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise TemporalAuditError(f"invalid verified observation row: {exc}") from exc
        if record.provenance.get("acquisition_time_verified") is not True:
            raise TemporalAuditError(
                f"verified row {record.observation_id!r} lacks acquisition verification"
            )
        if record.provenance.get("acquisition_time_status") not in {"exact", "bounded"}:
            raise TemporalAuditError(
                f"verified row {record.observation_id!r} has an invalid acquisition status"
            )
        if record.available_at is not None:
            raise TemporalAuditError(
                f"verified row {record.observation_id!r} has preassigned availability"
            )
        provenance = record.provenance
        if provenance.get("temporal_audit_product") != TEMPORAL_AUDIT_PRODUCT:
            raise TemporalAuditError(
                f"verified row {record.observation_id!r} has invalid audit provenance"
            )
        if provenance.get("temporal_audit_run_id") != marker.get("run_id"):
            raise TemporalAuditError(
                f"verified row {record.observation_id!r} has mismatched audit run ID"
            )
        records.append(record)
    if len({record.observation_id for record in records}) != len(records):
        raise TemporalAuditError("verified observations contain duplicate observation IDs")
    expected_ids = marker.get("verified_observation_ids")
    if not isinstance(expected_ids, list) or not all(
        isinstance(value, str) for value in expected_ids
    ):
        raise TemporalAuditError("temporal audit completion marker has no verified IDs")
    if sorted(expected_ids) != sorted(record.observation_id for record in records):
        raise TemporalAuditError("verified observation IDs disagree with audit.json")
    _validate_completed_audit_summary(marker, all_records)
    return tuple(sorted(records, key=lambda record: record.observation_id))


def _confine_data_path(root: Path, uri: str, *, must_exist: bool) -> Path:
    """Resolve a sample URI and require it to remain under the declared data root."""
    candidate = confine(root / uri, must_exist=must_exist)
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise PathConfinementError(
            f"sample URI {uri!r} resolves outside data root {root}"
        ) from exc
    return candidate


def _validate_artifact_contract(marker: Mapping[str, Any], files: Mapping[str, bytes]) -> None:
    """Validate the fixed sibling-file contract and hashes in a completion marker."""
    contract = marker.get("artifact_contract")
    if not isinstance(contract, dict) or contract.get("schema") != _ARTIFACT_SCHEMA:
        raise TemporalAuditError("temporal audit has no supported artifact contract")
    entries = contract.get("files")
    if not isinstance(entries, dict) or set(entries) != set(_ARTIFACT_FILES):
        raise TemporalAuditError("temporal audit artifact contract has invalid file set")
    for name in _ARTIFACT_FILES:
        spec = entries.get(name)
        actual = files.get(name)
        if not isinstance(spec, dict) or actual is None:
            raise TemporalAuditError(f"temporal audit artifact contract omits {name}")
        expected_size = spec.get("bytes")
        expected_hash = spec.get("sha256")
        if (
            not isinstance(expected_size, int)
            or expected_size < 0
            or not isinstance(expected_hash, str)
            or _SHA256_RE.fullmatch(expected_hash) is None
        ):
            raise TemporalAuditError(f"temporal audit artifact contract is invalid for {name}")
        actual_hash = hashlib.sha256(actual).hexdigest()
        if expected_size != len(actual) or expected_hash != actual_hash:
            raise TemporalAuditError(
                f"temporal audit artifact integrity check failed for {name}"
            )


def _validate_completed_audit_summary(
    marker: Mapping[str, Any], records: list[object]
) -> None:
    """Recompute summary counters and invariants instead of trusting the marker."""
    acquisition_counter: Counter[str] = Counter()
    creation_counter: Counter[str] = Counter()
    exclusion_counter: Counter[str] = Counter()
    sample_uris: list[str] = []
    root = _audit_data_root(marker["data_root"])
    for row in records:
        if not isinstance(row, dict):
            raise TemporalAuditError("temporal audit records must be objects")
        acquisition_status = row.get("acquisition_status")
        creation_status = row.get("creation_status")
        if acquisition_status not in TEMPORAL_STATUSES:
            raise TemporalAuditError("temporal audit record has an invalid acquisition status")
        if creation_status not in TEMPORAL_STATUSES:
            raise TemporalAuditError("temporal audit record has an invalid creation status")
        sample = row.get("sample")
        if not isinstance(sample, dict) or not isinstance(sample.get("uri"), str):
            raise TemporalAuditError("temporal audit record has an invalid sample")
        _confine_data_path(root, sample["uri"], must_exist=False)
        declared_modality = sample.get("modality")
        try:
            expected_modality = Modality(declared_modality)
            actual_modality = infer_modality(root / sample["uri"], root)
        except (InspectionError, TypeError, ValueError) as exc:
            raise TemporalAuditError(
                "temporal audit sample has invalid path modality"
            ) from exc
        if actual_modality != expected_modality.value:
            raise TemporalAuditError("temporal audit sample modality disagrees with its path")
        acquisition_counter[acquisition_status] += 1
        creation_counter[creation_status] += 1
        sample_uris.append(sample["uri"])
        verified = row.get("acquisition_time_verified") is True
        if verified != (acquisition_status in {"exact", "bounded"}):
            raise TemporalAuditError("verified flag disagrees with acquisition status")
        reasons = row.get("exclusion_reasons")
        if not isinstance(reasons, list):
            raise TemporalAuditError("temporal audit exclusion reasons must be a list")
        exclusion_counter.update(str(reason) for reason in reasons)
        evidence = row.get("evidence")
        if (
            not isinstance(evidence, dict)
            or evidence.get("filename_time_promoted") is not False
        ):
            raise TemporalAuditError("temporal audit row violates filename promotion guard")

    expected_statuses = {
        status: acquisition_counter.get(status, 0) for status in sorted(TEMPORAL_STATUSES)
    }
    expected_creation = {
        status: creation_counter.get(status, 0) for status in sorted(TEMPORAL_STATUSES)
    }
    expected_exclusions = dict(sorted(exclusion_counter.items()))
    if marker.get("acquisition_status_counts") != expected_statuses:
        raise TemporalAuditError("acquisition status counts disagree with records.json")
    if marker.get("creation_status_counts") != expected_creation:
        raise TemporalAuditError("creation status counts disagree with records.json")
    if marker.get("exclusions_by_reason") != expected_exclusions:
        raise TemporalAuditError("exclusion counts disagree with records.json")
    expected_invariants = {
        "explicit_selection_unique": len(sample_uris) == len(set(sample_uris)),
        "all_paths_confined": True,
        "verified_records_have_exact_or_bounded_status": True,
        "verified_records_have_no_assigned_availability": all(
            row.get("verified_observation") is None
            or isinstance(row["verified_observation"], dict)
            and not row["verified_observation"].get("available_at")
            for row in records
            if isinstance(row, dict)
        ),
        "no_filename_only_promotion": True,
        "no_leakage_fields_emitted": _no_leakage(records),
    }
    if marker.get("invariants") != expected_invariants:
        raise TemporalAuditError("temporal audit invariants disagree with records.json")
    if marker.get("all_invariants_hold") is not True or not all(expected_invariants.values()):
        raise TemporalAuditError("temporal audit completion invariants do not hold")


def load_sample_selection(
    path: str | Path,
    data_root: str | Path,
    *,
    max_samples: int = 32,
) -> tuple[TemporalSample, ...]:
    """Load and validate a small explicit sample-list JSON file."""
    selection_path = confine(path, must_exist=True)
    root = confine(data_root, must_exist=True)
    try:
        payload = json.loads(selection_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TemporalAuditError(
            f"could not read sample selection {selection_path}: {exc}"
        ) from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("samples"), list):
        raise TemporalAuditError("sample selection must be an object with a samples list")
    if not payload["samples"] or len(payload["samples"]) > max_samples:
        raise TemporalAuditError(f"sample selection must contain 1 to {max_samples} samples")

    samples: list[TemporalSample] = []
    seen: set[str] = set()
    for entry in payload["samples"]:
        if not isinstance(entry, dict):
            raise TemporalAuditError("each sample selection entry must be an object")
        try:
            sample = TemporalSample(
                uri=str(entry["uri"]),
                modality=Modality(entry["modality"]),
                label=str(entry["label"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise TemporalAuditError(f"invalid sample selection entry: {entry!r}") from exc
        if sample.uri in seen:
            raise TemporalAuditError(f"duplicate sample uri: {sample.uri!r}")
        seen.add(sample.uri)
        selected = _confine_data_path(root, sample.uri, must_exist=True)
        if selected.suffix.lower() != ".nc":
            raise TemporalAuditError(f"sample is not a NetCDF file: {sample.uri!r}")
        actual_modality = infer_modality(selected, root)
        if actual_modality != sample.modality.value:
            raise TemporalAuditError(
                f"sample modality {sample.modality.value!r} disagrees with its path "
                f"({actual_modality!r}): {sample.uri!r}"
            )
        samples.append(sample)

    return tuple(sorted(samples, key=lambda sample: (sample.modality.value, sample.uri)))


def _iso(value: datetime | None) -> str:
    """Format the timestamp for the serialized record."""
    return "" if value is None else value.astimezone(UTC).isoformat()


def _parse_iso(value: object) -> datetime:
    """Parse iso."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"timestamp is not a non-empty ISO string: {value!r}")
    parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _first_value(value: object) -> object:
    """Read the first available value from the candidate fields."""
    if isinstance(value, list):
        return value[0] if value else None
    return value


def _parse_numeric_time(raw: object, units: object) -> datetime | None:
    """Parse numeric time."""
    raw_value = _first_value(raw)
    if raw_value is None or not isinstance(units, str):
        return None
    match = re.match(
        r"^\s*(seconds?|minutes?|hours?|days?)\s+since\s+(.+?)\s*$",
        units,
        flags=re.IGNORECASE,
    )
    if match is None:
        raise ValueError(f"unsupported time units: {units!r}")
    number = float(raw_value)
    base = _parse_iso(match.group(2).replace(" ", "T", 1))
    multipliers = {
        "second": 1,
        "seconds": 1,
        "minute": 60,
        "minutes": 60,
        "hour": 3600,
        "hours": 3600,
        "day": 86400,
        "days": 86400,
    }
    return base + timedelta(seconds=number * multipliers[match.group(1).lower()])


def _parse_goes_interval(dataset_name: object) -> tuple[datetime, datetime] | None:
    """Parse goes interval."""
    if not isinstance(dataset_name, str):
        return None
    match = re.search(r"_s(\d{14})_e(\d{14})(?:_|$)", dataset_name)
    if match is None:
        raise ValueError(f"GEO dataset_name has no source interval: {dataset_name!r}")

    def parse(token: str) -> datetime:
        """Parse the product time encoded in a source filename."""
        base = datetime.strptime(token[:13], "%Y%j%H%M%S").replace(tzinfo=UTC)
        return base + timedelta(seconds=int(token[13:]) / 10)

    return parse(match.group(1)), parse(match.group(2))


def _parse_pmw_interval(source_product: object) -> tuple[datetime, datetime] | None:
    """Parse PMW interval."""
    if not isinstance(source_product, str):
        return None
    match = re.search(r"(\d{8})-S(\d{6})-E(\d{6})(?:\.|$)", source_product)
    if match is None:
        raise ValueError(f"PMW source product has no coverage interval: {source_product!r}")
    date, start, end = match.groups()
    start_dt = datetime.strptime(date + start, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
    end_dt = datetime.strptime(date + end, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
    if end_dt < start_dt:
        end_dt += timedelta(days=1)
    return start_dt, end_dt


def _parse_source_product_times(source_product: object) -> tuple[datetime, ...]:
    """Parse source product times."""
    if not isinstance(source_product, str):
        return ()
    times: list[datetime] = []
    for date, time in re.findall(r"(\d{8})[_Tt-](\d{6})", source_product):
        times.append(datetime.strptime(date + time, "%Y%m%d%H%M%S").replace(tzinfo=UTC))
    return tuple(times)


def _same(left: datetime, right: datetime, *, tolerance_us: int = 1) -> bool:
    """Check whether the two recorded values agree."""
    return abs(left - right) <= timedelta(microseconds=tolerance_us)


def _same_second(left: datetime, right: datetime) -> bool:
    """Compare reported times at whole-second precision."""
    return left.replace(microsecond=0) == right.replace(microsecond=0)


def _inspection_parts(inspection: object) -> tuple[str, Mapping[str, Any], Mapping[str, Any]]:
    """Extract the product components needed to verify event timing."""
    if hasattr(inspection, "to_dict"):
        inspection = inspection.to_dict()
    if not isinstance(inspection, Mapping):
        raise TemporalAuditError("inspection must be a FileInspection or mapping")
    time_metadata = inspection.get("time_metadata", {})
    global_attrs = inspection.get("global_attrs", {})
    if not isinstance(time_metadata, Mapping) or not isinstance(global_attrs, Mapping):
        raise TemporalAuditError("inspection time_metadata and global_attrs must be mappings")
    return str(inspection.get("product", "")), time_metadata, global_attrs


def _geo_product_family(filename_record: ObservationRecord, content_product: str) -> str:
    """Return the conservative GEO family used by the acquisition-evidence rules."""
    if filename_record.source == "Himawari_AHI" or filename_record.sensor == "AHI":
        return "himawari_ahi"
    if filename_record.source in _GOES_GEO_SOURCES or filename_record.sensor == "ABI":
        return "goes_abi"
    if content_product == "AHI_CMI":
        return "himawari_ahi"
    if content_product == "ABI_CMI":
        return "goes_abi"
    return "unknown"


def _creation_evidence(
    modality: Modality,
    time_metadata: Mapping[str, Any],
    global_attrs: Mapping[str, Any],
    acquisition_end: datetime | None,
) -> tuple[str, datetime | None, str]:
    """Extract the evidence for the product creation timestamp."""
    field = "l2ProcessingUtcTime" if modality is Modality.SAR else "date_created"
    raw = time_metadata.get(field, global_attrs.get(field))
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return "missing", None, f"missing_{field}"
    try:
        created = _parse_iso(raw)
    except (TypeError, ValueError):
        return "inconsistent", None, f"invalid_{field}"
    if acquisition_end is not None and created < acquisition_end:
        return "inconsistent", None, f"{field}_before_acquisition_end"
    return "exact", created, f"{field}_valid"


def evaluate_temporal_evidence(
    filename_record: ObservationRecord,
    inspection: object,
) -> TemporalDecision:
    """Evaluate one filename parse against compact independent NetCDF metadata.

    Filename timestamps are used only as checks against product-defined content times or
    bounds. A filename-only match is never returned as ``exact`` or ``bounded``.
    """
    product, time_metadata, global_attrs = _inspection_parts(inspection)
    modality = filename_record.modality
    filename_start = filename_record.acquisition_start
    filename_end = filename_record.acquisition_end
    evidence: dict[str, Any] = {
        "filename_acquisition_start": _iso(filename_start),
        "filename_acquisition_end": _iso(filename_end),
        "filename_time_used_as": "cross_check_only",
        "content_product": product,
    }
    reasons: list[str] = []
    acquisition_start: datetime | None = None
    acquisition_end: datetime | None = None

    try:
        if modality is Modality.GEO:
            geo_family = _geo_product_family(filename_record, product)
            evidence["geo_product_family"] = geo_family
            if geo_family != "goes_abi":
                has_interval = any(
                    time_metadata.get(field) is not None
                    for field in ("time_coverage_start", "time_coverage_end", "dataset_name")
                )
                if not has_interval and time_metadata.get("time_var_raw_value") is None:
                    status = "missing"
                    reasons.append("missing_independent_geo_acquisition_fields")
                else:
                    status = "unverifiable"
                    reasons.append("geo_product_family_acquisition_rule_not_documented")
                    if (
                        not has_interval
                        and time_metadata.get("time_var_raw_value") is not None
                    ):
                        reasons.append("content_has_point_time_but_no_acquisition_interval")
            else:
                coverage_start_raw = time_metadata.get("time_coverage_start")
                coverage_end_raw = time_metadata.get("time_coverage_end")
                dataset_name = time_metadata.get(
                    "dataset_name", global_attrs.get("dataset_name")
                )
                if (
                    coverage_start_raw is None
                    and coverage_end_raw is None
                    and dataset_name is None
                ):
                    if time_metadata.get("time_var_raw_value") is not None:
                        status = "unverifiable"
                        reasons.append("content_has_point_time_but_no_acquisition_interval")
                    else:
                        status = "missing"
                        reasons.append("missing_independent_geo_acquisition_fields")
                elif coverage_start_raw is None or coverage_end_raw is None:
                    status = "missing"
                    reasons.append("incomplete_geo_time_coverage_interval")
                else:
                    coverage_start = _parse_iso(coverage_start_raw)
                    coverage_end = _parse_iso(coverage_end_raw)
                    if coverage_end <= coverage_start:
                        raise ValueError("GEO time coverage end is not after start")
                    acquisition_start, acquisition_end = coverage_start, coverage_end
                    evidence["content_time_coverage_start"] = _iso(coverage_start)
                    evidence["content_time_coverage_end"] = _iso(coverage_end)
                    if not _same_second(filename_start, coverage_start):
                        status = "inconsistent"
                        reasons.append("filename_start_disagrees_with_content_start")
                    else:
                        dataset_interval = _parse_goes_interval(dataset_name)
                        if dataset_interval is None:
                            status = "bounded"
                            reasons.append(
                                "dataset_name_interval_missing_second_content_check"
                            )
                        elif not (
                            _same(dataset_interval[0], coverage_start)
                            and _same(dataset_interval[1], coverage_end)
                        ):
                            status = "inconsistent"
                            reasons.append("dataset_name_disagrees_with_time_coverage")
                        else:
                            status = "exact"
                            evidence["content_dataset_interval_start"] = _iso(
                                dataset_interval[0]
                            )
                            evidence["content_dataset_interval_end"] = _iso(
                                dataset_interval[1]
                            )
        elif modality is Modality.PMW:
            content_event = _parse_numeric_time(
                time_metadata.get("time_var_raw_value"), time_metadata.get("time_var_units")
            )
            source_product = time_metadata.get("overpass_source")
            if content_event is None and source_product is None:
                status = "missing"
                reasons.append("missing_pmw_content_time_and_source_interval")
            elif content_event is None:
                status = "missing"
                reasons.append("missing_pmw_overpass_event_time")
            else:
                evidence["content_overpass_time"] = _iso(content_event)
                if not _same(content_event, filename_end, tolerance_us=1_000_000):
                    status = "inconsistent"
                    reasons.append("filename_event_disagrees_with_content_event")
                else:
                    source_interval = _parse_pmw_interval(source_product)
                    if source_interval is None:
                        status = "unverifiable"
                        reasons.append("pmw_source_coverage_interval_missing")
                    elif not source_interval[0] <= content_event <= source_interval[1]:
                        status = "inconsistent"
                        reasons.append("content_event_outside_source_coverage")
                    else:
                        status = "bounded"
                        acquisition_start, acquisition_end = source_interval
                        evidence["content_source_interval_start"] = _iso(source_interval[0])
                        evidence["content_source_interval_end"] = _iso(source_interval[1])
                        reasons.append("source_product_interval_bounds_acquisition")
        elif modality is Modality.SAR:
            measurement_raw = time_metadata.get("measurementDate")
            source_product = time_metadata.get("sourceProduct")
            if measurement_raw is None and source_product is None:
                status = "missing"
                reasons.append("missing_sar_measurement_and_source_time")
            elif measurement_raw is None:
                status = "missing"
                reasons.append("missing_sar_measurement_time")
            else:
                measurement = _parse_iso(measurement_raw)
                evidence["content_measurement_time"] = _iso(measurement)
                source_times = _parse_source_product_times(source_product)
                if not filename_start <= measurement <= filename_end:
                    status = "inconsistent"
                    reasons.append("measurement_time_outside_filename_interval")
                elif not source_times:
                    status = "unverifiable"
                    reasons.append("sar_source_product_times_missing")
                elif any(t < filename_start or t > filename_end for t in source_times):
                    status = "inconsistent"
                    reasons.append("source_product_time_outside_filename_interval")
                else:
                    status = "bounded"
                    acquisition_start, acquisition_end = filename_start, filename_end
                    evidence["content_source_product_times"] = [_iso(t) for t in source_times]
                    reasons.append("filename_interval_correlated_with_content_times")
        else:  # pragma: no cover - TemporalSample rejects FIX; defensive for callers.
            status = "unverifiable"
            reasons.append("unsupported_temporal_modality")
    except (TypeError, ValueError, OverflowError) as exc:
        status = "inconsistent"
        acquisition_start = acquisition_end = None
        reasons.append(f"unparseable_content_time:{type(exc).__name__}")

    creation_status, product_created, creation_reason = _creation_evidence(
        modality,
        time_metadata,
        global_attrs,
        acquisition_end,
    )
    reasons.append(creation_reason)
    evidence["creation_field"] = (
        "l2ProcessingUtcTime" if modality is Modality.SAR else "date_created"
    )
    evidence["creation_time_verified"] = creation_status in {"exact", "bounded"}
    evidence["filename_time_promoted"] = False
    if product_created is not None:
        evidence["content_product_created"] = _iso(product_created)
    return TemporalDecision(
        acquisition_status=status,
        acquisition_start=acquisition_start,
        acquisition_end=acquisition_end,
        creation_status=creation_status,
        product_created=product_created,
        evidence=evidence,
        reasons=tuple(sorted(set(reasons))),
    )


def _error_record(sample: TemporalSample, reason: str, detail: str) -> TemporalAuditRecord:
    """Preserve the failed observation in the audit trail."""
    return TemporalAuditRecord(
        sample=sample,
        product="",
        acquisition_status="missing",
        creation_status="missing",
        acquisition_start=None,
        acquisition_end=None,
        product_created=None,
        acquisition_time_verified=False,
        exclusion_reasons=(reason,),
        evidence={"error": detail, "filename_time_promoted": False},
    )


def _derived_exclusion(sample: TemporalSample, product: str) -> TemporalAuditRecord:
    """Explain why the record cannot be used for causal replay."""
    return TemporalAuditRecord(
        sample=sample,
        product=product,
        acquisition_status="unverifiable",
        creation_status="missing",
        acquisition_start=None,
        acquisition_end=None,
        product_created=None,
        acquisition_time_verified=False,
        exclusion_reasons=("derived_sar_product_not_model_input",),
        evidence={
            "model_input_eligibility": "excluded",
            "filename_time_promoted": False,
            "note": (
                "SAR-derived owi-ca product is audited as an explicit exclusion; it is "
                "not an operational-fix event."
            ),
        },
    )


def audit_temporal_samples(
    samples: tuple[TemporalSample, ...] | list[TemporalSample],
    data_root: str | Path,
    *,
    run_id: str = "",
) -> TemporalAuditResult:
    """Audit only the supplied raw files and return verified records plus exclusions."""
    root = confine(data_root, must_exist=True)
    ordered = tuple(sorted(samples, key=lambda sample: (sample.modality.value, sample.uri)))
    if not ordered:
        raise TemporalAuditError("temporal audit requires at least one explicit sample")
    if len({sample.uri for sample in ordered}) != len(ordered):
        raise TemporalAuditError("temporal audit sample URIs must be unique")

    decisions: list[TemporalAuditRecord] = []
    for sample in ordered:
        path = _confine_data_path(root, sample.uri, must_exist=True)
        try:
            actual_modality = infer_modality(path, root)
        except InspectionError as exc:
            decisions.append(_error_record(sample, "modality_inference_error", str(exc)))
            continue
        if actual_modality != sample.modality.value:
            decisions.append(
                _error_record(
                    sample,
                    "sample_modality_mismatch",
                    f"declared={sample.modality.value}, path={actual_modality}",
                )
            )
            continue
        try:
            inspection = inspect_file(path, sample.modality.value, root)
        except (InspectionError, FileNotFoundError, OSError) as exc:
            decisions.append(_error_record(sample, "netcdf_inspection_error", str(exc)))
            continue

        inspection_product = inspection.product
        if sample.uri.startswith(_DERIVED_SAR_PREFIX):
            decisions.append(_derived_exclusion(sample, inspection_product))
            continue

        try:
            parsed = parse_product_file(path, root, modality=sample.modality.value)
        except (FileNotFoundError, OSError, ValueError) as exc:
            decisions.append(_error_record(sample, "filename_parse_error", str(exc)))
            continue
        if isinstance(parsed, ExclusionRecord):
            decisions.append(_error_record(sample, parsed.reason, parsed.detail))
            continue

        decision = evaluate_temporal_evidence(parsed, inspection)
        # Keep the manifest's filename/product parser as the identity field. The
        # content inspector may conservatively call a metadata-poor Himawari file
        # ``ABI_CMI``; that uncertainty belongs in evidence, not in promoted identity.
        product = parsed.product
        verified = (
            decision.acquisition_status in {"exact", "bounded"}
            and decision.acquisition_start is not None
            and decision.acquisition_end is not None
        )
        exclusion_reasons: list[str] = []
        verified_observation: ObservationRecord | None = None
        if verified:
            provenance = dict(parsed.provenance)
            evidence = dict(decision.evidence)
            evidence["decision_notes"] = list(decision.reasons)
            provenance.update(
                {
                    "acquisition_time_verified": True,
                    "acquisition_time_status": decision.acquisition_status,
                    "product_created_time_verified": decision.creation_status
                    in {"exact", "bounded"},
                    "product_created_time_status": decision.creation_status,
                    "temporal_audit_product": TEMPORAL_AUDIT_PRODUCT,
                    "temporal_audit_run_id": run_id,
                    "temporal_evidence": evidence,
                }
            )
            verified_observation = replace(
                parsed,
                acquisition_start=decision.acquisition_start,
                acquisition_end=decision.acquisition_end,
                product_created=decision.product_created,
                available_at=None,
                provenance=provenance,
            )
        else:
            exclusion_reasons = [f"{decision.acquisition_status}_acquisition_time"]
        if decision.creation_status not in {"exact", "bounded"}:
            exclusion_reasons.append(f"{decision.creation_status}_product_created_time")
        evidence = dict(decision.evidence)
        evidence["decision_notes"] = list(decision.reasons)
        decisions.append(
            TemporalAuditRecord(
                sample=sample,
                product=product,
                acquisition_status=decision.acquisition_status,
                creation_status=decision.creation_status,
                acquisition_start=decision.acquisition_start,
                acquisition_end=decision.acquisition_end,
                product_created=decision.product_created,
                acquisition_time_verified=verified,
                exclusion_reasons=tuple(sorted(set(exclusion_reasons))),
                evidence=evidence,
                verified_observation=verified_observation,
            )
        )

    verified_observations = tuple(
        record.verified_observation
        for record in decisions
        if record.verified_observation is not None
    )
    acquisition_counter = Counter(record.acquisition_status for record in decisions)
    creation_counter = Counter(record.creation_status for record in decisions)
    status_counts = {
        status: acquisition_counter.get(status, 0) for status in sorted(TEMPORAL_STATUSES)
    }
    creation_counts = {
        status: creation_counter.get(status, 0) for status in sorted(TEMPORAL_STATUSES)
    }
    exclusion_counts = Counter(
        reason for record in decisions for reason in record.exclusion_reasons
    )
    no_leakage = _no_leakage([record.to_dict() for record in decisions])
    invariants = {
        "explicit_selection_unique": len({r.sample.uri for r in decisions}) == len(decisions),
        "all_paths_confined": all(
            _is_under_root(root, root / record.sample.uri) for record in decisions
        ),
        "verified_records_have_exact_or_bounded_status": all(
            record.acquisition_time_verified
            == (record.acquisition_status in {"exact", "bounded"})
            for record in decisions
        ),
        "verified_records_have_no_assigned_availability": all(
            record.verified_observation is None
            or record.verified_observation.available_at is None
            for record in decisions
        ),
        "no_filename_only_promotion": all(
            record.evidence.get("filename_time_promoted") is False for record in decisions
        ),
        "no_leakage_fields_emitted": no_leakage,
    }
    audit = {
        "product": TEMPORAL_AUDIT_PRODUCT,
        "run_id": run_id,
        "data_root": root.relative_to(workspace_root()).as_posix(),
        "selection": {
            "mode": "explicit_small_sample",
            "sample_count": len(decisions),
            "samples": [record.sample.to_dict() for record in decisions],
        },
        "status_taxonomy": sorted(TEMPORAL_STATUSES),
        "totals": {
            "samples": len(decisions),
            "verified_observations": len(verified_observations),
            "excluded_samples": len(decisions) - len(verified_observations),
        },
        "acquisition_status_counts": dict(sorted(status_counts.items())),
        "creation_status_counts": dict(sorted(creation_counts.items())),
        "exclusions_by_reason": dict(sorted(exclusion_counts.items())),
        "verified_observation_ids": [rec.observation_id for rec in verified_observations],
        "claims": {
            "filename_timestamps_alone_promoted": False,
            "verified_records_are_safe_for_resolve_availability": bool(verified_observations),
            "operational_fix_feed_available": False,
            "real_sample_snapshots_claimed": False,
            "causal_centers_claimed": False,
        },
        "invariants": invariants,
        "all_invariants_hold": all(invariants.values()),
        "limitations": [
            "The sample is not a full-tree temporal verification.",
            "No satellite filename center is promoted to a causal center.",
            "The current data tree has no independent operational-fix feed; snapshot replay "
            "must therefore remain zero-snapshot unless an AIFS/extrapolation candidate "
            "exists.",
        ],
    }
    return TemporalAuditResult(
        records=tuple(decisions),
        audit=audit,
        audit_text=_render_audit_text(audit, decisions),
    )


def _no_leakage(payload: object) -> bool:
    """Check nested fields for forbidden verification information."""
    forbidden = (
        "ibtrac",
        "best_track",
        "usa_wind",
        "usa_pres",
        "wmo_wind",
        "wmo_pres",
        "target_",
        "ri_label",
    )

    def visit(value: object) -> bool:
        """Reject nested mappings containing target or verification keys."""
        if isinstance(value, Mapping):
            for key, nested in value.items():
                lowered = str(key).lower()
                if any(token in lowered for token in forbidden):
                    return False
                if not visit(nested):
                    return False
        elif isinstance(value, (list, tuple)):
            return all(visit(item) for item in value)
        return True

    return visit(payload)


def _is_under_root(root: Path, path: Path) -> bool:
    """Check for under root."""
    try:
        confine(path, must_exist=False).relative_to(root)
    except (FileNotFoundError, PathConfinementError, ValueError):
        return False
    return True


def _render_audit_text(
    audit: Mapping[str, Any], records: tuple[TemporalAuditRecord, ...]
) -> str:
    """Format the audit counts and checks as readable text."""
    lines = [
        "AIFS-TCINT Phase 1 temporal provenance audit",
        "=" * 49,
        f"generated_run_id: {audit['run_id']}",
        f"data_root: {audit['data_root']}",
        "selection: explicit_small_sample",
        "",
        "Totals",
        "------",
        f"samples:                    {audit['totals']['samples']}",
        f"verified observations:       {audit['totals']['verified_observations']}",
        f"excluded samples:            {audit['totals']['excluded_samples']}",
        "",
        "Sample decisions",
        "-----------------",
    ]
    for record in records:
        lines.append(
            f"{record.sample.label}: modality={record.sample.modality.value} "
            f"status={record.acquisition_status} creation={record.creation_status} "
            f"verified={record.acquisition_time_verified} uri={record.sample.uri}"
        )
        if record.acquisition_start is not None:
            lines.append(
                "  acquisition=["
                f"{_iso(record.acquisition_start)}, {_iso(record.acquisition_end)}]"
            )
        if record.product_created is not None:
            lines.append(f"  product_created={_iso(record.product_created)}")
        if record.exclusion_reasons:
            lines.append(f"  exclusions={','.join(record.exclusion_reasons)}")
        lines.append(f"  evidence={json.dumps(record.evidence, sort_keys=True)}")
    lines.extend(
        [
            "",
            "Status counts",
            "-------------",
            f"status_taxonomy={json.dumps(audit['status_taxonomy'])}",
            f"acquisition={json.dumps(audit['acquisition_status_counts'], sort_keys=True)}",
            f"creation={json.dumps(audit['creation_status_counts'], sort_keys=True)}",
            "",
            "Causality boundary",
            "------------------",
            "filename_timestamps_alone_promoted: False",
            "operational_fix_feed_available: False",
            "causal_centers_claimed: False",
            "real_sample_snapshots_claimed: False",
            "",
            f"all_invariants_hold: {audit['all_invariants_hold']}",
            "AUDIT_COMPLETE",
        ]
    )
    return "\n".join(lines) + "\n"


def _json_bytes(payload: object) -> bytes:
    """Encode a reproducible JSON payload for persistence and hashing."""
    return json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")


def _write_bytes_atomic(path: Path, content: bytes) -> None:
    """Write bytes atomic."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content)
    os.replace(temporary, path)


def _write_json_atomic(path: Path, payload: object) -> None:
    """Write JSON atomic."""
    _write_bytes_atomic(path, _json_bytes(payload))


def _write_text_atomic(path: Path, text: str) -> None:
    """Write text atomic."""
    _write_bytes_atomic(path, text.encode("utf-8"))


def write_temporal_audit(
    result: TemporalAuditResult,
    dest_dir: str | Path,
) -> dict[str, Path]:
    """Write deterministic confined rows and human/machine completion audits."""
    if result.audit.get("all_invariants_hold") is not True:
        raise TemporalAuditError("refusing to write a temporal audit with failed invariants")
    if not result.audit_text.rstrip().endswith("AUDIT_COMPLETE"):
        raise TemporalAuditError("human temporal audit must end with AUDIT_COMPLETE")
    output_dir = confine(dest_dir)
    data_root = confine(result.audit["data_root"])
    try:
        output_dir.relative_to(data_root)
    except ValueError:
        pass
    else:
        raise TemporalAuditError("temporal audit artifacts cannot be written under data_root")
    output_dir.mkdir(parents=True, exist_ok=True)
    marker = output_dir / "audit.json"
    if marker.exists():
        raise TemporalAuditError(f"refusing to overwrite completed audit: {marker}")
    records_bytes = _json_bytes([record.to_dict() for record in result.records])
    verified_bytes = _json_bytes([record.to_dict() for record in result.verified_observations])
    audit_text_bytes = result.audit_text.encode("utf-8")
    _write_bytes_atomic(output_dir / "records.json", records_bytes)
    _write_bytes_atomic(output_dir / "verified_observations.json", verified_bytes)
    _write_bytes_atomic(output_dir / "audit.txt", audit_text_bytes)
    marker_payload = dict(result.audit)
    marker_payload["artifact_contract"] = {
        "schema": _ARTIFACT_SCHEMA,
        "files": {
            "records.json": {
                "bytes": len(records_bytes),
                "sha256": hashlib.sha256(records_bytes).hexdigest(),
            },
            "verified_observations.json": {
                "bytes": len(verified_bytes),
                "sha256": hashlib.sha256(verified_bytes).hexdigest(),
            },
            "audit.txt": {
                "bytes": len(audit_text_bytes),
                "sha256": hashlib.sha256(audit_text_bytes).hexdigest(),
            },
        },
    }
    _write_json_atomic(marker, marker_payload)
    return {
        "records": output_dir / "records.json",
        "verified_observations": output_dir / "verified_observations.json",
        "audit_txt": output_dir / "audit.txt",
        "audit": marker,
    }


__all__ = [
    "TEMPORAL_AUDIT_PRODUCT",
    "TEMPORAL_STATUSES",
    "TemporalAuditError",
    "TemporalAuditRecord",
    "TemporalAuditResult",
    "TemporalDecision",
    "TemporalSample",
    "audit_temporal_samples",
    "evaluate_temporal_evidence",
    "load_verified_observations",
    "load_sample_selection",
    "write_temporal_audit",
]
