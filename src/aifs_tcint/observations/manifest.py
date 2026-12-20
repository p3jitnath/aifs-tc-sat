"""Phase 1 provisional product index (filename-based).

Indexes raw product filenames into ``ObservationRecord`` rows rather than using the
suspect existing manifests (project_context.md §3.2/§3.3), which embed best-track
centers/targets. The index NEVER emits IBTrACS target or best-track columns: those are
leakage sources (project_context.md §4).

This is a PROVISIONAL PRODUCT INDEX, not the canonical causal manifest. Honest limitations:

- GEO/PMW filename timestamps are NOT verified as acquisition start/end; they are copied
  from the filename and stored as PROVISIONAL ``acquisition_start``/``acquisition_end``
  fields and repeated in ``provenance``. The ``available_at`` field is deliberately left
  ``None``: the filename timestamps are unverified, so setting ``available_at`` would let
  ``select_available`` consume an unverified time as if it were proven causal availability.
  Availability is assigned only when a verified ``AvailabilityScenario`` is applied (later
  Phase 1+); until then every provisional record is excluded by ``select_available`` (which
  requires ``available_at is not None``). Do not treat the filename times as proven
  availability bounds.
- ``product_created`` is NOT extracted (no filename carries it; NetCDF inspection deferred).
- channels/quality/coverage are NOT inspected (no NetCDF content is read); channel lists
  use spec defaults where noted, and quality/coverage fields are empty.
- Center provenance is UNKNOWN (assumption A4): GEO filenames embed a lat/lon whose source
  (operational fix vs best track) is unaudited, and PMW/SAR filenames carry no center. Every
  record is tagged ``center_source="filename_unknown"`` (``is_center_causal=False``). No
  causal centering is claimed; causal crop centers are resolved at Phase 2.
- The toy-dataset reconciliation (observations + exclusions = source ``*.nc`` count) is
  evidence for discovered FILENAME COUNTS only, not for causal availability or content.

File writes are atomic (``.tmp`` + ``os.replace``) with ``audit.json`` written last as an
incomplete-run marker: a directory lacking ``audit.json`` is incomplete. This provides
atomic-file integrity and incomplete-run detection. It is NOT safe resumption: the CLI
always allocates a fresh run directory, and explicit ``--resume`` is not implemented.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from .. import __version__
from ..paths import confine
from ..schema import Modality, ObservationRecord

INDEXER_VERSION = __version__

# Modality subdirectories relative to the configured data root.
MODALITY_DIRS: dict[str, str] = {
    "geo": "goes-east",
    "pmw": "tc-primed",
    "sar": "cyclobs/l2-sar-ovw",
}

# All authoritative raw product trees for each modality. The primary mapping above is
# retained for callers that need the historical toy-dataset paths. The full-tree
# manifest uses this mapping so GOES-West and Himawari are not silently omitted.
MODALITY_SOURCE_DIRS: dict[str, tuple[str, ...]] = {
    "geo": ("goes-east", "goes-west", "himawari"),
    "pmw": ("tc-primed",),
    "sar": ("cyclobs/l2-sar-ovw",),
}

# This tree contains SAR-derived cyclone crop products, not operational-fix events.
# It is never turned into ObservationRecord inputs; a full-tree run may record every
# file here as an explicit exclusion for source reconciliation.
DERIVED_PRODUCT_DIRS: dict[str, tuple[str, ...]] = {
    "sar": ("cyclobs/l2-sar-fix",),
}
DERIVED_PRODUCT_EXCLUSION_REASON = "derived_sar_product_not_model_input"

# Directories never scanned (project_context.md §3.3 quarantined tensors). Recorded in the
# audit so the exclusion is explicit rather than silent.
QUARANTINED_DIRS: tuple[str, ...] = (
    "paired-dataset-preprocessed",
    "pretraining-dataset-preprocessed",
)

# Columns that must never appear in the manifest (project_context.md §4 leakage sources).
LEAKAGE_COLUMNS: frozenset[str] = frozenset(
    {
        "usa_wind",
        "usa_pres",
        "wmo_wind",
        "wmo_pres",
        "ibtracs_center_lat",
        "ibtracs_center_lon",
        "metadata_ibtracs",
        "best_track_lat",
        "best_track_lon",
    }
)

# Canonical column order for observations.csv. Must equal ObservationRecord.to_dict() keys.
OBSERVATION_COLUMNS: list[str] = [
    "observation_id",
    "storm_id",
    "modality",
    "source",
    "sensor",
    "product",
    "processing_level",
    "acquisition_start",
    "acquisition_end",
    "product_created",
    "available_at",
    "uri",
    "center_lat",
    "center_lon",
    "center_source",
    "is_center_causal",
    "height",
    "width",
    "coverage_fraction",
    "channels",
    "channel_mask",
    "quality_flags",
    "provenance",
]

EXCLUSION_COLUMNS: list[str] = ["uri", "modality", "reason", "detail"]

# GEO: 20230928060020_AL182023_[+15.622deg_-44.510deg]_512_patch.nc
_GEO_RE = re.compile(
    r"^(\d{14})_([A-Z]{2}\d{6})_\[([-+]?\d+\.\d+)deg_([-+]?\d+\.\d+)deg\]_(\d+)_patch\.nc$"
)
# PMW overpass: TCPRIMED_v01r01-final_AL182023_AMSR2_GCOMW1_060451_20230928161932.nc
_PMW_RE = re.compile(
    r"^TCPRIMED_v01r01-(final|preliminary)_([A-Z]{2}\d{6})_"
    r"([A-Z0-9]+)_([A-Z0-9]+)_(\d+)_(\d{14})\.nc$"
)
# PMW environment file (one per storm; carries best-track metadata -> excluded).
_PMW_ENV_RE = re.compile(
    r"^TCPRIMED_v01r01-(final|preliminary)_([A-Z]{2}\d{6})_env_s(\d{14})_e(\d{14})\.nc$"
)
# SAR OWV: rcm1-sclnd-owi-cm-20240620t004603-20240620t004719-00003-xxxxx_ll_gd.nc
_SAR_RE = re.compile(
    r"^([a-z0-9]+)-([a-z0-9]+)-owi-cm-(\d{8}[Tt]\d{6})-(\d{8}[Tt]\d{6})"
    r"-(\d+)-([A-Za-z0-9]+)_ll_gd\.nc$"
)


class FilenameParseError(ValueError):
    """Raised when a product filename cannot be parsed (kept for callers/tests)."""


@dataclass(frozen=True)
class ExclusionRecord:
    """A product deliberately left out of the manifest, with a recorded reason."""

    uri: str
    modality: str
    reason: str
    detail: str = ""


@dataclass(frozen=True)
class IndexerConfig:
    """Where to scan and where the manifest for this run is written.

    ``inspections_path`` optionally points at a completed ``inspections.json`` artifact
    (from :mod:`aifs_tcint.observations.inspect_nc`) used for matched records. When ``None``
    (the default) the manifest is the un-enriched provisional product index and behavior
    is unchanged. Enrichment populates only semantically-proven fields; see
    :mod:`aifs_tcint.observations.enrich`.
    """

    data_root: Path
    modalities: tuple[str, ...] = ("geo", "pmw", "sar")
    output_dir: Path = field(default_factory=lambda: Path("outputs/manifests"))
    inspections_path: Path | None = None
    include_derived_exclusions: bool = False


@dataclass(frozen=True)
class ManifestResult:
    """In-memory manifest plus the audit summary. ``write_manifest`` persists it."""

    run_id: str
    data_root: str
    observations: list[ObservationRecord]
    exclusions: list[ExclusionRecord]
    output_dir: Path
    audit: dict


def _parse_compact_utc(s: str) -> datetime:
    """Parse ``YYYYMMDDHHMMSS`` or ``YYYYMMDDTHHMMSS`` into an aware UTC datetime."""
    s = s.strip()
    digits = s.replace("T", "").replace("t", "")
    if len(digits) == 14 and digits.isdigit():
        return datetime.strptime(digits, "%Y%m%d%H%M%S").replace(tzinfo=UTC)
    raise FilenameParseError(f"unrecognized compact timestamp: {s!r}")


def _hash8(text: str) -> str:
    """Return a compact digest for stable observation identifiers."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


def _rel_uri(path: Path, root: Path) -> str:
    """Express the source product path relative to the data directory."""
    return path.relative_to(root).as_posix()


def _obs_id(modality: Modality, storm_id: str, acq_end: datetime, uri: str) -> str:
    """Derive a stable identifier from product metadata."""
    return f"{modality.value}-{storm_id}-{acq_end:%Y%m%dT%H%M%SZ}-{_hash8(uri)}"


def _provenance(parse_source: str, **extra: object) -> dict[str, object]:
    """Describe the product and the evidence used to identify it."""
    return {
        "indexer": "aifs_tcint.manifest",
        "indexer_version": INDEXER_VERSION,
        "parse_source": parse_source,
        "netcdf_inspected": False,
        **extra,
    }


def _geo_record(path: Path, root: Path) -> ObservationRecord | ExclusionRecord:
    """Index a geostationary satellite product."""
    filename = path.name.strip()
    m = _GEO_RE.match(filename)
    if not m:
        return ExclusionRecord(
            uri=_rel_uri(path, root),
            modality="geo",
            reason="unparseable_filename",
            detail=f"no match: {path.name}",
        )
    ts, storm_id, lat_s, lon_s, size_s = m.groups()
    acq = _parse_compact_utc(ts)
    size = int(size_s)
    uri = _rel_uri(path, root)
    source_tree = next(
        (
            part
            for part in path.relative_to(root).parts
            if part in {"goes-east", "goes-west", "himawari"}
        ),
        "goes-east",
    )
    source, sensor = {
        "goes-east": ("GOES-East_ABI", "ABI"),
        "goes-west": ("GOES-West_ABI", "ABI"),
        "himawari": ("Himawari_AHI", "AHI"),
    }[source_tree]
    return ObservationRecord(
        observation_id=_obs_id(Modality.GEO, storm_id, acq, uri),
        storm_id=storm_id,
        modality=Modality.GEO,
        source=source,
        sensor=sensor,
        product="CMI",
        processing_level="L2",
        acquisition_start=acq,
        acquisition_end=acq,
        uri=uri,
        center_lat=float(lat_s),
        center_lon=float(lon_s),
        center_source="filename_unknown",  # A4: unaudited; NOT claimed causal
        height=size,
        width=size,
        channels=[f"C{i:02d}" for i in range(1, 17)],
        # available_at deliberately None: filename timestamp is unverified, so setting it
        # would let select_available consume an unverified time as causal availability.
        provenance=_provenance(
            "filename",
            storm_id=storm_id,
            source_tree=source_tree,
            scan_time=ts,
            filename_whitespace_normalized=filename != path.name,
            center_note="filename center unaudited (assumption A4)",
            channels_note="16-band ABI/AHI spec default; not verified from file contents",
            availability_note="available_at undetermined; filename timestamp unverified",
        ),
    )


def _pmw_record(path: Path, root: Path) -> ObservationRecord | ExclusionRecord:
    """Index a passive microwave product."""
    if _PMW_ENV_RE.match(path.name):
        return ExclusionRecord(
            uri=_rel_uri(path, root),
            modality="pmw",
            reason="env_file_not_overpass",
            detail="TC-PRIMED environment file, not an overpass; carries best-track "
            "storm metadata (project_context.md §4)",
        )
    m = _PMW_RE.match(path.name)
    if not m:
        return ExclusionRecord(
            uri=_rel_uri(path, root),
            modality="pmw",
            reason="unparseable_filename",
            detail=f"no match: {path.name}",
        )
    level, storm_id, sensor, platform, pass_no, ts = m.groups()
    acq = _parse_compact_utc(ts)
    uri = _rel_uri(path, root)
    return ObservationRecord(
        observation_id=_obs_id(Modality.PMW, storm_id, acq, uri),
        storm_id=storm_id,
        modality=Modality.PMW,
        source=f"{sensor}_{platform}",
        sensor=sensor,
        product="TC-PRIMED",
        processing_level=level,
        acquisition_start=acq,
        acquisition_end=acq,
        uri=uri,
        center_lat=0.0,
        center_lon=0.0,
        center_source="filename_unknown",  # no center in filename; NOT claimed causal
        channels=[],  # 37H/37V/89H/89V require NetCDF inspection (deferred)
        # available_at deliberately None: filename timestamp is unverified, so setting it
        # would let select_available consume an unverified time as causal availability.
        provenance=_provenance(
            "filename",
            storm_id=storm_id,
            sensor=sensor,
            platform=platform,
            pass_number=pass_no,
            overpass_time=ts,
            processing_status=level,
            center_note="no center in filename; causal centering at Phase 2 crop extraction",
            channels_note="channels require NetCDF inspection (deferred)",
            availability_note="available_at undetermined; filename timestamp unverified",
        ),
    )


def _sar_record(path: Path, root: Path) -> ObservationRecord | ExclusionRecord:
    """Index a synthetic aperture radar product."""
    m = _SAR_RE.match(path.name)
    if not m:
        return ExclusionRecord(
            uri=_rel_uri(path, root),
            modality="sar",
            reason="unparseable_filename",
            detail=f"no match: {path.name}",
        )
    sensor, beam, start_s, end_s, _rev, _uid = m.groups()
    acq_start = _parse_compact_utc(start_s)
    acq_end = _parse_compact_utc(end_s)
    storm_id = path.parent.name
    uri = _rel_uri(path, root)
    return ObservationRecord(
        observation_id=_obs_id(Modality.SAR, storm_id, acq_end, uri),
        storm_id=storm_id,
        modality=Modality.SAR,
        source=f"{sensor.upper()}_SAR",
        sensor=sensor.upper(),
        product="owi-cm",
        processing_level="L2",
        acquisition_start=acq_start,
        acquisition_end=acq_end,
        uri=uri,
        center_lat=0.0,
        center_lon=0.0,
        center_source="filename_unknown",  # no center in filename; NOT claimed causal
        channels=[],
        # available_at deliberately None: filename timestamp is unverified, so setting it
        # would let select_available consume an unverified time as causal availability.
        provenance=_provenance(
            "filename",
            storm_id=storm_id,
            sensor=sensor,
            beam=beam,
            acq_start=start_s,
            acq_end=end_s,
            center_note="no center in filename; causal centering at Phase 2 crop extraction",
            nwp_note="ancillary_wind (ECMWF/NWP) excluded from inputs (project_context §4)",
            availability_note="available_at undetermined; filename timestamp unverified",
        ),
    )


_PARSERS: dict[str, Callable[[Path, Path], ObservationRecord | ExclusionRecord]] = {
    "geo": _geo_record,
    "pmw": _pmw_record,
    "sar": _sar_record,
}


def _walk_products(modality_dir: Path) -> Iterator[Path]:
    """Walk products."""
    if not modality_dir.is_dir():
        return
    yield from sorted(modality_dir.rglob("*.nc"))


def parse_product_file(
    path: str | Path,
    data_root: str | Path,
    *,
    modality: str,
) -> ObservationRecord | ExclusionRecord:
    """Parse one explicitly selected product without scanning its source tree.

    This is the bounded counterpart to :func:`build_manifest`. It is used by the
    temporal provenance audit so an explicit sample can reuse the canonical filename
    parser without rescanning the completed full-tree inspection artifact or manifest.
    """
    root = confine(data_root, must_exist=True)
    product_path = confine(path, must_exist=True)
    if modality not in _PARSERS:
        raise ValueError(f"unknown modality {modality!r}")
    try:
        product_path.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"product {path!r} is outside data root {data_root!r}") from exc
    return _PARSERS[modality](product_path, root)


def build_manifest(config: IndexerConfig, *, run_id: str) -> ManifestResult:
    """Scan the configured data root and build the in-memory manifest.

    Pure computation: writes nothing. ``write_manifest`` persists the result so this
    function stays easy to unit-test.

    When ``config.inspections_path`` is set, a completed ``inspections.json`` is joined
    onto records by relative URI (:mod:`aifs_tcint.observations.enrich`). Enrichment
    only populates semantically-proven fields and preserves identity, acquisition times,
    center, availability, and coverage; the default (no inspections) is unchanged.
    """
    root = confine(config.data_root, must_exist=True)
    observations: list[ObservationRecord] = []
    exclusions: list[ExclusionRecord] = []
    scanned_dirs: list[tuple[str, str]] = []
    for modality in config.modalities:
        if modality not in _PARSERS:
            raise ValueError(f"unknown modality {modality!r}")
        parser = _PARSERS[modality]
        for relative_dir in MODALITY_SOURCE_DIRS[modality]:
            modality_dir = root / relative_dir
            if not modality_dir.is_dir():
                continue
            scanned_dirs.append((modality, relative_dir))
            for path in _walk_products(modality_dir):
                result = parser(path, root)
                if isinstance(result, ObservationRecord):
                    observations.append(result)
                else:
                    exclusions.append(result)

    if config.include_derived_exclusions:
        for modality, relative_dirs in DERIVED_PRODUCT_DIRS.items():
            for relative_dir in relative_dirs:
                product_dir = root / relative_dir
                if not product_dir.is_dir():
                    continue
                scanned_dirs.append((modality, relative_dir))
                for path in _walk_products(product_dir):
                    exclusions.append(
                        ExclusionRecord(
                            uri=_rel_uri(path, root),
                            modality=modality,
                            reason=DERIVED_PRODUCT_EXCLUSION_REASON,
                            detail=(
                                "SAR-derived cyclone crop product; not an operational-fix "
                                "feed and not a model-input observation tree"
                            ),
                        )
                    )

    enrichment = None
    if config.inspections_path is not None:
        from .enrich import enrich_observations, load_compact_inspections

        inspections = load_compact_inspections(config.inspections_path)
        enrichment = enrich_observations(observations, inspections)
        observations = enrichment.observations

    audit = _build_audit(
        run_id=run_id,
        data_root=str(root),
        modalities=config.modalities,
        observations=observations,
        exclusions=exclusions,
        scanned_dirs=scanned_dirs,
        include_derived_exclusions=config.include_derived_exclusions,
    )
    if enrichment is not None:
        audit["enrichment"] = enrichment.audit_section(config.inspections_path)
        audit["totals"]["enriched"] = enrichment.summary["matched_count"]
        audit["product_note"] = (
            audit["product_note"]
            + " Enrichment (inspections.json) populated channels/channel_mask/product/"
            "product_created/height/width for matched records; quality/mask field names "
            "are recorded in provenance only (quality_flags preserved empty); see "
            "'enrichment'."
        )
    return ManifestResult(
        run_id=run_id,
        data_root=str(root),
        observations=observations,
        exclusions=exclusions,
        output_dir=config.output_dir,
        audit=audit,
    )


def _build_audit(
    *,
    run_id: str,
    data_root: str,
    modalities: tuple[str, ...],
    observations: list[ObservationRecord],
    exclusions: list[ExclusionRecord],
    scanned_dirs: list[tuple[str, str]],
    include_derived_exclusions: bool,
) -> dict:
    """Build audit."""
    source_rows = [r.uri for r in observations] + [e.uri for e in exclusions]
    source_reconciliation: list[dict[str, object]] = []
    for modality, relative_dir in scanned_dirs:
        prefix = relative_dir.rstrip("/") + "/"
        source_files = sum(uri.startswith(prefix) for uri in source_rows)
        observation_files = sum(r.uri.startswith(prefix) for r in observations)
        exclusion_files = sum(e.uri.startswith(prefix) for e in exclusions)
        source_reconciliation.append(
            {
                "directory": relative_dir,
                "modality": modality,
                "source_files": source_files,
                "observations": observation_files,
                "exclusions": exclusion_files,
                "reconciles": source_files == observation_files + exclusion_files,
            }
        )
    source_files_by_modality: dict[str, int] = {}
    for row in source_reconciliation:
        modality = str(row["modality"])
        source_files_by_modality[modality] = source_files_by_modality.get(modality, 0) + int(
            row["source_files"]
        )
    by_modality: dict[str, dict[str, int]] = {}
    for mod in ("geo", "pmw", "sar"):
        recs = [r for r in observations if r.modality.value == mod]
        excs = [e for e in exclusions if e.modality == mod]
        by_modality[mod] = {
            "observations": len(recs),
            "exclusions": len(excs),
            "source_files": source_files_by_modality.get(mod, 0),
            "causal_centers": sum(1 for r in recs if r.is_center_causal),
            "noncausal_centers": sum(1 for r in recs if not r.is_center_causal),
        }
    storms = {r.storm_id for r in observations}
    excl_by_reason: dict[str, int] = {}
    for e in exclusions:
        excl_by_reason[e.reason] = excl_by_reason.get(e.reason, 0) + 1
    causal = sum(1 for r in observations if r.is_center_causal)
    noncausal = sum(1 for r in observations if not r.is_center_causal)
    return {
        "indexer_version": INDEXER_VERSION,
        "run_id": run_id,
        "data_root": data_root,
        "product": "provisional_product_index",
        "product_note": (
            "Filename-based provisional product index, NOT the canonical causal manifest. "
            "GEO/PMW filename timestamps are NOT verified as acquisition start/end; they "
            "are stored as PROVISIONAL acquisition_start/end and provenance only. "
            "available_at is deliberately None: the filename timestamps are unverified, so "
            "select_available excludes every provisional record until a verified "
            "AvailabilityScenario is applied. product_created is missing. "
            "channels/quality/coverage are not inspected. Center provenance is unknown "
            "(A4). Toy reconciliation is evidence for discovered filename counts only."
        ),
        "modalities_scanned": list(modalities),
        "modality_dirs": dict(MODALITY_DIRS),
        "modality_source_dirs": {
            modality: list(MODALITY_SOURCE_DIRS[modality]) for modality in modalities
        },
        "derived_product_dirs": {
            modality: list(dirs) for modality, dirs in DERIVED_PRODUCT_DIRS.items()
        },
        "include_derived_exclusions": include_derived_exclusions,
        "source_reconciliation": source_reconciliation,
        "source_reconciliation_totals": {
            "source_files": sum(int(row["source_files"]) for row in source_reconciliation),
            "observations": len(observations),
            "exclusions": len(exclusions),
            "all_directories_reconcile": all(
                bool(row["reconciles"]) for row in source_reconciliation
            ),
            "all_records_reconcile": sum(
                int(row["source_files"]) for row in source_reconciliation
            )
            == len(observations) + len(exclusions),
        },
        "filename_normalization": {
            "geo_surrounding_whitespace_records": sum(
                bool(r.provenance.get("filename_whitespace_normalized", False))
                for r in observations
            ),
            "note": (
                "Only surrounding whitespace is stripped for GEO filename parsing; the "
                "original relative URI is preserved."
            ),
        },
        "quarantined_dirs_not_scanned": list(QUARANTINED_DIRS),
        "availability_basis": "undetermined",
        "availability_note": (
            "available_at is None for every provisional record. The filename timestamps "
            "are unverified, so setting available_at would let select_available consume an "
            "unverified time as causal availability. The filename times are retained only "
            "as provisional acquisition_start/end fields and provenance. Availability is "
            "assigned when a verified AvailabilityScenario is applied (later Phase 1+); "
            "until then select_available returns no provisional records."
        ),
        "totals": {
            "observations": len(observations),
            "exclusions": len(exclusions),
            "storms": len(storms),
            "available_at_set": sum(1 for r in observations if r.available_at is not None),
        },
        "by_modality": by_modality,
        "center_audit": {
            "causal_centers": causal,
            "noncausal_centers": noncausal,
            "causal_centering_claim": "none",
            "note": (
                "GEO filename centers are unaudited (assumption A4); PMW/SAR filenames "
                "carry no center. Every record is tagged filename_unknown. No causal "
                "centering is claimed; causal crop centers are resolved at Phase 2 from "
                "operational fixes / the AIFS track."
            ),
        },
        "exclusions_by_reason": excl_by_reason,
        "not_implemented": [
            "causal crop centering (GEO filename center audit)",
            "NetCDF content inspection (channels/quality/coverage)",
            "ERA5 / AIFS / IBTrACS target indexing",
            "pseudo-operational availability scenarios (derived from this base manifest)",
        ],
    }


def _write_csv_atomic(path: Path, rows: list[dict], columns: list[str]) -> None:
    """Write CSV atomic."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def _write_json_atomic(path: Path, payload: dict) -> None:
    """Write JSON atomic."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _manifest_audit_text(audit: dict) -> str:
    """Render the compact human-readable manifest reconciliation audit."""
    totals = audit["totals"]
    lines = [
        "AIFS-TCINT manifest audit",
        f"product: {audit['product']}",
        f"data_root: {audit['data_root']}",
        f"observations: {totals['observations']}",
        f"exclusions: {totals['exclusions']}",
        f"storms: {totals['storms']}",
        f"available_at_set: {totals['available_at_set']}",
        "source reconciliation:",
    ]
    for row in audit["source_reconciliation"]:
        lines.append(
            f"  {row['directory']} ({row['modality']}): "
            f"source={row['source_files']} observations={row['observations']} "
            f"exclusions={row['exclusions']} reconciles={row['reconciles']}"
        )
    lines.extend(
        [
            "exclusions by reason:",
            *[
                f"  {reason}: {count}"
                for reason, count in sorted(audit["exclusions_by_reason"].items())
            ],
            "center audit:",
            f"  causal_centers: {audit['center_audit']['causal_centers']}",
            f"  noncausal_centers: {audit['center_audit']['noncausal_centers']}",
            f"  causal_centering_claim: {audit['center_audit']['causal_centering_claim']}",
            "AUDIT_COMPLETE",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_text_atomic(path: Path, text: str) -> None:
    """Write text atomic."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_manifest(result: ManifestResult) -> dict[str, Path]:
    """Persist manifest CSVs plus machine and human-readable audits atomically.

    Each file is written to a sibling ``.tmp`` and ``os.replace``-d into place so an
    interrupted run never leaves a corrupt half-file (atomic-file integrity). ``audit.json``
    is removed FIRST and written LAST: its presence is the completion marker, so a directory
    lacking ``audit.json`` is incomplete (incomplete-run detection). Removing it before the
    rewrite ensures a stale completion marker from a prior completed write cannot survive
    while observations/exclusions are being replaced on a rerun into the same directory; a
    failed rewrite therefore cannot appear complete.

    This provides atomic-file integrity and incomplete-run detection. It is NOT safe
    resumption: the CLI always allocates a fresh run directory, and explicit ``--resume``
    with config/input fingerprint validation is not implemented.

    The output directory is workspace-confined here (not just at the CLI boundary): a
    ``PathConfinementError`` is raised if ``result.output_dir`` resolves outside the
    workspace root, so this public write boundary cannot be used to write outside it.
    """
    if LEAKAGE_COLUMNS & set(OBSERVATION_COLUMNS):
        raise AssertionError("leakage column present in OBSERVATION_COLUMNS")
    out = confine(result.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Remove any stale completion marker FIRST so a failed rewrite cannot appear complete.
    # If this is a fresh directory there is no audit.json to remove; ignore that case.
    audit_path = out / "audit.json"
    audit_txt_path = out / "audit.txt"
    audit_path.unlink(missing_ok=True)
    audit_txt_path.unlink(missing_ok=True)
    _write_csv_atomic(
        out / "observations.csv",
        [r.to_dict() for r in result.observations],
        OBSERVATION_COLUMNS,
    )
    _write_csv_atomic(
        out / "exclusions.csv",
        [asdict(e) for e in result.exclusions],
        EXCLUSION_COLUMNS,
    )
    _write_text_atomic(audit_txt_path, _manifest_audit_text(result.audit))
    # Written last: presence of audit.json marks a complete directory.
    _write_json_atomic(audit_path, result.audit)
    return {
        "observations": out / "observations.csv",
        "exclusions": out / "exclusions.csv",
        "audit_txt": audit_txt_path,
        "audit": audit_path,
    }
