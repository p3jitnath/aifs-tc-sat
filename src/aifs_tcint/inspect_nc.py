"""Metadata-only NetCDF content inspection for the canonical manifest (PLAN.md Phase 1).

This is a building block toward the canonical causal manifest. The filename-based
``aifs_tcint.manifest`` indexer records product identity and *provisional* filename
timestamps but leaves channels, quality/mask fields, coverage, ``product_created``, and
exclusion flags un-inspected (its ``audit.json`` lists "NetCDF content inspection" under
``not_implemented``). This module closes that gap for the actual observation modalities
without overclaiming causality.

What it records per file (the contract asked for by Phase 1):

- modality / product (product derived from content; modality passed or inferred)
- dimensions and variables (full group-aware inventory, metadata only)
- coordinates and spatial coordinate fields
- time / coverage metadata when present (raw strings + tiny scalar values; never parsed
  into datetimes here, so no deprecation-prone ``num2date``)
- quality / mask fields
- safe channel candidates (GEO CMI band labels; PMW brightness-temperature vars per
  swath; SAR retrieved 10 m wind field)
- excluded fields with reasons (IBTrACS target/position/structure, best-track-derived
  storm metadata, SAR ancillary NWP wind)

Honest limitations (do not read past these):

- METADATA ONLY. Variable values are never loaded except for a few explicitly named
  tiny (<= ``_MAX_READ_ELEMS``) label / coordinate / scalar variables (GEO ``channel``,
  ``time``, PMW ``coverage_fraction``, SAR ``percent_outside``). 2D+ field arrays and
  leakage scalars (target/position values) are never read.
- No causal center is ever claimed. GEO centers come from the filename (assumption A4,
  unaudited); PMW ``overpass_storm_metadata`` centers are best-track-derived and excluded;
  SAR ``owi-ca`` centers are SAR/IBTrACS-derived and excluded. ``is_center_causal`` is
  always ``False`` from content inspection alone.
- Excluded fields are RECORDED with a reason for auditability; they are never exposed as
  inputs. A guard raises ``InspectionError`` if ``safe_channel_candidates`` overlaps
  ``excluded_fields`` or contains an IBTrACS/NWP/best-track marker; it raises (not
  ``assert``) so it survives ``python -O``.
- Time values are recorded as raw ints with their ``units`` string; conversion to datetime
  is left to the manifest/availability layer (avoids ``netCDF4.num2date`` deprecation).
- This inspector does NOT assign ``available_at``, extract crops, or modify
  ``ObservationRecord``. Wiring it into the manifest indexer is future Phase 1 work.
- ``cyclobs/l2-sar-fix`` is a SAR product type (``owi-ca``), NOT an operational-fix source.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .paths import confine

# Only variables this small may have their values read (channel labels, time, coverage
# fraction, percent scalars). Anything larger is metadata-only. This is the hard guard
# that keeps the inspector from loading field arrays.
_MAX_READ_ELEMS = 1024

INSPECTOR_VERSION = "0.0.1-inspect"

# The ``product`` value written into every inspection ``audit.json``. Identifies an
# audit as a completed netCDF-content-inspection run (consumed by
# :mod:`aifs_tcint.enrich` to validate the completion marker). Do not change without
# updating the enrichment validation that reads it.
INSPECTION_AUDIT_PRODUCT = "netcdf_content_inspection"

# Root global attributes worth recording when present (deterministic, auditable subset).
_CURATED_GLOBAL_ATTRS: tuple[str, ...] = (
    "Conventions",
    "title",
    "institution",
    "license",
    "date_created",
    "date_issued",
    "date_modified",
    "product_version",
    "platform_ID",
    "orbital_slot",
    "instrument_type",
    "scene_id",
    "dataset_name",
    "spatial_resolution",
    "time_coverage_start",
    "time_coverage_end",
    "measurementDate",
    "l2ProcessingUtcTime",
    "sourceProduct",
    "missionName",
    "instrument",
    "platform",
    "polarization",
    "coverage",
    "footprint",
    "data_groups",
    "Storm ID",
    "Track source file",
    "Source satellite file",
    "Satellite mission",
    "Algorithm version",
    "CyclObs version",
    "automated_tropical_cyclone_forecasting_system_storm_identifier",
)

# Variable attributes worth recording when present.
_CURATED_VAR_ATTRS: tuple[str, ...] = (
    "long_name",
    "standard_name",
    "units",
    "description",
    "comment",
    "valid_range",
    "flag_values",
    "flag_meanings",
    "coordinates",
    "grid_mapping",
    "_FillValue",
)

# Coordinate-like variable names / standard names (for the generic `coordinates` field).
_COORD_NAMES: frozenset[str] = frozenset(
    {
        "time",
        "t",
        "latitude",
        "longitude",
        "lat",
        "lon",
        "x",
        "y",
        "ScanTime",
        "angle_bins",
        "quad",
        "channel",
    }
)
_COORD_STD_NAMES: frozenset[str] = frozenset(
    {"time", "latitude", "longitude", "projection_x_coordinate", "projection_y_coordinate"}
)
_SPATIAL_NAMES: frozenset[str] = frozenset({"latitude", "longitude", "lat", "lon", "x", "y"})
_SPATIAL_STD_NAMES: frozenset[str] = frozenset(
    {"latitude", "longitude", "projection_x_coordinate", "projection_y_coordinate"}
)

# Exclusion reasons (auditable taxonomy).
REASON_NWP_ANCILLARY = "nwp_ancillary"
REASON_IBTRACS_TARGET = "ibtracs_target"
REASON_IBTRACS_POSITION = "ibtracs_position"
REASON_IBTRACS_STRUCTURE = "ibtracs_structure"
REASON_IBTRACS_METADATA = "ibtracs_metadata"
REASON_IBTRACS_DERIVED = "ibtracs_derived"
REASON_SAR_DERIVED_POSITION = "sar_derived_position"
REASON_BEST_TRACK_POSITION = "best_track_position"
REASON_BEST_TRACK_TARGET = "best_track_target"
REASON_FUTURE_INTENSITY = "future_intensity_leakage"
REASON_BEST_TRACK_MOTION = "best_track_motion"
REASON_BEST_TRACK_METADATA = "best_track_metadata"

# IBTrACS sub-reason mapping (SAR owi-ca `_ibt` / `_ibt+` fields).
_IBTRACS_TARGET_VARS: frozenset[str] = frozenset({"msw_ibt", "mslp_ibt"})
_IBTRACS_POSITION_VARS: frozenset[str] = frozenset(
    {"lon_storm_center_ibt", "lat_storm_center_ibt"}
)
_IBTRACS_STRUCTURE_VARS: frozenset[str] = frozenset(
    {"rmw_ibt", "r64_geo_quadrant_ibt", "r50_geo_quadrant_ibt", "r34_geo_quadrant_ibt"}
)
_IBTRACS_METADATA_VARS: frozenset[str] = frozenset(
    {
        "storm_cat_ibt",
        "storm_speed_ibt",
        "storm_dir_ibt",
        "dist_to_coast_ibt",
        "dist_to_acquisition_ibt",
        "storm_id_ibt",
    }
)

# PMW overpass_storm_metadata best-track-derived fields.
_PMW_BEST_TRACK_POSITION: frozenset[str] = frozenset({"storm_latitude", "storm_longitude"})
_PMW_BEST_TRACK_TARGET: frozenset[str] = frozenset({"intensity", "central_min_pressure"})
_PMW_FUTURE_INTENSITY: frozenset[str] = frozenset(
    {"intensity_change", "intensity_change_times"}
)
_PMW_BEST_TRACK_MOTION: frozenset[str] = frozenset(
    {
        "storm_speed",
        "storm_heading",
        "storm_speed_meridional_component",
        "storm_speed_zonal_component",
    }
)
_PMW_BEST_TRACK_METADATA: frozenset[str] = frozenset({"development_level", "distance_to_land"})

# PLAN.md names four common PMW channels. The source products use slightly different
# frequency labels; selection records the actual field and the declared alias instead
# of renaming or filling a field. SSMIS's 91.665 GHz channel is the declared ~89 GHz
# alias; the exact source frequency remains in ``channel_selection`` for auditability.
PMW_CANONICAL_CHANNELS: tuple[str, ...] = ("37H", "37V", "89H", "89V")
_PMW_SENSOR_RULES: dict[str, dict[str, tuple[str, ...]]] = {
    "AMSR2": {
        "37": ("36.5", "36.64", "37.0"),
        "89": ("A89.0", "89.0", "B89.0"),
    },
    "GMI": {
        "37": ("36.64", "36.5", "37.0"),
        "89": ("89.0", "A89.0", "B89.0"),
    },
    "SSMIS": {
        "37": ("37.0", "36.5", "36.64"),
        "89": ("91.665",),
    },
}


class InspectionError(RuntimeError):
    """Report a file that cannot be safely inspected.

    This includes missing, corrupt, non-NetCDF, or unknown-modality files and leakage
    guard violations.
    """


@dataclass(frozen=True)
class FileInspection:
    """Deterministic, JSON-serializable content metadata for one observation file.

    Fields map 1:1 to the Phase 1 inspector contract (see module docstring).
    ``excluded_fields`` maps a qualified variable name to an exclusion reason; those
    variables must never be used as model inputs. ``safe_channel_candidates`` is the
    modality's safe observation channel/field set and is guaranteed disjoint from
    ``excluded_fields``.
    """

    uri: str
    modality: str
    product: str
    format: str
    global_attrs: dict[str, object]
    dimensions: list[dict]
    variables: list[dict]
    coordinates: list[str]
    time_metadata: dict[str, object]
    coverage_metadata: dict[str, object]
    quality_mask_fields: list[str]
    spatial_coordinate_fields: list[str]
    safe_channel_candidates: list[str]
    excluded_fields: dict[str, str]
    center_source: str
    is_center_causal: bool
    selected_channel_candidates: list[str] = field(default_factory=list)
    channel_mask: dict[str, bool] = field(default_factory=dict)
    channel_selection: dict[str, dict[str, object]] = field(default_factory=dict)
    provenance: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Serialize file metadata to a JSON-compatible mapping."""
        return asdict(self)


# Path-component -> modality, for inferring modality from a file's location. Broader than
# ``manifest.MODALITY_DIRS`` (which scans only goes-east) so the inspector works on the
# full product tree too.
_PATH_TO_MODALITY: dict[str, str] = {
    "goes-east": "geo",
    "goes-west": "geo",
    "himawari": "geo",
    "tc-primed": "pmw",
    "cyclobs": "sar",
}

_SUPPORTED_MODALITIES: frozenset[str] = frozenset({"geo", "pmw", "sar"})

# Content inspection covers both usable SAR OWV products and the separately audited
# SAR-derived ``l2-sar-fix`` tree. The latter is inspected to prove its provenance and
# exclusions, never promoted to an operational-fix modality.
INSPECTION_SOURCE_DIRS: dict[str, tuple[str, ...]] = {
    "geo": ("goes-east", "goes-west", "himawari"),
    "pmw": ("tc-primed",),
    "sar": ("cyclobs/l2-sar-ovw", "cyclobs/l2-sar-fix"),
}


def infer_modality(path: Path, data_root: Path) -> str:
    """Infer modality from the file's path relative to the data root.

    Returns ``"geo"``/``"pmw"``/``"sar"``. Raises ``InspectionError`` if no known
    modality directory is a path component.
    """
    p = confine(path)
    root = confine(data_root)
    try:
        rel = p.relative_to(root)
    except ValueError as exc:
        raise InspectionError(f"path {path!r} is outside data root {data_root!r}") from exc
    for part in rel.parts:
        if part in _PATH_TO_MODALITY:
            return _PATH_TO_MODALITY[part]
    raise InspectionError(
        f"cannot infer modality from path {path!r} relative to {data_root!r}"
    )


def discover_netcdf_files(
    data_root: Path | str,
    *,
    modalities: tuple[str, ...] = ("geo", "pmw", "sar"),
) -> list[Path]:
    """Discover all authoritative NetCDF product files for a full-tree audit.

    Discovery is deterministic and confined to the declared product directories. It
    includes SAR-derived ``l2-sar-fix`` files because content inspection audits their
    leakage fields; later manifest construction records that tree as excluded.
    Missing product directories are reported in the caller's audit through the source
    counts rather than treated as an implicit recursive scan of unrelated data.
    """
    root = confine(data_root, must_exist=True)
    unknown = set(modalities) - _SUPPORTED_MODALITIES
    if unknown:
        raise InspectionError(f"unsupported modalities for discovery: {sorted(unknown)}")
    paths: list[Path] = []
    for modality in modalities:
        for relative_dir in INSPECTION_SOURCE_DIRS[modality]:
            product_dir = root / relative_dir
            if product_dir.is_dir():
                paths.extend(sorted(product_dir.rglob("*.nc")))
    return sorted(set(paths))


def inspect_file(path: Path | str, modality: str, data_root: Path | str) -> FileInspection:
    """Inspect one NetCDF file and return deterministic content metadata.

    ``modality`` must be one of geo/pmw/sar. ``data_root`` is the workspace data root
    used to compute the relative ``uri``. The file is opened read-only and only
    metadata + explicitly-named tiny variables are read (see module docstring).
    """
    root = confine(data_root, must_exist=True)
    p = confine(path, must_exist=True)
    if modality not in _SUPPORTED_MODALITIES:
        raise InspectionError(f"unsupported modality {modality!r}")
    try:
        uri = p.relative_to(root).as_posix()
    except ValueError as exc:
        raise InspectionError(f"file {path!r} is not under data root {data_root!r}") from exc

    # netCDF4 imports numpy/OpenBLAS lazily. A full-tree process pool must not make each
    # worker create a large BLAS thread team for this metadata-only workload.
    for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(variable, "1")
    from netCDF4 import Dataset  # imported lazily so module import stays side-effect-free

    try:
        ds = Dataset(p, "r")
    except OSError as exc:
        raise InspectionError(f"cannot open NetCDF file {path!r}: {exc}") from exc
    try:
        raw = _collect(ds)
        extractor = _EXTRACTORS[modality]
        ext = extractor(ds, raw)
    except OSError as exc:
        raise InspectionError(f"cannot read NetCDF file {path!r}: {exc}") from exc
    finally:
        ds.close()

    excluded = ext["excluded_fields"]
    safe = ext["safe_channel_candidates"]
    _check_no_exposed_exclusions(safe, excluded)
    selected = list(ext.get("selected_channel_candidates", safe))
    channel_mask = dict(ext.get("channel_mask", {}))
    channel_selection = dict(ext.get("channel_selection", {}))

    return FileInspection(
        uri=uri,
        modality=modality,
        product=ext["product"],
        format="NetCDF4",
        global_attrs=raw["global_attrs"],
        dimensions=raw["dimensions"],
        variables=raw["variables"],
        coordinates=ext["coordinates"],
        time_metadata=ext["time_metadata"],
        coverage_metadata=ext["coverage_metadata"],
        quality_mask_fields=ext["quality_mask_fields"],
        spatial_coordinate_fields=ext["spatial_coordinate_fields"],
        safe_channel_candidates=safe,
        excluded_fields=excluded,
        center_source=ext["center_source"],
        is_center_causal=False,  # content inspection never claims a causal center
        selected_channel_candidates=selected,
        channel_mask=channel_mask,
        channel_selection=channel_selection,
        provenance=ext["provenance"],
    )


def inspect_files(
    paths: list[Path | str],
    data_root: Path | str,
    *,
    modality: str | None = None,
) -> list[FileInspection]:
    """Inspect a bounded list of files. ``modality`` applies to all if given, else inferred.

    Per-file inspection errors are raised. Callers wrapping a batch (e.g. the CLI) should
    catch ``InspectionError`` per file to produce partial results with recorded errors.
    """
    root = confine(data_root, must_exist=True)
    results: list[FileInspection] = []
    for p in paths:
        mod = modality if modality is not None else infer_modality(Path(p), root)
        results.append(inspect_file(p, mod, root))
    return results


def inspect_path(
    path: Path | str,
    data_root: Path | str,
    modality: str | None = None,
) -> tuple[FileInspection | None, dict[str, str] | None]:
    """Inspect one path while converting ordinary file failures to an audit record."""
    try:
        root = confine(data_root, must_exist=True)
        candidate = confine(path, must_exist=True)
        selected_modality = modality or infer_modality(candidate, root)
        return inspect_file(candidate, selected_modality, root), None
    except (InspectionError, FileNotFoundError) as exc:
        return None, {"uri": str(path), "error": f"{type(exc).__name__}: {exc}"}


def inspect_path_job(
    job: tuple[Path | str, Path | str, str | None],
) -> tuple[FileInspection | None, dict[str, str] | None]:
    """Pickle-friendly wrapper for process-parallel full-tree inspection."""
    return inspect_path(*job)


def write_inspections(
    inspections: list[FileInspection],
    output_dir: Path | str,
    *,
    run_id: str,
    errors: list[dict] | None = None,
    discovery: dict[str, object] | None = None,
) -> dict[str, Path]:
    """Persist ``inspections.json`` and ``audit.json`` atomically under ``output_dir``.

    ``audit.json`` is written LAST as the completion marker (a directory lacking it is
    incomplete), matching the manifest writer's atomic-file / incomplete-run contract.
    The output directory is workspace-confined at this write boundary.
    """
    return _write_inspection_artifacts(
        inspections,
        output_dir,
        run_id=run_id,
        errors=errors or [],
        discovery=discovery,
    )


def write_inspection_batch(
    inspections: list[FileInspection],
    errors: list[dict],
    output_dir: Path | str,
    *,
    batch_index: int,
) -> Path:
    """Atomically persist one resumable inspection batch without a completion marker."""
    if batch_index < 0:
        raise InspectionError(f"inspection batch index must be non-negative: {batch_index}")
    out = confine(output_dir)
    batches = out / "batches"
    batches.mkdir(parents=True, exist_ok=True)
    path = batches / f"batch-{batch_index:06d}.json"
    if path.exists():
        return path
    payload = {
        "batch_index": batch_index,
        "inspections": [inspection.to_dict() for inspection in inspections],
        "errors": errors,
    }
    _write_json_atomic(path, payload)
    return path


def finalize_inspection_batches(
    output_dir: Path | str,
    *,
    run_id: str,
    discovery: dict[str, object],
) -> dict[str, Path]:
    """Combine completed batch checkpoints and write the final inspection artifact."""
    out = confine(output_dir, must_exist=True)
    batch_paths = sorted((out / "batches").glob("batch-*.json"))
    if not batch_paths:
        raise InspectionError(f"no inspection batches found under {out / 'batches'}")
    for expected_index, path in enumerate(batch_paths):
        actual_index = _batch_index(path)
        if actual_index != expected_index:
            raise InspectionError(
                "inspection batch indices are not contiguous: "
                f"expected {expected_index:06d}, found {actual_index:06d} ({path.name})"
            )
    return _write_inspection_batch_artifacts(
        batch_paths,
        out,
        run_id=run_id,
        discovery=discovery,
    )


def _write_inspection_artifacts(
    inspections: list[FileInspection],
    output_dir: Path | str,
    *,
    run_id: str,
    errors: list[dict],
    discovery: dict[str, object] | None,
) -> dict[str, Path]:
    """Write final inspection JSON, human audit, and completion marker atomically."""
    out = confine(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    audit_path = out / "audit.json"
    audit_txt_path = out / "audit.txt"
    audit_path.unlink(missing_ok=True)  # remove stale completion marker first
    audit_txt_path.unlink(missing_ok=True)

    payload = sorted((i.to_dict() for i in inspections), key=lambda d: d["uri"])
    _write_json_atomic(out / "inspections.json", payload)

    audit = _build_audit(inspections, run_id=run_id, errors=errors)
    if discovery is not None:
        audit["discovery"] = dict(discovery)
        audit["discovery"]["reconciles"] = discovery.get("discovered_files") == (
            len(inspections) + len(errors)
        )
    _write_text_atomic(audit_txt_path, _inspection_audit_text(audit))
    _write_json_atomic(audit_path, audit)
    return {
        "inspections": out / "inspections.json",
        "audit_txt": audit_txt_path,
        "audit": audit_path,
    }


def _write_inspection_batch_artifacts(
    batch_paths: list[Path],
    output_dir: Path,
    *,
    run_id: str,
    discovery: dict[str, object],
) -> dict[str, Path]:
    """Stream batch checkpoints into final artifacts without duplicating metadata."""
    out = confine(output_dir)
    audit_path = out / "audit.json"
    audit_txt_path = out / "audit.txt"
    audit_path.unlink(missing_ok=True)
    audit_txt_path.unlink(missing_ok=True)

    accumulator = _new_audit_accumulator()
    errors: list[dict] = []
    seen: set[str] = set()
    previous_uri = ""
    inspections_tmp = out / "inspections.json.tmp"
    with inspections_tmp.open("w", encoding="utf-8") as handle:
        handle.write("[\n")
        first = True
        for path in batch_paths:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise InspectionError(f"inspection batch is not an object: {path}")
            expected_batch_index = _batch_index(path)
            if payload.get("batch_index") != expected_batch_index:
                raise InspectionError(
                    f"inspection batch index mismatch in {path}: "
                    f"payload={payload.get('batch_index')!r}, "
                    f"filename={expected_batch_index}"
                )
            entries = payload.get("inspections", [])
            if not isinstance(entries, list):
                raise InspectionError(f"inspection batch inspections are not a list: {path}")
            if any(
                not isinstance(entry, dict) or not isinstance(entry.get("uri"), str)
                for entry in entries
            ):
                raise InspectionError(f"invalid inspection entry in batch: {path}")
            for entry in sorted(entries, key=lambda item: item["uri"]):
                if not isinstance(entry, dict) or not isinstance(entry.get("uri"), str):
                    raise InspectionError(f"invalid inspection entry in batch: {path}")
                uri = entry["uri"]
                if uri in seen:
                    raise InspectionError(f"duplicate inspection uri across batches: {uri}")
                if previous_uri and uri <= previous_uri:
                    raise InspectionError(
                        "inspection batches are not in strictly increasing URI order: "
                        f"{previous_uri!r}, {uri!r}"
                    )
                seen.add(uri)
                previous_uri = uri
                _update_audit_accumulator(accumulator, entry)
                if not first:
                    handle.write(",\n")
                json.dump(entry, handle, indent=2, sort_keys=True)
                first = False
            batch_errors = payload.get("errors", [])
            if not isinstance(batch_errors, list):
                raise InspectionError(f"inspection batch errors are not a list: {path}")
            errors.extend(batch_errors)
        handle.write("\n]\n")
    os.replace(inspections_tmp, out / "inspections.json")

    audit = _audit_from_accumulator(accumulator, run_id=run_id, errors=errors)
    audit["discovery"] = dict(discovery)
    reconciles = discovery.get("discovered_files") == (len(seen) + len(errors))
    if not reconciles:
        raise InspectionError(
            "inspection batch rows do not reconcile with discovered_files: "
            f"{len(seen) + len(errors)} != {discovery.get('discovered_files')}"
        )
    audit["discovery"]["reconciles"] = True
    _write_text_atomic(audit_txt_path, _inspection_audit_text(audit))
    _write_json_atomic(audit_path, audit)
    return {
        "inspections": out / "inspections.json",
        "audit_txt": audit_txt_path,
        "audit": audit_path,
    }


def _batch_index(path: Path) -> int:
    """Return and validate the numeric index encoded by a batch filename."""
    prefix = "batch-"
    suffix = ".json"
    if not path.name.startswith(prefix) or not path.name.endswith(suffix):
        raise InspectionError(f"invalid inspection batch filename: {path.name}")
    token = path.name[len(prefix) : -len(suffix)]
    if len(token) != 6 or not token.isdigit():
        raise InspectionError(f"invalid inspection batch filename: {path.name}")
    return int(token)


# --------------------------------------------------------------------------- #
# Generic NetCDF walk (metadata only)
# --------------------------------------------------------------------------- #


def _collect(ds) -> dict:
    """Walk all groups and collect dimensions, variables, and root global attrs."""
    dims: list[dict] = []
    vars_: list[dict] = []
    _walk_group(ds, "", dims, vars_)
    global_attrs: dict[str, object] = {}
    for a in _CURATED_GLOBAL_ATTRS:
        if a in ds.ncattrs():
            global_attrs[a] = _to_jsonable(ds.getncattr(a))
    return {"dimensions": dims, "variables": vars_, "global_attrs": global_attrs}


def _walk_group(grp, group_path: str, dims: list[dict], vars_: list[dict]) -> None:
    """Walk group."""
    for dn, d in grp.dimensions.items():
        size = "UNLIMITED" if d.isunlimited() else d.size
        dims.append({"group": group_path, "name": dn, "size": size})
    for vn, v in grp.variables.items():
        vars_.append(_var_info(vn, v, group_path))
    for sgn in grp.groups:
        sub = f"{group_path}/{sgn}" if group_path else sgn
        _walk_group(grp.groups[sgn], sub, dims, vars_)


def _var_info(vn: str, v, group_path: str) -> dict:
    """Describe the dimensions and attributes of a NetCDF variable."""
    attrs: dict[str, object] = {}
    for a in _CURATED_VAR_ATTRS:
        if a in v.ncattrs():
            attrs[a] = _to_jsonable(v.getncattr(a))
    return {
        "group": group_path,
        "name": vn,
        "dtype": str(v.dtype),
        "dims": list(v.dimensions),
        "shape": list(v.shape),
        "attrs": attrs,
    }


def _to_jsonable(v: object) -> object:
    """Convert numpy / bytes / tuples to plain JSON-able Python values."""
    if isinstance(v, bytes | bytearray):
        return v.decode("utf-8", "replace")
    if hasattr(v, "tolist"):
        return v.tolist()
    if isinstance(v, tuple):
        return [_to_jsonable(x) for x in v]
    if isinstance(v, list):
        return [_to_jsonable(x) for x in v]
    if isinstance(v, str | int | float | bool) or v is None:
        return v
    return str(v)


def _qualified(name: str, group: str) -> str:
    """Qualify a variable name with its NetCDF group."""
    return f"{group}/{name}" if group else name


def _get_var(ds, qualified: str):
    """Navigate groups by a qualified name "g1/g2/var" and return the Variable or None."""
    parts = qualified.split("/")
    g = ds
    for p in parts[:-1]:
        if p not in g.groups:
            return None
        g = g.groups[p]
    return g.variables.get(parts[-1])


def _read_small(ds, qualified: str):
    """Read a tiny variable's values, or None if absent / too large / not tiny.

    Enforces the metadata-only contract: only variables with ``size <= _MAX_READ_ELEMS``
    are read, and only when the caller explicitly asks by qualified name.
    """
    v = _get_var(ds, qualified)
    if v is None:
        return None
    if v.size > _MAX_READ_ELEMS:
        return None
    return _to_jsonable(v[:])


# --------------------------------------------------------------------------- #
# Per-modality extractors
# --------------------------------------------------------------------------- #


def _geo_extract(ds, raw: dict) -> dict:
    """Extract metadata from a geostationary product."""
    title = str(raw["global_attrs"].get("title", ""))
    instrument = str(raw["global_attrs"].get("instrument_type", ""))
    if "AHI" in title or "Himawari" in instrument or "Himawari" in title:
        product = "AHI_CMI"
    else:
        product = "ABI_CMI"

    channel_labels = _read_small(ds, "channel")
    if isinstance(channel_labels, list):
        safe_channels = [str(c) for c in channel_labels]
    else:
        safe_channels = []

    root_vars = [v for v in raw["variables"] if v["group"] == ""]
    quality = sorted(
        _qualified(v["name"], v["group"])
        for v in root_vars
        if v["name"].endswith("_DQF") or v["name"] in {"mask_binary", "mask_advanced", "phase"}
    )
    coords, spatial = _coords_from_vars(raw["variables"])

    time_meta = {
        "time_var": "t",
        "time_var_units": _var_attr(ds, "t", "units"),
        "time_var_raw_value": _read_small(ds, "t"),
        "time_coverage_start": raw["global_attrs"].get("time_coverage_start"),
        "time_coverage_end": raw["global_attrs"].get("time_coverage_end"),
        "date_created": raw["global_attrs"].get("date_created"),
        "dataset_name": raw["global_attrs"].get("dataset_name"),
    }
    coverage = {
        "spatial_resolution": raw["global_attrs"].get("spatial_resolution"),
        "grid_dims": _dims_as_dict(raw["dimensions"], ""),
    }

    return {
        "product": product,
        "coordinates": coords,
        "spatial_coordinate_fields": spatial,
        "time_metadata": _drop_none(time_meta),
        "coverage_metadata": _drop_none(coverage),
        "quality_mask_fields": quality,
        "safe_channel_candidates": safe_channels,
        "excluded_fields": {},  # GEO carries no IBTrACS/NWP fields
        "center_source": "filename_unknown",
        "provenance": {
            "inspector": "aifs_tcint.inspect_nc",
            "inspector_version": INSPECTOR_VERSION,
            "center_note": (
                "GEO storm center is in the filename only (assumption A4, unaudited); "
                "not extracted from content. No causal center claimed."
            ),
            "channels_note": "ABI/AHI 16-band CMI labels read from the channel variable.",
            "product_created_note": "date_created global attr is the product creation time.",
        },
    }


def _pmw_sensor(ds, raw: dict) -> str:
    """Resolve the PMW instrument token from non-target product metadata."""
    candidates: list[str] = []
    for key in ("instrument", "platform"):
        value = raw["global_attrs"].get(key)
        if value is not None:
            candidates.append(str(value))
    instrument_name = _read_small(ds, "overpass_metadata/instrument_name")
    if isinstance(instrument_name, list):
        candidates.extend(str(value) for value in instrument_name)
    elif instrument_name is not None:
        candidates.append(str(instrument_name))
    source = _group_attr(ds, "overpass_metadata", "source")
    if source is not None:
        candidates.append(str(source))
    text = " ".join(candidates).upper()
    for sensor in _PMW_SENSOR_RULES:
        if sensor in text:
            return sensor
    return ""


def _pmw_channel_selection(
    safe_channels: list[str], sensor: str
) -> tuple[list[str], dict[str, bool], dict[str, dict[str, object]]]:
    """Select the PLAN common PMW channels without renaming or filling fields."""
    fields_by_suffix = {
        field.rsplit("/", 1)[-1].removeprefix("TB_"): field for field in safe_channels
    }
    rules = _PMW_SENSOR_RULES.get(sensor, {})
    selected: list[str] = []
    channel_mask: dict[str, bool] = {}
    channel_selection: dict[str, dict[str, object]] = {}
    for canonical in PMW_CANONICAL_CHANNELS:
        band, polarization = canonical[:-1], canonical[-1]
        preferred = rules.get(band, ())
        chosen_suffix = next(
            (suffix for suffix in preferred if f"{suffix}{polarization}" in fields_by_suffix),
            None,
        )
        chosen_field = (
            fields_by_suffix.get(f"{chosen_suffix}{polarization}") if chosen_suffix else None
        )
        available = chosen_field is not None
        if available:
            selected.append(chosen_field)
        channel_mask[canonical] = available
        channel_selection[canonical] = {
            "selected_field": chosen_field or "",
            "available": available,
            "source_channel": f"TB_{chosen_suffix}{polarization}" if chosen_suffix else "",
            "sensor": sensor,
            "declared_band": canonical,
            "selection_rule": "sensor-specific preferred frequency aliases; no fill",
        }
    return selected, channel_mask, channel_selection


def _pmw_extract(ds, raw: dict) -> dict:
    """Extract metadata from a passive microwave product."""
    has_pmw = "passive_microwave" in getattr(ds, "groups", {})
    product = "TC-PRIMED" if has_pmw else "TC-PRIMED?"

    # Safe channel candidates = all brightness-temperature vars across swaths.
    safe_channels = sorted(
        _qualified(v["name"], v["group"])
        for v in raw["variables"]
        if v["name"].startswith("TB_") and v["group"].startswith("passive_microwave/S")
    )
    sensor = _pmw_sensor(ds, raw)
    selected_channels, channel_mask, channel_selection = _pmw_channel_selection(
        safe_channels, sensor
    )

    coords, spatial = _coords_from_vars(raw["variables"])

    # Quality: per-swath surface_type.
    quality = sorted(
        _qualified(v["name"], v["group"])
        for v in raw["variables"]
        if v["name"] == "surface_type"
    )

    cov_frac = _read_small(ds, "overpass_metadata/coverage_fraction")
    coverage = {
        "coverage_fraction_raw": cov_frac,
        "coverage_fraction_units": _var_attr(
            ds, "overpass_metadata/coverage_fraction", "units"
        ),
        "swath_groups": sorted(
            g for g in getattr(ds.groups.get("passive_microwave"), "groups", {})
        ),
    }

    time_meta = {
        "time_var": "overpass_metadata/time",
        "time_var_units": _var_attr(ds, "overpass_metadata/time", "units"),
        "time_var_raw_value": _read_small(ds, "overpass_metadata/time"),
        "date_created": raw["global_attrs"].get("date_created"),
        "date_issued": raw["global_attrs"].get("date_issued"),
        "product_version": raw["global_attrs"].get("product_version"),
        "instrument": sensor or raw["global_attrs"].get("instrument"),
        "overpass_source": _group_attr(ds, "overpass_metadata", "source"),
    }

    excluded = _pmw_exclusions(raw["variables"])

    return {
        "product": product,
        "coordinates": coords,
        "spatial_coordinate_fields": spatial,
        "time_metadata": _drop_none(time_meta),
        "coverage_metadata": _drop_none(coverage),
        "quality_mask_fields": quality,
        "safe_channel_candidates": safe_channels,
        "selected_channel_candidates": selected_channels,
        "channel_mask": channel_mask,
        "channel_selection": channel_selection,
        "excluded_fields": excluded,
        "center_source": "filename_unknown",
        "provenance": {
            "inspector": "aifs_tcint.inspect_nc",
            "inspector_version": INSPECTOR_VERSION,
            "center_note": (
                "overpass_storm_metadata centers are best-track-derived and excluded; "
                "no causal center claimed. PMW filename carries no center."
            ),
            "channels_note": (
                "All TB_* vars across passive_microwave swaths remain safe candidates; "
                "selected_channel_candidates applies the PLAN 37H/37V/89V rule only "
                "to compatible AMSR2/GMI/SSMIS sensors and records missing channels."
            ),
            "pmw_sensor": sensor,
            "pmw_channel_selection": channel_selection,
            "product_created_note": "date_created global attr is the product creation time.",
        },
    }


def _sar_extract(ds, raw: dict) -> dict:
    # owi-ca (cyclobs analysis crop) has a `quad` dim and IBTrACS `_ibt` fields; owi-cm
    # (OWV) does not. Detect from content.
    """Extract metadata from a synthetic aperture radar product."""
    dim_names = {d["name"] for d in raw["dimensions"]}
    has_ibt = any("_ibt" in v["name"] for v in raw["variables"])
    product = "owi-ca" if ("quad" in dim_names or has_ibt) else "owi-cm"

    safe_channels = ["wind_speed"]  # PLAN: retrieved 10 m wind field (no channels)

    coords, spatial = _coords_from_vars(raw["variables"])

    quality = sorted(
        _qualified(v["name"], v["group"])
        for v in raw["variables"]
        if v["name"]
        in {
            "quality_level",
            "rejection_flag",
            "heterogeneity_mask",
            "mask_nrcs_co",
            "mask_nrcs_cross",
            "center_quality_flag",
        }
    )

    time_meta = {
        "time_var": "time",
        "time_var_units": _var_attr(ds, "time", "units"),
        "time_var_raw_value": _read_small(ds, "time"),
        "measurementDate": raw["global_attrs"].get("measurementDate"),
        "l2ProcessingUtcTime": raw["global_attrs"].get("l2ProcessingUtcTime"),
        "sourceProduct": raw["global_attrs"].get("sourceProduct"),
        "missionName": raw["global_attrs"].get("missionName"),
        "polarization": raw["global_attrs"].get("polarization"),
        "storm_id_attr": raw["global_attrs"].get("Storm ID"),
        "track_source_file": raw["global_attrs"].get("Track source file"),
        "source_satellite_file": raw["global_attrs"].get("Source satellite file"),
    }

    if product == "owi-cm":
        coverage = {
            "footprint": raw["global_attrs"].get("footprint"),
            "coverage": raw["global_attrs"].get("coverage"),
        }
    else:
        coverage = {
            "grid_dims": _dims_as_dict(raw["dimensions"], ""),
            "percent_outside": _read_small(ds, "percent_outside"),
        }

    excluded = _sar_exclusions(raw["variables"])

    nwp_note = (
        "ancillary_wind_* are ECMWF/NWP and excluded from inputs "
        "(project_context.md §4); NWP dependence recorded in provenance."
    )
    ibt_note = (
        (
            "owi-ca embeds IBTrACS target/position/structure fields (_ibt/_ibt+) and a "
            "bdeck track source; all excluded. owi-ca is a SAR product, not an "
            "operational-fix source."
        )
        if has_ibt
        else "owi-cm carries no IBTrACS fields."
    )

    return {
        "product": product,
        "coordinates": coords,
        "spatial_coordinate_fields": spatial,
        "time_metadata": _drop_none(time_meta),
        "coverage_metadata": _drop_none(coverage),
        "quality_mask_fields": quality,
        "safe_channel_candidates": safe_channels,
        "excluded_fields": excluded,
        "center_source": "filename_unknown",
        "provenance": {
            "inspector": "aifs_tcint.inspect_nc",
            "inspector_version": INSPECTOR_VERSION,
            "center_note": (
                "SAR content centers (SAR-derived lon/lat_storm_center, IBTrACS "
                "_ibt centers) are excluded; no causal center claimed. SAR filename "
                "carries no center; crop centering is resolved at Phase 2."
            ),
            "nwp_note": nwp_note,
            "ibtracs_note": ibt_note,
            "product_created_note": (
                "l2ProcessingUtcTime is the product creation time (owi-cm); owi-ca "
                "does not expose it."
            ),
        },
    }


_EXTRACTORS: dict[str, object] = {
    "geo": _geo_extract,
    "pmw": _pmw_extract,
    "sar": _sar_extract,
}


# --------------------------------------------------------------------------- #
# Exclusion builders
# --------------------------------------------------------------------------- #


def _pmw_exclusions(vars_: list[dict]) -> dict[str, str]:
    """Flag best-track-derived fields in overpass_storm_metadata as excluded."""
    excluded: dict[str, str] = {}
    for v in vars_:
        if v["group"] != "overpass_storm_metadata":
            continue
        name = v["name"]
        q = _qualified(name, v["group"])
        if name in _PMW_BEST_TRACK_POSITION:
            excluded[q] = REASON_BEST_TRACK_POSITION
        elif name in _PMW_BEST_TRACK_TARGET:
            excluded[q] = REASON_BEST_TRACK_TARGET
        elif name in _PMW_FUTURE_INTENSITY:
            excluded[q] = REASON_FUTURE_INTENSITY
        elif name in _PMW_BEST_TRACK_MOTION:
            excluded[q] = REASON_BEST_TRACK_MOTION
        elif name in _PMW_BEST_TRACK_METADATA:
            excluded[q] = REASON_BEST_TRACK_METADATA
    return excluded


def _sar_exclusions(vars_: list[dict]) -> dict[str, str]:
    """Flag SAR ancillary NWP, IBTrACS-derived, and SAR-derived position fields."""
    excluded: dict[str, str] = {}
    for v in vars_:
        name = v["name"]
        q = _qualified(name, v["group"])
        if name.startswith("ancillary_wind_"):
            excluded[q] = REASON_NWP_ANCILLARY
        elif name in _IBTRACS_TARGET_VARS:
            excluded[q] = REASON_IBTRACS_TARGET
        elif name in _IBTRACS_POSITION_VARS:
            excluded[q] = REASON_IBTRACS_POSITION
        elif name in _IBTRACS_STRUCTURE_VARS:
            excluded[q] = REASON_IBTRACS_STRUCTURE
        elif name in _IBTRACS_METADATA_VARS:
            excluded[q] = REASON_IBTRACS_METADATA
        elif "_ibt" in name:  # remaining _ibt / _ibt+ computed fields
            excluded[q] = REASON_IBTRACS_DERIVED
        elif name in {"lon_storm_center", "lat_storm_center"}:
            excluded[q] = REASON_SAR_DERIVED_POSITION
    return excluded


# --------------------------------------------------------------------------- #
# Coordinate detection + small helpers
# --------------------------------------------------------------------------- #


def _coords_from_vars(vars_: list[dict]) -> tuple[list[str], list[str]]:
    """Return (coordinate qualified names, spatial coordinate qualified names)."""
    # A var is a dim-coord if its name matches one of its own group's dimension names.
    group_dims: dict[str, set[str]] = {}
    for v in vars_:
        g = v["group"]
        group_dims.setdefault(g, set()).update(v["dims"])

    coords: list[str] = []
    spatial: list[str] = []
    for v in vars_:
        name = v["name"]
        g = v["group"]
        std = str(v["attrs"].get("standard_name", ""))
        is_coord = (
            name in group_dims.get(g, set()) or name in _COORD_NAMES or std in _COORD_STD_NAMES
        )
        if is_coord:
            coords.append(_qualified(name, g))
        is_spatial = name in _SPATIAL_NAMES or std in _SPATIAL_STD_NAMES
        if is_spatial:
            spatial.append(_qualified(name, g))
    return sorted(coords), sorted(spatial)


def _var_attr(ds, qualified: str, attr: str):
    """Look up an attribute of a NetCDF variable."""
    v = _get_var(ds, qualified)
    if v is None or attr not in v.ncattrs():
        return None
    return _to_jsonable(v.getncattr(attr))


def _group_attr(ds, group: str, attr: str):
    """Group attr."""
    g = ds.groups.get(group)
    if g is None or attr not in g.ncattrs():
        return None
    return _to_jsonable(g.getncattr(attr))


def _dims_as_dict(dimensions: list[dict], group: str) -> dict[str, object]:
    """Record named dimension lengths for the inspected group."""
    return {d["name"]: d["size"] for d in dimensions if d["group"] == group}


def _drop_none(d: dict) -> dict:
    """Drop none."""
    return {k: v for k, v in d.items() if v is not None}


# Hard guard: excluded fields must never appear in safe channel candidates, and no
# IBTrACS/NWP/best-track field name may leak into the safe set. This raises
# InspectionError (not ``assert``) so it still runs under ``python -O``.
_UNSAFE_NAME_MARKERS: tuple[str, ...] = (
    "_ibt",
    "ancillary_wind",
    "storm_latitude",
    "storm_longitude",
    "central_min_pressure",
    "intensity_change",
)


def _check_no_exposed_exclusions(safe: list[str], excluded: dict[str, str]) -> None:
    """Check no exposed exclusions."""
    safe_set = set(safe)
    leaked = safe_set & set(excluded)
    if leaked:
        raise InspectionError(f"excluded fields exposed as safe channels: {sorted(leaked)}")
    for name in safe_set:
        lname = name.rsplit("/", 1)[-1].lower()
        for marker in _UNSAFE_NAME_MARKERS:
            if marker in lname:
                raise InspectionError(
                    f"unsafe field {name!r} (marker {marker!r}) appeared in safe channels"
                )


# --------------------------------------------------------------------------- #
# Audit + atomic write
# --------------------------------------------------------------------------- #


def _new_audit_accumulator() -> dict[str, object]:
    """Initialize the counts for incremental file inspection."""
    return {
        "files": 0,
        "by_modality": {},
        "by_product": {},
        "reason_counts": {},
        "excluded_total": 0,
        "pmw_sensor_counts": {},
        "pmw_channel_presence": {channel: 0 for channel in PMW_CANONICAL_CHANNELS},
        "pmw_complete": 0,
        "pmw_partial": 0,
        "pmw_unavailable": 0,
    }


def _update_audit_accumulator(accumulator: dict[str, object], inspection: dict) -> None:
    """Update compact audit counters from one serialized inspection entry."""
    by_modality = accumulator["by_modality"]
    by_product = accumulator["by_product"]
    reason_counts = accumulator["reason_counts"]
    if not all(isinstance(value, dict) for value in (by_modality, by_product, reason_counts)):
        raise InspectionError("invalid inspection audit accumulator")
    modality = str(inspection["modality"])
    product = str(inspection["product"])
    by_modality[modality] = by_modality.get(modality, 0) + 1
    by_product[product] = by_product.get(product, 0) + 1
    excluded = inspection.get("excluded_fields", {})
    if isinstance(excluded, dict):
        for reason in excluded.values():
            reason_key = str(reason)
            reason_counts[reason_key] = reason_counts.get(reason_key, 0) + 1
            accumulator["excluded_total"] = accumulator["excluded_total"] + 1
    accumulator["files"] = accumulator["files"] + 1
    if modality != "pmw":
        return
    provenance = inspection.get("provenance", {})
    sensor = ""
    if isinstance(provenance, dict):
        sensor = str(provenance.get("pmw_sensor", ""))
    pmw_sensor_counts = accumulator["pmw_sensor_counts"]
    pmw_channel_presence = accumulator["pmw_channel_presence"]
    if not isinstance(pmw_sensor_counts, dict) or not isinstance(pmw_channel_presence, dict):
        raise InspectionError("invalid PMW inspection audit accumulator")
    sensor = sensor or "unknown"
    pmw_sensor_counts[sensor] = pmw_sensor_counts.get(sensor, 0) + 1
    mask = inspection.get("channel_mask", {})
    if not isinstance(mask, dict):
        mask = {}
    for channel in PMW_CANONICAL_CHANNELS:
        if mask.get(channel, False):
            pmw_channel_presence[channel] += 1
    present = sum(bool(mask.get(channel, False)) for channel in PMW_CANONICAL_CHANNELS)
    if present == len(PMW_CANONICAL_CHANNELS):
        accumulator["pmw_complete"] = accumulator["pmw_complete"] + 1
    elif present:
        accumulator["pmw_partial"] = accumulator["pmw_partial"] + 1
    else:
        accumulator["pmw_unavailable"] = accumulator["pmw_unavailable"] + 1


def _audit_from_accumulator(
    accumulator: dict[str, object], *, run_id: str, errors: list[dict]
) -> dict:
    """Summarize the counts collected during file inspection."""
    by_modality = accumulator["by_modality"]
    by_product = accumulator["by_product"]
    reason_counts = accumulator["reason_counts"]
    pmw_sensor_counts = accumulator["pmw_sensor_counts"]
    pmw_channel_presence = accumulator["pmw_channel_presence"]
    if not all(
        isinstance(value, dict)
        for value in (
            by_modality,
            by_product,
            reason_counts,
            pmw_sensor_counts,
            pmw_channel_presence,
        )
    ):
        raise InspectionError("invalid inspection audit accumulator")
    return {
        "inspector_version": INSPECTOR_VERSION,
        "run_id": run_id,
        "product": INSPECTION_AUDIT_PRODUCT,
        "totals": {
            "files": accumulator["files"],
            "excluded_fields": accumulator["excluded_total"],
            "errors": len(errors),
        },
        "by_modality": dict(sorted(by_modality.items())),
        "by_product": dict(sorted(by_product.items())),
        "exclusion_reasons": dict(sorted(reason_counts.items())),
        "pmw_channel_selection": {
            "canonical_channels": list(PMW_CANONICAL_CHANNELS),
            "sensor_file_counts": dict(sorted(pmw_sensor_counts.items())),
            "channel_presence_file_counts": pmw_channel_presence,
            "complete_files": accumulator["pmw_complete"],
            "partial_files": accumulator["pmw_partial"],
            "unavailable_files": accumulator["pmw_unavailable"],
            "note": (
                "Presence is metadata-derived and sensor-specific. Selected fields retain "
                "their source names; no missing channel is filled."
            ),
        },
        "causal_centering_claim": "none",
        "center_note": (
            "Content inspection never claims a causal center. GEO centers are filename-"
            "only (A4 unaudited); PMW/SAR content centers are best-track/SAR/IBTrACS-"
            "derived and excluded."
        ),
        "metadata_only_note": (
            f"Only variable metadata and explicitly-named tiny (<= {_MAX_READ_ELEMS} "
            "element) label/coordinate/scalar variables are read; 2D+ field arrays and "
            "leakage scalars are never loaded."
        ),
        "errors": errors,
        "not_implemented": [
            "causal acquisition-time verification and availability assignment",
            "actual NetCDF crop extraction",
            "ERA5 content inspection (no ERA5 present in data/)",
        ],
    }


def _build_audit(
    inspections: list[FileInspection], *, run_id: str, errors: list[dict]
) -> dict:
    """Build audit."""
    accumulator = _new_audit_accumulator()
    for inspection in inspections:
        _update_audit_accumulator(accumulator, inspection.to_dict())
    return _audit_from_accumulator(accumulator, run_id=run_id, errors=errors)


def _inspection_audit_text(audit: dict) -> str:
    """Render the compact human-readable inspection audit."""
    totals = audit["totals"]
    lines = [
        "AIFS-TCINT NetCDF content inspection audit",
        f"product: {audit['product']}",
        f"inspector_version: {audit['inspector_version']}",
        f"files: {totals['files']}",
        f"errors: {totals['errors']}",
        f"excluded_fields: {totals['excluded_fields']}",
        f"by_modality: {json.dumps(audit['by_modality'], sort_keys=True)}",
        f"by_product: {json.dumps(audit['by_product'], sort_keys=True)}",
        "PMW channel selection:",
        f"  {json.dumps(audit['pmw_channel_selection'], sort_keys=True)}",
    ]
    if "discovery" in audit:
        lines.extend(
            [
                f"discovery: {json.dumps(audit['discovery'], sort_keys=True)}",
            ]
        )
    lines.extend(
        [
            "causal_centering_claim: none",
            "AUDIT_COMPLETE",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_json_atomic(path: Path, payload: object) -> None:
    """Write JSON atomic."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _write_text_atomic(path: Path, text: str) -> None:
    """Write text atomic."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)
