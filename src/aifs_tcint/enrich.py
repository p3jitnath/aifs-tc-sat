"""Join a completed NetCDF inspections artifact into the provisional manifest.

This is the Phase 1 bounded integration slice.

This module NEVER opens a NetCDF file. It joins an already-completed ``inspections.json``
(produced by :mod:`aifs_tcint.inspect_nc`) onto provisional ``ObservationRecord`` rows by
exact relative-uri match, enriching only semantically-proven fields. It is the bounded wire
between the session-6/7 content inspector and the session-3 provisional product index; the
ordinary ``build-manifest`` default (no inspections) is unchanged.

Contract (PLAN.md Phase 1 + AGENTS.md surgical scope):

- The join key is the relative ``uri`` (POSIX, relative to the data root), identical in the
  inspection artifact and ``ObservationRecord.uri``.
- Observation identity (``observation_id``, ``storm_id``, ``modality``, ``source``,
  ``sensor``, ``processing_level``, ``uri``, ``center_lat/lon``, ``center_source``) and
  filename-derived acquisition fields (``acquisition_start``/``acquisition_end``) are
  PRESERVED. Content does not provide a verified acquisition-time mapping (its time values
  are raw ints + units), so acquisition times are never overwritten.
- ``available_at`` is NEVER created (stays ``None``) and no causal center is ever claimed
  (``center_source`` stays ``"filename_unknown"``); enrichment never touches availability.
- Only semantically-proven fields are populated from inspection metadata:

  * ``channels`` <- content-selected candidates when present, otherwise
    ``safe_channel_candidates`` (backward-compatible with older inspection artifacts)
  * PMW ``channel_mask`` <- the canonical 37H/37V/89H/89V presence mask from the
    inspector; no missing channel is filled
  * ``product`` <- content product, when compatible (confident value, modality-matched)
  * ``product_created`` <- a single unambiguous ISO creation timestamp per modality
    (GEO/PMW: ``date_created``; SAR: ``l2ProcessingUtcTime``); missing/unparseable -> None
  * ``height``/``width`` <- obvious content grid dims where deterministic (GEO y/x;
    SAR lat/lon or y/x; PMW has no single root grid -> unchanged)
  * ``quality_flags`` <- PRESERVED exactly (normally empty). Inspection metadata proves
    only the NAMES of quality/mask fields, never their values, so no field-to-True
    mapping is written. The sorted quality/mask field names are recorded in compact
    provenance under ``quality_field_names`` (names only; values never read).
  * ``provenance`` <- a compact enrichment summary only

- Excluded IBTrACS/best-track/NWP fields are recorded ONLY as compact reason counts and a
  name list in provenance for audit; they never become channels/quality/inputs. The
  inspector already guarantees ``safe_channel_candidates`` is disjoint from
  ``excluded_fields``.
- The huge full variables/dimensions/global-attrs inventory is NEVER copied into a CSV row.
- Coverage scaling is NEVER inferred (``coverage_fraction`` stays at its manifest default;
  the PMW ``coverage_fraction_raw`` is a scaled int whose scale factor is unverified).
- Records without a matching inspection remain valid and are explicitly marked
  ``provenance["enriched"] = False``; matched records are ``True``.
- Extra inspection entries (uri with no manifest record) are audited, not dropped.
- Duplicate inspection uris and modality mismatches raise :class:`EnrichmentError`.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from .inspect_nc import INSPECTION_AUDIT_PRODUCT, INSPECTOR_VERSION
from .paths import confine
from .schema import Modality, ObservationRecord

# Per-modality source field for the product-creation timestamp. Only these fields are
# trusted as "the product creation time", and only when the value parses cleanly as an
# unambiguous ISO 8601 timestamp (see ``_parse_iso_or_none``).
_PRODUCT_CREATED_SOURCE: dict[Modality, str] = {
    Modality.GEO: "date_created",
    Modality.PMW: "date_created",
    Modality.SAR: "l2ProcessingUtcTime",
}


class EnrichmentError(ValueError):
    """Report an inspections artifact that violates the enrichment contract.

    Violations include duplicate URIs, modality mismatches, and malformed structures.
    """


@dataclass(frozen=True)
class EnrichmentResult:
    """Outcome of joining inspections onto provisional observations.

    ``observations`` are the (possibly enriched) records in input order. ``matched_uris``
    is the set of uris that received an inspection. ``extra_inspections`` lists inspection
    entries whose uri matched no record (audited, not dropped). ``summary`` carries the
    counts consumed by the manifest audit.
    """

    observations: list[ObservationRecord]
    matched_uris: frozenset[str]
    extra_inspections: list[dict[str, Any]]
    summary: dict[str, int]

    def audit_section(self, inspections_path: str | Path | None) -> dict[str, Any]:
        """Compact, JSON-serializable audit block for the manifest ``audit.json``."""
        return {
            "enabled": True,
            "inspections_path": str(inspections_path) if inspections_path is not None else "",
            **self.summary,
            "extra_inspections": [
                {
                    "uri": e.get("uri", ""),
                    "modality": e.get("modality", ""),
                    "product": e.get("product", ""),
                }
                for e in self.extra_inspections
            ],
            "enriched_fields": [
                "channels (content-selected candidates; safe fallback for old audits)",
                "channel_mask (PMW canonical presence; no filling)",
                "product (content, when compatible)",
                "product_created (unambiguous ISO only)",
                "height/width (deterministic grid only)",
                "provenance (compact summary; quality_field_names = sorted field names only)",
            ],
            "preserved_fields": [
                "observation_id",
                "storm_id",
                "modality",
                "source",
                "sensor",
                "processing_level",
                "acquisition_start",
                "acquisition_end",
                "uri",
                "center_lat",
                "center_lon",
                "center_source",
                "available_at",
                "coverage_fraction",
            ],
            "not_inferred": [
                "available_at (never created by enrichment)",
                "causal center (never claimed)",
                "coverage_fraction (scaled content values not converted)",
                "quality_flags (preserved; field names in provenance only, never values)",
                "full variables inventory (not copied into rows)",
            ],
            "note": (
                "Optional deterministic join of a completed inspections.json onto the "
                "provisional manifest by relative uri. Only semantically-proven fields "
                "are populated; identity, acquisition times, center, availability, and "
                "coverage are preserved. Records without a matching inspection are marked "
                "enriched=False; extra inspections are listed above."
            ),
        }


def load_inspections(path: str | Path) -> list[dict[str, Any]]:
    """Load a completed ``inspections.json`` artifact and validate its completion.

    Requires a sibling ``audit.json`` (the completion marker written LAST by
    :func:`aifs_tcint.inspect_nc.write_inspections`; a directory lacking it is an
    incomplete run) and validates it identifies a completed inspection run using the
    actual inspector audit schema: ``product == "netcdf_content_inspection"`` and a
    matching ``inspector_version``. The audit's ``totals.files`` must also reconcile
    with the number of inspection entries (a real consistency check, not an invented
    schema).

    Returns the list of inspection dicts (as written by
    :func:`aifs_tcint.inspect_nc.write_inspections`). Raises :class:`EnrichmentError` if
    the artifact is not a completed inspection run (missing/inconsistent sibling audit,
    non-list payload, entries lacking a ``uri``, duplicate uris, or a files-count
    mismatch). The ``inspections.json`` path and its sibling ``audit.json`` are both
    workspace-confined.
    """
    return list(iter_inspections(path))


def load_compact_inspections(path: str | Path) -> list[dict[str, Any]]:
    """Load only fields needed to enrich manifest rows from a completed audit.

    Full inspection entries contain a large variable/dimension inventory that is useful
    for content auditing but is never copied into manifest rows. This projection keeps
    the enrichment join bounded when the completed inspection artifact covers the full
    raw product tree.
    """
    return list(iter_inspections(path, compact=True))


def iter_inspections(path: str | Path, *, compact: bool = False) -> Iterator[dict[str, Any]]:
    """Stream a completed inspection JSON array with audit reconciliation."""
    p = confine(path, must_exist=True)
    audit = _load_inspection_audit(confine(p.parent / "audit.json"))
    seen: set[str] = set()
    count = 0
    for entry in _iter_json_array(p):
        if not isinstance(entry, dict) or "uri" not in entry:
            raise EnrichmentError(
                "inspections artifact entries must be dicts with a 'uri' key"
            )
        uri = entry["uri"]
        if uri in seen:
            raise EnrichmentError(f"duplicate inspection uri: {uri!r}")
        seen.add(uri)
        count += 1
        yield _compact_inspection(entry) if compact else entry
    audit_files = audit.get("totals", {}).get("files")
    if not isinstance(audit_files, int) or audit_files != count:
        raise EnrichmentError(
            f"inspection audit totals.files ({audit_files!r}) does not match "
            f"inspections count ({count})"
        )


def _iter_json_array(path: Path, *, chunk_size: int = 1024 * 1024) -> Iterator[Any]:
    """Stream values from a JSON array using the standard-library decoder."""
    decoder = json.JSONDecoder()
    buffer = ""
    position = 0
    eof = False

    with path.open("r", encoding="utf-8", buffering=chunk_size) as handle:

        def read_more() -> None:
            """Append another chunk to the incremental JSON buffer."""
            nonlocal buffer, eof
            if eof:
                return
            chunk = handle.read(chunk_size)
            if chunk:
                buffer += chunk
            else:
                eof = True

        def skip_whitespace() -> None:
            """Advance to the next JSON token across chunk boundaries."""
            nonlocal position
            while True:
                while position < len(buffer) and buffer[position].isspace():
                    position += 1
                if position < len(buffer) or eof:
                    return
                read_more()

        def compact_buffer() -> None:
            """Discard consumed JSON text while retaining any partial token."""
            nonlocal buffer, position
            if position >= chunk_size * 2:
                buffer = buffer[position:]
                position = 0

        read_more()
        skip_whitespace()
        if position >= len(buffer) or buffer[position] != "[":
            actual = (
                "end of file" if position >= len(buffer) else type(buffer[position]).__name__
            )
            raise EnrichmentError(f"inspections artifact must be a JSON list, got {actual}")
        position += 1

        while True:
            skip_whitespace()
            if position >= len(buffer):
                raise EnrichmentError("unterminated inspections JSON array")
            if buffer[position] == "]":
                position += 1
                break
            while True:
                try:
                    value, end = decoder.raw_decode(buffer, position)
                    break
                except json.JSONDecodeError as exc:
                    if eof:
                        raise EnrichmentError(
                            f"invalid inspections JSON at character {exc.pos}: {exc.msg}"
                        ) from exc
                    read_more()
            yield value
            position = end
            skip_whitespace()
            if position >= len(buffer):
                raise EnrichmentError("unterminated inspections JSON array")
            if buffer[position] == ",":
                position += 1
                compact_buffer()
                continue
            if buffer[position] == "]":
                position += 1
                break
            raise EnrichmentError(
                "inspections JSON array requires ',' or ']' after each entry"
            )

        skip_whitespace()
        while not eof and position >= len(buffer):
            read_more()
            skip_whitespace()
        if position != len(buffer):
            raise EnrichmentError("unexpected content after inspections JSON array")


def _compact_inspection(entry: dict[str, Any]) -> dict[str, Any]:
    """Project one full inspection entry to fields consumed by enrichment."""
    compact: dict[str, Any] = {
        "uri": entry.get("uri", ""),
        "modality": entry.get("modality", ""),
        "product": entry.get("product", ""),
        "safe_channel_candidates": list(entry.get("safe_channel_candidates", [])),
        "quality_mask_fields": list(entry.get("quality_mask_fields", [])),
        "excluded_fields": dict(entry.get("excluded_fields", {})),
        "time_metadata": {
            key: entry.get("time_metadata", {}).get(key)
            for key in ("date_created", "l2ProcessingUtcTime")
            if entry.get("time_metadata", {}).get(key) is not None
        },
        "dimensions": [
            {
                "group": dimension.get("group", ""),
                "name": dimension.get("name", ""),
                "size": dimension.get("size"),
            }
            for dimension in entry.get("dimensions", [])
            if isinstance(dimension, dict)
            and dimension.get("group", "") == ""
            and dimension.get("name") in {"y", "x", "lat", "lon"}
        ],
        "provenance": {
            "inspector_version": entry.get("provenance", {}).get("inspector_version", "")
        },
    }
    if "selected_channel_candidates" in entry:
        compact["selected_channel_candidates"] = list(
            entry.get("selected_channel_candidates", [])
        )
        compact["channel_mask"] = dict(entry.get("channel_mask", {}))
        compact["channel_selection"] = dict(entry.get("channel_selection", {}))
    return compact


def _load_inspection_audit(audit_path: Path) -> dict[str, Any]:
    """Load and validate the sibling ``audit.json`` completion marker.

    Uses the actual inspector audit schema (:func:`aifs_tcint.inspect_nc._build_audit`):
    a completed inspection run is identified by ``product == INSPECTION_AUDIT_PRODUCT``
    and a matching ``inspector_version``. The audit's presence is the completion marker
    (it is written last). Raises :class:`EnrichmentError` on missing or inconsistent
    evidence; no schema is invented beyond the fields the inspector itself writes.
    """
    try:
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EnrichmentError(
            f"missing or unreadable completion marker audit.json at {audit_path}: {exc}"
        ) from exc
    if not isinstance(audit, dict):
        raise EnrichmentError(
            f"inspection audit must be a JSON object, got {type(audit).__name__}"
        )
    if audit.get("product") != INSPECTION_AUDIT_PRODUCT:
        raise EnrichmentError(
            f"sibling audit.json is not a completed inspection audit "
            f"(product={audit.get('product')!r}, expected {INSPECTION_AUDIT_PRODUCT!r})"
        )
    if audit.get("inspector_version") != INSPECTOR_VERSION:
        raise EnrichmentError(
            f"inspection audit inspector_version {audit.get('inspector_version')!r} "
            f"does not match expected {INSPECTOR_VERSION!r}"
        )
    return audit


def enrich_observations(
    observations: list[ObservationRecord],
    inspections: list[dict[str, Any]],
) -> EnrichmentResult:
    """Pure deterministic join of ``inspections`` onto ``observations`` by uri.

    No I/O. ``observations`` are the provisional filename-based records; ``inspections``
    are the already-completed content-inspection dicts. See the module docstring for the
    full preserve/populate contract. Raises :class:`EnrichmentError` on duplicate
    inspection uris or a modality mismatch at a matched uri.
    """
    by_uri: dict[str, dict[str, Any]] = {}
    for entry in inspections:
        uri = entry["uri"]
        if uri in by_uri:
            raise EnrichmentError(f"duplicate inspection uri: {uri!r}")
        by_uri[uri] = entry

    record_uris = {r.uri for r in observations}
    extra = [by_uri[u] for u in by_uri if u not in record_uris]

    enriched: list[ObservationRecord] = []
    matched: set[str] = set()
    for rec in observations:
        insp = by_uri.get(rec.uri)
        if insp is None:
            enriched.append(_mark_unenriched(rec))
        else:
            enriched.append(_enrich_one(rec, insp))
            matched.add(rec.uri)

    summary = {
        "inspections_count": len(inspections),
        "records_count": len(observations),
        "matched_count": len(matched),
        "unenriched_count": len(observations) - len(matched),
        "extra_inspections_count": len(extra),
    }
    return EnrichmentResult(
        observations=enriched,
        matched_uris=frozenset(matched),
        extra_inspections=extra,
        summary=summary,
    )


# --------------------------------------------------------------------------- #
# Per-record enrichment (pure)
# --------------------------------------------------------------------------- #


def _enrich_one(rec: ObservationRecord, insp: dict[str, Any]) -> ObservationRecord:
    """Enrich one."""
    modality = insp.get("modality", "")
    if modality != rec.modality.value:
        raise EnrichmentError(
            f"modality mismatch for uri {rec.uri!r}: record is {rec.modality.value!r}, "
            f"inspection is {modality!r}"
        )

    safe = list(insp.get("safe_channel_candidates", []))
    if rec.modality is Modality.PMW and "selected_channel_candidates" in insp:
        channels = list(insp.get("selected_channel_candidates", []))
        channel_mask = dict(insp.get("channel_mask", {}))
    else:
        channels = safe
        channel_mask = {channel: True for channel in channels}
    quality_mask_fields = list(insp.get("quality_mask_fields", []))
    excluded = dict(insp.get("excluded_fields", {}))
    time_meta = dict(insp.get("time_metadata", {}))

    product_created = _product_created(rec.modality, time_meta)
    grid = _grid_dims(rec.modality, insp.get("dimensions", []))

    # quality_flags is deliberately NOT populated: inspection metadata proves only the
    # NAMES of quality/mask fields, never their values. The pre-enrichment quality_flags
    # (normally empty) is preserved exactly; sorted field names go to provenance only.
    updates: dict[str, Any] = {
        "channels": channels,
        "channel_mask": channel_mask,
        "product": _content_product(rec.product, insp.get("product", "")),
        "provenance": _enriched_provenance(
            rec.provenance, insp, rec.modality, product_created, excluded, quality_mask_fields
        ),
    }
    if product_created is not None:
        updates["product_created"] = product_created
    if grid is not None:
        updates["height"], updates["width"] = grid
    return replace(rec, **updates)


def _mark_unenriched(rec: ObservationRecord) -> ObservationRecord:
    """Add an explicit ``enriched=False`` marker; leave all other fields unchanged."""
    prov = dict(rec.provenance)
    prov["enriched"] = False
    return replace(rec, provenance=prov)


def _content_product(rec_product: str, content_product: str) -> str:
    """Return a confident compatible content product.

    Otherwise, retain the manifest product. A trailing ``'?'`` marks an uncertain
    product, such as PMW ``'TC-PRIMED?'``, which cannot overwrite the filename product.
    """
    if content_product and not content_product.endswith("?"):
        return content_product
    return rec_product


def _product_created(modality: Modality, time_metadata: dict[str, Any]) -> datetime | None:
    """Parse a single unambiguous ISO creation timestamp per modality, or None.

    GEO/PMW use ``date_created``; SAR uses ``l2ProcessingUtcTime``. A missing or
    non-ISO value yields None (only an unambiguous ISO creation timestamp is trusted).
    """
    source = _PRODUCT_CREATED_SOURCE.get(modality, "")
    raw = time_metadata.get(source) if source else None
    return _parse_iso_or_none(raw)


def _parse_iso_or_none(s: Any) -> datetime | None:
    """Parse iso or none."""
    if not isinstance(s, str) or not s.strip():
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None


def _grid_dims(modality: Modality, dimensions: list[dict[str, Any]]) -> tuple[int, int] | None:
    """Return ``(height, width)`` from obvious content grid dims, or None.

    GEO: root dims y, x. SAR owi-cm: root dims lat, lon (falls back to y, x for owi-ca).
    PMW: no single root grid (per-swath scan/pixel) -> None. UNLIMITED / missing /
    non-positive dims -> None (not deterministic).
    """
    root = _root_dims(dimensions)
    if modality is Modality.GEO:
        return _pair(root, "y", "x")
    if modality is Modality.SAR:
        return _pair(root, "lat", "lon") or _pair(root, "y", "x")
    return None


def _root_dims(dimensions: list[dict[str, Any]]) -> dict[str, int]:
    """Extract global dimension metadata from the inspected product."""
    out: dict[str, int] = {}
    for d in dimensions:
        if d.get("group", "") != "":
            continue
        size = d.get("size")
        if isinstance(size, int) and size > 0:
            out[d["name"]] = size
    return out


def _pair(root: dict[str, int], hname: str, wname: str) -> tuple[int, int] | None:
    """Return a pair of related product attributes."""
    if hname in root and wname in root:
        return root[hname], root[wname]
    return None


def _enriched_provenance(
    base: dict[str, Any],
    insp: dict[str, Any],
    modality: Modality,
    product_created: datetime | None,
    excluded: dict[str, str],
    quality_mask_fields: list[str],
) -> dict[str, Any]:
    """Compact enrichment provenance. Never copies variables/dimensions/global_attrs."""
    reason_counts: dict[str, int] = {}
    for reason in excluded.values():
        reason_counts[reason] = reason_counts.get(reason, 0) + 1
    source = _PRODUCT_CREATED_SOURCE.get(modality, "")
    prov = dict(base)
    prov.update(
        {
            "enriched": True,
            "inspector_version": str(insp.get("provenance", {}).get("inspector_version", "")),
            "product_created_source": source,
            "product_created_set": product_created is not None,
            "channels_source": (
                "content:pmw_canonical_selection"
                if modality is Modality.PMW and "selected_channel_candidates" in insp
                else "content:safe_channel_candidates"
            ),
            "channel_selection": dict(insp.get("channel_selection", {})),
            "excluded_field_count": len(excluded),
            "exclusion_reasons": dict(sorted(reason_counts.items())),
            "excluded_field_names": sorted(excluded.keys()),
            "quality_field_names": sorted(quality_mask_fields),
            "quality_note": (
                "provenance-only field names; quality_flags preserved (metadata-only; "
                "values not read)"
            ),
            "coverage_fraction_note": "not inferred from scaled content; unchanged",
            "available_at_note": "not set by enrichment",
            "center_note": "unchanged (filename_unknown); no causal center claimed",
        }
    )
    return prov
