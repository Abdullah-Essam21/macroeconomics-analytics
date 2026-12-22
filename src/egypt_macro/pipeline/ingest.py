"""Ingest pipeline: discover adapters, fetch/snapshot, parse into Bronze.

Bronze is append-only and content-addressed: re-ingesting identical bytes maps
to the same ``snapshot_id`` and never duplicates rows (spec §1.11).  Parsed
source-shaped rows are persisted in the directory-based
``data/bronze/observations_raw/`` dataset and snapshot provenance in
``data/bronze/snapshot_registry/``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import polars as pl

from egypt_macro.adapters import get_adapter
from egypt_macro.adapters.base import (
    AdapterError,
    IngestContext,
    RawSnapshot,
    Resource,
)
from egypt_macro.catalog import (
    IndicatorCatalog,
    SourceCatalog,
    SourceConfig,
    SourceMapping,
)
from egypt_macro.config import AppConfig, ConfigError, Paths, get_env, get_paths, load_app_config
from egypt_macro.hashing import new_run_id, row_hash
from egypt_macro.io import atomic_write_json, ensure_dir, utc_now
from egypt_macro.log import get_logger
from egypt_macro.pipeline.common import (
    read_optional_dataset,
    to_naive_utc,
    write_dataset,
)

__all__ = [
    "BRONZE_OBSERVATIONS_SCHEMA",
    "BRONZE_REGISTRY_SCHEMA",
    "IngestResult",
    "ingest",
    "run_ingest",
]

logger = get_logger("pipeline.ingest")

BRONZE_REGISTRY_COLUMNS: list[str] = [
    "snapshot_id",
    "source_id",
    "source_url",
    "source_file",
    "retrieved_at",
    "vintage_date",
    "sha256",
    "content_type",
    "license_url",
    "ingestion_run_id",
    "row_count",
    "status",
    "created_at",
]

BRONZE_REGISTRY_SCHEMA: dict[str, Any] = {
    "snapshot_id": pl.String,
    "source_id": pl.String,
    "source_url": pl.String,
    "source_file": pl.String,
    "retrieved_at": pl.Datetime("us"),
    "vintage_date": pl.Date,
    "sha256": pl.String,
    "content_type": pl.String,
    "license_url": pl.String,
    "ingestion_run_id": pl.String,
    "row_count": pl.Int64,
    "status": pl.String,
    "created_at": pl.Datetime("us"),
}

BRONZE_OBSERVATIONS_COLUMNS: list[str] = [
    "snapshot_id",
    "source_id",
    "source_series_code",
    "source_series_name",
    "source_period",
    "source_frequency",
    "source_value",
    "source_column_name",
    "source_unit",
    "source_status",
    "source_vintage_date",
    "raw_row_hash",
    "loaded_at",
]

BRONZE_OBSERVATIONS_SCHEMA: dict[str, Any] = {
    "snapshot_id": pl.String,
    "source_id": pl.String,
    "source_series_code": pl.String,
    "source_series_name": pl.String,
    "source_period": pl.String,
    "source_frequency": pl.String,
    "source_value": pl.String,
    "source_column_name": pl.String,
    "source_unit": pl.String,
    "source_status": pl.String,
    "source_vintage_date": pl.Date,
    "raw_row_hash": pl.String,
    "loaded_at": pl.Datetime("us"),
}


@dataclass(frozen=True)
class IngestResult:
    """Summary of one ingestion run."""

    run_id: str
    started_at: datetime
    finished_at: datetime
    vintage_date: date
    snapshots: list[dict[str, Any]] = field(default_factory=list)
    observation_rows_written: int = 0
    errors: list[str] = field(default_factory=list)
    metadata_path: Path | None = None


def _frame(rows: Sequence[dict[str, Any]], schema: dict[str, Any]) -> pl.DataFrame:
    columns = {name: [row.get(name) for row in rows] for name in schema}
    return pl.DataFrame(columns, schema=schema)


def _as_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _raw_row_frame(
    rows: Sequence[Mapping[str, Any]],
    *,
    snapshot: RawSnapshot,
    mapping: SourceMapping,
    vintage_date: date,
    loaded_at: datetime,
) -> pl.DataFrame:
    output: list[dict[str, Any]] = []
    for row in rows:
        series_code = row.get("series_code")
        if series_code is None:
            series_code = mapping.source_series_code
        row_period = row.get("source_period")
        if row_period is None:
            row_period = row.get("period_label")
        row_frequency = row.get("source_frequency")
        if row_frequency is None:
            row_frequency = mapping.source_frequency.value
        row_unit = row.get("source_unit")
        if row_unit is None:
            row_unit = mapping.source_unit
        status = row.get("obs_status")
        output.append(
            {
                "snapshot_id": snapshot.snapshot_id,
                "source_id": snapshot.source_id,
                "source_series_code": _as_text(series_code),
                "source_series_name": _as_text(row.get("source_series_name")),
                "source_period": _as_text(row_period),
                "source_frequency": _as_text(row_frequency),
                "source_value": _as_text(row.get("raw_value")),
                "source_column_name": _as_text(row.get("source_column_name")),
                "source_unit": _as_text(row_unit),
                "source_status": _as_text(status) if status not in (None, "") else None,
                "source_vintage_date": vintage_date,
                "raw_row_hash": row_hash(dict(row)),
                "loaded_at": loaded_at,
            }
        )
    return _frame(output, BRONZE_OBSERVATIONS_SCHEMA)


def _registry_row(
    snapshot: RawSnapshot,
    *,
    ingestion_run_id: str,
    row_count: int,
    status: str,
    created_at: datetime,
) -> dict[str, Any]:
    return {
        "snapshot_id": snapshot.snapshot_id,
        "source_id": snapshot.source_id,
        "source_url": snapshot.source_url,
        "source_file": snapshot.source_file,
        "retrieved_at": to_naive_utc(snapshot.retrieved_at),
        "vintage_date": snapshot.vintage_date,
        "sha256": snapshot.sha256,
        "content_type": snapshot.content_type,
        "license_url": snapshot.license_url,
        "ingestion_run_id": ingestion_run_id,
        "row_count": row_count,
        "status": status,
        "created_at": created_at,
    }


def _fill_missing_columns(frame: pl.DataFrame, schema: dict[str, Any]) -> pl.DataFrame:
    missing = [
        pl.lit(None, dtype=dtype).alias(name)
        for name, dtype in schema.items()
        if name not in frame.columns
    ]
    if missing:
        frame = frame.with_columns(missing)
    return frame.select(
        [pl.col(name).cast(dtype, strict=False).alias(name) for name, dtype in schema.items()]
    )


def _concat(existing: pl.DataFrame | None, new: pl.DataFrame, schema: dict[str, Any]) -> pl.DataFrame:
    if existing is None or existing.height == 0:
        return _frame(new.to_dicts(), schema)
    existing_frame = _fill_missing_columns(existing, schema)
    new_frame = _fill_missing_columns(new, schema)
    return pl.concat([existing_frame, new_frame], how="vertical")


def _missing_fred_credential(source: SourceConfig) -> bool:
    if source.adapter != "fred":
        return False
    env_name = source.api_key_env or "FRED_API_KEY"
    return not get_env(env_name)


def _selected_sources(
    sources: SourceCatalog,
    source_ids: Sequence[str] | None,
) -> list[SourceConfig]:
    enabled = sources.enabled_sources()
    if source_ids is None:
        return sorted(enabled, key=lambda source: source.source_id)
    wanted = set(source_ids)
    unknown = wanted - set(sources.sources)
    if unknown:
        raise ConfigError(f"Unknown source_id(s): {', '.join(sorted(unknown))}")
    return sorted(
        (source for source in enabled if source.source_id in wanted),
        key=lambda source: source.source_id,
    )


def ingest(
    paths: Paths | None = None,
    *,
    sources: SourceCatalog | None = None,
    indicators: IndicatorCatalog | None = None,
    app: AppConfig | None = None,
    vintage_date: date | None = None,
    run_id: str | None = None,
    start_year: int | None = None,
    end_year: int | None = None,
    source_ids: Sequence[str] | None = None,
    logger: Any | None = None,
) -> IngestResult:
    """Fetch/register enabled sources and persist immutable Bronze snapshots/rows."""
    active_logger = logger or globals()["logger"]
    resolved_paths = paths or get_paths()
    resolved_sources = sources or SourceCatalog.load(
        resolved_paths.sources_config if resolved_paths.sources_config.is_file() else None
    )
    resolved_indicators = indicators or IndicatorCatalog.load(
        resolved_paths.indicators_config if resolved_paths.indicators_config.is_dir() else None
    )
    resolved_app = app or load_app_config(
        resolved_paths.app_config if resolved_paths.app_config.is_file() else None
    )
    for warning in resolved_indicators.validate(resolved_sources, resolved_app):
        active_logger.debug("catalog warning: %s", warning)

    resolved_run_id = run_id or new_run_id()
    started_at = utc_now()
    resolved_vintage = vintage_date or started_at.date()
    if isinstance(resolved_vintage, datetime):
        resolved_vintage = resolved_vintage.date()
    context = IngestContext(
        ingestion_run_id=resolved_run_id,
        vintage_date=resolved_vintage,
        start_year=start_year if start_year is not None else resolved_app.platform.default_start_year,
        end_year=end_year if end_year is not None else started_at.year + 5,
    )
    loaded_at = to_naive_utc(utc_now())
    created_at = loaded_at

    existing_registry = read_optional_dataset(resolved_paths.bronze_snapshot_registry)
    existing_raw = read_optional_dataset(resolved_paths.bronze_observations_raw)
    known_snapshot_ids: set[str] = set()
    if existing_registry is not None and "snapshot_id" in existing_registry.columns:
        known_snapshot_ids = set(existing_registry["snapshot_id"].to_list())
    known_raw_snapshot_ids: set[str] = set()
    if existing_raw is not None and "snapshot_id" in existing_raw.columns:
        known_raw_snapshot_ids = set(existing_raw["snapshot_id"].to_list())

    new_registry_rows: list[dict[str, Any]] = []
    new_raw_frames: list[pl.DataFrame] = []
    snapshot_summaries: list[dict[str, Any]] = []
    errors: list[str] = []
    rows_written = 0

    for source in _selected_sources(resolved_sources, source_ids):
        if _missing_fred_credential(source):
            message = (
                f"skip source {source.source_id}: required environment variable "
                f"{source.api_key_env or 'FRED_API_KEY'} is not set"
            )
            active_logger.warning(message)
            errors.append(message)
            continue

        mappings = resolved_indicators.active_mappings_for_source(
            resolved_sources, source.source_id
        )
        adapter = None
        try:
            # Parse/normalize happen in transform; ingest only fetches/snapshots/parses.
            adapter = get_adapter(source, paths=resolved_paths, logger=active_logger)
            resources = adapter.discover(mappings, context)
        except Exception as exc:
            message = f"source {source.source_id} discovery failed: {exc}"
            active_logger.warning(message)
            errors.append(message)
            if adapter is not None:
                adapter.close()
            continue

        try:
            for resource in resources:
                if resource.mapping is None:
                    # Resolve the mapping from the catalog when an adapter did
                    # not attach it (file-drop resources always include one).
                    resource = _resolve_resource_mapping(
                        resource, source, resolved_indicators, resolved_sources
                    )
                try:
                    payload = adapter.fetch(resource)
                    snapshot = adapter.snapshot(resource, payload, context)
                except Exception as exc:
                    message = (
                        f"source {source.source_id} resource {resource.resource_id} "
                        f"fetch/snapshot failed: {exc}"
                    )
                    active_logger.warning(message)
                    errors.append(message)
                    continue

                summary: dict[str, Any] = {
                    "snapshot_id": snapshot.snapshot_id,
                    "source_id": snapshot.source_id,
                    "sha256": snapshot.sha256,
                    "resource_id": resource.resource_id,
                    "indicator_code": resource.indicator_code,
                    "row_count": 0,
                    "status": "ALREADY_PRESENT",
                }
                snapshot_summaries.append(summary)

                need_parse = snapshot.snapshot_id not in known_raw_snapshot_ids
                if not need_parse:
                    if snapshot.snapshot_id not in known_snapshot_ids:
                        new_registry_rows.append(
                            _registry_row(
                                snapshot,
                                ingestion_run_id=context.ingestion_run_id,
                                row_count=0,
                                status="INGESTED",
                                created_at=created_at,
                            )
                        )
                        known_snapshot_ids.add(snapshot.snapshot_id)
                    continue

                mapping = resource.mapping
                if mapping is None:
                    message = (
                        f"source {source.source_id} resource {resource.resource_id} "
                        "has no catalog mapping; snapshot retained without rows"
                    )
                    active_logger.warning(message)
                    errors.append(message)
                    if snapshot.snapshot_id not in known_snapshot_ids:
                        new_registry_rows.append(
                            _registry_row(
                                snapshot,
                                ingestion_run_id=context.ingestion_run_id,
                                row_count=0,
                                status="NO_MAPPING",
                                created_at=created_at,
                            )
                        )
                        known_snapshot_ids.add(snapshot.snapshot_id)
                    continue

                try:
                    parsed_rows = adapter.parse(snapshot)
                except AdapterError as exc:
                    message = (
                        f"source {source.source_id} snapshot {snapshot.snapshot_id} "
                        f"parse failed: {exc}"
                    )
                    active_logger.warning(message)
                    errors.append(message)
                    if snapshot.snapshot_id not in known_snapshot_ids:
                        new_registry_rows.append(
                            _registry_row(
                                snapshot,
                                ingestion_run_id=context.ingestion_run_id,
                                row_count=0,
                                status="PARSE_FAILED",
                                created_at=created_at,
                            )
                        )
                        known_snapshot_ids.add(snapshot.snapshot_id)
                    summary["status"] = "PARSE_FAILED"
                    known_raw_snapshot_ids.add(snapshot.snapshot_id)
                    continue

                raw_frame = _raw_row_frame(
                    parsed_rows,
                    snapshot=snapshot,
                    mapping=mapping,
                    vintage_date=context.vintage_date,
                    loaded_at=loaded_at,
                )
                new_raw_frames.append(raw_frame)
                rows_written += raw_frame.height
                known_raw_snapshot_ids.add(snapshot.snapshot_id)
                summary["row_count"] = raw_frame.height
                summary["status"] = "INGESTED"

                if snapshot.snapshot_id not in known_snapshot_ids:
                    new_registry_rows.append(
                        _registry_row(
                            snapshot,
                            ingestion_run_id=context.ingestion_run_id,
                            row_count=raw_frame.height,
                            status="INGESTED",
                            created_at=created_at,
                        )
                    )
                    known_snapshot_ids.add(snapshot.snapshot_id)
        finally:
            if adapter is not None:
                adapter.close()

    if new_registry_rows:
        new_registry = _frame(new_registry_rows, BRONZE_REGISTRY_SCHEMA)
        combined_registry = _concat(existing_registry, new_registry, BRONZE_REGISTRY_SCHEMA)
        write_dataset(combined_registry, resolved_paths.bronze_snapshot_registry)

    if new_raw_frames:
        new_raw = (
            new_raw_frames[0]
            if len(new_raw_frames) == 1
            else pl.concat(new_raw_frames, how="vertical")
        )
        combined_raw = _concat(existing_raw, new_raw, BRONZE_OBSERVATIONS_SCHEMA)
        write_dataset(combined_raw, resolved_paths.bronze_observations_raw)

    finished_at = utc_now()
    metadata_payload = {
        "run_id": resolved_run_id,
        "started_at": started_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "finished_at": finished_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "vintage_date": resolved_vintage.isoformat(),
        "observation_rows_written": rows_written,
        "snapshots": snapshot_summaries,
        "errors": errors,
    }
    metadata_path = ensure_dir(resolved_paths.metadata_ingestion_runs) / (
        f"{resolved_run_id}.json"
    )
    atomic_write_json(metadata_path, metadata_payload)

    active_logger.info(
        "ingest complete run_id=%s snapshots=%d raw_rows_written=%d errors=%d",
        resolved_run_id,
        len(snapshot_summaries),
        rows_written,
        len(errors),
    )
    return IngestResult(
        run_id=resolved_run_id,
        started_at=started_at,
        finished_at=finished_at,
        vintage_date=resolved_vintage,
        snapshots=snapshot_summaries,
        observation_rows_written=rows_written,
        errors=errors,
        metadata_path=metadata_path,
    )


def _resolve_resource_mapping(
    resource: Resource,
    source: SourceConfig,
    indicators: IndicatorCatalog,
    sources: SourceCatalog,
) -> Resource:
    if resource.mapping is not None:
        return resource
    if resource.indicator_code:
        indicator = indicators.indicators.get(resource.indicator_code)
        if indicator is not None:
            mapping = indicator.mapping_for(source.source_id)
            if mapping is not None:
                return Resource(
                    source_id=resource.source_id,
                    resource_id=resource.resource_id,
                    indicator_code=resource.indicator_code,
                    mapping=mapping,
                    url=resource.url,
                    params=resource.params,
                    path=resource.path,
                    file_spec=resource.file_spec,
                    metadata=resource.metadata,
                )
    for indicator, mapping in indicators.active_mappings_for_source(
        sources, source.source_id
    ):
        if mapping.source_series_code == resource.metadata.get("series_code"):
            return Resource(
                source_id=resource.source_id,
                resource_id=resource.resource_id,
                indicator_code=resource.indicator_code or indicator.indicator_code,
                mapping=mapping,
                url=resource.url,
                params=resource.params,
                path=resource.path,
                file_spec=resource.file_spec,
                metadata=resource.metadata,
            )
    return resource


# Short alias used by some call sites / tests.
run_ingest = ingest
