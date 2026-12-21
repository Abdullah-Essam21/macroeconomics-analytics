"""Transform pipeline: Bronze snapshots -> Silver canonical -> Gold marts.

Normalization runs inside the adapter layer (re-parsing immutable Bronze
snapshots and metadata sidecars), then the deterministic SQL DAG in ``sql/``
builds Silver current-resolution views, Gold ``macro_series``, ``kpi_macro``,
coverage and relationship tables.  Final tables are exported as directory-based
Parquet datasets (spec §5.6).
"""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from egypt_macro.adapters import get_adapter
from egypt_macro.adapters.base import (
    AdapterError,
    NormalizedObservation,
    RawSnapshot,
)
from egypt_macro.align import DatedValue, aggregate_to_annual
from egypt_macro.catalog import (
    FileSpec,
    IndicatorCatalog,
    IndicatorConfig,
    SourceCatalog,
    SourceConfig,
    SourceMapping,
)
from egypt_macro.config import AppConfig, Paths, get_paths, load_app_config
from egypt_macro.hashing import new_run_id, observation_id
from egypt_macro.io import read_json, utc_now
from egypt_macro.log import get_logger
from egypt_macro.periods import CalendarBasis, Frequency, Period
from egypt_macro.pipeline.common import (
    parse_iso_date,
    parse_iso_datetime,
    read_optional_dataset,
    write_dataset,
)
from egypt_macro.sql_runner import SqlRunner

__all__ = [
    "DIM_INDICATOR_SCHEMA",
    "DIM_PERIOD_SCHEMA",
    "DIM_SOURCE_SCHEMA",
    "GOLD_COVERAGE_COLUMNS",
    "GOLD_KPI_COLUMNS",
    "GOLD_MACRO_COLUMNS",
    "GOLD_RELATIONSHIP_COLUMNS",
    "GOLD_ROLLING_COLUMNS",
    "OBSERVATION_COLUMNS",
    "TransformResult",
    "build_dimension_frames",
    "normalize_snapshots",
    "observations_frame",
    "run_transform",
    "transform",
]

logger = get_logger("pipeline.transform")

# ---------------------------------------------------------------------------
# Schemas / column lists
# ---------------------------------------------------------------------------

OBSERVATION_COLUMNS: list[str] = [
    "observation_id",
    "indicator_code",
    "freq",
    "period_start",
    "period_end",
    "calendar_basis",
    "fiscal_year",
    "source_id",
    "source_series_code",
    "source_unit",
    "value",
    "unit",
    "is_forecast",
    "vintage_date",
    "snapshot_hash",
    "ingestion_run_id",
    "is_current",
    "missingness_code",
    "source_quality",
]

OBSERVATION_SCHEMA: dict[str, Any] = {
    "observation_id": pl.String,
    "indicator_code": pl.String,
    "freq": pl.String,
    "period_start": pl.Date,
    "period_end": pl.Date,
    "calendar_basis": pl.String,
    "fiscal_year": pl.Int64,
    "source_id": pl.String,
    "source_series_code": pl.String,
    "source_unit": pl.String,
    "value": pl.Float64,
    "unit": pl.String,
    "is_forecast": pl.Boolean,
    "vintage_date": pl.Date,
    "snapshot_hash": pl.String,
    "ingestion_run_id": pl.String,
    "is_current": pl.Boolean,
    "missingness_code": pl.String,
    "source_quality": pl.String,
}

DIM_INDICATOR_SCHEMA: dict[str, Any] = {
    "indicator_code": pl.String,
    "label": pl.String,
    "domain": pl.String,
    "semantic_type": pl.String,
    "canonical_unit": pl.String,
    "description": pl.String,
    "enabled": pl.Boolean,
}

DIM_SOURCE_SCHEMA: dict[str, Any] = {
    "source_id": pl.String,
    "source_name": pl.String,
    "tier": pl.Int64,
    "source_url": pl.String,
    "license_url": pl.String,
    "attribution_required": pl.Boolean,
}

DIM_PERIOD_SCHEMA: dict[str, Any] = {
    "period_end": pl.Date,
    "freq": pl.String,
    "calendar_basis": pl.String,
    "period_start": pl.Date,
    "fiscal_year": pl.Int64,
}

PRECEDENCE_SCHEMA: dict[str, Any] = {
    "indicator_code": pl.String,
    "source_id": pl.String,
    "priority": pl.Int64,
}

GOLD_MACRO_COLUMNS: list[str] = [
    "indicator_code",
    "freq",
    "period_start",
    "period_end",
    "calendar_basis",
    "fiscal_year",
    "value",
    "unit",
    "source_id",
    "vintage_date",
    "is_forecast",
]

GOLD_KPI_COLUMNS: list[str] = [
    "period_start",
    "period_end",
    "freq",
    "calendar_basis",
    "fiscal_year",
    "is_forecast",
    "real_gdp_growth",
    "inflation",
    "unemployment_rate",
    "nominal_interest_rate",
    "real_interest_rate",
    "exchange_rate_egp_usd",
    "exports_usd",
    "imports_usd",
    "current_account_gdp",
    "fdi_usd",
    "remittances_usd",
    "fiscal_balance_gdp",
    "public_debt_gdp",
    "gdp_current_usd",
    "population",
    "gdp_per_capita_usd",
    "trade_balance_usd",
    "trade_openness_pct",
    "fdi_gdp",
    "remittances_gdp",
    "exact_ex_post_real_rate",
]

GOLD_COVERAGE_COLUMNS: list[str] = [
    "indicator_code",
    "freq",
    "calendar_basis",
    "is_forecast",
    "first_period_start",
    "last_period_end",
    "observed_periods",
    "source_ids",
    "latest_vintage_date",
]

GOLD_RELATIONSHIP_COLUMNS: list[str] = [
    "relationship_name",
    "indicator_x",
    "indicator_y",
    "freq",
    "calendar_basis",
    "is_forecast",
    "date_range_start",
    "date_range_end",
    "paired_observation_count",
    "correlation",
    "missingness_treatment",
    "source_resolution",
]

GOLD_ROLLING_COLUMNS: list[str] = [
    "relationship_name",
    "indicator_x",
    "indicator_y",
    "freq",
    "calendar_basis",
    "is_forecast",
    "window_periods",
    "window_end",
    "date_range_start",
    "date_range_end",
    "paired_observation_count",
    "rolling_correlation",
    "missingness_treatment",
    "source_resolution",
]

_BRONZE_REGISTRY_COLUMNS = [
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

_BRONZE_RAW_COLUMNS = [
    "snapshot_id",
    "source_id",
    "source_series_code",
    "source_series_name",
    "source_period",
    "source_frequency",
    "source_value",
    "source_unit",
    "source_status",
    "source_vintage_date",
    "raw_row_hash",
    "loaded_at",
]


@dataclass(frozen=True)
class TransformResult:
    """Summary of one transform run and the datasets it wrote."""

    run_id: str
    started_at: datetime
    finished_at: datetime
    observations: int
    macro_series: int
    kpi_macro: int
    coverage: int
    relationship_correlations: int
    relationship_rolling: int
    outputs: dict[str, Path]


# ---------------------------------------------------------------------------
# Frame helpers
# ---------------------------------------------------------------------------


def _frame(rows: Sequence[dict[str, Any]], schema: dict[str, Any]) -> pl.DataFrame:
    columns = {name: [row.get(name) for row in rows] for name in schema}
    return pl.DataFrame(columns, schema=schema)


def observations_frame(observations: Sequence[NormalizedObservation]) -> pl.DataFrame:
    """Build a Polars frame matching the Silver candidate columns."""
    return _frame([observation.as_row() for observation in observations], OBSERVATION_SCHEMA)


def build_dimension_frames(
    sources: SourceCatalog,
    indicators: IndicatorCatalog,
    observations: Sequence[NormalizedObservation],
) -> dict[str, pl.DataFrame]:
    """Build the Silver dimension and precedence frames."""
    indicator_rows = [
        {
            "indicator_code": indicator.indicator_code,
            "label": indicator.label,
            "domain": indicator.domain,
            "semantic_type": indicator.semantic_type.value,
            "canonical_unit": indicator.unit,
            "description": indicator.description,
            "enabled": True,
        }
        for indicator in sorted(
            indicators.indicators.values(), key=lambda item: item.indicator_code
        )
    ]
    source_rows = [
        {
            "source_id": source.source_id,
            "source_name": source.name,
            "tier": source.tier,
            "source_url": source.homepage_url or source.base_url,
            "license_url": source.license_url,
            "attribution_required": source.attribution_required,
        }
        for source in sorted(sources.sources.values(), key=lambda item: item.source_id)
    ]
    periods: dict[tuple[Any, ...], Period] = {}
    for observation in observations:
        period = observation.period
        periods[(period.period_end, period.freq.value, period.calendar_basis.value)] = period
    period_rows = [
        periods[key].as_row()
        for key in sorted(periods, key=lambda item: (item[1], item[2], item[0]))
    ]
    precedence_rows = indicators.precedence_rows()
    return {
        "dim_indicator": _frame(indicator_rows, DIM_INDICATOR_SCHEMA),
        "dim_source": _frame(source_rows, DIM_SOURCE_SCHEMA),
        "dim_period": _frame(period_rows, DIM_PERIOD_SCHEMA),
        "source_precedence": _frame(precedence_rows, PRECEDENCE_SCHEMA),
    }


# ---------------------------------------------------------------------------
# Snapshot reconstruction + normalization
# ---------------------------------------------------------------------------


def _resolve_mapping(
    meta: dict[str, Any],
    source: SourceConfig,
    indicators: IndicatorCatalog,
) -> tuple[IndicatorConfig, SourceMapping, FileSpec | None] | None:
    indicator_code = meta.get("indicator_code")
    series_code = meta.get("series_code")
    file_spec_name = meta.get("file_spec")

    indicator: IndicatorConfig | None = None
    if isinstance(indicator_code, str):
        indicator = indicators.indicators.get(indicator_code)
    if indicator is None:
        for candidate in indicators.indicators.values():
            for mapping in candidate.mappings:
                if (
                    mapping.source_id == source.source_id
                    and mapping.source_series_code == series_code
                ):
                    return candidate, mapping, None
            for spec in source.files:
                if spec.name == series_code and spec.indicator_code == candidate.indicator_code:
                    return candidate, spec.to_mapping(), spec
        return None

    if isinstance(file_spec_name, str) and file_spec_name:
        for spec in source.files:
            if spec.name == file_spec_name and spec.indicator_code == indicator.indicator_code:
                return indicator, spec.to_mapping(), spec

    for mapping in indicator.mappings:
        if mapping.source_id != source.source_id:
            continue
        if series_code is None or mapping.source_series_code == series_code:
            return indicator, mapping, None

    for spec in source.files:
        if spec.indicator_code != indicator.indicator_code:
            continue
        if series_code is None or spec.name == series_code:
            return indicator, spec.to_mapping(), spec

    mapping = indicator.mapping_for(source.source_id)
    if mapping is not None:
        return indicator, mapping, None
    return None


def _snapshot_from_metadata(
    meta: dict[str, Any],
    source: SourceConfig,
    paths: Paths,
) -> RawSnapshot:
    source_id = str(meta["source_id"])
    digest = str(meta["sha256"])
    stored_path = Path(meta["path"]) if meta.get("path") else None
    suffix = stored_path.suffix if stored_path is not None and stored_path.suffix else ".json"
    candidate = paths.bronze_snapshots / source_id / f"{digest}{suffix}"
    if not candidate.is_file() and stored_path is not None and stored_path.is_file():
        candidate = stored_path
    if not candidate.is_file():
        raise FileNotFoundError(
            f"Snapshot payload not found for {meta.get('snapshot_id') or digest}: {candidate}"
        )

    file_spec: FileSpec | None = None
    file_spec_name = meta.get("file_spec")
    if isinstance(file_spec_name, str) and file_spec_name:
        for spec in source.files:
            if spec.name == file_spec_name:
                file_spec = spec
                break

    return RawSnapshot(
        snapshot_id=str(meta.get("snapshot_id") or f"{source_id}::{digest}"),
        source_id=source_id,
        sha256=digest,
        path=candidate,
        size_bytes=candidate.stat().st_size,
        retrieved_at=parse_iso_datetime(meta["retrieved_at"]),
        vintage_date=parse_iso_date(meta["vintage_date"]),
        ingestion_run_id=str(meta["ingestion_run_id"]),
        resource_id=meta.get("resource_id"),
        indicator_code=meta.get("indicator_code"),
        series_code=meta.get("series_code"),
        source_url=meta.get("source_url"),
        source_file=meta.get("source_file"),
        content_type=meta.get("content_type"),
        license_url=meta.get("license_url"),
        file_spec=file_spec,
    )


def _align_monthly_to_annual(
    observations: Sequence[NormalizedObservation],
    indicator: IndicatorConfig,
    mapping: SourceMapping,
) -> list[NormalizedObservation]:
    if (
        mapping.source_frequency is not Frequency.MONTHLY
        or indicator.frequency is not Frequency.ANNUAL
    ):
        return list(observations)
    rule = indicator.monthly_to_annual()
    if rule is None:
        return list(observations)

    grouped: dict[tuple[Any, ...], list[NormalizedObservation]] = {}
    for observation in observations:
        key = (
            observation.source_id,
            observation.indicator_code,
            observation.source_series_code,
            observation.is_forecast,
            observation.vintage_date,
            observation.snapshot_hash,
            observation.ingestion_run_id,
        )
        grouped.setdefault(key, []).append(observation)

    aligned: list[NormalizedObservation] = []
    for key in sorted(grouped, key=lambda item: tuple(str(part) for part in item)):
        group = grouped[key]
        points: dict[tuple[Any, ...], DatedValue] = {}
        for observation in group:
            points[observation.period.identity] = DatedValue(
                period=observation.period,
                value=observation.value,
                missingness=observation.missingness_code,
            )
        aggregations = aggregate_to_annual(
            points.values(),
            basis=CalendarBasis.CALENDAR_YEAR,
            rule=rule,
            semantic_type=indicator.semantic_type,
        )
        for point in aggregations:
            if point.value is None and not mapping.emit_missing:
                continue
            first = group[0]
            obs_id = observation_id(
                indicator_code=indicator.indicator_code,
                period=point.period,
                source_id=mapping.source_id,
                is_forecast=first.is_forecast,
                vintage_date=first.vintage_date,
                snapshot_hash=first.snapshot_hash,
                source_series_code=mapping.source_series_code,
            )
            aligned.append(
                NormalizedObservation(
                    observation_id=obs_id,
                    indicator_code=indicator.indicator_code,
                    period=point.period,
                    source_id=mapping.source_id,
                    source_series_code=mapping.source_series_code,
                    source_unit=mapping.source_unit,
                    value=point.value,
                    unit=indicator.unit,
                    is_forecast=first.is_forecast,
                    vintage_date=first.vintage_date,
                    snapshot_hash=first.snapshot_hash,
                    ingestion_run_id=first.ingestion_run_id,
                    missingness_code=point.missingness_code,
                    source_quality=None,
                    is_current=False,
                )
            )
    return aligned


def normalize_snapshots(
    paths: Paths,
    sources: SourceCatalog,
    indicators: IndicatorCatalog,
    *,
    log: Any | None = None,
) -> list[NormalizedObservation]:
    """Re-parse retained Bronze snapshots into canonical Silver candidates."""
    active_logger = log or logger
    metadata_root = paths.metadata_source_registry / "snapshots"
    if not metadata_root.is_dir():
        return []

    metadata_files = sorted(
        (path for path in metadata_root.rglob("*.json") if path.is_file()),
        key=lambda item: item.as_posix(),
    )
    adapters: dict[str, Any] = {}
    observations: dict[str, NormalizedObservation] = {}

    try:
        for metadata_path in metadata_files:
            meta = read_json(metadata_path)
            if not isinstance(meta, dict):
                active_logger.warning("skip non-object snapshot metadata: %s", metadata_path)
                continue
            source_id = meta.get("source_id")
            source = sources.sources.get(source_id) if isinstance(source_id, str) else None
            if source is None:
                active_logger.warning(
                    "skip snapshot metadata for unknown source %r: %s", source_id, metadata_path
                )
                continue
            resolved = _resolve_mapping(meta, source, indicators)
            if resolved is None:
                active_logger.warning(
                    "skip snapshot metadata with no catalog mapping: %s", metadata_path
                )
                continue
            indicator, mapping, _file_spec = resolved
            snapshot = _snapshot_from_metadata(meta, source, paths)

            adapter = adapters.get(source.source_id)
            if adapter is None:
                # Parse/normalize never touch HTTP; pass a placeholder to avoid
                # constructing an HTTP client for an offline transformation.
                adapter = get_adapter(source, http=object(), paths=paths)
                adapters[source.source_id] = adapter

            try:
                rows = adapter.parse(snapshot)
                candidates = adapter.normalize(
                    rows,
                    indicator=indicator,
                    mapping=mapping,
                    snapshot=snapshot,
                )
            except AdapterError as exc:
                active_logger.warning(
                    "skip snapshot %s during normalization: %s",
                    snapshot.snapshot_id,
                    exc,
                )
                continue

            aligned = _align_monthly_to_annual(candidates, indicator, mapping)
            for observation in aligned:
                observations[observation.observation_id] = observation
    finally:
        for adapter in adapters.values():
            with contextlib.suppress(Exception):  # pragma: no cover - defensive cleanup
                adapter.close()

    return [observations[key] for key in sorted(observations)]


# ---------------------------------------------------------------------------
# DuckDB loading hooks
# ---------------------------------------------------------------------------


def _insert_frame(
    con: Any,
    register_name: str,
    frame: pl.DataFrame,
    table: str,
    columns: Sequence[str],
    *,
    select_columns: Sequence[str] | None = None,
) -> None:
    con.register(register_name, frame)
    selected = list(select_columns or columns)
    con.execute(
        f"INSERT INTO {table} ({', '.join(columns)}) "
        f"SELECT {', '.join(selected)} FROM {register_name}"
    )


def _load_bronze(
    con: Any,
    registry: pl.DataFrame | None,
    raw: pl.DataFrame | None,
) -> None:
    if registry is not None and registry.height > 0:
        _insert_frame(
            con,
            "_bronze_registry",
            registry.select(_BRONZE_REGISTRY_COLUMNS),
            "bronze.snapshot_registry",
            _BRONZE_REGISTRY_COLUMNS,
        )
    if raw is not None and raw.height > 0:
        _insert_frame(
            con,
            "_bronze_raw",
            raw.select(_BRONZE_RAW_COLUMNS),
            "bronze.observations_raw",
            _BRONZE_RAW_COLUMNS,
        )


def _load_silver_inputs(
    con: Any,
    dimensions: dict[str, pl.DataFrame],
    observations: pl.DataFrame,
) -> None:
    _insert_frame(
        con,
        "_dim_indicator",
        dimensions["dim_indicator"],
        "silver.dim_indicator",
        list(DIM_INDICATOR_SCHEMA),
    )
    _insert_frame(
        con,
        "_dim_source",
        dimensions["dim_source"],
        "silver.dim_source",
        list(DIM_SOURCE_SCHEMA),
    )
    _insert_frame(
        con,
        "_dim_period",
        dimensions["dim_period"],
        "silver.dim_period",
        list(DIM_PERIOD_SCHEMA),
    )
    _insert_frame(
        con,
        "_source_precedence",
        dimensions["source_precedence"],
        "silver.source_precedence",
        list(PRECEDENCE_SCHEMA),
    )
    _insert_frame(
        con,
        "_silver_observations",
        observations,
        "silver.indicator_observations",
        OBSERVATION_COLUMNS,
    )


# ---------------------------------------------------------------------------
# Transform entry point
# ---------------------------------------------------------------------------


def _add_year(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        pl.col("period_end").cast(pl.Date).dt.year().alias("year"),
    )


def transform(
    paths: Paths | None = None,
    *,
    sql_dir: str | Path | None = None,
    sources: SourceCatalog | None = None,
    indicators: IndicatorCatalog | None = None,
    app: AppConfig | None = None,
    run_id: str | None = None,
    logger: Any | None = None,
) -> TransformResult:
    """Run normalization + the SQL DAG and write Silver/Gold Parquet datasets."""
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
    warnings = resolved_indicators.validate(resolved_sources, resolved_app)
    for warning in warnings:
        active_logger.debug("catalog warning: %s", warning)

    resolved_sql_dir = Path(sql_dir) if sql_dir is not None else resolved_paths.sql
    resolved_run_id = run_id or new_run_id()
    started_at = utc_now()

    observations = normalize_snapshots(
        resolved_paths,
        resolved_sources,
        resolved_indicators,
        log=active_logger,
    )
    observations_df = observations_frame(observations)
    dimensions = build_dimension_frames(resolved_sources, resolved_indicators, observations)
    bronze_registry = read_optional_dataset(resolved_paths.bronze_snapshot_registry)
    bronze_raw = read_optional_dataset(resolved_paths.bronze_observations_raw)

    con = duckdb.connect(":memory:")
    try:
        hooks = {
            "20_silver/001_dimensions.sql": lambda connection: _load_bronze(
                connection, bronze_registry, bronze_raw
            ),
            "20_silver/020_current_views.sql": lambda connection: _load_silver_inputs(
                connection, dimensions, observations_df
            ),
        }
        runner = SqlRunner(
            resolved_sql_dir,
            stages=["00_bootstrap", "10_bronze", "20_silver", "30_gold"],
        )
        runner.run(con, run_id=resolved_run_id, pre_hooks=hooks)

        silver_df = con.execute(
            f"SELECT {', '.join(OBSERVATION_COLUMNS)}, created_at "
            "FROM silver.indicator_observations ORDER BY observation_id"
        ).pl()
        macro_df = con.execute(
            f"SELECT {', '.join(GOLD_MACRO_COLUMNS)} "
            "FROM gold.macro_series "
            "ORDER BY indicator_code, freq, calendar_basis, period_start, is_forecast"
        ).pl()
        kpi_df = con.execute(
            f"SELECT {', '.join(GOLD_KPI_COLUMNS)} "
            "FROM gold.kpi_macro "
            "ORDER BY freq, calendar_basis, period_start, is_forecast"
        ).pl()
        coverage_df = con.execute(
            f"SELECT {', '.join(GOLD_COVERAGE_COLUMNS)} "
            "FROM gold.coverage "
            "ORDER BY indicator_code, freq, calendar_basis, is_forecast"
        ).pl()
        relationships_df = con.execute(
            f"SELECT {', '.join(GOLD_RELATIONSHIP_COLUMNS)} "
            "FROM gold.relationship_correlations "
            "ORDER BY relationship_name, freq, calendar_basis, is_forecast"
        ).pl()
        rolling_df = con.execute(
            f"SELECT {', '.join(GOLD_ROLLING_COLUMNS)} "
            "FROM gold.relationship_rolling_correlations "
            "ORDER BY relationship_name, freq, calendar_basis, is_forecast, "
            "window_periods, window_end"
        ).pl()
    finally:
        con.close()

    outputs = {
        "silver_observations": resolved_paths.silver_observations,
        "gold_macro_series": resolved_paths.gold_macro_series,
        "gold_kpi_macro": resolved_paths.gold_kpi_macro,
        "gold_coverage": resolved_paths.gold_coverage,
        "gold_relationship_correlations": resolved_paths.gold_relationship_correlations,
        "gold_relationship_rolling": resolved_paths.gold_relationship_rolling,
    }

    write_dataset(
        _add_year(silver_df),
        resolved_paths.silver_observations,
        partition_by=["source_id", "freq", "year"],
    )
    write_dataset(
        _add_year(macro_df),
        resolved_paths.gold_macro_series,
        partition_by=["freq", "calendar_basis", "year"],
    )
    write_dataset(
        _add_year(kpi_df),
        resolved_paths.gold_kpi_macro,
        partition_by=["freq", "calendar_basis", "year"],
    )
    write_dataset(coverage_df, resolved_paths.gold_coverage)
    write_dataset(relationships_df, resolved_paths.gold_relationship_correlations)
    write_dataset(rolling_df, resolved_paths.gold_relationship_rolling)

    finished_at = utc_now()
    active_logger.info(
        "transform complete run_id=%s observations=%d macro_series=%d kpi_macro=%d",
        resolved_run_id,
        silver_df.height,
        macro_df.height,
        kpi_df.height,
    )
    return TransformResult(
        run_id=resolved_run_id,
        started_at=started_at,
        finished_at=finished_at,
        observations=silver_df.height,
        macro_series=macro_df.height,
        kpi_macro=kpi_df.height,
        coverage=coverage_df.height,
        relationship_correlations=relationships_df.height,
        relationship_rolling=rolling_df.height,
        outputs=outputs,
    )


# Short alias used by some call sites / tests.
run_transform = transform
