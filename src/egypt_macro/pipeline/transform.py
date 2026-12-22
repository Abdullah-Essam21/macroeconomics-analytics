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
from datetime import date, datetime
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
    ensure_ops_runtime,
    load_fx_regimes,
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
    "GOLD_CONFLICT_COLUMNS",
    "GOLD_CONFLICT_SCHEMA",
    "GOLD_COVERAGE_COLUMNS",
    "GOLD_COVERAGE_SCHEMA",
    "GOLD_FX_REGIME_COLUMNS",
    "GOLD_FX_REGIME_SCHEMA",
    "GOLD_KPI_COLUMNS",
    "GOLD_KPI_SCHEMA",
    "GOLD_MACRO_COLUMNS",
    "GOLD_MACRO_SCHEMA",
    "GOLD_MPED_COLUMNS",
    "GOLD_MPED_SCHEMA",
    "GOLD_REBASE_COLUMNS",
    "GOLD_REBASE_SCHEMA",
    "GOLD_RELATIONSHIP_COLUMNS",
    "GOLD_RELATIONSHIP_SCHEMA",
    "GOLD_REVISION_COLUMNS",
    "GOLD_REVISION_SCHEMA",
    "GOLD_ROLLING_COLUMNS",
    "GOLD_ROLLING_SCHEMA",
    "OBSERVATION_COLUMNS",
    "OBSERVATION_SCHEMA",
    "TransformResult",
    "build_dimension_frames",
    "ensure_schema",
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
    "source_column_name",
    "base_year",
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
    "source_column_name": pl.String,
    "base_year": pl.Int64,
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
    "base_year",
]

GOLD_MACRO_SCHEMA: dict[str, Any] = {
    "indicator_code": pl.String,
    "freq": pl.String,
    "period_start": pl.Date,
    "period_end": pl.Date,
    "calendar_basis": pl.String,
    "fiscal_year": pl.Int64,
    "value": pl.Float64,
    "unit": pl.String,
    "source_id": pl.String,
    "vintage_date": pl.Date,
    "is_forecast": pl.Boolean,
    "base_year": pl.Int64,
}

GOLD_MPED_COLUMNS: list[str] = [
    "series_code",
    "dataset",
    "freq",
    "calendar_basis",
    "period_start",
    "period_end",
    "fiscal_year",
    "quarter",
    "price_basis",
    "metric",
    "sector",
    "governorate",
    "region",
    "unit",
    "source_unit",
    "scale_factor",
    "value",
    "is_forecast",
    "base_year",
    "vintage_date",
    "snapshot_hash",
    "source_id",
    "indicator_label",
    "source_column_name",
    "missingness_code",
    "source_period",
]

GOLD_MPED_SCHEMA: dict[str, Any] = {
    "series_code": pl.String,
    "dataset": pl.String,
    "freq": pl.String,
    "calendar_basis": pl.String,
    "period_start": pl.Date,
    "period_end": pl.Date,
    "fiscal_year": pl.Int64,
    "quarter": pl.Int64,
    "price_basis": pl.String,
    "metric": pl.String,
    "sector": pl.String,
    "governorate": pl.String,
    "region": pl.String,
    "unit": pl.String,
    "source_unit": pl.String,
    "scale_factor": pl.Float64,
    "value": pl.Float64,
    "is_forecast": pl.Boolean,
    "base_year": pl.Int64,
    "vintage_date": pl.Date,
    "snapshot_hash": pl.String,
    "source_id": pl.String,
    "indicator_label": pl.String,
    "source_column_name": pl.String,
    "missingness_code": pl.String,
    "source_period": pl.String,
}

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
    "first_period_start",
    "last_period_end",
    "observed_periods",
    "expected_periods",
    "coverage_pct",
    "max_gap",
    "actual_observed_periods",
    "actual_expected_periods",
    "actual_coverage_pct",
    "forecast_observed_periods",
    "forecast_expected_periods",
    "forecast_coverage_pct",
    "coverage_badge",
    "source_ids",
    "latest_vintage_date",
    "latest_observation_period_end",
    "reporting_lag_days",
    "freshness_badge",
    "as_of_date",
    "green_max_days",
    "yellow_max_days",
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

GOLD_KPI_SCHEMA: dict[str, Any] = {
    "period_start": pl.Date,
    "period_end": pl.Date,
    "freq": pl.String,
    "calendar_basis": pl.String,
    "fiscal_year": pl.Int64,
    "is_forecast": pl.Boolean,
    "real_gdp_growth": pl.Float64,
    "inflation": pl.Float64,
    "unemployment_rate": pl.Float64,
    "nominal_interest_rate": pl.Float64,
    "real_interest_rate": pl.Float64,
    "exchange_rate_egp_usd": pl.Float64,
    "exports_usd": pl.Float64,
    "imports_usd": pl.Float64,
    "current_account_gdp": pl.Float64,
    "fdi_usd": pl.Float64,
    "remittances_usd": pl.Float64,
    "fiscal_balance_gdp": pl.Float64,
    "public_debt_gdp": pl.Float64,
    "gdp_current_usd": pl.Float64,
    "population": pl.Float64,
    "gdp_per_capita_usd": pl.Float64,
    "trade_balance_usd": pl.Float64,
    "trade_openness_pct": pl.Float64,
    "fdi_gdp": pl.Float64,
    "remittances_gdp": pl.Float64,
    "exact_ex_post_real_rate": pl.Float64,
}

GOLD_COVERAGE_SCHEMA: dict[str, Any] = {
    "indicator_code": pl.String,
    "freq": pl.String,
    "calendar_basis": pl.String,
    "first_period_start": pl.Date,
    "last_period_end": pl.Date,
    "observed_periods": pl.Int64,
    "expected_periods": pl.Int64,
    "coverage_pct": pl.Float64,
    "max_gap": pl.Int64,
    "actual_observed_periods": pl.Int64,
    "actual_expected_periods": pl.Int64,
    "actual_coverage_pct": pl.Float64,
    "forecast_observed_periods": pl.Int64,
    "forecast_expected_periods": pl.Int64,
    "forecast_coverage_pct": pl.Float64,
    "coverage_badge": pl.String,
    "source_ids": pl.String,
    "latest_vintage_date": pl.Date,
    "latest_observation_period_end": pl.Date,
    "reporting_lag_days": pl.Int64,
    "freshness_badge": pl.String,
    "as_of_date": pl.Date,
    "green_max_days": pl.Int64,
    "yellow_max_days": pl.Int64,
}

GOLD_RELATIONSHIP_SCHEMA: dict[str, Any] = {
    "relationship_name": pl.String,
    "indicator_x": pl.String,
    "indicator_y": pl.String,
    "freq": pl.String,
    "calendar_basis": pl.String,
    "is_forecast": pl.Boolean,
    "date_range_start": pl.Date,
    "date_range_end": pl.Date,
    "paired_observation_count": pl.Int64,
    "correlation": pl.Float64,
    "missingness_treatment": pl.String,
    "source_resolution": pl.String,
}

GOLD_ROLLING_SCHEMA: dict[str, Any] = {
    "relationship_name": pl.String,
    "indicator_x": pl.String,
    "indicator_y": pl.String,
    "freq": pl.String,
    "calendar_basis": pl.String,
    "is_forecast": pl.Boolean,
    "window_periods": pl.Int64,
    "window_end": pl.Date,
    "date_range_start": pl.Date,
    "date_range_end": pl.Date,
    "paired_observation_count": pl.Int64,
    "rolling_correlation": pl.Float64,
    "missingness_treatment": pl.String,
    "source_resolution": pl.String,
}

GOLD_REVISION_COLUMNS: list[str] = [
    "indicator_code",
    "freq",
    "period_start",
    "period_end",
    "calendar_basis",
    "source_id",
    "is_forecast",
    "vintage_date",
    "value",
    "previous_vintage",
    "previous_value",
    "absolute_change",
    "relative_change",
    "revision_class",
]

GOLD_REVISION_SCHEMA: dict[str, Any] = {
    "indicator_code": pl.String,
    "freq": pl.String,
    "period_start": pl.Date,
    "period_end": pl.Date,
    "calendar_basis": pl.String,
    "source_id": pl.String,
    "is_forecast": pl.Boolean,
    "vintage_date": pl.Date,
    "value": pl.Float64,
    "previous_vintage": pl.Date,
    "previous_value": pl.Float64,
    "absolute_change": pl.Float64,
    "relative_change": pl.Float64,
    "revision_class": pl.String,
}

GOLD_REBASE_COLUMNS: list[str] = [
    "indicator_code",
    "freq",
    "period_start",
    "period_end",
    "calendar_basis",
    "is_forecast",
    "event_type",
    "event_code",
    "previous_base_year",
    "new_base_year",
    "previous_source_id",
    "new_source_id",
    "previous_vintage_date",
    "new_vintage_date",
]

GOLD_REBASE_SCHEMA: dict[str, Any] = {
    "indicator_code": pl.String,
    "freq": pl.String,
    "period_start": pl.Date,
    "period_end": pl.Date,
    "calendar_basis": pl.String,
    "is_forecast": pl.Boolean,
    "event_type": pl.String,
    "event_code": pl.String,
    "previous_base_year": pl.Int64,
    "new_base_year": pl.Int64,
    "previous_source_id": pl.String,
    "new_source_id": pl.String,
    "previous_vintage_date": pl.Date,
    "new_vintage_date": pl.Date,
}

GOLD_CONFLICT_COLUMNS: list[str] = [
    "indicator_code",
    "freq",
    "period_start",
    "period_end",
    "calendar_basis",
    "is_forecast",
    "preferred_source_id",
    "preferred_value",
    "preferred_vintage_date",
    "conflicting_source_id",
    "conflicting_value",
    "conflicting_vintage_date",
    "absolute_difference",
    "relative_difference",
    "status",
]

GOLD_CONFLICT_SCHEMA: dict[str, Any] = {
    "indicator_code": pl.String,
    "freq": pl.String,
    "period_start": pl.Date,
    "period_end": pl.Date,
    "calendar_basis": pl.String,
    "is_forecast": pl.Boolean,
    "preferred_source_id": pl.String,
    "preferred_value": pl.Float64,
    "preferred_vintage_date": pl.Date,
    "conflicting_source_id": pl.String,
    "conflicting_value": pl.Float64,
    "conflicting_vintage_date": pl.Date,
    "absolute_difference": pl.Float64,
    "relative_difference": pl.Float64,
    "status": pl.String,
}

GOLD_FX_REGIME_COLUMNS: list[str] = [
    "regime_id",
    "start_date",
    "end_date",
    "label",
    "description",
]

GOLD_FX_REGIME_SCHEMA: dict[str, Any] = {
    "regime_id": pl.String,
    "start_date": pl.Date,
    "end_date": pl.Date,
    "label": pl.String,
    "description": pl.String,
}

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
    "source_column_name",
    "source_unit",
    "source_status",
    "source_vintage_date",
    "raw_row_hash",
    "loaded_at",
]

_BRONZE_REGISTRY_SCHEMA: dict[str, Any] = {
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

_BRONZE_RAW_SCHEMA: dict[str, Any] = {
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
class TransformResult:
    """Summary of one transform run and the datasets it wrote."""

    run_id: str
    started_at: datetime
    finished_at: datetime
    observations: int
    macro_series: int
    kpi_macro: int
    coverage: int
    mped_series: int
    revisions: int
    rebase_events: int
    source_conflicts: int
    fx_regimes: int
    relationship_correlations: int
    relationship_rolling: int
    outputs: dict[str, Path]


# ---------------------------------------------------------------------------
# Frame helpers
# ---------------------------------------------------------------------------


def _frame(rows: Sequence[dict[str, Any]], schema: dict[str, Any]) -> pl.DataFrame:
    columns = {name: [row.get(name) for row in rows] for name in schema}
    return pl.DataFrame(columns, schema=schema)


def ensure_schema(frame: pl.DataFrame, schema: dict[str, Any]) -> pl.DataFrame:
    """Fill missing columns with typed nulls and return the schema order."""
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
                    source_column_name=first.source_column_name,
                    base_year=first.base_year,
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
            if source.adapter == "mped":
                # The official MPED matrices are dimensionally distinct from
                # catalog indicators and are built into gold.mped_series.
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


def _build_mped_series(
    paths: Paths,
    sources: SourceCatalog,
    *,
    log: Any | None = None,
) -> pl.DataFrame:
    """Build ``gold.mped_series`` rows from immutable MPED Bronze snapshots.

    MPED matrices are parsed directly into dimensional Gold rows by the
    dedicated adapter; every unique series/period keeps only its latest
    vintage (ties broken by retrieval timestamp and snapshot hash).
    """
    active_logger = log or logger
    metadata_root = paths.metadata_source_registry / "snapshots"
    if not metadata_root.is_dir():
        return _frame([], GOLD_MPED_SCHEMA)

    metadata_files = sorted(
        (path for path in metadata_root.rglob("*.json") if path.is_file()),
        key=lambda item: item.as_posix(),
    )
    adapters: dict[str, Any] = {}
    winners: dict[tuple[Any, ...], tuple[tuple[Any, ...], dict[str, Any]]] = {}
    try:
        for metadata_path in metadata_files:
            meta = read_json(metadata_path)
            if not isinstance(meta, dict):
                continue
            source_id = meta.get("source_id")
            source = sources.sources.get(source_id) if isinstance(source_id, str) else None
            if source is None or source.adapter != "mped":
                continue
            try:
                snapshot = _snapshot_from_metadata(meta, source, paths)
            except (OSError, KeyError, ValueError) as exc:
                active_logger.warning(
                    "skip MPED snapshot metadata %s: %s", metadata_path, exc
                )
                continue
            adapter = adapters.get(source.source_id)
            if adapter is None:
                adapter = get_adapter(source, http=object(), paths=paths)
                adapters[source.source_id] = adapter
            try:
                rows = adapter.parse(snapshot)
            except AdapterError as exc:
                active_logger.warning(
                    "skip MPED snapshot %s during parsing: %s",
                    snapshot.snapshot_id,
                    exc,
                )
                continue
            for row in rows:
                record = {column: row.get(column) for column in GOLD_MPED_COLUMNS}
                key = (
                    record["series_code"],
                    record["freq"],
                    record["calendar_basis"],
                    record["period_start"],
                    record["period_end"],
                    record["is_forecast"],
                )
                rank = (
                    record["vintage_date"],
                    snapshot.retrieved_at,
                    record["snapshot_hash"] or snapshot.sha256,
                )
                existing = winners.get(key)
                if existing is None or rank >= existing[0]:
                    winners[key] = (rank, record)
    finally:
        for adapter in adapters.values():
            with contextlib.suppress(Exception):  # pragma: no cover - defensive cleanup
                adapter.close()

    ordered = [winners[key][1] for key in sorted(winners, key=lambda item: tuple(str(p) for p in item))]
    return _frame(ordered, GOLD_MPED_SCHEMA)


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
            ensure_schema(registry, _BRONZE_REGISTRY_SCHEMA),
            "bronze.snapshot_registry",
            _BRONZE_REGISTRY_COLUMNS,
        )
    if raw is not None and raw.height > 0:
        _insert_frame(
            con,
            "_bronze_raw",
            ensure_schema(raw, _BRONZE_RAW_SCHEMA),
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
    as_of_date: date | None = None,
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
    resolved_as_of_date = as_of_date or date.today()
    started_at = utc_now()

    observations = normalize_snapshots(
        resolved_paths,
        resolved_sources,
        resolved_indicators,
        log=active_logger,
    )
    mped_frame = _build_mped_series(
        resolved_paths,
        resolved_sources,
        log=active_logger,
    )
    observations_df = observations_frame(observations)
    dimensions = build_dimension_frames(resolved_sources, resolved_indicators, observations)
    bronze_registry = read_optional_dataset(resolved_paths.bronze_snapshot_registry)
    bronze_raw = read_optional_dataset(resolved_paths.bronze_observations_raw)

    con = duckdb.connect(":memory:")
    try:
        def load_silver_inputs(connection: Any) -> None:
            _load_silver_inputs(connection, dimensions, observations_df)
            ensure_ops_runtime(
                connection,
                app=resolved_app,
                sources=resolved_sources,
                as_of_date=resolved_as_of_date,
            )
            load_fx_regimes(
                connection,
                resolved_app.fx_regimes,
                table="silver.fx_regimes",
            )

        hooks = {
            "20_silver/001_dimensions.sql": lambda connection: _load_bronze(
                connection, bronze_registry, bronze_raw
            ),
            "20_silver/020_current_views.sql": load_silver_inputs,
        }
        runner = SqlRunner(
            resolved_sql_dir,
            stages=["00_bootstrap", "10_bronze", "20_silver", "30_gold"],
        )
        runner.run(con, run_id=resolved_run_id, pre_hooks=hooks)
        if mped_frame.height > 0:
            _insert_frame(
                con,
                "_gold_mped_frame",
                mped_frame,
                "gold.mped_series",
                GOLD_MPED_COLUMNS,
            )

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
        mped_df = con.execute(
            f"SELECT {', '.join(GOLD_MPED_COLUMNS)} "
            "FROM gold.mped_series "
            "ORDER BY dataset, metric, sector, freq, calendar_basis, period_start, "
            "is_forecast, governorate, region"
        ).pl()
        coverage_df = con.execute(
            f"SELECT {', '.join(GOLD_COVERAGE_COLUMNS)} "
            "FROM gold.coverage "
            "ORDER BY indicator_code, freq, calendar_basis"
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
        revisions_df = con.execute(
            f"SELECT {', '.join(GOLD_REVISION_COLUMNS)} "
            "FROM gold.revisions "
            "ORDER BY indicator_code, freq, calendar_basis, period_start, "
            "source_id, is_forecast, vintage_date"
        ).pl()
        rebase_df = con.execute(
            f"SELECT {', '.join(GOLD_REBASE_COLUMNS)} "
            "FROM gold.rebase_events "
            "ORDER BY indicator_code, freq, calendar_basis, period_start, "
            "event_type, new_vintage_date"
        ).pl()
        conflicts_df = con.execute(
            f"SELECT {', '.join(GOLD_CONFLICT_COLUMNS)} "
            "FROM gold.source_conflicts "
            "ORDER BY indicator_code, freq, calendar_basis, period_start, "
            "is_forecast, conflicting_source_id"
        ).pl()
        fx_regimes_df = con.execute(
            f"SELECT {', '.join(GOLD_FX_REGIME_COLUMNS)} "
            "FROM gold.fx_regimes "
            "ORDER BY start_date, regime_id"
        ).pl()
    finally:
        con.close()

    outputs = {
        "silver_observations": resolved_paths.silver_observations,
        "gold_macro_series": resolved_paths.gold_macro_series,
        "gold_kpi_macro": resolved_paths.gold_kpi_macro,
        "gold_mped_series": resolved_paths.gold_mped_series,
        "gold_coverage": resolved_paths.gold_coverage,
        "gold_relationship_correlations": resolved_paths.gold_relationship_correlations,
        "gold_relationship_rolling": resolved_paths.gold_relationship_rolling,
        "gold_revisions": resolved_paths.gold_revisions,
        "gold_rebase_events": resolved_paths.gold_rebase_events,
        "gold_source_conflicts": resolved_paths.gold_source_conflicts,
        "gold_fx_regimes": resolved_paths.gold_fx_regimes,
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
    write_dataset(mped_df, resolved_paths.gold_mped_series)
    write_dataset(coverage_df, resolved_paths.gold_coverage)
    write_dataset(relationships_df, resolved_paths.gold_relationship_correlations)
    write_dataset(rolling_df, resolved_paths.gold_relationship_rolling)
    write_dataset(revisions_df, resolved_paths.gold_revisions)
    write_dataset(rebase_df, resolved_paths.gold_rebase_events)
    write_dataset(conflicts_df, resolved_paths.gold_source_conflicts)
    write_dataset(fx_regimes_df, resolved_paths.gold_fx_regimes)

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
        mped_series=mped_df.height,
        revisions=revisions_df.height,
        rebase_events=rebase_df.height,
        source_conflicts=conflicts_df.height,
        fx_regimes=fx_regimes_df.height,
        relationship_correlations=relationships_df.height,
        relationship_rolling=rolling_df.height,
        outputs=outputs,
    )


# Short alias used by some call sites / tests.
run_transform = transform
