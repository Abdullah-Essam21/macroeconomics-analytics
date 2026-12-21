"""Validation pipeline: load persisted Parquet layers, run DQ assertions.

Validation builds a fresh DuckDB from the persisted Bronze/Silver/Gold Parquet
datasets, runs ``sql/90_validation`` (with fail-fast SQL execution), records the
checks in ``ops.validation_results`` and writes a JSON artifact under
``metadata/dq_results/``.  Publishing is blocked whenever any check fails.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from egypt_macro.catalog import IndicatorCatalog, SourceCatalog
from egypt_macro.config import Paths, get_paths
from egypt_macro.hashing import new_run_id
from egypt_macro.io import atomic_write_json, ensure_dir, utc_now
from egypt_macro.log import get_logger
from egypt_macro.pipeline.common import (
    dataset_exists,
    read_optional_dataset,
)
from egypt_macro.pipeline.transform import (
    GOLD_COVERAGE_COLUMNS,
    GOLD_KPI_COLUMNS,
    GOLD_MACRO_COLUMNS,
    GOLD_RELATIONSHIP_COLUMNS,
    GOLD_ROLLING_COLUMNS,
    OBSERVATION_COLUMNS,
    PRECEDENCE_SCHEMA,
)
from egypt_macro.sql_runner import SqlRunner

__all__ = [
    "REQUIRED_DATASETS",
    "ValidationCheck",
    "ValidationResult",
    "load_validation_database",
    "run_validation_sql",
    "validate",
    "write_validation_result",
]

logger = get_logger("pipeline.validate")

REQUIRED_DATASETS: tuple[str, ...] = (
    "silver_observations",
    "gold_macro_series",
    "gold_kpi_macro",
)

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

_SILVER_VIEWS_SQL = """
CREATE OR REPLACE VIEW silver.v_source_current_observations AS
SELECT
    observation_id,
    indicator_code,
    freq,
    period_start,
    period_end,
    calendar_basis,
    fiscal_year,
    source_id,
    source_series_code,
    source_unit,
    value,
    unit,
    is_forecast,
    vintage_date,
    snapshot_hash,
    ingestion_run_id,
    missingness_code,
    source_quality
FROM silver.indicator_observations
WHERE is_current = TRUE;

CREATE OR REPLACE VIEW silver.v_current_observations AS
WITH ranked AS (
    SELECT
        o.*,
        COALESCE(p.priority, 9999) AS source_priority,
        ROW_NUMBER() OVER (
            PARTITION BY
                o.indicator_code,
                o.freq,
                o.period_start,
                o.period_end,
                o.calendar_basis,
                o.is_forecast
            ORDER BY
                COALESCE(p.priority, 9999),
                o.vintage_date DESC,
                o.snapshot_hash DESC,
                o.source_id
        ) AS rn
    FROM silver.v_source_current_observations AS o
    LEFT JOIN silver.source_precedence AS p
      ON p.indicator_code = o.indicator_code
     AND p.source_id = o.source_id
)
SELECT * EXCLUDE (source_priority, rn)
FROM ranked
WHERE rn = 1;

CREATE OR REPLACE VIEW silver.v_all_vintages AS
SELECT
    indicator_code,
    freq,
    period_start,
    period_end,
    calendar_basis,
    fiscal_year,
    source_id,
    source_series_code,
    value,
    unit,
    is_forecast,
    vintage_date,
    snapshot_hash,
    ingestion_run_id,
    is_current
FROM silver.indicator_observations;
"""


@dataclass(frozen=True)
class ValidationCheck:
    """One validation rule result."""

    check_name: str
    category: str
    passed: bool
    violations: int
    details: str | None = None


@dataclass(frozen=True)
class ValidationResult:
    """Outcome of one validation run."""

    run_id: str
    status: str
    validated_at: datetime
    checks: tuple[ValidationCheck, ...]
    results_path: Path | None = None

    @property
    def passed(self) -> bool:
        return self.status == "PASSED"

    @property
    def failures(self) -> list[ValidationCheck]:
        return [check for check in self.checks if not check.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "validated_at": self.validated_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "checks": [
                {
                    "check_name": check.check_name,
                    "category": check.category,
                    "passed": check.passed,
                    "violations": check.violations,
                    "details": check.details,
                }
                for check in self.checks
            ],
        }


def _create_table_from_frame(con: Any, table: str, frame: pl.DataFrame, columns: list[str]) -> None:
    register_name = f"_{table.replace('.', '_')}"
    con.register(register_name, frame.select(columns))
    con.execute(
        f"CREATE OR REPLACE TABLE {table} AS "
        f"SELECT {', '.join(columns)} FROM {register_name}"
    )


def _empty_observations_frame() -> pl.DataFrame:
    schema: dict[str, Any] = {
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
        "created_at": pl.Datetime("us"),
    }
    return pl.DataFrame({name: [] for name in schema}, schema=schema)


def load_validation_database(
    con: Any,
    paths: Paths,
    *,
    sources: SourceCatalog | None = None,
    indicators: IndicatorCatalog | None = None,
) -> None:
    """Load persisted Parquet layers into DuckDB tables/views for validation."""
    con.execute("SET TimeZone = 'UTC'")
    con.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    con.execute("CREATE SCHEMA IF NOT EXISTS silver")
    con.execute("CREATE SCHEMA IF NOT EXISTS gold")

    bronze_registry = read_optional_dataset(paths.bronze_snapshot_registry)
    if bronze_registry is not None:
        available = [c for c in _BRONZE_REGISTRY_COLUMNS if c in bronze_registry.columns]
        _create_table_from_frame(
            con, "bronze.snapshot_registry", bronze_registry, available
        )
    bronze_raw = read_optional_dataset(paths.bronze_observations_raw)
    if bronze_raw is not None:
        available = [c for c in _BRONZE_RAW_COLUMNS if c in bronze_raw.columns]
        _create_table_from_frame(con, "bronze.observations_raw", bronze_raw, available)

    silver_df = read_optional_dataset(paths.silver_observations)
    if silver_df is None:
        silver_df = _empty_observations_frame()
    else:
        if "created_at" not in silver_df.columns:
            silver_df = silver_df.with_columns(pl.lit(None).alias("created_at"))
    silver_columns = [*OBSERVATION_COLUMNS, "created_at"]
    _create_table_from_frame(
        con,
        "silver.indicator_observations",
        silver_df,
        silver_columns,
    )

    precedence_rows = indicators.precedence_rows() if indicators is not None else []
    precedence_frame = pl.DataFrame(
        {
            "indicator_code": [row["indicator_code"] for row in precedence_rows],
            "source_id": [row["source_id"] for row in precedence_rows],
            "priority": [row["priority"] for row in precedence_rows],
        },
        schema=PRECEDENCE_SCHEMA,
    )
    _create_table_from_frame(
        con,
        "silver.source_precedence",
        precedence_frame,
        list(PRECEDENCE_SCHEMA),
    )
    con.execute(_SILVER_VIEWS_SQL)

    gold_specs: list[tuple[str, Path, list[str]]] = [
        ("gold.macro_series", paths.gold_macro_series, GOLD_MACRO_COLUMNS),
        ("gold.kpi_macro", paths.gold_kpi_macro, GOLD_KPI_COLUMNS),
        ("gold.coverage", paths.gold_coverage, GOLD_COVERAGE_COLUMNS),
        (
            "gold.relationship_correlations",
            paths.gold_relationship_correlations,
            GOLD_RELATIONSHIP_COLUMNS,
        ),
        (
            "gold.relationship_rolling_correlations",
            paths.gold_relationship_rolling,
            GOLD_ROLLING_COLUMNS,
        ),
    ]
    for table, directory, columns in gold_specs:
        frame = read_optional_dataset(directory)
        if frame is None:
            continue
        available = [column for column in columns if column in frame.columns]
        _create_table_from_frame(con, table, frame, available)

    _ = sources


def run_validation_sql(
    con: Any,
    sql_dir: str | Path,
    *,
    run_id: str | None = None,
) -> list[ValidationCheck]:
    """Execute the ``90_validation`` SQL stage and return its check rows."""
    resolved_run_id = run_id or new_run_id()
    runner = SqlRunner(sql_dir, stages=["90_validation"])
    runner.run(con, run_id=resolved_run_id)
    rows = con.execute(
        "SELECT check_name, category, passed, violations, details "
        "FROM ops.validation_results ORDER BY check_name"
    ).fetchall()
    checks: list[ValidationCheck] = []
    for check_name, category, passed, violations, details in rows:
        checks.append(
            ValidationCheck(
                check_name=str(check_name),
                category=str(category),
                passed=bool(passed),
                violations=int(violations or 0),
                details=str(details) if details is not None else None,
            )
        )
    return checks


def write_validation_result(paths: Paths, result: ValidationResult) -> Path:
    """Atomically persist the validation artifact and the ``latest.json`` pointer."""
    directory = ensure_dir(paths.metadata_dq_results)
    payload = result.to_dict()
    target = directory / f"{result.run_id}.json"
    atomic_write_json(target, payload)
    atomic_write_json(directory / "latest.json", payload)
    return target


def _dataset_presence_checks(paths: Paths) -> list[ValidationCheck]:
    locations = {
        "silver_observations": paths.silver_observations,
        "gold_macro_series": paths.gold_macro_series,
        "gold_kpi_macro": paths.gold_kpi_macro,
    }
    checks: list[ValidationCheck] = []
    for name, directory in locations.items():
        present = dataset_exists(directory)
        checks.append(
            ValidationCheck(
                check_name=f"dataset_present_{name}",
                category="pipeline",
                passed=present,
                violations=0 if present else 1,
                details=f"directory-based Parquet dataset: {directory}",
            )
        )
    return checks


def finalize_validation(
    paths: Paths,
    checks: list[ValidationCheck],
    *,
    run_id: str,
    validated_at: datetime | None = None,
) -> ValidationResult:
    """Assemble, persist and return a :class:`ValidationResult`."""
    moment = validated_at or utc_now()
    ordered = sorted(checks, key=lambda check: (check.category, check.check_name))
    status = "PASSED" if all(check.passed for check in ordered) else "FAILED"
    result = ValidationResult(
        run_id=run_id,
        status=status,
        validated_at=moment,
        checks=tuple(ordered),
    )
    results_path = write_validation_result(paths, result)
    return replace(result, results_path=results_path)


def validate(
    paths: Paths | None = None,
    *,
    sql_dir: str | Path | None = None,
    sources: SourceCatalog | None = None,
    indicators: IndicatorCatalog | None = None,
    run_id: str | None = None,
    logger: Any | None = None,
) -> ValidationResult:
    """Validate the persisted Parquet layers and write DQ results."""
    active_logger = logger or globals()["logger"]
    resolved_paths = paths or get_paths()
    resolved_sql_dir = Path(sql_dir) if sql_dir is not None else resolved_paths.sql
    resolved_sources = sources or SourceCatalog.load(
        resolved_paths.sources_config if resolved_paths.sources_config.is_file() else None
    )
    resolved_indicators = indicators or IndicatorCatalog.load(
        resolved_paths.indicators_config if resolved_paths.indicators_config.is_dir() else None
    )
    resolved_run_id = run_id or new_run_id()

    checks = _dataset_presence_checks(resolved_paths)
    if not all(check.passed for check in checks):
        result = finalize_validation(resolved_paths, checks, run_id=resolved_run_id)
        active_logger.error("validation failed: missing required datasets")
        return result

    con = duckdb.connect(":memory:")
    try:
        load_validation_database(
            con,
            resolved_paths,
            sources=resolved_sources,
            indicators=resolved_indicators,
        )
        checks.extend(run_validation_sql(con, resolved_sql_dir, run_id=resolved_run_id))
    finally:
        con.close()

    result = finalize_validation(resolved_paths, checks, run_id=resolved_run_id)
    active_logger.info(
        "validation complete run_id=%s status=%s checks=%d failures=%d",
        resolved_run_id,
        result.status,
        len(result.checks),
        len(result.failures),
    )
    return result
