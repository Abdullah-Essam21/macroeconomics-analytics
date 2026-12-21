"""Shared helpers for the ingest/transform/validate/publish pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from egypt_macro.config import FreshnessSettings, FxRegime, RevisionThresholds
from egypt_macro.io import dataset_files, read_parquet_dataset, write_parquet_dataset

__all__ = [
    "dataset_exists",
    "ensure_ops_runtime",
    "load_fx_regimes",
    "parse_iso_date",
    "parse_iso_datetime",
    "read_optional_dataset",
    "to_naive_utc",
    "write_dataset",
]


def to_naive_utc(value: datetime) -> datetime:
    """Convert an aware datetime to naive UTC (DuckDB ``TIMESTAMP`` convention)."""
    if value.tzinfo is None:
        return value
    return value.astimezone(timezone.utc).replace(tzinfo=None)


def parse_iso_datetime(value: str | datetime) -> datetime:
    """Parse an ISO-8601 timestamp into an aware UTC datetime."""
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def parse_iso_date(value: str | date | datetime) -> date:
    """Parse an ISO date or datetime into a :class:`datetime.date`."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value).strip()[:10])


def dataset_exists(directory: str | Path) -> bool:
    """Return ``True`` when a directory-based Parquet dataset has part files."""
    return bool(dataset_files(directory))


def read_optional_dataset(directory: str | Path) -> pl.DataFrame | None:
    """Read a Parquet dataset if it exists, else return ``None``."""
    if not dataset_exists(directory):
        return None
    return read_parquet_dataset(directory)


_OPS_RUNTIME_DDL = """
CREATE SCHEMA IF NOT EXISTS ops;
CREATE TABLE IF NOT EXISTS ops.freshness_thresholds (
    freq VARCHAR PRIMARY KEY,
    green_max_days INTEGER NOT NULL,
    yellow_max_days INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS ops.revision_thresholds (
    threshold_id INTEGER PRIMARY KEY,
    minor_relative DOUBLE NOT NULL,
    material_relative DOUBLE NOT NULL,
    major_relative DOUBLE NOT NULL
);
CREATE TABLE IF NOT EXISTS ops.conflict_policy (
    policy_id INTEGER PRIMARY KEY,
    absolute_tolerance DOUBLE NOT NULL,
    relative_tolerance DOUBLE NOT NULL,
    status VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS ops.pipeline_context (
    context_id INTEGER PRIMARY KEY,
    as_of_date DATE NOT NULL
);
"""


def ensure_ops_runtime(
    con: Any,
    *,
    app: Any | None = None,
    sources: Any | None = None,
    as_of_date: date | None = None,
) -> None:
    """Create/populate the ``ops`` runtime config tables used by the SQL DAG.

    Defaults mirror ``sql/00_bootstrap/002_ops_runtime.sql``; when ``app`` or
    ``sources`` are supplied their configured values overwrite the defaults so
    the SQL layer and Python configuration share one source of truth.
    """
    con.execute(_OPS_RUNTIME_DDL)

    freshness = getattr(app, "freshness", None) or FreshnessSettings()
    revision_thresholds = getattr(app, "revision_thresholds", None) or RevisionThresholds()
    policy = getattr(sources, "conflict_policy", None)
    absolute_tolerance = float(getattr(policy, "absolute_tolerance", 1e-6))
    relative_tolerance = float(getattr(policy, "relative_tolerance", 0.005))
    conflict_status = str(getattr(policy, "status", "REVIEW"))
    effective_as_of = as_of_date or date.today()

    con.execute("DELETE FROM ops.freshness_thresholds")
    for freq, band in (
        ("MONTHLY", freshness.monthly),
        ("QUARTERLY", freshness.quarterly),
        ("ANNUAL", freshness.annual),
    ):
        con.execute(
            "INSERT INTO ops.freshness_thresholds (freq, green_max_days, yellow_max_days) "
            "VALUES (?, ?, ?)",
            [freq, int(band.green_max_days), int(band.yellow_max_days)],
        )
    con.execute("DELETE FROM ops.revision_thresholds")
    con.execute(
        "INSERT INTO ops.revision_thresholds "
        "(threshold_id, minor_relative, material_relative, major_relative) "
        "VALUES (1, ?, ?, ?)",
        [
            float(revision_thresholds.minor_relative),
            float(revision_thresholds.material_relative),
            float(revision_thresholds.major_relative),
        ],
    )
    con.execute("DELETE FROM ops.conflict_policy")
    con.execute(
        "INSERT INTO ops.conflict_policy "
        "(policy_id, absolute_tolerance, relative_tolerance, status) "
        "VALUES (1, ?, ?, ?)",
        [absolute_tolerance, relative_tolerance, conflict_status],
    )
    con.execute("DELETE FROM ops.pipeline_context")
    con.execute(
        "INSERT INTO ops.pipeline_context (context_id, as_of_date) VALUES (1, ?)",
        [effective_as_of],
    )


_FX_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS {table} (
    regime_id VARCHAR PRIMARY KEY,
    start_date DATE NOT NULL,
    end_date DATE,
    label VARCHAR NOT NULL,
    description VARCHAR
);
"""


def load_fx_regimes(
    con: Any,
    regimes: Sequence[FxRegime | dict[str, Any]],
    *,
    table: str = "silver.fx_regimes",
) -> None:
    """Replace the rows of an FX regime table from config or Gold Parquet."""
    con.execute(_FX_TABLE_DDL.format(table=table))
    con.execute(f"DELETE FROM {table}")
    rows: list[list[Any]] = []
    for regime in regimes:
        if isinstance(regime, dict):
            rows.append(
                [
                    regime.get("regime_id"),
                    regime.get("start_date"),
                    regime.get("end_date"),
                    regime.get("label"),
                    regime.get("description"),
                ]
            )
        else:
            rows.append(
                [
                    regime.regime_id,
                    regime.start_date,
                    regime.end_date,
                    regime.label,
                    regime.description,
                ]
            )
    if rows:
        con.executemany(
            f"INSERT INTO {table} "
            "(regime_id, start_date, end_date, label, description) "
            "VALUES (?, ?, ?, ?, ?)",
            rows,
        )


def write_dataset(
    frame: pl.DataFrame,
    directory: str | Path,
    *,
    partition_by: list[str] | None = None,
) -> list[Path]:
    """Write a directory-based dataset, handling empty frames safely.

    Empty datasets are written without Hive partitions (a single part file
    carrying the schema) because partition writers cannot emit directories for
    zero rows.  Non-empty datasets use ``partition_by`` when provided.
    """
    if frame.height == 0:
        return write_parquet_dataset(frame, directory)
    if partition_by:
        return write_parquet_dataset(frame, directory, partition_by=partition_by)
    return write_parquet_dataset(frame, directory)
