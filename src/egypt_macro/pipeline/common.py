"""Shared helpers for the ingest/transform/validate/publish pipeline."""

from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import polars as pl

from egypt_macro.io import dataset_files, read_parquet_dataset, write_parquet_dataset

__all__ = [
    "dataset_exists",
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
