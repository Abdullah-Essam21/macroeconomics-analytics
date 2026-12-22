"""Atomic publish pipeline: validated Gold Parquet -> versioned DuckDB manifest.

Spec §3.14 and §5.7 define the publish sequence::

    data/gold/*
           |
    warehouse/staging/build_<run_id>.duckdb   (load Bronze/Silver/Gold + DQ)
           |
           +-- validation fails -> block, leave warehouse/current.json untouched
           |
    warehouse/published/macro_<run_id>.duckdb (built from validated Gold Parquet)
           |
    warehouse/current.json                    (atomic manifest swap)

The DuckDB file is never the durable source of truth: it is always rebuilt
from directory-based Parquet datasets.  Windows file-lock safety forbids
replacing a database that a reader may have open, so every publish creates a
*new* versioned file and only the small JSON manifest is atomically replaced.
Old versions are pruned best-effort after the manifest swap and the newest
version referenced by the manifest is never touched.
"""

from __future__ import annotations

import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from egypt_macro.catalog import IndicatorCatalog, SourceCatalog
from egypt_macro.config import AppConfig, Paths, get_paths, load_app_config
from egypt_macro.hashing import new_run_id
from egypt_macro.io import atomic_replace, atomic_write_json, ensure_dir, read_json
from egypt_macro.log import get_logger
from egypt_macro.pipeline.common import dataset_exists, read_optional_dataset
from egypt_macro.pipeline.transform import (
    GOLD_CONFLICT_COLUMNS,
    GOLD_COVERAGE_COLUMNS,
    GOLD_FX_REGIME_COLUMNS,
    GOLD_KPI_COLUMNS,
    GOLD_MACRO_COLUMNS,
    GOLD_MPED_COLUMNS,
    GOLD_REBASE_COLUMNS,
    GOLD_RELATIONSHIP_COLUMNS,
    GOLD_REVISION_COLUMNS,
    GOLD_ROLLING_COLUMNS,
)
from egypt_macro.pipeline.validate import (
    ValidationResult,
    _create_table_from_frame,
    finalize_validation,
    load_validation_database,
    run_validation_sql,
)

__all__ = [
    "GOLD_TABLES",
    "PublishError",
    "PublishResult",
    "publish",
    "read_manifest",
]

logger = get_logger("pipeline.publish")

GOLD_TABLES: tuple[tuple[str, str, list[str]], ...] = (
    ("gold.macro_series", "gold_macro_series", GOLD_MACRO_COLUMNS),
    ("gold.kpi_macro", "gold_kpi_macro", GOLD_KPI_COLUMNS),
    ("gold.coverage", "gold_coverage", GOLD_COVERAGE_COLUMNS),
    (
        "gold.relationship_correlations",
        "gold_relationship_correlations",
        GOLD_RELATIONSHIP_COLUMNS,
    ),
    (
        "gold.relationship_rolling_correlations",
        "gold_relationship_rolling",
        GOLD_ROLLING_COLUMNS,
    ),
    ("gold.revisions", "gold_revisions", GOLD_REVISION_COLUMNS),
    ("gold.rebase_events", "gold_rebase_events", GOLD_REBASE_COLUMNS),
    ("gold.source_conflicts", "gold_source_conflicts", GOLD_CONFLICT_COLUMNS),
    ("gold.fx_regimes", "gold_fx_regimes", GOLD_FX_REGIME_COLUMNS),
    ("gold.mped_series", "gold_mped_series", GOLD_MPED_COLUMNS),
)

REQUIRED_GOLD_DATASETS: tuple[str, ...] = ("gold_macro_series", "gold_kpi_macro")


class PublishError(RuntimeError):
    """Raised when the publish pipeline cannot produce a valid, published DB."""


@dataclass(frozen=True)
class PublishResult:
    """Outcome of one publish run."""

    run_id: str
    status: str
    database_path: Path
    manifest_path: Path
    staging_database: Path
    published_at: datetime
    git_commit: str
    validation: ValidationResult
    table_row_counts: dict[str, int]
    manifest: dict[str, Any]
    retained_databases: list[str]


def read_manifest(paths: Paths | None = None) -> dict[str, Any] | None:
    """Read ``warehouse/current.json`` if it exists."""
    resolved = paths or get_paths()
    if not resolved.manifest.is_file():
        return None
    payload = read_json(resolved.manifest)
    if not isinstance(payload, dict):
        raise PublishError(f"Manifest is not a JSON object: {resolved.manifest}")
    return payload


def _git_commit(root: Path) -> str:
    """Return the short git commit for ``root``, or ``"unknown"`` outside git."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if completed.returncode != 0:
        return "unknown"
    commit = completed.stdout.strip()
    return commit or "unknown"


def _dataset_path(paths: Paths, attribute: str) -> Path:
    value = getattr(paths, attribute)
    if not isinstance(value, Path):  # pragma: no cover - defensive sanity
        raise PublishError(f"Paths.{attribute} is not a filesystem path")
    return value


def _validate_required_datasets(paths: Paths) -> None:
    missing = [
        attribute
        for attribute in REQUIRED_GOLD_DATASETS
        if not dataset_exists(_dataset_path(paths, attribute))
    ]
    if missing:
        raise PublishError(
            "Cannot publish: required Gold Parquet dataset(s) are missing or empty: "
            + ", ".join(missing)
        )


def _load_gold_frames(paths: Paths) -> dict[str, pl.DataFrame]:
    """Read every present Gold dataset and verify its expected schema."""
    frames: dict[str, pl.DataFrame] = {}
    for table, attribute, columns in GOLD_TABLES:
        directory = _dataset_path(paths, attribute)
        if not dataset_exists(directory):
            if attribute in REQUIRED_GOLD_DATASETS:
                raise PublishError(
                    f"Cannot publish: required Gold dataset is missing: {directory}"
                )
            continue
        frame = read_optional_dataset(directory)
        if frame is None:
            continue
        missing_columns = [column for column in columns if column not in frame.columns]
        if missing_columns:
            raise PublishError(
                f"Schema invariant failed for {table}: missing column(s) "
                f"{', '.join(missing_columns)} in {directory}"
            )
        frames[table] = frame.select(columns)
    return frames


def _verify_staging_invariants(
    con: Any,
    frames: Mapping[str, pl.DataFrame],
) -> dict[str, int]:
    """Check schema and row-count invariants against the loaded Gold frames."""
    row_counts: dict[str, int] = {}
    for table, _attribute, columns in GOLD_TABLES:
        if table not in frames:
            continue
        existing = {
            row[1]
            for row in con.execute(f"PRAGMA table_info('{table}')").fetchall()
            if len(row) > 1
        }
        if not existing:
            raise PublishError(f"Invariant failed: table {table} is missing from staging DB")
        missing = [column for column in columns if column not in existing]
        if missing:
            raise PublishError(
                f"Invariant failed: table {table} is missing columns {', '.join(missing)}"
            )
        staged_count = int(con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        expected_count = frames[table].height
        if staged_count != expected_count:
            raise PublishError(
                f"Invariant failed: {table} row count {staged_count} does not match "
                f"Gold Parquet row count {expected_count}"
            )
        row_counts[table] = staged_count
    if not row_counts:
        raise PublishError("Invariant failed: no Gold tables were loaded for publishing")
    return row_counts


def _build_staging_database(
    paths: Paths,
    staging_path: Path,
    *,
    sources: SourceCatalog,
    indicators: IndicatorCatalog,
    app: AppConfig,
    frames: Mapping[str, pl.DataFrame],
) -> duckdb.DuckDBPyConnection:
    """Create the staging DuckDB from persisted Parquet layers (Bronze/Silver/Gold)."""
    ensure_dir(staging_path.parent)
    for candidate in (staging_path, staging_path.with_name(staging_path.name + ".wal")):
        candidate.unlink(missing_ok=True)
    con = duckdb.connect(str(staging_path))
    try:
        load_validation_database(
            con,
            paths,
            sources=sources,
            indicators=indicators,
            app=app,
        )
        _verify_staging_invariants(con, frames)
    except BaseException:
        con.close()
        raise
    return con


def _build_published_database(
    published_path: Path,
    frames: Mapping[str, pl.DataFrame],
) -> None:
    """Write a fresh versioned DuckDB from the validated Gold Parquet frames."""
    ensure_dir(published_path.parent)
    temp_path = published_path.with_name(f".{published_path.name}.tmp")
    for candidate in (temp_path, temp_path.with_name(temp_path.name + ".wal")):
        candidate.unlink(missing_ok=True)
    con = duckdb.connect(str(temp_path))
    try:
        con.execute("SET TimeZone = 'UTC'")
        con.execute("CREATE SCHEMA IF NOT EXISTS gold")
        for table, _attribute, columns in GOLD_TABLES:
            if table not in frames:
                continue
            _create_table_from_frame(con, table, frames[table], columns)
        con.execute("CHECKPOINT")
    finally:
        con.close()
    wal = temp_path.with_name(temp_path.name + ".wal")
    wal.unlink(missing_ok=True)
    atomic_replace(temp_path, published_path)


def _verify_read_only_open(
    published_path: Path,
    frames: Mapping[str, pl.DataFrame],
) -> dict[str, int]:
    """Open the published DB read-only and verify tables and row counts."""
    con = duckdb.connect(str(published_path), read_only=True)
    try:
        row_counts: dict[str, int] = {}
        for table, _attribute, _columns in GOLD_TABLES:
            if table not in frames:
                continue
            rows = con.execute(f"SELECT COUNT(*) FROM {table}").fetchall()
            count = int(rows[0][0]) if rows else 0
            if count != frames[table].height:
                raise PublishError(
                    f"Read-only verification failed: {table} has {count} rows, "
                    f"expected {frames[table].height}"
                )
            row_counts[table] = count
        return row_counts
    finally:
        con.close()


def _cleanup_old_versions(
    published_dir: Path,
    *,
    current_database: str,
    keep_versions: int,
    log: Any,
) -> list[str]:
    """Prune old ``macro_*.duckdb`` files best-effort.

    The database referenced by the freshly written manifest is never deleted,
    and locked files (e.g. still open in a Streamlit process on Windows) are
    left in place without failing the publish.
    """
    candidates = sorted(
        path
        for path in published_dir.glob("macro_*.duckdb")
        if path.is_file() and path.name != current_database
    )
    allowed_other = max(0, keep_versions - 1)
    if len(candidates) <= allowed_other:
        return [current_database] + [path.name for path in candidates]
    removable = candidates[: len(candidates) - allowed_other]
    kept = [current_database] + [path.name for path in candidates[len(removable) :]]
    for path in removable:
        try:
            path.unlink()
            wal = path.with_name(path.name + ".wal")
            if wal.exists():
                wal.unlink(missing_ok=True)
        except OSError as exc:  # locked file on Windows: keep it
            log.debug("retention kept locked published database %s: %s", path, exc)
    final = sorted(
        p.name for p in published_dir.glob("macro_*.duckdb") if p.is_file()
    )
    return final or kept


def publish(
    paths: Paths | None = None,
    *,
    sql_dir: str | Path | None = None,
    sources: SourceCatalog | None = None,
    indicators: IndicatorCatalog | None = None,
    app: AppConfig | None = None,
    run_id: str | None = None,
    logger: Any | None = None,
) -> PublishResult:
    """Validate persisted Gold Parquet and atomically publish a versioned DB.

    Raises :class:`PublishError` (leaving any existing manifest untouched) when
    required datasets are missing, validation fails, or schema/row-count
    invariants are violated.
    """
    active_logger = logger or globals()["logger"]
    resolved_paths = paths or get_paths()
    resolved_sql_dir = Path(sql_dir) if sql_dir is not None else resolved_paths.sql
    resolved_sources = sources or SourceCatalog.load(
        resolved_paths.sources_config if resolved_paths.sources_config.is_file() else None
    )
    resolved_indicators = indicators or IndicatorCatalog.load(
        resolved_paths.indicators_config if resolved_paths.indicators_config.is_dir() else None
    )
    resolved_app = app or load_app_config(
        resolved_paths.app_config if resolved_paths.app_config.is_file() else None
    )
    resolved_run_id = run_id or new_run_id()

    _validate_required_datasets(resolved_paths)
    database_name = f"macro_{resolved_run_id}.duckdb"
    published_dir = resolved_paths.warehouse_published
    published_path = published_dir / database_name
    if published_path.exists():
        raise PublishError(
            f"Published database already exists for run_id {resolved_run_id!r}: "
            f"{published_path}. Published versions are immutable; use a new run_id."
        )
    frames = _load_gold_frames(resolved_paths)

    staging_path = resolved_paths.warehouse_staging / f"build_{resolved_run_id}.duckdb"
    staging_con = _build_staging_database(
        resolved_paths,
        staging_path,
        sources=resolved_sources,
        indicators=resolved_indicators,
        app=resolved_app,
        frames=frames,
    )
    try:
        checks = run_validation_sql(
            staging_con, resolved_sql_dir, run_id=resolved_run_id
        )
    finally:
        staging_con.close()

    validation = finalize_validation(
        resolved_paths, checks, run_id=resolved_run_id
    )
    if not validation.passed:
        failed = ", ".join(check.check_name for check in validation.failures)
        raise PublishError(
            f"Publish blocked: validation failed ({len(validation.failures)} check(s): "
            f"{failed}). Manifest was not modified."
        )

    published_dir = ensure_dir(published_dir)
    _build_published_database(published_path, frames)
    table_row_counts = _verify_read_only_open(published_path, frames)

    published_at = datetime.now(timezone.utc)
    published_iso = published_at.strftime("%Y-%m-%dT%H:%M:%SZ")
    git_commit = _git_commit(resolved_paths.root)
    manifest: dict[str, Any] = {
        "schema_version": resolved_app.publishing.schema_version,
        "run_id": resolved_run_id,
        "database": database_name,
        "published_at": published_iso,
        "git_commit": git_commit,
        "status": "published",
    }
    atomic_write_json(resolved_paths.manifest, manifest)

    try:
        retained = _cleanup_old_versions(
            published_dir,
            current_database=database_name,
            keep_versions=resolved_app.publishing.keep_published_versions,
            log=active_logger,
        )
    except Exception as exc:  # pragma: no cover - retention is best-effort
        active_logger.warning("retention cleanup failed (ignored): %s", exc)
        retained = [database_name]

    active_logger.info(
        "publish complete run_id=%s database=%s tables=%d",
        resolved_run_id,
        database_name,
        len(table_row_counts),
    )
    return PublishResult(
        run_id=resolved_run_id,
        status="published",
        database_path=published_path,
        manifest_path=resolved_paths.manifest,
        staging_database=staging_path,
        published_at=published_at,
        git_commit=git_commit,
        validation=validation,
        table_row_counts=table_row_counts,
        manifest=manifest,
        retained_databases=retained,
    )
