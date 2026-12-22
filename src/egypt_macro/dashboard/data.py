"""Read-only access to the published DuckDB serving artifact (spec §5.3).

The dashboard never connects read-write and never modifies or replaces the
active database.  It resolves the versioned database through
``warehouse/current.json``, opens it with ``read_only=True``, reads the Gold
marts into memory and closes the connection immediately.  The manifest and
database are the only inputs; no pipeline state is mutated.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from egypt_macro.catalog import IndicatorCatalog, SourceCatalog
from egypt_macro.config import ConfigError, Paths, get_paths
from egypt_macro.io import read_json

__all__ = [
    "DashboardData",
    "DashboardDataError",
    "PublishedSnapshot",
    "connect_read_only",
    "load_dashboard_data",
    "load_published_snapshot",
    "published_connection",
    "resolve_database_path",
]

_REQUIRED_MANIFEST_KEYS = (
    "schema_version",
    "run_id",
    "database",
    "published_at",
    "git_commit",
    "status",
)

_ORDER_BY: dict[str, str] = {
    "macro_series": (
        "indicator_code, freq, calendar_basis, period_end, is_forecast, source_id"
    ),
    "kpi_macro": "freq, calendar_basis, period_end, is_forecast",
    "coverage": "indicator_code, freq, calendar_basis",
    "fx_regimes": "start_date, regime_id",
    "revisions": (
        "indicator_code, freq, calendar_basis, period_end, source_id, "
        "is_forecast, vintage_date"
    ),
    "rebase_events": (
        "indicator_code, freq, calendar_basis, period_end, event_type, "
        "new_vintage_date"
    ),
    "source_conflicts": (
        "indicator_code, freq, calendar_basis, period_end, is_forecast, "
        "conflicting_source_id"
    ),
    "relationship_correlations": (
        "relationship_name, freq, calendar_basis, is_forecast"
    ),
    "relationship_rolling_correlations": (
        "relationship_name, freq, calendar_basis, is_forecast, "
        "window_periods, window_end"
    ),
    "mped_series": (
        "dataset, metric, sector, freq, calendar_basis, period_end, is_forecast"
    ),
}

_TABLE_ATTRIBUTES: dict[str, str] = {
    "macro_series": "macro_series",
    "kpi_macro": "kpi_macro",
    "coverage": "coverage",
    "fx_regimes": "fx_regimes",
    "revisions": "revisions",
    "rebase_events": "rebase_events",
    "source_conflicts": "source_conflicts",
    "relationship_correlations": "relationship_correlations",
    "relationship_rolling_correlations": "relationship_rolling",
    "mped_series": "mped_series",
}


class DashboardDataError(RuntimeError):
    """Raised when the published dashboard database cannot be read safely."""


@dataclass(frozen=True)
class PublishedSnapshot:
    """In-memory copy of the Gold tables from one published database version."""

    manifest: dict[str, Any]
    database_path: Path
    macro_series: pl.DataFrame
    kpi_macro: pl.DataFrame
    coverage: pl.DataFrame
    fx_regimes: pl.DataFrame
    revisions: pl.DataFrame
    rebase_events: pl.DataFrame
    source_conflicts: pl.DataFrame
    relationship_correlations: pl.DataFrame
    relationship_rolling: pl.DataFrame
    mped_series: pl.DataFrame
    table_row_counts: dict[str, int]


@dataclass(frozen=True)
class DashboardData:
    """Published snapshot plus the local catalogs used for labels and domains."""

    paths: Paths
    snapshot: PublishedSnapshot
    indicators: IndicatorCatalog
    sources: SourceCatalog

    @property
    def manifest(self) -> dict[str, Any]:
        return self.snapshot.manifest

    def indicator_label(self, indicator_code: str) -> str:
        indicator = self.indicators.indicators.get(indicator_code)
        return indicator.label if indicator is not None else indicator_code

    def indicator_domain(self, indicator_code: str) -> str | None:
        indicator = self.indicators.indicators.get(indicator_code)
        return indicator.domain if indicator is not None else None

    def indicator_unit(self, indicator_code: str) -> str | None:
        indicator = self.indicators.indicators.get(indicator_code)
        return indicator.unit if indicator is not None else None

    def source_label(self, source_id: str | None) -> str:
        if not source_id:
            return "Unknown source"
        source = self.sources.sources.get(source_id)
        return source.name if source is not None else source_id


def _manifest_object(paths: Paths) -> dict[str, Any]:
    if not paths.manifest.is_file():
        raise DashboardDataError(
            "No published database manifest was found at "
            f"{paths.manifest}. Run `python -m egypt_macro.cli publish` first."
        )
    try:
        manifest = read_json(paths.manifest)
    except (OSError, ValueError) as exc:
        raise DashboardDataError(f"Could not read manifest {paths.manifest}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise DashboardDataError(f"Manifest is not a JSON object: {paths.manifest}")
    missing = [key for key in _REQUIRED_MANIFEST_KEYS if key not in manifest]
    if missing:
        raise DashboardDataError(
            f"Manifest {paths.manifest} is missing required key(s): {', '.join(missing)}"
        )
    if manifest.get("status") != "published":
        raise DashboardDataError(
            f"Manifest status is not 'published': {manifest.get('status')!r}"
        )
    return manifest


def resolve_database_path(paths: Paths | None = None) -> tuple[Path, dict[str, Any]]:
    """Resolve the published database path from ``warehouse/current.json``."""
    resolved = paths or get_paths()
    manifest = _manifest_object(resolved)

    database_name = manifest.get("database")
    if not isinstance(database_name, str) or not database_name.strip():
        raise DashboardDataError("Manifest 'database' must be a non-empty string")
    if Path(database_name).name != database_name or "/" in database_name or "\\" in database_name:
        raise DashboardDataError(
            f"Manifest 'database' must be a plain filename inside warehouse/published: "
            f"{database_name!r}"
        )

    published_root = resolved.warehouse_published.resolve()
    database_path = (published_root / database_name).resolve()
    if database_path.parent != published_root:
        raise DashboardDataError(
            f"Manifest database resolves outside {published_root}: {database_name!r}"
        )
    if not database_path.is_file():
        raise DashboardDataError(
            f"Published database referenced by manifest is missing: {database_path}"
        )
    return database_path, manifest


def connect_read_only(paths: Paths | None = None) -> duckdb.DuckDBPyConnection:
    """Open the manifest's published DuckDB strictly with ``read_only=True``."""
    database_path, _manifest = resolve_database_path(paths)
    try:
        # Gold marts are small local tables; bounding DuckDB's threads and
        # buffer pool keeps read-only dashboard loads predictable on
        # low-memory machines instead of asking for gigabytes of RAM.
        return duckdb.connect(
            str(database_path),
            read_only=True,
            config={"threads": 1, "memory_limit": "256MB"},
        )
    except duckdb.Error as exc:
        raise DashboardDataError(f"Could not open published database read-only: {exc}") from exc


@contextmanager
def published_connection(paths: Paths | None = None) -> Iterator[duckdb.DuckDBPyConnection]:
    """Yield a read-only DuckDB connection and always close it on exit."""
    con = connect_read_only(paths)
    try:
        yield con
    finally:
        con.close()


def _gold_tables(con: duckdb.DuckDBPyConnection) -> set[str]:
    rows = con.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = 'gold'"
    ).fetchall()
    return {str(row[0]) for row in rows}


def _load_table(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    present: set[str],
) -> pl.DataFrame:
    if table_name not in present:
        return pl.DataFrame()
    order_by = _ORDER_BY.get(table_name)
    sql = f"SELECT * FROM gold.{table_name}"
    if order_by:
        sql += f" ORDER BY {order_by}"
    try:
        return con.execute(sql).pl()
    except (duckdb.Error, pl.exceptions.PolarsError) as exc:
        raise DashboardDataError(
            f"Could not read gold.{table_name} from the published database: {exc}"
        ) from exc


def load_published_snapshot(paths: Paths | None = None) -> PublishedSnapshot:
    """Read all Gold marts from the active published database in read-only mode."""
    resolved = paths or get_paths()
    database_path, manifest = resolve_database_path(resolved)
    con = connect_read_only(resolved)
    try:
        present = _gold_tables(con)
        frames: dict[str, pl.DataFrame] = {}
        row_counts: dict[str, int] = {}
        for table_name in _ORDER_BY:
            frame = _load_table(con, table_name, present)
            frames[table_name] = frame
            row_counts[f"gold.{table_name}"] = frame.height
    except DashboardDataError:
        raise
    except duckdb.Error as exc:
        raise DashboardDataError(
            f"Could not inspect published database {database_path}: {exc}"
        ) from exc
    finally:
        con.close()

    return PublishedSnapshot(
        manifest=dict(manifest),
        database_path=database_path,
        macro_series=frames["macro_series"],
        kpi_macro=frames["kpi_macro"],
        coverage=frames["coverage"],
        fx_regimes=frames["fx_regimes"],
        revisions=frames["revisions"],
        rebase_events=frames["rebase_events"],
        source_conflicts=frames["source_conflicts"],
        relationship_correlations=frames["relationship_correlations"],
        relationship_rolling=frames["relationship_rolling_correlations"],
        mped_series=frames["mped_series"],
        table_row_counts=row_counts,
    )


def load_indicators(paths: Paths) -> IndicatorCatalog:
    """Load the indicator catalog used for dashboard labels and domains."""
    try:
        return IndicatorCatalog.load(
            paths.indicators_config if paths.indicators_config.is_dir() else None
        )
    except ConfigError as exc:
        raise DashboardDataError(f"Could not load indicator catalog: {exc}") from exc


def load_sources(paths: Paths) -> SourceCatalog:
    """Load the source catalog used for dashboard provenance labels."""
    try:
        return SourceCatalog.load(
            paths.sources_config if paths.sources_config.is_file() else None
        )
    except ConfigError as exc:
        raise DashboardDataError(f"Could not load source catalog: {exc}") from exc


def load_dashboard_data(paths: Paths | None = None) -> DashboardData:
    """Load the published snapshot and catalogs without modifying any file."""
    resolved = paths or get_paths()
    snapshot = load_published_snapshot(resolved)
    return DashboardData(
        paths=resolved,
        snapshot=snapshot,
        indicators=load_indicators(resolved),
        sources=load_sources(resolved),
    )
