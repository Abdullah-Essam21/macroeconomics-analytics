"""Phase 5 dashboard tests: formatting, read-only data, filters, analytics, charts, UI."""

from __future__ import annotations

import gc
import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from egypt_macro.config import Paths, get_paths
from egypt_macro.dashboard.analytics import (
    add_period_labels,
    build_relationship_long_frame,
    distribution_values,
    fx_regime_for_date,
    fx_regimes_overlapping,
    pair_analysis,
    relationship_indicator_options,
    rolling_pair_correlation,
    rolling_statistics,
)
from egypt_macro.dashboard.charts import (
    ChartSeries,
    build_line_figure,
    empty_figure,
    fx_regime_figure,
    histogram_figure,
    relationship_scatter_figure,
    relationship_time_figure,
    rolling_correlation_figure,
    rolling_figure,
)
from egypt_macro.dashboard.data import (
    DashboardData,
    DashboardDataError,
    connect_read_only,
    load_dashboard_data,
    load_published_snapshot,
    published_connection,
    resolve_database_path,
)
from egypt_macro.dashboard.filters import (
    FREQUENCIES,
    MODE_ACTUAL,
    MODE_BOTH,
    MODE_FORECAST,
    SOURCE_DEFAULT,
    FilterSelection,
    basis_choices,
    filter_coverage,
    filter_kpi,
    filter_macro_series,
    resolve_basis,
    selected_indicator_codes,
)
from egypt_macro.dashboard.formatting import (
    badge_display,
    format_date,
    format_value,
    period_label,
    unit_label,
)
from egypt_macro.dashboard.ui import (
    build_filter_context,
    kpi_series_for,
    latest_kpi_for,
    latest_macro_for,
    macro_series_for,
)
from egypt_macro.io import read_json

REPO_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = REPO_ROOT / "dashboard"
MANIFEST_KEYS = {
    "schema_version",
    "run_id",
    "database",
    "published_at",
    "git_commit",
    "status",
}
GOLD_TABLES = (
    "macro_series",
    "kpi_macro",
    "coverage",
    "fx_regimes",
    "revisions",
    "rebase_events",
    "source_conflicts",
    "relationship_correlations",
    "relationship_rolling_correlations",
)
PAGE_SCRIPTS = (
    DASHBOARD / "app.py",
    DASHBOARD / "pages" / "1_Growth_and_Prices.py",
    DASHBOARD / "pages" / "2_External_Sector.py",
    DASHBOARD / "pages" / "3_Fiscal.py",
    DASHBOARD / "pages" / "4_Relationships.py",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_manifest(paths: Paths, **overrides: Any) -> None:
    payload: dict[str, Any] = {
        "schema_version": 1,
        "run_id": "manifest-run",
        "database": "macro_manifest-run.duckdb",
        "published_at": "2026-12-21T00:00:00Z",
        "git_commit": "unknown",
        "status": "published",
    }
    payload.update(overrides)
    paths.manifest.parent.mkdir(parents=True, exist_ok=True)
    paths.manifest.write_text(json.dumps(payload), encoding="utf-8")


def _obs(
    code: str,
    start: date,
    end: date,
    *,
    basis: str = "CALENDAR_YEAR",
    freq: str = "ANNUAL",
    fiscal_year: int | None = None,
    forecast: bool = False,
    value: float | None,
    source: str = "s1",
    vintage: date | None = date(2026, 1, 1),
) -> dict[str, Any]:
    return {
        "indicator_code": code,
        "period_start": start,
        "period_end": end,
        "freq": freq,
        "calendar_basis": basis,
        "fiscal_year": fiscal_year,
        "is_forecast": forecast,
        "value": value,
        "source_id": source,
        "vintage_date": vintage,
    }


_LONG_SCHEMA: dict[str, Any] = {
    "indicator_code": pl.String,
    "period_start": pl.Date,
    "period_end": pl.Date,
    "freq": pl.String,
    "calendar_basis": pl.String,
    "fiscal_year": pl.Int64,
    "is_forecast": pl.Boolean,
    "value": pl.Float64,
    "source_id": pl.String,
    "vintage_date": pl.Date,
}


def _long_frame(rows: list[dict[str, Any]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_LONG_SCHEMA)


def _chart_frame(rows: list[tuple[date, date, bool, float | None, str]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "period_start": [row[0] for row in rows],
            "period_end": [row[1] for row in rows],
            "freq": ["ANNUAL"] * len(rows),
            "calendar_basis": ["CALENDAR_YEAR"] * len(rows),
            "fiscal_year": [None] * len(rows),
            "is_forecast": [row[2] for row in rows],
            "value": [row[3] for row in rows],
            "unit": ["percent"] * len(rows),
            "source_id": [row[4] for row in rows],
            "vintage_date": [date(2026, 1, 1)] * len(rows),
        },
        schema_overrides={
            "period_start": pl.Date,
            "period_end": pl.Date,
            "fiscal_year": pl.Int64,
            "is_forecast": pl.Boolean,
            "value": pl.Float64,
            "vintage_date": pl.Date,
        },
    )


def _trace_years(trace: Any) -> list[int]:
    return [int(value.year) for value in trace.x]


def _app_test(script: Path) -> AppTest:
    # Each AppTest retains a few hundred MB of native buffers until its
    # reference cycles are collected; collect before creating a new session.
    gc.collect()
    at = AppTest.from_file(str(script), default_timeout=60)
    at.run()
    return at


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------


def test_period_label_keeps_fiscal_and_calendar_bases_distinct() -> None:
    assert (
        period_label(
            {
                "freq": "ANNUAL",
                "calendar_basis": "CALENDAR_YEAR",
                "period_start": date(2024, 1, 1),
                "period_end": date(2024, 12, 31),
                "fiscal_year": None,
            }
        )
        == "2024"
    )
    assert (
        period_label(
            {
                "freq": "ANNUAL",
                "calendar_basis": "FISCAL_YEAR",
                "period_start": date(2023, 7, 1),
                "period_end": date(2024, 6, 30),
                "fiscal_year": 2024,
            }
        )
        == "FY2024"
    )
    assert (
        period_label(
            {
                "freq": "QUARTERLY",
                "calendar_basis": "CALENDAR_QUARTER",
                "period_start": date(2024, 10, 1),
                "period_end": date(2024, 12, 31),
                "fiscal_year": None,
            }
        )
        == "Q4 2024"
    )
    assert (
        period_label(
            {
                "freq": "QUARTERLY",
                "calendar_basis": "FISCAL_QUARTER",
                "period_start": date(2023, 10, 1),
                "period_end": date(2023, 12, 31),
                "fiscal_year": 2024,
            }
        )
        == "FY2024 Q2"
    )
    assert (
        period_label(
            {
                "freq": "MONTHLY",
                "calendar_basis": "CALENDAR_MONTH",
                "period_start": date(2024, 12, 1),
                "period_end": date(2024, 12, 31),
                "fiscal_year": None,
            }
        )
        == "Dec 2024"
    )


def test_format_value_never_converts_missing_to_zero() -> None:
    assert format_value(None, "percent") == "—"
    assert format_value(None, "USD") == "—"
    assert format_value(None, "count") == "—"
    assert format_value(0.0, "percent") == "0.00%"
    assert format_value(12.5, "percent") == "12.50%"
    assert format_value(-6.5, "percent_gdp") == "-6.50% of GDP"
    assert format_value(1_500_000_000, "USD") == "$1.50B"
    assert format_value(1_234_567, "USD_per_person") == "$1,234,567.00"
    assert format_value(1_234.5, "EGP_per_USD") == "1,234.50 EGP/USD"
    assert format_value(12.345, "ratio") == "12.35"
    assert format_value(7.25, "unknown_unit") == "7.25"
    assert format_date(None) == "—"
    assert format_date(date(2024, 6, 30)) == "2024-06-30"
    assert badge_display("GREEN") == "🟢 GREEN"
    assert badge_display(None) == "—"
    assert unit_label("percent_gdp") == "% of GDP"
    assert unit_label(None) == ""


# ---------------------------------------------------------------------------
# Read-only published data layer
# ---------------------------------------------------------------------------


def test_dashboard_requires_manifest(project_factory: Any) -> None:
    paths = project_factory(name="no-manifest", standard_data=False)
    with pytest.raises(DashboardDataError, match="No published database manifest"):
        load_published_snapshot(paths)
    with pytest.raises(DashboardDataError, match="No published database manifest"):
        load_dashboard_data(paths)


def test_manifest_validation_rejects_missing_keys_bad_status_and_unsafe_paths(
    project_factory: Any,
) -> None:
    paths = project_factory(name="bad-manifest", standard_data=False)

    _write_manifest(paths)
    payload = read_json(paths.manifest)
    del payload["git_commit"]
    paths.manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(DashboardDataError, match="missing required key"):
        resolve_database_path(paths)

    _write_manifest(paths, status="staging")
    with pytest.raises(DashboardDataError, match="status is not 'published'"):
        resolve_database_path(paths)

    _write_manifest(paths, database="../outside.duckdb")
    with pytest.raises(DashboardDataError, match="plain filename"):
        resolve_database_path(paths)

    _write_manifest(paths, database="nested/macro.duckdb")
    with pytest.raises(DashboardDataError, match="plain filename"):
        resolve_database_path(paths)

    _write_manifest(paths, database="macro_missing.duckdb")
    with pytest.raises(DashboardDataError, match="missing"):
        resolve_database_path(paths)


def test_published_snapshot_loads_all_nine_gold_tables(
    published_paths: Paths,
    published_data: DashboardData,
) -> None:
    snapshot = published_data.snapshot
    assert snapshot.database_path.parent == published_paths.warehouse_published
    assert set(snapshot.table_row_counts) == {f"gold.{table}" for table in GOLD_TABLES}
    assert snapshot.table_row_counts == {
        "gold.macro_series": 8,
        "gold.kpi_macro": 5,
        "gold.coverage": 3,
        "gold.fx_regimes": 15,
        "gold.revisions": 0,
        "gold.rebase_events": 0,
        "gold.source_conflicts": 0,
        "gold.relationship_correlations": 1,
        "gold.relationship_rolling_correlations": 1,
    }
    assert set(snapshot.manifest) == MANIFEST_KEYS
    assert snapshot.manifest["run_id"] == "fixture-publish"
    assert snapshot.manifest["database"] == "macro_fixture-publish.duckdb"
    assert snapshot.macro_series.height == 8
    assert snapshot.kpi_macro.height == 5
    assert snapshot.coverage.height == 3
    assert snapshot.fx_regimes.height == 15
    assert published_data.indicator_label("CPI_INFLATION") == "Consumer Price Inflation"
    assert published_data.source_label("capmas").startswith("Central Agency")


def test_dashboard_connection_is_read_only_and_closed(
    published_paths: Paths,
) -> None:
    database_path, _manifest = resolve_database_path(published_paths)
    manifest_before = published_paths.manifest.read_bytes()
    db_before = hashlib.sha256(database_path.read_bytes()).hexdigest()

    con = connect_read_only(published_paths)
    try:
        assert con.execute("SELECT COUNT(*) FROM gold.macro_series").fetchone()[0] == 8
        with pytest.raises(duckdb.Error, match="read-only"):
            con.execute("CREATE TABLE gold.should_fail AS SELECT 1 AS x")
    finally:
        con.close()
    with pytest.raises(duckdb.Error, match="closed"):
        con.execute("SELECT 1")

    with published_connection(published_paths) as bounded:
        assert bounded.execute("SELECT COUNT(*) FROM gold.kpi_macro").fetchone()[0] == 5
    with pytest.raises(duckdb.Error, match="closed"):
        bounded.execute("SELECT 1")

    load_dashboard_data(published_paths)
    assert published_paths.manifest.read_bytes() == manifest_before
    assert hashlib.sha256(database_path.read_bytes()).hexdigest() == db_before
    assert sorted(path.name for path in database_path.parent.iterdir()) == [database_path.name]


# ---------------------------------------------------------------------------
# Filters and basis resolution
# ---------------------------------------------------------------------------


def test_basis_choices_and_filter_selection_validation() -> None:
    assert basis_choices("ANNUAL") == (
        SOURCE_DEFAULT,
        "CALENDAR_YEAR",
        "FISCAL_YEAR",
    )
    assert basis_choices("QUARTERLY") == (
        SOURCE_DEFAULT,
        "CALENDAR_QUARTER",
        "FISCAL_QUARTER",
    )
    assert basis_choices("MONTHLY") == (SOURCE_DEFAULT, "CALENDAR_MONTH")
    assert FREQUENCIES == ("ANNUAL", "QUARTERLY", "MONTHLY")

    with pytest.raises(ValueError, match="Unknown frequency"):
        FilterSelection(frequency="WEEKLY")
    with pytest.raises(ValueError, match="Unknown mode"):
        FilterSelection(mode="NEITHER")
    with pytest.raises(ValueError, match="Unknown source resolution"):
        FilterSelection(source_resolution="NEWEST")
    with pytest.raises(ValueError, match="date_end must be on or after"):
        FilterSelection(date_start=date(2024, 1, 1), date_end=date(2023, 1, 1))


def test_resolve_basis_never_combines_calendar_and_fiscal() -> None:
    frame = pl.DataFrame(
        {
            "indicator_code": ["A", "A", "B"],
            "freq": ["ANNUAL", "ANNUAL", "ANNUAL"],
            "calendar_basis": ["CALENDAR_YEAR", "CALENDAR_YEAR", "FISCAL_YEAR"],
        }
    )
    # Equal counts tie-break to the calendar basis.
    assert resolve_basis(frame, "ANNUAL") == "CALENDAR_YEAR"
    assert resolve_basis(frame, "ANNUAL", indicator_codes=["B"]) == "FISCAL_YEAR"
    assert resolve_basis(frame, "ANNUAL", indicator_codes=["A"]) == "CALENDAR_YEAR"
    assert resolve_basis(frame, "ANNUAL", "FISCAL_YEAR") == "FISCAL_YEAR"
    assert resolve_basis(pl.DataFrame(), "QUARTERLY") == "CALENDAR_QUARTER"
    with pytest.raises(ValueError, match="not valid"):
        resolve_basis(frame, "MONTHLY", "FISCAL_YEAR")
    with pytest.raises(ValueError, match="not valid"):
        resolve_basis(frame, "ANNUAL", "CALENDAR_MONTH")


def test_global_filters_apply_frequency_basis_mode_dates_indicator_and_source() -> None:
    rows = [
        _obs("A", date(2020, 1, 1), date(2020, 12, 31), value=10.0, source="s1"),
        _obs("A", date(2021, 1, 1), date(2021, 12, 31), value=20.0, source="s2"),
        _obs(
            "A",
            date(2022, 1, 1),
            date(2022, 12, 31),
            forecast=True,
            value=30.0,
            source="s1",
        ),
        _obs(
            "A",
            date(2023, 7, 1),
            date(2024, 6, 30),
            basis="FISCAL_YEAR",
            fiscal_year=2024,
            value=40.0,
            source="s1",
        ),
        _obs("B", date(2020, 1, 1), date(2020, 12, 31), value=50.0, source="s1"),
        _obs(
            "A",
            date(2020, 1, 1),
            date(2020, 1, 31),
            basis="CALENDAR_MONTH",
            freq="MONTHLY",
            value=99.0,
            source="s1",
        ),
    ]
    frame = _long_frame(rows)

    labels = [
        str(value)
        for value in filter_macro_series(
            frame,
            FilterSelection(
                date_start=date(2020, 1, 1),
                date_end=date(2021, 12, 31),
                basis_choice="CALENDAR_YEAR",
                mode=MODE_ACTUAL,
            ),
            basis="CALENDAR_YEAR",
        )["value"].to_list()
    ]
    assert labels == ["10.0", "20.0", "50.0"]

    actual_indicator = filter_macro_series(
        frame,
        FilterSelection(
            date_start=date(2020, 1, 1),
            date_end=date(2022, 12, 31),
            basis_choice="CALENDAR_YEAR",
            mode=MODE_ACTUAL,
        ),
        basis="CALENDAR_YEAR",
        indicator_codes=["A"],
    )
    assert actual_indicator["value"].to_list() == [10.0, 20.0]

    both = filter_macro_series(
        frame,
        FilterSelection(
            date_start=date(2020, 1, 1),
            date_end=date(2022, 12, 31),
            basis_choice="CALENDAR_YEAR",
            mode=MODE_BOTH,
        ),
        basis="CALENDAR_YEAR",
    )
    assert both["value"].to_list() == [10.0, 20.0, 30.0, 50.0]

    forecast_only = filter_macro_series(
        frame,
        FilterSelection(
            date_start=date(2020, 1, 1),
            date_end=date(2022, 12, 31),
            basis_choice="CALENDAR_YEAR",
            mode=MODE_FORECAST,
        ),
        basis="CALENDAR_YEAR",
    )
    assert forecast_only["value"].to_list() == [30.0]

    fiscal = filter_macro_series(
        frame,
        FilterSelection(
            date_start=date(2020, 1, 1),
            date_end=date(2024, 12, 31),
            basis_choice="FISCAL_YEAR",
        ),
        basis="FISCAL_YEAR",
    )
    assert fiscal["calendar_basis"].unique().to_list() == ["FISCAL_YEAR"]
    assert fiscal["fiscal_year"].to_list() == [2024]
    assert fiscal["value"].to_list() == [40.0]

    by_source = filter_macro_series(
        frame,
        FilterSelection(
            date_start=date(2020, 1, 1),
            date_end=date(2022, 12, 31),
            basis_choice="CALENDAR_YEAR",
            mode=MODE_BOTH,
            source_id="s1",
        ),
        basis="CALENDAR_YEAR",
    )
    assert by_source["value"].to_list() == [10.0, 30.0, 50.0]

    # Empty indicator selection never falls back to "all".
    empty = filter_macro_series(
        frame,
        FilterSelection(basis_choice="CALENDAR_YEAR"),
        basis="CALENDAR_YEAR",
        indicator_codes=[],
    )
    assert empty.is_empty()

    # KPI frame filters time/frequency/basis/mode but ignores indicator codes.
    kpi_frame = pl.DataFrame(
        {
            "freq": ["ANNUAL", "ANNUAL", "ANNUAL"],
            "calendar_basis": ["CALENDAR_YEAR", "CALENDAR_YEAR", "FISCAL_YEAR"],
            "is_forecast": [False, True, False],
            "period_start": [
                date(2020, 1, 1),
                date(2021, 1, 1),
                date(2023, 7, 1),
            ],
            "period_end": [
                date(2020, 12, 31),
                date(2021, 12, 31),
                date(2024, 6, 30),
            ],
            "inflation": [10.0, 20.0, 30.0],
        }
    )
    kpi_actual = filter_kpi(
        kpi_frame,
        FilterSelection(basis_choice="CALENDAR_YEAR", mode=MODE_ACTUAL),
        basis="CALENDAR_YEAR",
    )
    assert kpi_actual["inflation"].to_list() == [10.0]

    coverage_frame = pl.DataFrame(
        {
            "indicator_code": ["A", "B"],
            "freq": ["ANNUAL", "ANNUAL"],
            "calendar_basis": ["CALENDAR_YEAR", "FISCAL_YEAR"],
            "coverage_badge": ["GREEN", "YELLOW"],
        }
    )
    filtered_coverage = filter_coverage(
        coverage_frame,
        FilterSelection(basis_choice="CALENDAR_YEAR"),
        basis="CALENDAR_YEAR",
        indicator_codes=["A"],
    )
    assert filtered_coverage["indicator_code"].to_list() == ["A"]
    assert filtered_coverage["coverage_badge"].to_list() == ["GREEN"]


def test_selected_indicator_codes_respect_domain_and_explicit_indicators(
    published_data: DashboardData,
) -> None:
    catalog = published_data.indicators
    assert selected_indicator_codes(FilterSelection(), catalog) == tuple(catalog.codes())
    fiscal = selected_indicator_codes(FilterSelection(domain="fiscal"), catalog)
    assert fiscal == (
        "GOV_BALANCE_GDP",
        "GOV_EXPENDITURE_GDP",
        "GOV_REVENUE_GDP",
        "PUBLIC_DEBT_GDP",
    )
    assert selected_indicator_codes(
        FilterSelection(indicators=("CPI_INFLATION",)), catalog
    ) == ("CPI_INFLATION",)
    pruned = selected_indicator_codes(
        FilterSelection(domain="fiscal", indicators=("CPI_INFLATION", "GOV_BALANCE_GDP")),
        catalog,
    )
    assert pruned == ("GOV_BALANCE_GDP",)


def test_filter_context_resolves_one_basis_and_uses_page_default_scope(
    published_data: DashboardData,
) -> None:
    data = published_data
    calendar_ctx = build_filter_context(data, FilterSelection())
    assert calendar_ctx.basis == "CALENDAR_YEAR"
    assert set(calendar_ctx.macro["calendar_basis"].to_list()) == {"CALENDAR_YEAR"}
    assert set(calendar_ctx.kpi["calendar_basis"].to_list()) == {"CALENDAR_YEAR"}
    assert calendar_ctx.macro.height == 6
    assert calendar_ctx.kpi.height == 3
    assert calendar_ctx.coverage.height == 2

    fiscal_ctx = build_filter_context(
        data, FilterSelection(basis_choice="FISCAL_YEAR")
    )
    assert fiscal_ctx.basis == "FISCAL_YEAR"
    assert set(fiscal_ctx.macro["calendar_basis"].to_list()) == {"FISCAL_YEAR"}
    assert set(fiscal_ctx.kpi["calendar_basis"].to_list()) == {"FISCAL_YEAR"}
    assert fiscal_ctx.macro.height == 2
    assert fiscal_ctx.kpi.height == 2
    assert fiscal_ctx.coverage.height == 1

    scoped_ctx = build_filter_context(
        data, FilterSelection(), default_codes=("GOV_BALANCE_GDP",)
    )
    assert scoped_ctx.basis == "FISCAL_YEAR"
    assert scoped_ctx.indicator_codes == ("GOV_BALANCE_GDP",)
    assert scoped_ctx.macro["indicator_code"].unique().to_list() == ["GOV_BALANCE_GDP"]
    assert scoped_ctx.coverage["indicator_code"].to_list() == ["GOV_BALANCE_GDP"]
    series = macro_series_for(scoped_ctx, "GOV_BALANCE_GDP")
    assert series["period_label"].to_list() == ["FY2021", "FY2022"]

    # Explicit user indicator selection wins over the page default scope.
    explicit_ctx = build_filter_context(
        data,
        FilterSelection(indicators=("CPI_INFLATION",)),
        default_codes=("GOV_BALANCE_GDP",),
    )
    assert explicit_ctx.basis == "CALENDAR_YEAR"
    assert explicit_ctx.indicator_codes == ("CPI_INFLATION",)
    assert explicit_ctx.coverage["indicator_code"].to_list() == ["CPI_INFLATION"]
    assert explicit_ctx.in_scope("CPI_INFLATION")
    assert not explicit_ctx.in_scope("GOV_BALANCE_GDP")


def test_latest_helpers_ignore_missing_values_and_label_bases(
    published_data: DashboardData,
) -> None:
    data = published_data
    ctx = build_filter_context(data, FilterSelection())
    inflation = latest_kpi_for(
        ctx,
        "inflation",
        label="Inflation",
        unit="percent",
        indicator_code="CPI_INFLATION",
    )
    assert inflation.value == 30.0
    assert inflation.period_label == "2022"
    assert inflation.formatted == "30.00%"
    assert inflation.is_forecast is False
    inflation_series = kpi_series_for(ctx, "inflation", "CPI_INFLATION")
    assert inflation_series["period_label"].to_list() == ["2020", "2021", "2022"]

    missing = latest_macro_for(ctx, data, "GDP_REAL_GROWTH")
    assert missing.value is None
    assert missing.formatted == "—"
    assert missing.period_label is None

    excluded_ctx = build_filter_context(
        data, FilterSelection(indicators=("CPI_INFLATION",))
    )
    excluded = latest_macro_for(excluded_ctx, data, "GOV_BALANCE_GDP")
    assert not excluded_ctx.in_scope("GOV_BALANCE_GDP")
    assert excluded.value is None
    assert excluded.formatted == "—"

    fiscal_ctx = build_filter_context(
        data,
        FilterSelection(basis_choice="FISCAL_YEAR"),
        default_codes=("GOV_BALANCE_GDP",),
    )
    balance = latest_macro_for(fiscal_ctx, data, "GOV_BALANCE_GDP")
    assert balance.value == -6.5
    assert balance.period_label == "FY2022"
    assert balance.formatted == "-6.50% of GDP"
    assert balance.source_id == "ministry_finance"
    assert balance.vintage_date == date(2026, 6, 1)
    assert balance.base_year is None
    assert balance.is_forecast is False


# ---------------------------------------------------------------------------
# Analytics: rolling statistics, pairwise-complete relationships, FX regimes
# ---------------------------------------------------------------------------


def test_rolling_statistics_require_full_windows_and_distribution_is_observed_only() -> None:
    frame = pl.DataFrame(
        {
            "period_start": [
                date(2020, 1, 1),
                date(2021, 1, 1),
                date(2022, 1, 1),
                date(2023, 1, 1),
            ],
            "period_end": [
                date(2020, 12, 31),
                date(2021, 12, 31),
                date(2022, 12, 31),
                date(2023, 12, 31),
            ],
            "freq": ["ANNUAL"] * 4,
            "calendar_basis": ["CALENDAR_YEAR"] * 4,
            "fiscal_year": [None] * 4,
            "is_forecast": [False] * 4,
            "value": [10.0, 20.0, 30.0, 40.0],
        }
    )
    stats = rolling_statistics(frame, "value", window=3)
    assert stats["rolling_mean"].to_list() == [None, None, 20.0, 30.0]
    assert stats["rolling_std"].to_list() == [None, None, 10.0, 10.0]

    one_obs = frame.head(1)
    short = rolling_statistics(one_obs, "value", window=3)
    assert short["rolling_mean"].to_list() == [None]
    with pytest.raises(ValueError, match="window must be >= 1"):
        rolling_statistics(frame, "value", window=0)

    with_null = frame.with_columns(
        pl.when(pl.col("value") > 25.0)
        .then(None)
        .otherwise(pl.col("value"))
        .alias("maybe")
    )
    assert distribution_values(with_null, "maybe") == [10.0, 20.0]
    assert distribution_values(pl.DataFrame(), "value") == []

    labelled = add_period_labels(frame.head(1))
    assert labelled["period_label"].to_list() == ["2020"]


def test_relationship_long_frame_exposes_derived_kpis_without_null_only_options(
    published_data: DashboardData,
) -> None:
    snapshot = published_data.snapshot
    long_frame = build_relationship_long_frame(snapshot)
    assert long_frame.height > snapshot.macro_series.height
    derived = long_frame.filter(pl.col("source_id") == "derived_kpi")
    assert set(derived["indicator_code"].to_list()) == {
        "REAL_INTEREST_RATE",
        "GDP_PER_CAPITA_USD",
        "TRADE_BALANCE_USD",
        "TRADE_OPENNESS_PCT",
        "FDI_GDP",
        "REMITTANCES_GDP",
        "EXACT_EX_POST_REAL_RATE",
        "EXCHANGE_RATE_CHANGE_PCT",
    }
    non_null = derived.filter(pl.col("value").is_not_null())
    assert set(non_null["indicator_code"].to_list()) == {
        "REAL_INTEREST_RATE",
        "EXACT_EX_POST_REAL_RATE",
    }
    real_rate = derived.filter(
        (pl.col("indicator_code") == "REAL_INTEREST_RATE")
        & pl.col("value").is_not_null()
    ).sort("period_end")
    assert real_rate["value"].to_list() == [5.0, -2.0, -5.0]
    exact_rate = derived.filter(
        (pl.col("indicator_code") == "EXACT_EX_POST_REAL_RATE")
        & pl.col("value").is_not_null()
    ).sort("period_end")
    assert exact_rate["value"].to_list() == pytest.approx(
        [4.545454545454519, -1.6666666666666718, -3.8461538461538547]
    )
    options = relationship_indicator_options(long_frame, published_data.indicators)
    codes = [code for code, _label in options]
    assert codes == [
        "CPI_INFLATION",
        "GOV_BALANCE_GDP",
        "NOMINAL_INTEREST_RATE",
        "REAL_INTEREST_RATE",
        "EXACT_EX_POST_REAL_RATE",
    ]
    assert dict(options)["EXACT_EX_POST_REAL_RATE"] == "Exact Ex-Post Fisher Real Rate"
    assert relationship_indicator_options(pl.DataFrame(), published_data.indicators) == []


def test_pair_analysis_uses_full_period_identity_and_pairwise_complete_rows() -> None:
    rows = [
        _obs("X", date(2024, 1, 1), date(2024, 12, 31), value=1.0, source="s1"),
        _obs("Y", date(2024, 1, 1), date(2024, 12, 31), value=2.0, source="s2"),
        _obs("X", date(2025, 1, 1), date(2025, 12, 31), value=3.0, source="s1"),
        _obs("Y", date(2025, 1, 1), date(2025, 12, 31), value=5.0, source="s2"),
        _obs("X", date(2026, 1, 1), date(2026, 12, 31), value=None, source="s1"),
        _obs("Y", date(2026, 1, 1), date(2026, 12, 31), value=7.0, source="s2"),
        _obs(
            "X",
            date(2027, 1, 1),
            date(2027, 12, 31),
            forecast=True,
            value=9.0,
            source="s1",
        ),
        _obs("Y", date(2027, 1, 1), date(2027, 12, 31), value=11.0, source="s2"),
        _obs(
            "X",
            date(2023, 7, 1),
            date(2024, 6, 30),
            basis="FISCAL_YEAR",
            fiscal_year=2024,
            value=100.0,
            source="s1",
        ),
        _obs(
            "Y",
            date(2023, 7, 1),
            date(2024, 6, 30),
            basis="FISCAL_YEAR",
            fiscal_year=2024,
            value=200.0,
            source="s2",
        ),
    ]
    frame = _long_frame(rows)
    selection = FilterSelection(mode=MODE_BOTH, date_end=date(2030, 12, 31))

    calendar = pair_analysis(
        frame, "X", "Y", selection=selection, basis="CALENDAR_YEAR"
    )
    assert calendar.paired_observation_count == 2
    assert calendar.correlation == pytest.approx(1.0)
    assert calendar.x_observation_count == 3
    assert calendar.y_observation_count == 4
    assert calendar.unpaired_x == 1
    assert calendar.unpaired_y == 2
    assert calendar.x_missing_values == 1
    assert calendar.y_missing_values == 0
    assert calendar.sources_x == ("s1",)
    assert calendar.sources_y == ("s2",)
    assert calendar.latest_vintage_x == date(2026, 1, 1)
    assert calendar.latest_vintage_y == date(2026, 1, 1)
    assert calendar.date_range_start == date(2024, 1, 1)
    assert calendar.date_range_end == date(2025, 12, 31)
    assert calendar.missingness_treatment == "PAIRWISE_COMPLETE_NO_INTERPOLATION"
    assert calendar.source_resolution == "GLOBAL_CURRENT_PRECEDENCE_WITH_DERIVED_KPIS"
    assert calendar.pairs["period_label"].to_list() == ["2024", "2025"]
    assert calendar.pairs["x_value"].to_list() == [1.0, 3.0]
    assert calendar.pairs["y_value"].to_list() == [2.0, 5.0]

    # Fiscal rows form their own pair only; they are never joined to CY rows.
    fiscal = pair_analysis(frame, "X", "Y", selection=selection, basis="FISCAL_YEAR")
    assert fiscal.paired_observation_count == 1
    assert fiscal.correlation is None
    assert fiscal.pairs["period_label"].to_list() == ["FY2024"]
    assert fiscal.pairs["x_value"].to_list() == [100.0]

    # ACTUAL mode drops the forecast row before pairing.
    actual = pair_analysis(
        frame,
        "X",
        "Y",
        selection=FilterSelection(mode=MODE_ACTUAL, date_end=date(2030, 12, 31)),
        basis="CALENDAR_YEAR",
    )
    assert actual.paired_observation_count == 2
    assert actual.unpaired_x == 0
    assert actual.unpaired_y == 2


def test_pair_analysis_on_published_fixture_reports_paired_n_and_provenance(
    published_data: DashboardData,
) -> None:
    long_frame = build_relationship_long_frame(published_data.snapshot)
    result = pair_analysis(
        long_frame,
        "CPI_INFLATION",
        "REAL_INTEREST_RATE",
        selection=FilterSelection(),
        basis="CALENDAR_YEAR",
    )
    assert result.paired_observation_count == 3
    assert result.correlation == pytest.approx(-0.9743547036924463)
    assert result.sources_x == ("capmas",)
    assert result.sources_y == ("derived_kpi",)
    assert result.latest_vintage_x == date(2026, 6, 1)
    assert result.latest_vintage_y is None
    assert result.pairs["period_label"].to_list() == ["2020", "2021", "2022"]
    assert result.pairs["x_value"].to_list() == [10.0, 20.0, 30.0]
    assert result.pairs["y_value"].to_list() == [5.0, -2.0, -5.0]

    exact = pair_analysis(
        long_frame,
        "CPI_INFLATION",
        "EXACT_EX_POST_REAL_RATE",
        selection=FilterSelection(),
        basis="CALENDAR_YEAR",
    )
    assert exact.paired_observation_count == 3
    assert exact.pairs["y_value"].to_list() == pytest.approx(
        [4.545454545454519, -1.6666666666666718, -3.8461538461538547]
    )

    # A fiscal indicator and a calendar indicator never pair; no year-only join.
    cross_basis = pair_analysis(
        long_frame,
        "GOV_BALANCE_GDP",
        "CPI_INFLATION",
        selection=FilterSelection(basis_choice="FISCAL_YEAR"),
        basis="FISCAL_YEAR",
    )
    assert cross_basis.paired_observation_count == 0
    assert cross_basis.correlation is None
    assert cross_basis.date_range_start is None

    rolling = rolling_pair_correlation(result.pairs, window=3)
    assert rolling["rolling_correlation"].to_list()[:2] == [None, None]
    assert rolling["rolling_correlation"].to_list()[2] == pytest.approx(
        -0.9743547036924463
    )
    rolling_two = rolling_pair_correlation(result.pairs, window=2)
    assert rolling_two["rolling_correlation"].to_list()[0] is None
    assert rolling_two["rolling_correlation"].to_list()[1] == pytest.approx(-1.0)
    assert rolling_two["rolling_correlation"].to_list()[2] == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="window must be >= 2"):
        rolling_pair_correlation(result.pairs, window=1)
    short = rolling_pair_correlation(result.pairs.head(2), window=5)
    assert short["rolling_correlation"].to_list() == [None, None]
    assert rolling_pair_correlation(pl.DataFrame(), window=3).is_empty()


def test_fx_regime_helpers_overlap_and_lookup(published_data: DashboardData) -> None:
    regimes = published_data.snapshot.fx_regimes

    overlapping = fx_regimes_overlapping(
        regimes, date(2024, 1, 1), date(2024, 12, 31)
    )
    assert overlapping["regime_id"].to_list() == [
        "EG_FX_2023_2024",
        "EG_FX_2024_PRESENT",
    ]
    later = fx_regimes_overlapping(
        regimes, date(2024, 3, 7), date(2024, 12, 31)
    )
    assert later["regime_id"].to_list() == ["EG_FX_2024_PRESENT"]
    assert fx_regimes_overlapping(regimes, date(1950, 1, 1), date(1955, 1, 1)).is_empty()

    current = fx_regime_for_date(regimes, date(2024, 3, 7))
    assert current is not None
    assert current["regime_id"] == "EG_FX_2024_PRESENT"
    assert current["label"] == "FLOAT"
    previous = fx_regime_for_date(regimes, date(2024, 3, 6))
    assert previous is not None
    assert previous["regime_id"] == "EG_FX_2023_2024"
    assert previous["label"] == "MANAGED_FLOAT"
    assert fx_regime_for_date(regimes, date(1950, 1, 1)) is None
    assert fx_regime_for_date(pl.DataFrame(), date(2024, 1, 1)) is None


# ---------------------------------------------------------------------------
# Charts: gap-aware traces, forecast styling, labels and FX overlays
# ---------------------------------------------------------------------------


def test_line_figure_splits_gaps_and_styles_actuals_vs_forecasts() -> None:
    frame = _chart_frame(
        [
            (date(2020, 1, 1), date(2020, 12, 31), False, 10.0, "s1"),
            (date(2021, 1, 1), date(2021, 12, 31), False, 20.0, "s2"),
            (date(2023, 1, 1), date(2023, 12, 31), False, 40.0, "s1"),
            (date(2024, 1, 1), date(2024, 12, 31), True, 50.0, "s1"),
        ]
    )
    fig = build_line_figure(
        [ChartSeries(frame=frame, name="Inflation", unit="percent")],
        title="Inflation",
        y_title="Percent",
    )
    assert len(fig.data) == 3
    assert all(trace.connectgaps is False for trace in fig.data)
    assert [_trace_years(trace) for trace in fig.data] == [[2020, 2021], [2023], [2024]]
    assert [trace.line.dash for trace in fig.data] == ["solid", "solid", "dash"]
    assert fig.data[0].name == "Inflation"
    assert fig.data[2].name == "Inflation (forecast)"

    actual_hover = fig.data[0].customdata[0]
    assert actual_hover == ["2020", "10.00%", "Actual", "s1", "2026-01-01"]
    forecast_hover = fig.data[2].customdata[0]
    assert forecast_hover == ["2024", "50.00%", "Forecast", "s1", "2026-01-01"]
    assert fig.layout.yaxis.title.text == "Percent"
    assert fig.layout.showlegend is True

    # Empty and all-null inputs produce an explicit empty-state annotation.
    empty = build_line_figure([ChartSeries(frame=frame.head(0), name="None")])
    assert len(empty.data) == 0
    assert empty.layout.annotations[0].text == "No observations match the current filters."
    nulls = _chart_frame([(date(2020, 1, 1), date(2020, 12, 31), False, None, "s1")])
    null_fig = build_line_figure([ChartSeries(frame=nulls, name="Nulls")])
    assert len(null_fig.data) == 0
    placeholder = empty_figure("Nothing here")
    assert len(placeholder.data) == 0
    assert placeholder.layout.annotations[0].text == "Nothing here"


def test_line_figure_renders_fiscal_labels_dual_axes_and_fx_regimes(
    published_data: DashboardData,
) -> None:
    fiscal_row = pl.DataFrame(
        {
            "period_start": [date(2023, 7, 1)],
            "period_end": [date(2024, 6, 30)],
            "freq": ["ANNUAL"],
            "calendar_basis": ["FISCAL_YEAR"],
            "fiscal_year": [2024],
            "is_forecast": [False],
            "value": [-6.5],
            "unit": ["percent_gdp"],
            "source_id": ["ministry_finance"],
            "vintage_date": [date(2026, 6, 1)],
        },
        schema_overrides={
            "period_start": pl.Date,
            "period_end": pl.Date,
            "fiscal_year": pl.Int64,
            "is_forecast": pl.Boolean,
            "value": pl.Float64,
            "vintage_date": pl.Date,
        },
    )
    fiscal_fig = build_line_figure(
        [
            ChartSeries(
                frame=fiscal_row,
                name="Fiscal Balance",
                unit="percent_gdp",
            )
        ]
    )
    assert fiscal_fig.data[0].customdata[0][0] == "FY2024"
    assert fiscal_fig.data[0].customdata[0][1] == "-6.50% of GDP"

    dual_fig = build_line_figure(
        [
            ChartSeries(frame=fiscal_row, name="Balance", unit="percent_gdp"),
            ChartSeries(
                frame=fiscal_row,
                name="Other",
                unit="percent_gdp",
                secondary=True,
            ),
        ],
        y_title="Left",
        secondary_y_title="Right",
    )
    assert len(dual_fig.data) == 2
    assert dual_fig.data[0].yaxis == "y"
    assert dual_fig.data[1].yaxis == "y2"
    assert dual_fig.layout.yaxis2.title.text == "Right"

    fx_frame = _chart_frame(
        [
            (date(2023, 1, 1), date(2023, 12, 31), False, 30.0, "cbe"),
            (date(2024, 1, 1), date(2024, 12, 31), False, 45.0, "cbe"),
        ]
    )
    overlay = fx_regime_figure(
        [ChartSeries(frame=fx_frame, name="FX", unit="EGP_per_USD")],
        published_data.snapshot.fx_regimes,
        title="FX with regimes",
    )
    shapes = list(overlay.layout.shapes)
    annotations = list(overlay.layout.annotations)
    assert len(shapes) == 3
    assert len(annotations) == 3
    assert all(shape.type == "rect" for shape in shapes)
    assert all(shape.xref == "x" and shape.yref == "paper" for shape in shapes)
    assert [annotation.text for annotation in annotations] == [
        "DEVALUATION PERIOD",
        "MANAGED FLOAT",
        "FLOAT",
    ]
    # Overlays are clipped to the observed data bounds.
    assert shapes[0].x0 == date(2023, 1, 1)
    assert shapes[2].x1 == date(2024, 12, 31)

    no_overlay = build_line_figure(
        [ChartSeries(frame=fx_frame, name="FX")], fx_regimes=pl.DataFrame()
    )
    assert not list(no_overlay.layout.shapes or [])


def test_histogram_rolling_and_relationship_figures(
    published_data: DashboardData,
) -> None:
    hist = histogram_figure([1.0, 2.0, 2.0, None], x_title="Value")
    assert len(hist.data) == 1
    assert list(hist.data[0].x) == [1.0, 2.0, 2.0]
    assert hist.layout.showlegend is False
    empty_hist = histogram_figure([])
    assert len(empty_hist.data) == 0
    assert empty_hist.layout.annotations[0].text == "No observed values to summarise."

    frame = _chart_frame(
        [
            (date(2020, 1, 1), date(2020, 12, 31), False, 10.0, "s1"),
            (date(2021, 1, 1), date(2021, 12, 31), False, 20.0, "s1"),
            (date(2022, 1, 1), date(2022, 12, 31), False, 30.0, "s1"),
        ]
    )
    stats = rolling_statistics(frame, "value", window=3)
    rolling_fig = rolling_figure(stats, "value", window=3, unit="percent")
    assert len(rolling_fig.data) == 3
    assert [trace.name for trace in rolling_fig.data] == [
        "Observed",
        "Rolling mean (3)",
        "Rolling std (3)",
    ]
    assert _trace_years(rolling_fig.data[1]) == [2022]
    assert list(rolling_fig.data[1].y) == [20.0]

    long_frame = build_relationship_long_frame(published_data.snapshot)
    result = pair_analysis(
        long_frame,
        "CPI_INFLATION",
        "REAL_INTEREST_RATE",
        selection=FilterSelection(),
        basis="CALENDAR_YEAR",
    )
    scatter = relationship_scatter_figure(
        result.pairs,
        x_label="Inflation",
        y_label="Real Rate",
        x_unit="percent",
        y_unit="percent",
    )
    assert len(scatter.data) == 1
    assert list(scatter.data[0].x) == [10.0, 20.0, 30.0]
    assert list(scatter.data[0].y) == [5.0, -2.0, -5.0]
    assert [row[0] for row in scatter.data[0].customdata] == ["2020", "2021", "2022"]
    assert scatter.layout.xaxis.title.text == "Inflation"
    assert scatter.layout.yaxis.title.text == "Real Rate"

    time_fig = relationship_time_figure(
        result.pairs,
        x_label="Inflation",
        y_label="Real Rate",
        x_unit="percent",
        y_unit="percent",
    )
    assert len(time_fig.data) == 2
    assert [trace.yaxis for trace in time_fig.data] == ["y", "y2"]
    assert [trace.name for trace in time_fig.data] == ["Inflation", "Real Rate"]

    rolling_pairs = rolling_pair_correlation(result.pairs, window=3)
    rolling_corr_fig = rolling_correlation_figure(rolling_pairs, window=3)
    assert len(rolling_corr_fig.data) == 1
    assert _trace_years(rolling_corr_fig.data[0]) == [2022]
    assert list(rolling_corr_fig.data[0].y) == pytest.approx(
        [-0.9743547036924463]
    )

    no_pairs = result.pairs.head(0)
    assert len(relationship_scatter_figure(no_pairs, x_label="X", y_label="Y").data) == 0
    assert len(relationship_time_figure(no_pairs, x_label="X", y_label="Y").data) == 0
    assert (
        rolling_correlation_figure(no_pairs, window=3).layout.annotations[0].text
        == "Not enough paired observations for a 3-period rolling correlation."
    )


# ---------------------------------------------------------------------------
# Streamlit AppTest smoke and interaction tests
# ---------------------------------------------------------------------------


def test_all_pages_render_cleanly_on_published_fixture(
    published_app_root: Paths,
) -> None:
    for script in PAGE_SCRIPTS:
        at = _app_test(script)
        assert not at.exception, f"{script.name}: {[exc.value for exc in at.exception]}"
        assert not at.error, f"{script.name}: {[err.value for err in at.error]}"
        del at
        gc.collect()

    overview = _app_test(DASHBOARD / "app.py")
    assert [title.value for title in overview.title] == ["Egypt Macro Overview"]
    assert [(metric.label, metric.value) for metric in overview.metric] == [
        ("GDP Growth", "—"),
        ("Inflation", "30.00%"),
        ("Unemployment", "—"),
        ("Exchange Rate", "—"),
    ]
    overview_captions = [caption.value for caption in overview.caption]
    assert any("Basis: **Calendar year (CY)**" in text for text in overview_captions)
    assert any("Missing values are shown as —" in text for text in overview_captions)
    assert any(
        "Coverage badges:" in text and "Freshness badges:" in text
        for text in overview_captions
    )
    assert any(
        "real_interest_rate = nominal_interest_rate - inflation" in text
        and "((1 + nominal/100) / (1 + inflation/100) - 1) * 100" in text
        for text in overview_captions
    )
    assert len(overview.dataframe) >= 1
    del overview
    gc.collect()

    growth = _app_test(DASHBOARD / "pages" / "1_Growth_and_Prices.py")
    assert [title.value for title in growth.title] == ["Growth & Prices"]
    growth_infos = [info.value for info in growth.info]
    assert "No real GDP growth observations match the current filters." in growth_infos
    assert "No Real GDP Growth observations match the current filters." in growth_infos
    assert {box.key for box in growth.selectbox} >= {
        "growth_stats_metric",
        "growth_rolling_window",
        "filter_frequency",
    }
    assert len(growth.get("plotly_chart")) >= 2
    del growth
    gc.collect()

    external = _app_test(DASHBOARD / "pages" / "2_External_Sector.py")
    assert [title.value for title in external.title] == ["External Sector"]
    external_infos = [info.value for info in external.info]
    assert any("No exports or imports" in text for text in external_infos)
    assert any("No exchange-rate observations" in text for text in external_infos)
    assert any("FX regimes overlapping the selected date range" in markdown.value
               for markdown in external.markdown)
    assert len(external.dataframe) >= 1
    external_metrics = [(metric.label, metric.value) for metric in external.metric]
    assert ("Egyptian Pound per US Dollar", "—") in external_metrics
    assert ("Official Foreign Exchange Reserves", "—") in external_metrics
    del external
    gc.collect()

    fiscal = _app_test(DASHBOARD / "pages" / "3_Fiscal.py")
    assert [title.value for title in fiscal.title] == ["Fiscal"]
    assert [(metric.label, metric.value) for metric in fiscal.metric] == [
        ("General Government Revenue (% of GDP)", "—"),
        ("General Government Expenditure (% of GDP)", "—"),
        ("General Government Balance (% of GDP)", "-6.50% of GDP"),
        ("General Government Gross Debt (% of GDP)", "—"),
    ]
    fiscal_captions = [caption.value for caption in fiscal.caption]
    assert any("Basis: **Fiscal year (Jul-Jun)**" in text for text in fiscal_captions)
    assert any(
        "FY2022 · Ministry of Finance of Egypt · vintage 2026-06-01" in text
        for text in fiscal_captions
    )
    assert any(
        "fiscal balance = government revenue - government expenditure" in info.value
        for info in fiscal.info
    )
    del fiscal
    gc.collect()

    relationships = _app_test(DASHBOARD / "pages" / "4_Relationships.py")
    assert [title.value for title in relationships.title] == ["Relationships"]
    relationship_metrics = {
        metric.label: metric.value for metric in relationships.metric
    }
    assert relationship_metrics == {
        "Paired observations (N)": "3",
        "Pearson correlation": "-0.974",
        "X observations": "3",
        "Y observations": "3",
        "Date range": "2020-01-01 → 2022-12-31",
    }
    assert not relationships.warning
    relationship_captions = [caption.value for caption in relationships.caption]
    assert any(
        "Pairs are joined on the full time identity" in text
        for text in relationship_captions
    )
    assert any(
        "Missingness treatment: `PAIRWISE_COMPLETE_NO_INTERPOLATION`" in text
        for text in relationship_captions
    )
    assert any(
        "Central Agency for Public Mobilization and Statistics (CAPMAS)" in text
        for text in relationship_captions
    )
    relationship_boxes = {box.key: box for box in relationships.selectbox}
    assert relationship_boxes["relationship_x"].value == "CPI_INFLATION"
    assert relationship_boxes["relationship_y"].value == "REAL_INTEREST_RATE"
    assert relationship_boxes["relationship_rolling_window"].value == 3
    assert len(relationships.get("plotly_chart")) >= 3
    del relationships
    gc.collect()


def test_overview_filters_preserve_missingness_and_never_mix_bases(
    published_app_root: Paths,
) -> None:
    at = _app_test(DASHBOARD / "app.py")
    assert not at.error, [err.value for err in at.error]

    # Frequency change: no quarterly rows => every card is missing, not zero.
    at.selectbox(key="filter_frequency").set_value("QUARTERLY").run()
    assert not at.exception
    assert all(metric.value == "—" for metric in at.metric)
    assert any(
        "Basis: **Calendar quarter (CQ)**" in caption.value for caption in at.caption
    )

    # Forecast-only mode has no forecast rows in the fixture.
    at.selectbox(key="filter_frequency").set_value("ANNUAL").run()
    at.selectbox(key="filter_mode").set_value("FORECAST").run()
    assert not at.exception
    assert all(metric.value == "—" for metric in at.metric)
    at.selectbox(key="filter_mode").set_value("BOTH").run()
    assert dict((m.label, m.value) for m in at.metric)["Inflation"] == "30.00%"

    # Explicit fiscal basis excludes every calendar observation.
    at.selectbox(key="filter_basis_ANNUAL").set_value("FISCAL_YEAR").run()
    assert not at.exception
    assert all(metric.value == "—" for metric in at.metric)
    assert any(
        "Basis: **Fiscal year (Jul-Jun)**" in caption.value for caption in at.caption
    )

    # Indicator filter scopes cards and labels excluded ones explicitly.
    at.selectbox(key="filter_basis_ANNUAL").set_value(SOURCE_DEFAULT).run()
    at.multiselect(key="filter_indicators").select("CPI_INFLATION").run()
    assert not at.exception
    metrics = dict((m.label, m.value) for m in at.metric)
    assert metrics == {
        "GDP Growth": "—",
        "Inflation": "30.00%",
        "Unemployment": "—",
        "Exchange Rate": "—",
    }
    assert any(
        caption.value == "Excluded by the indicator/domain filter"
        for caption in at.caption
    )

    # Domain filter re-resolves the single basis for the indicators in scope.
    at.selectbox(key="filter_domain").set_value("fiscal").run()
    assert not at.exception
    assert all(metric.value == "—" for metric in at.metric)
    assert any(
        "Basis: **Fiscal year (Jul-Jun)**" in caption.value for caption in at.caption
    )

    # Date range restricts included periods; missing periods stay missing.
    del at
    gc.collect()
    fresh = _app_test(DASHBOARD / "app.py")
    fresh.date_input(key="filter_date_range").set_value(
        (date(2020, 1, 1), date(2021, 12, 31))
    ).run()
    assert not fresh.exception
    assert dict((m.label, m.value) for m in fresh.metric)["Inflation"] == "20.00%"
    fresh.date_input(key="filter_date_range").set_value(
        (date(2019, 1, 1), date(2019, 12, 31))
    ).run()
    assert not fresh.exception
    assert all(metric.value == "—" for metric in fresh.metric)


def test_fiscal_and_relationships_pages_apply_global_filters(
    published_app_root: Paths,
) -> None:
    fiscal = _app_test(DASHBOARD / "pages" / "3_Fiscal.py")
    fiscal.selectbox(key="filter_source").set_value("cbe").run()
    assert not fiscal.exception
    balance_label = "General Government Balance (% of GDP)"
    assert dict((m.label, m.value) for m in fiscal.metric)[balance_label] == "—"

    fiscal.selectbox(key="filter_source").set_value("__ALL__").run()
    assert dict((m.label, m.value) for m in fiscal.metric)[balance_label] == (
        "-6.50% of GDP"
    )

    fiscal.selectbox(key="filter_mode").set_value("FORECAST").run()
    assert not fiscal.exception
    assert dict((m.label, m.value) for m in fiscal.metric)[balance_label] == "—"
    fiscal.selectbox(key="filter_mode").set_value("ACTUAL").run()

    fiscal.selectbox(key="filter_basis_ANNUAL").set_value("CALENDAR_YEAR").run()
    assert not fiscal.exception
    assert dict((m.label, m.value) for m in fiscal.metric)[balance_label] == "—"
    assert any(
        "Basis: **Calendar year (CY)**" in caption.value for caption in fiscal.caption
    )

    fiscal.selectbox(key="filter_basis_ANNUAL").set_value("FISCAL_YEAR").run()
    fiscal.multiselect(key="filter_indicators").select("GOV_REVENUE_GDP").run()
    assert not fiscal.exception
    metrics = dict((m.label, m.value) for m in fiscal.metric)
    assert metrics[balance_label] == "—"
    assert any(
        caption.value == "Excluded by the indicator/domain filter"
        for caption in fiscal.caption
    )
    del fiscal
    gc.collect()

    relationships = _app_test(DASHBOARD / "pages" / "4_Relationships.py")
    relationships.selectbox(key="relationship_x").set_value(
        "NOMINAL_INTEREST_RATE"
    ).run()
    relationships.selectbox(key="relationship_y").set_value(
        "EXACT_EX_POST_REAL_RATE"
    ).run()
    assert not relationships.exception
    metrics = {metric.label: metric.value for metric in relationships.metric}
    assert metrics["Paired observations (N)"] == "3"
    assert metrics["Pearson correlation"] != "—"
    assert not relationships.warning

    # Fiscal indicator selected for X/Y cannot pair with calendar indicators.
    relationships.selectbox(key="relationship_x").set_value("GOV_BALANCE_GDP").run()
    assert not relationships.exception
    metrics = {metric.label: metric.value for metric in relationships.metric}
    assert metrics["Paired observations (N)"] == "0"
    assert metrics["Pearson correlation"] == "—"
    assert any(
        "No paired observations exist for this selection" in warning.value
        for warning in relationships.warning
    )

    # Sidebar indicator/domain filters do not restrict the X/Y selectors.
    del relationships
    gc.collect()
    fresh_relationships = _app_test(DASHBOARD / "pages" / "4_Relationships.py")
    fresh_relationships.selectbox(key="filter_domain").set_value("fiscal").run()
    assert not fresh_relationships.exception
    metrics = {
        metric.label: metric.value for metric in fresh_relationships.metric
    }
    assert metrics["Paired observations (N)"] == "3"
    options = fresh_relationships.selectbox(key="relationship_x").options
    assert any("CPI_INFLATION" in option for option in options)


def test_dashboard_without_manifest_shows_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
    project_factory: Any,
) -> None:
    paths = project_factory(name="empty-dashboard", standard_data=False)
    monkeypatch.setenv("EGYPT_MACRO_ROOT", str(paths.root))
    get_paths.cache_clear()

    at = _app_test(DASHBOARD / "app.py")
    assert not at.exception
    assert not at.title
    assert len(at.error) == 1
    assert "Published data is not available" in at.error[0].value
    assert any("python -m egypt_macro.cli run" in info.value for info in at.info)
    del at
    gc.collect()

    page = _app_test(DASHBOARD / "pages" / "3_Fiscal.py")
    assert not page.exception
    assert not page.title
    assert "Published data is not available" in page.error[0].value
