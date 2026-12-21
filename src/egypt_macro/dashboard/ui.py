"""Shared Streamlit UI helpers: global filters, cards, badges and provenance.

The pages are thin compositions of the pure helpers in
:mod:`egypt_macro.dashboard.data`, ``filters``, ``analytics`` and ``charts``.
Every page loads the published snapshot strictly read-only and closes the
DuckDB connection before rendering.  Missing values render as ``—``.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime
from typing import Any

import polars as pl
import streamlit as st

from egypt_macro.catalog import IndicatorCatalog
from egypt_macro.config import Paths
from egypt_macro.dashboard.analytics import (
    LatestValue,
    add_period_labels,
    latest_kpi_value,
    latest_macro_value,
)
from egypt_macro.dashboard.charts import ChartSeries
from egypt_macro.dashboard.data import DashboardData, DashboardDataError, load_dashboard_data
from egypt_macro.dashboard.filters import (
    DEFAULT_DATE_START,
    FILTER_MODES,
    FREQUENCIES,
    MODE_ACTUAL,
    MODE_FORECAST,
    SOURCE_DEFAULT,
    SOURCE_RESOLUTIONS,
    FilterSelection,
    basis_choices,
    filter_coverage,
    filter_kpi,
    filter_macro_series,
    resolve_basis,
    selected_indicator_codes,
)
from egypt_macro.dashboard.formatting import (
    BASIS_LABELS,
    FREQUENCY_LABELS,
    MISSING_DISPLAY,
    MODE_LABELS,
    badge_display,
    format_date,
    format_value,
    period_label,
)

__all__ = [
    "ALL_DOMAINS",
    "FILTER_WIDGET_KEYS",
    "KPI_METRIC_CODES",
    "FilterContext",
    "available_years",
    "build_filter_context",
    "configure_page",
    "coverage_table",
    "ensure_selectbox_option",
    "indicator_chart_series",
    "kpi_series_for",
    "latest_indicator_frame",
    "latest_kpi_for",
    "latest_macro_for",
    "macro_series_for",
    "narrow_context_years",
    "page_indicator_options",
    "provenance_table",
    "render_chart",
    "render_coverage_badges",
    "render_empty",
    "render_metric_card",
    "render_metric_row",
    "render_page_header",
    "render_page_indicator_slicer",
    "render_page_year_slicer",
    "render_quality_and_provenance",
    "render_sidebar_filters",
    "require_data",
]

ALL_DOMAINS = "__ALL__"
ALL_SOURCES = "__ALL__"

FILTER_WIDGET_KEYS = {
    "date_range": "filter_date_range",
    "frequency": "filter_frequency",
    "basis_prefix": "filter_basis_",
    "mode": "filter_mode",
    "domain": "filter_domain",
    "indicators": "filter_indicators",
    "source_resolution": "filter_source_resolution",
    "source": "filter_source",
}

# Maps gold.kpi_macro metric columns back to indicator codes so the global
# indicator/domain filter can scope KPI cards and charts consistently.
KPI_METRIC_CODES: dict[str, str] = {
    "real_gdp_growth": "GDP_REAL_GROWTH",
    "inflation": "CPI_INFLATION",
    "unemployment_rate": "UNEMPLOYMENT_RATE",
    "nominal_interest_rate": "NOMINAL_INTEREST_RATE",
    "real_interest_rate": "REAL_INTEREST_RATE",
    "exchange_rate_egp_usd": "EXCHANGE_RATE_EGP_USD",
    "exports_usd": "EXPORTS_USD",
    "imports_usd": "IMPORTS_USD",
    "current_account_gdp": "CURRENT_ACCOUNT_GDP",
    "fdi_usd": "FDI_NET_INFLOW_USD",
    "remittances_usd": "REMITTANCES_USD",
    "fiscal_balance_gdp": "GOV_BALANCE_GDP",
    "public_debt_gdp": "PUBLIC_DEBT_GDP",
    "gdp_current_usd": "GDP_CURRENT_USD",
    "population": "POPULATION",
    "gdp_per_capita_usd": "GDP_PER_CAPITA_USD",
}


_DERIVED_DOMAINS: dict[str, str] = {
    "TRADE_BALANCE_USD": "external",
    "TRADE_OPENNESS_PCT": "external",
    "FDI_GDP": "external",
    "REMITTANCES_GDP": "external",
    "EXACT_EX_POST_REAL_RATE": "financial",
    "EXCHANGE_RATE_CHANGE_PCT": "external",
}


@dataclass(frozen=True)
class FilterContext:
    """Resolved basis plus every Gold frame filtered by the global controls."""

    selection: FilterSelection
    basis: str
    indicator_codes: tuple[str, ...]
    kpi: pl.DataFrame
    macro: pl.DataFrame
    coverage: pl.DataFrame
    catalog: IndicatorCatalog

    def in_scope(self, indicator_code: str) -> bool:
        """True when ``indicator_code`` is allowed by domain/indicator filters."""
        indicator = self.catalog.indicators.get(indicator_code)
        if self.selection.indicators:
            if indicator_code not in self.selection.indicators:
                return False
            return self.selection.domain is None or (
                indicator is not None and indicator.domain == self.selection.domain
            )
        if self.selection.domain is not None:
            return indicator is not None and indicator.domain == self.selection.domain
        if indicator is not None:
            return True
        return indicator_code in _DERIVED_DOMAINS


def configure_page(title: str) -> None:
    """Configure the Streamlit page consistently across all views."""
    st.set_page_config(
        page_title=f"{title} · Egypt Macro Platform",
        page_icon="🇪🇬",
        layout="wide",
    )


def require_data(paths: Paths | None = None) -> DashboardData:
    """Load the published snapshot or stop with actionable instructions."""
    try:
        return load_dashboard_data(paths)
    except DashboardDataError as exc:
        st.error(f"Published data is not available: {exc}")
        st.info(
            "Build and publish the warehouse first, then reload this page:\n\n"
            "```\npython -m egypt_macro.cli run\n```"
        )
        st.stop()
        raise  # pragma: no cover - st.stop always raises


def _coerce_date(value: Any, fallback: date) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return fallback


def render_sidebar_filters(data: DashboardData) -> FilterSelection:
    """Render the global filter controls in the sidebar (spec §5.1)."""
    sidebar = st.sidebar
    sidebar.header("Global filters")

    today = date.today()
    raw_range = sidebar.date_input(
        "Date range",
        value=(DEFAULT_DATE_START, today),
        min_value=date(1960, 1, 1),
        max_value=date(2100, 12, 31),
        key=FILTER_WIDGET_KEYS["date_range"],
        help="Per-period inclusion is determined by period start/end dates.",
    )
    if isinstance(raw_range, (tuple, list)):
        if len(raw_range) >= 2:
            date_start = _coerce_date(raw_range[0], DEFAULT_DATE_START)
            date_end = _coerce_date(raw_range[1], today)
        elif len(raw_range) == 1:
            date_start = _coerce_date(raw_range[0], DEFAULT_DATE_START)
            date_end = date_start
        else:
            date_start, date_end = DEFAULT_DATE_START, today
    else:
        date_start = _coerce_date(raw_range, DEFAULT_DATE_START)
        date_end = date_start
    if date_end < date_start:
        sidebar.warning("End date precedes start date; using the selected start date for both.")
        date_end = date_start

    frequency = sidebar.selectbox(
        "Frequency",
        options=list(FREQUENCIES),
        index=0,
        format_func=lambda value: FREQUENCY_LABELS.get(str(value), str(value)),
        key=FILTER_WIDGET_KEYS["frequency"],
    )
    frequency = str(frequency)

    basis_key = f"{FILTER_WIDGET_KEYS['basis_prefix']}{frequency}"
    basis_options = list(basis_choices(frequency))
    state = st.session_state
    if basis_key in state and state[basis_key] not in basis_options:
        del state[basis_key]
    basis_choice = sidebar.selectbox(
        "Calendar basis",
        options=basis_options,
        index=0,
        format_func=lambda value: (
            "Source default"
            if value == SOURCE_DEFAULT
            else BASIS_LABELS.get(str(value), str(value))
        ),
        key=basis_key,
        help=(
            "Calendar and fiscal periods are never combined. Source default "
            "resolves to one basis for the current frequency and selection."
        ),
    )
    basis_choice = str(basis_choice)

    mode = sidebar.selectbox(
        "Actual / Forecast",
        options=list(FILTER_MODES),
        index=0,
        format_func=lambda value: MODE_LABELS.get(str(value), str(value)),
        key=FILTER_WIDGET_KEYS["mode"],
        help="Default: preferred current actuals. Forecasts are always explicit.",
    )
    mode = str(mode)

    catalog = data.indicators
    domains = sorted({indicator.domain for indicator in catalog.indicators.values()})
    domain_choice = sidebar.selectbox(
        "Domain",
        options=[ALL_DOMAINS, *domains],
        index=0,
        format_func=lambda value: "All domains" if value == ALL_DOMAINS else str(value),
        key=FILTER_WIDGET_KEYS["domain"],
    )
    domain = None if domain_choice == ALL_DOMAINS else str(domain_choice)

    indicator_codes = sorted(
        code
        for code, indicator in catalog.indicators.items()
        if domain is None or indicator.domain == domain
    )
    ind_state = state.get(FILTER_WIDGET_KEYS["indicators"])
    if isinstance(ind_state, (list, tuple)):
        kept = [code for code in ind_state if code in indicator_codes]
        if list(kept) != list(ind_state):
            state[FILTER_WIDGET_KEYS["indicators"]] = kept
    selected_indicators = sidebar.multiselect(
        "Indicators",
        options=indicator_codes,
        default=[],
        format_func=lambda code: f"{data.indicator_label(code)} ({code})",
        placeholder="All indicators in scope",
        key=FILTER_WIDGET_KEYS["indicators"],
    )

    source_resolution = sidebar.selectbox(
        "Source resolution",
        options=list(SOURCE_RESOLUTIONS),
        index=0,
        format_func=lambda value: (
            "Preferred current source (global precedence)"
            if value == "PREFERRED_CURRENT"
            else str(value)
        ),
        key=FILTER_WIDGET_KEYS["source_resolution"],
        help=(
            "Gold marts expose the preferred current observation per period. "
            "Losing sources stay preserved in Silver/Bronze."
        ),
    )

    macro = data.snapshot.macro_series
    if not macro.is_empty() and "source_id" in macro.columns:
        present_sources = sorted(
            str(value) for value in macro["source_id"].drop_nulls().unique().to_list()
        )
    else:
        present_sources = []
    source_choice = sidebar.selectbox(
        "Source",
        options=[ALL_SOURCES, *present_sources],
        index=0,
        format_func=lambda value: (
            "All sources" if value == ALL_SOURCES else data.source_label(str(value))
        ),
        key=FILTER_WIDGET_KEYS["source"],
        help=(
            "Inspect periods where a specific source is the preferred current "
            "source. No data is merged across sources silently."
        ),
    )
    source_id = None if source_choice == ALL_SOURCES else str(source_choice)

    manifest = data.manifest
    sidebar.divider()
    sidebar.caption(
        f"Snapshot `{manifest.get('run_id', '—')}`  \n"
        f"Published {manifest.get('published_at', '—')}  \n"
        f"Git commit `{manifest.get('git_commit', '—')}` · schema "
        f"v{manifest.get('schema_version', '—')}"
    )

    return FilterSelection(
        date_start=date_start,
        date_end=date_end,
        frequency=frequency,
        basis_choice=basis_choice,
        mode=mode,
        domain=domain,
        indicators=tuple(selected_indicators),
        source_resolution=str(source_resolution),
        source_id=source_id,
    )


def build_filter_context(
    data: DashboardData,
    selection: FilterSelection,
    *,
    default_codes: Sequence[str] | None = None,
) -> FilterContext:
    """Resolve a single basis and apply every global filter to Gold frames.

    ``default_codes`` lets a page supply its natural indicator scope when the
    user has not chosen a domain/indicator, so "Source default" resolves to a
    basis that exists for that page (for example fiscal indicators resolve to
    ``FISCAL_YEAR``) without ever mixing bases.
    """
    if (
        default_codes is not None
        and not selection.indicators
        and selection.domain is None
    ):
        codes = tuple(dict.fromkeys(default_codes))
    else:
        codes = selected_indicator_codes(selection, data.indicators)
    macro_frame = data.snapshot.macro_series
    basis = resolve_basis(
        macro_frame,
        selection.frequency,
        selection.basis_choice,
        indicator_codes=codes,
    )
    kpi = filter_kpi(data.snapshot.kpi_macro, selection, basis=basis)
    macro = filter_macro_series(
        macro_frame,
        selection,
        basis=basis,
        indicator_codes=codes,
    )
    coverage = filter_coverage(
        data.snapshot.coverage,
        selection,
        basis=basis,
        indicator_codes=codes,
    )
    return FilterContext(
        selection=selection,
        basis=basis,
        indicator_codes=codes,
        kpi=kpi,
        macro=macro,
        coverage=coverage,
        catalog=data.indicators,
    )


def macro_series_for(ctx: FilterContext, indicator_code: str) -> pl.DataFrame:
    """Filtered, label-annotated macro series for one indicator code."""
    if ctx.macro.is_empty() or "indicator_code" not in ctx.macro.columns:
        return pl.DataFrame()
    subset = ctx.macro.filter(pl.col("indicator_code") == indicator_code)
    if subset.is_empty():
        return pl.DataFrame()
    subset = add_period_labels(subset)
    sort_columns = ["period_end"]
    if "is_forecast" in subset.columns:
        sort_columns.append("is_forecast")
    return subset.sort(sort_columns)


def _frame_years(frame: pl.DataFrame, column: str) -> list[int]:
    if frame.is_empty() or column not in frame.columns:
        return []
    dates = frame[column].cast(pl.Date, strict=False).drop_nulls()
    if dates.is_empty():
        return []
    return [int(value) for value in dates.dt.year().unique().to_list()]


def _frame_fiscal_years(frame: pl.DataFrame) -> list[int]:
    if frame.is_empty() or "fiscal_year" not in frame.columns:
        return []
    values = frame["fiscal_year"].cast(pl.Int64, strict=False).drop_nulls()
    if values.is_empty():
        return []
    return [int(value) for value in values.unique().to_list()]


def available_years(ctx: FilterContext) -> tuple[int, int] | None:
    """Return the inclusive ``(min_year, max_year)`` observed in the context.

    Fiscal-basis contexts use the canonical ``fiscal_year`` label so a slider
    year ``2021`` means FY2021 (not calendar 2021 overlapping both FY2021 and
    FY2022).  Calendar-basis contexts use calendar period years.
    """
    if ctx.macro.is_empty() and ctx.kpi.is_empty():
        return None
    if ctx.basis == "FISCAL_YEAR":
        years = [
            year
            for year in (
                *_frame_fiscal_years(ctx.macro),
                *_frame_fiscal_years(ctx.kpi),
            )
        ]
        if not years:
            years = [
                year
                for year in (
                    *_frame_years(ctx.macro, "period_end"),
                    *_frame_years(ctx.kpi, "period_end"),
                )
            ]
    else:
        years = [
            year
            for year in (
                *_frame_years(ctx.macro, "period_end"),
                *_frame_years(ctx.macro, "period_start"),
                *_frame_years(ctx.kpi, "period_end"),
                *_frame_years(ctx.kpi, "period_start"),
            )
        ]
    if not years:
        return None
    return (min(years), max(years))


def _filter_fiscal_year_window(
    frame: pl.DataFrame,
    start_year: int,
    end_year: int,
) -> pl.DataFrame:
    if frame.is_empty() or "fiscal_year" not in frame.columns:
        return frame
    years = frame["fiscal_year"].cast(pl.Int64, strict=False)
    return frame.filter(
        years.is_not_null() & (years >= int(start_year)) & (years <= int(end_year))
    )


def narrow_context_years(
    ctx: FilterContext,
    start_year: int,
    end_year: int,
) -> FilterContext:
    """Narrow a filtered context to an inclusive year window.

    The resolved calendar basis, indicator scope and all other active filters
    are preserved; only the date window is intersected with the current
    selection (the page-level slicer can narrow but never widen the global
    sidebar range).  For fiscal-basis contexts the requested years are matched
    against ``fiscal_year`` so FY2021 is selected by year 2021 without also
    pulling in FY2022 (whose period overlaps calendar 2021).  Calendar and
    fiscal rows are never mixed.
    """
    if end_year < start_year:
        start_year, end_year = end_year, start_year
    window_start = date(int(start_year), 1, 1)
    window_end = date(int(end_year), 12, 31)
    new_start = max(ctx.selection.date_start, window_start)
    new_end = min(ctx.selection.date_end, window_end)
    if new_end < new_start:
        # The requested year window does not overlap the global date range.
        new_start = ctx.selection.date_start
        new_end = ctx.selection.date_start
    new_selection = replace(
        ctx.selection,
        date_start=new_start,
        date_end=new_end,
    )
    macro = (
        filter_macro_series(
            ctx.macro,
            new_selection,
            basis=ctx.basis,
            indicator_codes=ctx.indicator_codes,
        )
        if ctx.indicator_codes
        else ctx.macro.head(0)
    )
    kpi = filter_kpi(ctx.kpi, new_selection, basis=ctx.basis)
    if ctx.basis == "FISCAL_YEAR":
        macro = _filter_fiscal_year_window(macro, start_year, end_year)
        kpi = _filter_fiscal_year_window(kpi, start_year, end_year)
    return FilterContext(
        selection=new_selection,
        basis=ctx.basis,
        indicator_codes=ctx.indicator_codes,
        kpi=kpi,
        macro=macro,
        coverage=filter_coverage(
            ctx.coverage,
            new_selection,
            basis=ctx.basis,
            indicator_codes=ctx.indicator_codes,
        ),
        catalog=ctx.catalog,
    )


def ensure_selectbox_option(key: str, options: Sequence[Any]) -> None:
    """Keep a keyed selectbox valid when page slicers shrink its options."""
    values = list(options)
    if not values:
        return
    if st.session_state.get(key) not in values:
        st.session_state[key] = values[0]


def render_page_year_slicer(
    ctx: FilterContext,
    *,
    key: str,
    label: str = "Year range (page slicer)",
    help: str | None = None,
) -> FilterContext:
    """Render a page-level year-range slider and return the narrowed context."""
    bounds = available_years(ctx)
    if bounds is None:
        return ctx
    low, high = bounds
    if low >= high:
        st.caption(f"{label}: {low} (only one year is available in the current filters)")
        return ctx
    widget_key = f"page_year_range_{key}"
    state = st.session_state
    current = state.get(widget_key)
    if (
        not isinstance(current, (list, tuple))
        or len(current) != 2
    ):
        state[widget_key] = (low, high)
    else:
        try:
            selected_low = max(low, min(high, int(current[0])))
            selected_high = max(low, min(high, int(current[1])))
        except (TypeError, ValueError):
            state[widget_key] = (low, high)
        else:
            if selected_high < selected_low:
                selected_low, selected_high = selected_high, selected_low
            if (selected_low, selected_high) != (int(current[0]), int(current[1])):
                state[widget_key] = (selected_low, selected_high)
    selected = st.slider(
        label,
        min_value=low,
        max_value=high,
        step=1,
        key=widget_key,
        help=help
        or "Page-level year filter. It narrows the global date range and never "
        "widens it or mixes calendar and fiscal periods.",
    )
    year_start, year_end = int(selected[0]), int(selected[1])
    return narrow_context_years(ctx, year_start, year_end)


def page_indicator_options(ctx: FilterContext, codes: Sequence[str]) -> list[str]:
    """Catalog indicator codes from ``codes`` allowed by the current filters."""
    ordered: list[str] = []
    for code in codes:
        if code in ordered:
            continue
        if code not in ctx.catalog.indicators:
            continue
        if ctx.in_scope(code):
            ordered.append(code)
    return ordered


def render_page_indicator_slicer(
    ctx: FilterContext,
    data: DashboardData,
    codes: Sequence[str],
    *,
    key: str,
    label: str = "Indicators shown on this page",
    default_codes: Sequence[str] | None = None,
    help: str | None = None,
) -> tuple[str, ...]:
    """Page-level indicator multiselect with session-state pruning.

    The widget state is initialized through ``st.session_state`` (no
    conflicting ``default=`` argument) and invalid/stale codes are removed
    whenever the sidebar domain/indicator filter changes.  Widget keys are
    namespaced with ``page_indicators_`` so they never collide with the
    global sidebar filters or page-specific tests.
    """
    options = page_indicator_options(ctx, codes)
    if not options:
        return ()
    defaults = [
        code
        for code in dict.fromkeys(default_codes if default_codes is not None else options)
        if code in options
    ]
    if not defaults:
        defaults = list(options)
    widget_key = f"page_indicators_{key}"
    state = st.session_state
    if widget_key not in state:
        state[widget_key] = defaults
    else:
        current = state[widget_key]
        if not isinstance(current, (list, tuple)):
            state[widget_key] = defaults
        else:
            kept = [code for code in current if code in options]
            if kept != list(current):
                if not kept and list(current):
                    kept = defaults
                state[widget_key] = kept
    selected = st.multiselect(
        label,
        options=options,
        format_func=lambda code: f"{data.indicator_label(code)} ({code})",
        key=widget_key,
        help=help
        or "Page-level slicer: choose which indicators appear in this page's "
        "charts and tables. Values, basis and provenance are unchanged.",
    )
    return tuple(str(code) for code in selected)


def indicator_chart_series(
    ctx: FilterContext,
    data: DashboardData,
    indicator_code: str,
    *,
    color: str | None = None,
    name: str | None = None,
    value_column: str = "value",
    unit: str | None = None,
    secondary: bool = False,
) -> ChartSeries | None:
    """Build a :class:`ChartSeries` from a macro indicator, or ``None``."""
    frame = macro_series_for(ctx, indicator_code)
    if frame.is_empty() or value_column not in frame.columns:
        return None
    frame = frame.filter(pl.col(value_column).is_not_null())
    if frame.is_empty():
        return None
    return ChartSeries(
        frame=frame,
        name=name or data.indicator_label(indicator_code),
        value_column=value_column,
        unit=unit or data.indicator_unit(indicator_code),
        source_column="source_id" if "source_id" in frame.columns else "",
        secondary=secondary,
        color=color,
    )


def latest_indicator_frame(
    ctx: FilterContext,
    data: DashboardData,
    codes: Sequence[str],
    *,
    value_column: str = "value",
    unit: str | None = None,
) -> pl.DataFrame:
    """One latest observed row per macro indicator (missing indicators omitted)."""
    rows: list[dict[str, Any]] = []
    for code in dict.fromkeys(codes):
        if not ctx.in_scope(code):
            continue
        frame = macro_series_for(ctx, code)
        if frame.is_empty() or value_column not in frame.columns:
            continue
        observed = frame.filter(pl.col(value_column).is_not_null())
        if observed.is_empty():
            continue
        sort_columns = ["period_end"]
        if "is_forecast" in observed.columns:
            sort_columns.append("is_forecast")
        latest = observed.sort(sort_columns).tail(1).row(0, named=True)
        value = latest.get(value_column)
        if value is None:
            continue
        rows.append(
            {
                "indicator_code": code,
                "label": data.indicator_label(code),
                "value": float(value),
                "unit": unit or data.indicator_unit(code),
                "period_label": latest.get("period_label")
                or period_label(latest),
                "is_forecast": bool(latest.get("is_forecast")),
                "source_id": latest.get("source_id"),
                "vintage_date": latest.get("vintage_date"),
            }
        )
    if not rows:
        return pl.DataFrame(
            schema={
                "indicator_code": pl.String,
                "label": pl.String,
                "value": pl.Float64,
                "unit": pl.String,
                "period_label": pl.String,
                "is_forecast": pl.Boolean,
                "source_id": pl.String,
                "vintage_date": pl.Date,
            }
        )
    return pl.DataFrame(
        rows,
        schema={
            "indicator_code": pl.String,
            "label": pl.String,
            "value": pl.Float64,
            "unit": pl.String,
            "period_label": pl.String,
            "is_forecast": pl.Boolean,
            "source_id": pl.String,
            "vintage_date": pl.Date,
        },
        strict=False,
    )


def kpi_series_for(ctx: FilterContext, column: str, indicator_code: str) -> pl.DataFrame:
    """Filtered, label-annotated KPI metric series for one column."""
    if not ctx.in_scope(indicator_code):
        return pl.DataFrame()
    frame = ctx.kpi
    if frame.is_empty() or column not in frame.columns:
        return pl.DataFrame()
    subset = frame.filter(pl.col(column).is_not_null())
    if subset.is_empty():
        return pl.DataFrame()
    subset = add_period_labels(subset)
    sort_columns = ["period_end"]
    if "is_forecast" in subset.columns:
        sort_columns.append("is_forecast")
    return subset.sort(sort_columns)


def _missing_latest(column: str, label: str, unit: str | None) -> LatestValue:
    return LatestValue(
        column=column,
        label=label,
        value=None,
        unit=unit,
        period_label=None,
        period_end=None,
        is_forecast=None,
    )


def latest_macro_for(
    ctx: FilterContext,
    data: DashboardData,
    indicator_code: str,
    *,
    label: str | None = None,
    unit: str | None = None,
) -> LatestValue:
    """Latest non-null macro observation in the current filtered context."""
    resolved_label = label or data.indicator_label(indicator_code)
    resolved_unit = unit or data.indicator_unit(indicator_code)
    if not ctx.in_scope(indicator_code):
        return _missing_latest(indicator_code, resolved_label, resolved_unit)
    return latest_macro_value(
        ctx.macro,
        indicator_code,
        label=resolved_label,
        unit=resolved_unit,
    )


def latest_kpi_for(
    ctx: FilterContext,
    column: str,
    *,
    label: str,
    unit: str,
    indicator_code: str | None = None,
) -> LatestValue:
    """Latest non-null KPI value in the current filtered context."""
    code = indicator_code or KPI_METRIC_CODES.get(column, column)
    if not ctx.in_scope(code):
        return _missing_latest(column, label, unit)
    return latest_kpi_value(ctx.kpi, column, label=label, unit=unit)


def render_page_header(
    data: DashboardData,
    ctx: FilterContext,
    *,
    title: str,
    subtitle: str | None = None,
) -> None:
    """Render the page title plus a compact filter/provenance summary."""
    st.title(title)
    if subtitle:
        st.caption(subtitle)
    manifest = data.manifest
    selection = ctx.selection
    st.caption(
        f"Basis: **{BASIS_LABELS.get(ctx.basis, ctx.basis)}** · "
        f"Frequency: **{FREQUENCY_LABELS.get(selection.frequency, selection.frequency)}** · "
        f"Mode: **{MODE_LABELS.get(selection.mode, selection.mode)}** · "
        f"Dates: **{selection.date_start.isoformat()} → {selection.date_end.isoformat()}** · "
        f"Source: **{data.source_label(selection.source_id) if selection.source_id else 'All sources (preferred current)'}**  \n"
        f"Snapshot `{manifest.get('run_id', '—')}` · published {manifest.get('published_at', '—')} · "
        f"git `{manifest.get('git_commit', '—')}` · schema v{manifest.get('schema_version', '—')}"
    )
    st.caption(
        "Calendar-year and fiscal-year periods are never combined or relabelled. "
        "Missing values are shown as — and are never interpolated or treated as zero."
    )


def render_metric_card(
    column: Any,
    latest: LatestValue,
    *,
    data: DashboardData,
    in_scope: bool = True,
    note: str | None = None,
) -> None:
    """Render one metric card with period, source and vintage caption."""
    with column:
        display = latest.formatted if in_scope else MISSING_DISPLAY
        st.metric(latest.label, display)
        parts: list[str] = []
        if not in_scope:
            parts.append("Excluded by the indicator/domain filter")
        elif latest.value is None:
            parts.append("No observation matches the current filters")
        else:
            if latest.period_label:
                flag = " (forecast)" if latest.is_forecast else ""
                parts.append(f"{latest.period_label}{flag}")
            if latest.source_id:
                parts.append(data.source_label(latest.source_id))
                if latest.vintage_date is not None:
                    parts.append(f"vintage {format_date(latest.vintage_date)}")
                if latest.base_year is not None:
                    parts.append(f"base year {latest.base_year}")
        if note:
            parts.append(note)
        if parts:
            st.caption(" · ".join(parts))


def render_metric_row(
    cards: Sequence[tuple[LatestValue, bool]],
    *,
    data: DashboardData,
    notes: Sequence[str | None] | None = None,
) -> None:
    """Render a responsive row of metric cards ``(latest, in_scope)``."""
    if not cards:
        return
    columns = st.columns(len(cards))
    for index, (latest, in_scope) in enumerate(cards):
        note = notes[index] if notes and index < len(notes) else None
        render_metric_card(
            columns[index],
            latest,
            data=data,
            in_scope=in_scope,
            note=note,
        )


def render_chart(figure: Any, *, key: str | None = None) -> None:
    """Render a Plotly figure full width."""
    st.plotly_chart(
        figure,
        width="stretch",
        config={"displaylogo": False, "responsive": True},
        key=key,
    )


def render_empty(message: str) -> None:
    """Render an explicit empty-state message (never a fabricated chart)."""
    st.info(message)


def _string_frame(rows: list[dict[str, str]], columns: Sequence[str]) -> pl.DataFrame:
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows, schema={column: pl.String for column in columns})


def coverage_table(coverage: pl.DataFrame, data: DashboardData) -> pl.DataFrame:
    """Build the display table for coverage/freshness badges."""
    if coverage.is_empty():
        return pl.DataFrame()
    columns = [
        "Indicator",
        "Code",
        "Frequency",
        "Basis",
        "Coverage",
        "Observed / Expected",
        "Actual / Forecast",
        "Max gap",
        "Freshness",
        "Latest vintage",
        "Last period end",
        "Sources",
    ]
    rows: list[dict[str, str]] = []
    for row in coverage.iter_rows(named=True):
        code = str(row.get("indicator_code"))
        basis = str(row.get("calendar_basis"))
        freq = str(row.get("freq"))
        expected = row.get("expected_periods")
        max_gap = row.get("max_gap")
        lag = row.get("reporting_lag_days")
        rows.append(
            {
                "Indicator": data.indicator_label(code),
                "Code": code,
                "Frequency": FREQUENCY_LABELS.get(freq, freq),
                "Basis": BASIS_LABELS.get(basis, basis),
                "Coverage": (
                    f"{badge_display(row.get('coverage_badge'))} "
                    f"({format_value(row.get('coverage_pct'), 'percent', decimals=1)})"
                ),
                "Observed / Expected": (
                    f"{row.get('observed_periods', MISSING_DISPLAY)} / "
                    f"{expected if expected is not None else MISSING_DISPLAY}"
                ),
                "Actual / Forecast": (
                    f"{row.get('actual_observed_periods', MISSING_DISPLAY)} / "
                    f"{row.get('forecast_observed_periods', MISSING_DISPLAY)}"
                ),
                "Max gap": (
                    format_value(max_gap, "count", decimals=0)
                    if max_gap is not None
                    else MISSING_DISPLAY
                ),
                "Freshness": (
                    f"{badge_display(row.get('freshness_badge'))} "
                    f"(lag {lag if lag is not None else MISSING_DISPLAY} d)"
                ),
                "Latest vintage": format_date(row.get("latest_vintage_date")),
                "Last period end": format_date(row.get("latest_observation_period_end")),
                "Sources": str(row.get("source_ids") or MISSING_DISPLAY),
            }
        )
    return _string_frame(rows, columns)


def render_coverage_badges(
    ctx: FilterContext,
    data: DashboardData,
    *,
    title: str = "Coverage / Freshness badges",
) -> None:
    """Render coverage and freshness badges for the filtered Gold coverage."""
    st.subheader(title)
    table = coverage_table(ctx.coverage, data)
    if table.is_empty():
        render_empty(
            "No coverage rows exist for the selected indicators, frequency and basis. "
            "Coverage is computed per (indicator, frequency, calendar basis)."
        )
        return
    counts = Counter(
        str(row.get("coverage_badge"))
        for row in ctx.coverage.iter_rows(named=True)
    )
    freshness = Counter(
        str(row.get("freshness_badge"))
        for row in ctx.coverage.iter_rows(named=True)
    )
    st.caption(
        "Coverage badges: "
        + " · ".join(f"{badge_display(name)} {counts.get(name, 0)}" for name in ("GREEN", "YELLOW", "RED", "GRAY"))
        + "   |   Freshness badges: "
        + " · ".join(f"{badge_display(name)} {freshness.get(name, 0)}" for name in ("GREEN", "YELLOW", "RED", "GRAY"))
    )
    st.dataframe(table, hide_index=True, width="stretch")


def provenance_table(frame: pl.DataFrame, data: DashboardData) -> pl.DataFrame:
    """Display table with period, value, source, vintage and forecast identity."""
    if frame.is_empty():
        return pl.DataFrame()
    columns = [
        "Indicator",
        "Period",
        "Frequency",
        "Basis",
        "Value",
        "Source",
        "Source ID",
        "Vintage",
        "Actual/Forecast",
        "Base year",
        "Fiscal year",
    ]
    rows: list[dict[str, str]] = []
    for row in frame.iter_rows(named=True):
        code = str(row.get("indicator_code"))
        basis = str(row.get("calendar_basis"))
        freq = str(row.get("freq"))
        forecast = bool(row.get("is_forecast"))
        base_year = row.get("base_year")
        fiscal_year = row.get("fiscal_year")
        source_id = row.get("source_id")
        unit = row.get("unit") or data.indicator_unit(code)
        rows.append(
            {
                "Indicator": data.indicator_label(code),
                "Period": period_label(row),
                "Frequency": FREQUENCY_LABELS.get(freq, freq),
                "Basis": BASIS_LABELS.get(basis, basis),
                "Value": format_value(row.get("value"), unit),
                "Source": data.source_label(str(source_id)) if source_id else MISSING_DISPLAY,
                "Source ID": str(source_id) if source_id else MISSING_DISPLAY,
                "Vintage": format_date(row.get("vintage_date")),
                "Actual/Forecast": "Forecast" if forecast else "Actual",
                "Base year": str(base_year) if base_year is not None else MISSING_DISPLAY,
                "Fiscal year": str(fiscal_year) if fiscal_year is not None else MISSING_DISPLAY,
            }
        )
    return _string_frame(rows, columns)


def _filter_forecast_mode(frame: pl.DataFrame, mode: str) -> pl.DataFrame:
    if frame.is_empty() or "is_forecast" not in frame.columns:
        return frame
    forecast = pl.col("is_forecast").cast(pl.Boolean).fill_null(False)
    if mode == MODE_ACTUAL:
        return frame.filter(~forecast)
    if mode == MODE_FORECAST:
        return frame.filter(forecast)
    return frame


def _plain(value: Any, decimals: int = 4) -> str:
    if value is None:
        return MISSING_DISPLAY
    try:
        return f"{float(value):,.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def _quality_rows(
    ctx: FilterContext,
    data: DashboardData,
) -> dict[str, tuple[pl.DataFrame, Sequence[str]]]:
    snapshot = data.snapshot
    selection = ctx.selection
    codes = list(ctx.indicator_codes)

    def _scope(frame: pl.DataFrame, source_column: str | None = None) -> pl.DataFrame:
        if frame.is_empty():
            return frame
        out = frame
        if codes and "indicator_code" in out.columns:
            out = out.filter(pl.col("indicator_code").is_in(codes))
        if "freq" in out.columns:
            out = out.filter(pl.col("freq") == selection.frequency)
        if "calendar_basis" in out.columns:
            out = out.filter(pl.col("calendar_basis") == ctx.basis)
        out = _filter_forecast_mode(out, selection.mode)
        if source_column and selection.source_id and source_column in out.columns:
            out = out.filter(pl.col(source_column) == selection.source_id)
        return out

    # Revisions
    rev_columns = [
        "Indicator",
        "Period",
        "Basis",
        "Source",
        "Vintage",
        "Value",
        "Previous vintage",
        "Previous value",
        "Absolute change",
        "Relative change",
        "Revision class",
        "Actual/Forecast",
    ]
    rev_rows: list[dict[str, str]] = []
    revisions = _scope(snapshot.revisions, "source_id")
    if not revisions.is_empty():
        sort_cols = [column for column in ("vintage_date", "period_end") if column in revisions.columns]
        if sort_cols:
            revisions = revisions.sort(sort_cols, descending=[True] * len(sort_cols), nulls_last=True)
        for row in revisions.head(100).iter_rows(named=True):
            code = str(row.get("indicator_code"))
            unit = data.indicator_unit(code)
            rev_rows.append(
                {
                    "Indicator": data.indicator_label(code),
                    "Period": period_label(row),
                    "Basis": BASIS_LABELS.get(str(row.get("calendar_basis")), str(row.get("calendar_basis"))),
                    "Source": data.source_label(str(row.get("source_id"))),
                    "Vintage": format_date(row.get("vintage_date")),
                    "Value": format_value(row.get("value"), unit),
                    "Previous vintage": format_date(row.get("previous_vintage")),
                    "Previous value": format_value(row.get("previous_value"), unit),
                    "Absolute change": _plain(row.get("absolute_change")),
                    "Relative change": _plain(row.get("relative_change")),
                    "Revision class": str(row.get("revision_class") or MISSING_DISPLAY),
                    "Actual/Forecast": "Forecast" if row.get("is_forecast") else "Actual",
                }
            )

    # Rebasing events
    rebase_columns = [
        "Indicator",
        "Period",
        "Basis",
        "Event type",
        "Event code",
        "Previous base year",
        "New base year",
        "Previous source",
        "New source",
        "Previous vintage",
        "New vintage",
    ]
    rebase_rows: list[dict[str, str]] = []
    rebases = _scope(snapshot.rebase_events)
    if not rebases.is_empty():
        sort_cols = [column for column in ("new_vintage_date", "period_end") if column in rebases.columns]
        if sort_cols:
            rebases = rebases.sort(sort_cols, descending=[True] * len(sort_cols), nulls_last=True)
        for row in rebases.head(100).iter_rows(named=True):
            code = str(row.get("indicator_code"))
            rebase_rows.append(
                {
                    "Indicator": data.indicator_label(code),
                    "Period": period_label(row),
                    "Basis": BASIS_LABELS.get(str(row.get("calendar_basis")), str(row.get("calendar_basis"))),
                    "Event type": str(row.get("event_type") or MISSING_DISPLAY),
                    "Event code": str(row.get("event_code") or MISSING_DISPLAY),
                    "Previous base year": str(row.get("previous_base_year") if row.get("previous_base_year") is not None else MISSING_DISPLAY),
                    "New base year": str(row.get("new_base_year") if row.get("new_base_year") is not None else MISSING_DISPLAY),
                    "Previous source": data.source_label(str(row["previous_source_id"])) if row.get("previous_source_id") else MISSING_DISPLAY,
                    "New source": data.source_label(str(row["new_source_id"])) if row.get("new_source_id") else MISSING_DISPLAY,
                    "Previous vintage": format_date(row.get("previous_vintage_date")),
                    "New vintage": format_date(row.get("new_vintage_date")),
                }
            )

    # Source conflicts
    conflict_columns = [
        "Indicator",
        "Period",
        "Basis",
        "Preferred source",
        "Preferred value",
        "Preferred vintage",
        "Conflicting source",
        "Conflicting value",
        "Conflicting vintage",
        "Absolute difference",
        "Relative difference",
        "Status",
        "Actual/Forecast",
    ]
    conflict_rows: list[dict[str, str]] = []
    conflicts = _scope(snapshot.source_conflicts)
    if not conflicts.is_empty() and selection.source_id:
        conflicts = conflicts.filter(
            (pl.col("preferred_source_id") == selection.source_id)
            | (pl.col("conflicting_source_id") == selection.source_id)
        )
    if not conflicts.is_empty():
        for row in conflicts.head(100).iter_rows(named=True):
            code = str(row.get("indicator_code"))
            unit = data.indicator_unit(code)
            conflict_rows.append(
                {
                    "Indicator": data.indicator_label(code),
                    "Period": period_label(row),
                    "Basis": BASIS_LABELS.get(str(row.get("calendar_basis")), str(row.get("calendar_basis"))),
                    "Preferred source": data.source_label(str(row.get("preferred_source_id"))),
                    "Preferred value": format_value(row.get("preferred_value"), unit),
                    "Preferred vintage": format_date(row.get("preferred_vintage_date")),
                    "Conflicting source": data.source_label(str(row.get("conflicting_source_id"))),
                    "Conflicting value": format_value(row.get("conflicting_value"), unit),
                    "Conflicting vintage": format_date(row.get("conflicting_vintage_date")),
                    "Absolute difference": _plain(row.get("absolute_difference")),
                    "Relative difference": _plain(row.get("relative_difference")),
                    "Status": str(row.get("status") or MISSING_DISPLAY),
                    "Actual/Forecast": "Forecast" if row.get("is_forecast") else "Actual",
                }
            )

    return {
        "revisions": (_string_frame(rev_rows, rev_columns), rev_columns),
        "rebase_events": (_string_frame(rebase_rows, rebase_columns), rebase_columns),
        "source_conflicts": (_string_frame(conflict_rows, conflict_columns), conflict_columns),
    }


def render_quality_and_provenance(
    ctx: FilterContext,
    data: DashboardData,
    *,
    title: str = "Source, vintage & quality inspection",
) -> None:
    """Collapsible provenance, revisions, rebasing and conflicts view."""
    with st.expander(title, expanded=False):
        st.markdown("**Observations in the current view**")
        observations = provenance_table(ctx.macro, data)
        if observations.is_empty():
            render_empty("No observations are in view for the current filters.")
        else:
            st.caption(
                f"{observations.height} observation row(s). Each row keeps its explicit "
                "frequency, calendar basis, actual/forecast identity, source and vintage."
            )
            st.dataframe(observations, hide_index=True, width="stretch")

        tables = _quality_rows(ctx, data)
        labels = {
            "revisions": "Revisions (latest 100)",
            "rebase_events": "GDP rebasing / level-break events (latest 100)",
            "source_conflicts": "Source conflicts beyond tolerance (latest 100)",
        }
        for key, (table, _columns) in tables.items():
            st.markdown(f"**{labels[key]}**")
            if table.is_empty():
                st.caption("None for the current filters.")
            else:
                st.dataframe(table, hide_index=True, width="stretch")
