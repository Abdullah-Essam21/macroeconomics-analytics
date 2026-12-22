"""MPED Official Accounts — read-only explorer over gold.mped_series."""

from __future__ import annotations

from typing import Any

import polars as pl
import streamlit as st

from egypt_macro.dashboard.charts import (
    PALETTE,
    ChartSeries,
    build_line_figure,
    indexed_figure,
    ranking_figure,
    stacked_figure,
    waterfall_figure,
)
from egypt_macro.dashboard.data import DashboardData
from egypt_macro.dashboard.formatting import (
    FREQUENCY_LABELS,
    MODE_LABELS,
    unit_label,
)
from egypt_macro.dashboard.mped import (
    DATASET_LABELS,
    EXPENDITURE_STACK_COMPONENTS,
    EXPENDITURE_WATERFALL_COMPONENTS,
    PRICE_BASIS_LABELS,
    PRODUCTION_DATASETS,
    apply_mped_filters,
    coverage_summary,
    default_sectors,
    display_table,
    expenditure_waterfall_steps,
    latest_complete_period,
    latest_period_rows,
    latest_ranking_frame,
    ordered_unique,
    prepare_mped_frame,
    ranking_frame,
    unique_values,
)
from egypt_macro.dashboard.ui import (
    configure_page,
    render_chart,
    render_empty,
    require_data,
)

MODES: tuple[str, ...] = ("ACTUAL", "FORECAST", "BOTH")
_FREQUENCY_ORDER: tuple[str, ...] = ("ANNUAL", "QUARTERLY", "MONTHLY")
_PRICE_ORDER: tuple[str, ...] = ("current", "constant")


# ---------------------------------------------------------------------------
# Widget helpers
# ---------------------------------------------------------------------------


def _select(
    label: str,
    options: list[str],
    *,
    key: str,
    default: str | None = None,
    format_func: Any | None = None,
    help: str | None = None,
) -> str | None:
    if not options:
        return None
    if st.session_state.get(key) not in options:
        st.session_state[key] = default if default in options else options[0]
    kwargs: dict[str, Any] = {"options": options, "key": key, "help": help}
    if format_func is not None:
        kwargs["format_func"] = format_func
    return st.selectbox(label, **kwargs)


def _multiselect(
    label: str,
    options: list[str],
    *,
    key: str,
    defaults: list[str],
    help: str | None = None,
) -> list[str]:
    if not options:
        st.session_state[key] = []
        return []
    state = st.session_state
    if key not in state:
        state[key] = [option for option in defaults if option in options]
    else:
        current = state[key]
        if not isinstance(current, (list, tuple)):
            state[key] = [option for option in defaults if option in options]
        else:
            kept = [option for option in current if option in options]
            if list(current) and not kept:
                kept = [option for option in defaults if option in options]
            if kept != list(current):
                state[key] = kept
    selected = st.multiselect(label, options=options, key=key, help=help)
    return [str(option) for option in selected]


def _year_range(frame: pl.DataFrame, *, key: str) -> tuple[int, int] | None:
    if frame.is_empty() or "fiscal_year" not in frame.columns:
        return None
    years = sorted({int(year) for year in frame["fiscal_year"].drop_nulls().to_list()})
    if not years:
        return None
    low, high = years[0], years[-1]
    state = st.session_state
    if low >= high:
        state[key] = (low, high)
        st.caption(f"Fiscal year: FY{low} (only one fiscal year matches the current scope)")
        return low, high
    current = state.get(key)
    if not isinstance(current, (list, tuple)) or len(current) != 2:
        state[key] = (low, high)
    else:
        try:
            selected_low = max(low, min(high, int(current[0])))
            selected_high = max(low, min(high, int(current[1])))
        except (TypeError, ValueError):
            state[key] = (low, high)
        else:
            if selected_high < selected_low:
                selected_low, selected_high = selected_high, selected_low
            if (selected_low, selected_high) != (int(current[0]), int(current[1])):
                state[key] = (selected_low, selected_high)
    selected = st.slider(
        "Fiscal year range",
        min_value=low,
        max_value=high,
        step=1,
        key=key,
        help="Filter on MPED fiscal years (FY). Fiscal periods are never mixed with calendar years.",
    )
    return int(selected[0]), int(selected[1])


def _frequency_options(frame: pl.DataFrame) -> list[str]:
    return ordered_unique(unique_values(frame, "freq"), preferred=_FREQUENCY_ORDER)


def _price_options(frame: pl.DataFrame) -> list[str]:
    return ["ALL", *ordered_unique(unique_values(frame, "price_basis"), preferred=_PRICE_ORDER)]


def _mode_label(value: str) -> str:
    return MODE_LABELS.get(value, value)


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------


def _unit_of(frame: pl.DataFrame) -> str:
    if frame.is_empty() or "unit" not in frame.columns:
        return ""
    units = ordered_unique(unique_values(frame, "unit"))
    return units[0] if units else ""


def _chart_series(frame: pl.DataFrame, sectors: list[str]) -> list[ChartSeries]:
    series: list[ChartSeries] = []
    for index, sector in enumerate(sectors):
        subset = frame.filter(pl.col("sector") == sector).sort(
            ["period_end", "is_forecast"], nulls_last=True
        )
        if subset.is_empty():
            continue
        if subset.filter(pl.col("value").is_not_null()).is_empty():
            continue
        series.append(
            ChartSeries(
                frame=subset,
                name=sector,
                unit=_unit_of(subset),
                color=PALETTE[index % len(PALETTE)],
            )
        )
    return series


def _render_line(
    filtered: pl.DataFrame,
    sectors: list[str],
    *,
    key: str,
    title: str,
) -> None:
    series = _chart_series(filtered, sectors)
    if not series:
        render_empty(
            "No observed values for the selected MPED series match the current filters."
        )
        return
    render_chart(
        build_line_figure(
            series,
            title=title,
            y_title=unit_label(series[0].unit) or None,
            height=380,
        ),
        key=key,
    )


def _render_indexed(
    filtered: pl.DataFrame,
    sectors: list[str],
    *,
    key_prefix: str,
    title: str,
) -> None:
    if not sectors:
        render_empty("Select one or more MPED series to draw an indexed comparison.")
        return
    observed = filtered.filter(
        pl.col("sector").is_in(sectors) & pl.col("value").is_not_null()
    )
    if observed.is_empty():
        render_empty("No observed values are available for an indexed comparison.")
        return
    periods = observed.select("period_end", "period_label").unique().sort(
        ["period_end", "period_label"]
    )
    options = ordered_unique(periods["period_label"].to_list())
    if not options:
        render_empty("No observed periods are available for an indexed comparison.")
        return
    base = _select(
        "Index base period (base = 100)",
        options,
        key=f"{key_prefix}_index_base",
        default=options[0],
        help=(
            "Each selected series is rebased to 100 at its own observed value in the base "
            "period. Missing or non-positive base values are never interpolated."
        ),
    )
    if base is None:
        render_empty("No observed periods are available for an indexed comparison.")
        return
    series = _chart_series(filtered, sectors)
    figure = indexed_figure(
        series,
        base_period=str(base),
        title=f"{title} — indexed to {base} = 100",
        height=380,
    )
    if not figure.data:
        render_empty(f"No selected series has an observed value for base period {base}.")
        return
    render_chart(figure, key=f"{key_prefix}_indexed")


def _render_stacked(
    filtered: pl.DataFrame,
    sectors: list[str],
    *,
    key: str,
    title: str,
    allowed: tuple[str, ...] | None = None,
    excluded: tuple[str, ...] = (),
) -> None:
    stack_sectors: list[str] = []
    for sector in sectors:
        if sector in excluded:
            continue
        if allowed is not None and sector not in allowed:
            continue
        subset = filtered.filter(pl.col("sector") == sector)
        observed = subset.filter(pl.col("value").is_not_null())
        if observed.is_empty():
            continue
        if observed.filter(pl.col("value") < 0).height > 0:
            # Negative components cannot be stacked as positive shares.
            continue
        stack_sectors.append(sector)
    if len(stack_sectors) < 2:
        render_empty(
            "Select at least two non-negative, non-aggregate components to draw a "
            "complete-period stacked chart."
        )
        return
    series = _chart_series(filtered, stack_sectors)
    if len(series) < 2:
        render_empty(
            "Select at least two non-negative, non-aggregate components to draw a "
            "complete-period stacked chart."
        )
        return
    figure = stacked_figure(
        series,
        kind="bar",
        title=title,
        y_title=unit_label(series[0].unit) or None,
        height=400,
        require_complete=True,
    )
    if not figure.data:
        render_empty(
            "No complete period has all selected stacking components observed."
        )
        return
    render_chart(figure, key=key)


def _render_ranking(
    frame: pl.DataFrame,
    *,
    key: str,
    title: str,
    category_title: str,
    color: str = PALETTE[1],
    top_n: int = 20,
) -> None:
    if frame.is_empty():
        render_empty("No observed values are available to rank for the current filters.")
        return
    unit = _unit_of(frame)
    render_chart(
        ranking_figure(
            frame,
            name="Latest value",
            unit=unit,
            title=title,
            category_title=category_title,
            value_title=unit_label(unit) or None,
            top_n=top_n,
            color=color,
            label_column="label",
            height=400,
        ),
        key=key,
    )


def _render_provenance(filtered: pl.DataFrame, *, label: str) -> None:
    table, total = display_table(filtered)
    with st.expander(f"{label} — filtered observations & provenance", expanded=False):
        if table.is_empty():
            render_empty("No MPED observation rows match the selected filters.")
        else:
            st.caption(
                f"Showing {table.height} of {total} filtered row(s), ordered by dimension and "
                "period. Missing values render as — and are never zero or interpolated; "
                "monetary values are scaled to EGP using the explicit scale factor while the "
                "raw source unit is preserved."
            )
            st.dataframe(table, hide_index=True, width="stretch")


def _render_waterfall(
    scope: pl.DataFrame,
    *,
    key: str,
) -> None:
    period_rows = latest_complete_period(scope, EXPENDITURE_WATERFALL_COMPONENTS)
    steps = expenditure_waterfall_steps(period_rows)
    if not steps:
        render_empty(
            "No complete period with all expenditure components and GDP observed is "
            "available for the waterfall."
        )
        return
    period_label = next(iter(period_rows.values())).get("period_label", "")
    unit = steps[0].get("unit") or ""
    figure = waterfall_figure(
        steps,
        title=f"GDP expenditure bridge — {period_label}",
        y_title=unit_label(unit) or None,
        unit=unit,
        height=400,
    )
    if not figure.data:
        render_empty(
            "A waterfall requires observed values for every expenditure component and GDP."
        )
        return
    render_chart(figure, key=key)
    st.caption(
        "The bridge uses only the latest period where every component and GDP are observed. "
        "MPED reports imports as a positive magnitude, so the imports step is explicitly "
        "shown as subtracted. Forecast steps remain labelled."
    )


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------


def _expenditure_tab(mped: pl.DataFrame) -> None:
    st.subheader("Expenditure GDP")
    st.caption(
        "GDP by expenditure at market prices. Current and constant prices are separate "
        "series and are never combined."
    )
    base = mped.filter(pl.col("dataset") == "gross_domestic_expenditure")
    if base.is_empty():
        render_empty("No MPED expenditure GDP observations are available in the published snapshot.")
        return

    row1 = st.columns(3)
    with row1[0]:
        frequency = _select(
            "Frequency",
            _frequency_options(base),
            key="mped_exp_frequency",
            default="ANNUAL",
            format_func=lambda value: FREQUENCY_LABELS.get(value, value),
        )
    frequency_scope = base.filter(pl.col("freq") == frequency) if frequency else base
    with row1[1]:
        price_basis = _select(
            "Price basis",
            _price_options(frequency_scope),
            key="mped_exp_price_basis",
            default="current",
            format_func=lambda value: (
                "All price bases"
                if value == "ALL"
                else PRICE_BASIS_LABELS.get(value, value)
            ),
        )
    with row1[2]:
        mode = _select(
            "Actual / forecast",
            list(MODES),
            key="mped_exp_mode",
            default="ACTUAL",
            format_func=_mode_label,
        ) or "ACTUAL"

    price_scope = apply_mped_filters(
        frequency_scope,
        frequency=frequency,
        price_basis=price_basis,
    )
    if price_scope.is_empty():
        render_empty("No MPED expenditure observations match the selected frequency and price basis.")
        return
    row2 = st.columns([2, 1])
    with row2[0]:
        sector_options = unique_values(price_scope, "sector")
        sectors = _multiselect(
            "Sector / expenditure component",
            sector_options,
            key="mped_exp_sector",
            defaults=default_sectors("gross_domestic_expenditure", sector_options),
            help="Choose the expenditure components shown in charts and tables.",
        )
    with row2[1]:
        year_range = _year_range(price_scope, key="mped_exp_year_range")

    filtered = apply_mped_filters(
        price_scope,
        frequency=frequency,
        price_basis=price_basis,
        sectors=sectors,
        year_range=year_range,
        mode=mode,
    )
    scope = apply_mped_filters(
        price_scope,
        frequency=frequency,
        price_basis=price_basis,
        year_range=year_range,
        mode=mode,
    )
    unit = _unit_of(filtered) or _unit_of(scope)

    if filtered.is_empty():
        render_empty("No MPED expenditure observations match the selected filters.")
    else:
        _render_line(
            filtered,
            sectors,
            key="mped_exp_line_chart",
            title="Expenditure GDP — selected components",
        )
        _render_indexed(
            filtered,
            sectors,
            key_prefix="mped_exp",
            title="Expenditure GDP — selected components",
        )
        _render_stacked(
            filtered,
            sectors,
            key="mped_exp_stacked_chart",
            title=(
                "Expenditure components — complete-period stacked bars"
                + (f" ({unit})" if unit else "")
            ),
            allowed=EXPENDITURE_STACK_COMPONENTS,
        )
        _render_waterfall(scope, key="mped_exp_waterfall_chart")
        _render_provenance(filtered, label="Expenditure GDP")


def _production_tab(mped: pl.DataFrame) -> None:
    st.subheader("Production & Growth")
    st.caption(
        "Gross value added by activity at current prices and real GDP/sector growth. "
        "Each dataset keeps its own metric, price basis and frequency."
    )
    base = mped.filter(pl.col("dataset").is_in(list(PRODUCTION_DATASETS)))
    if base.is_empty():
        render_empty(
            "No MPED production or growth observations are available in the published snapshot."
        )
        return
    dataset_options = [dataset for dataset in PRODUCTION_DATASETS if dataset in set(unique_values(base, "dataset"))]
    row1 = st.columns(4)
    with row1[0]:
        dataset = _select(
            "Dataset",
            dataset_options,
            key="mped_prod_dataset",
            default=dataset_options[0],
            format_func=lambda value: DATASET_LABELS.get(value, value),
        )
    dataset_frame = base.filter(pl.col("dataset") == dataset) if dataset else base
    with row1[1]:
        frequency = _select(
            "Frequency",
            _frequency_options(dataset_frame),
            key="mped_prod_frequency",
            default="ANNUAL",
            format_func=lambda value: FREQUENCY_LABELS.get(value, value),
        )
    frequency_scope = (
        dataset_frame.filter(pl.col("freq") == frequency) if frequency else dataset_frame
    )
    with row1[2]:
        price_basis = _select(
            "Price basis",
            _price_options(frequency_scope),
            key="mped_prod_price_basis",
            default="ALL",
            format_func=lambda value: (
                "All price bases"
                if value == "ALL"
                else PRICE_BASIS_LABELS.get(value, value)
            ),
        )
    with row1[3]:
        mode = _select(
            "Actual / forecast",
            list(MODES),
            key="mped_prod_mode",
            default="ACTUAL",
            format_func=_mode_label,
        ) or "ACTUAL"

    price_scope = apply_mped_filters(
        frequency_scope,
        frequency=frequency,
        price_basis=price_basis,
    )
    if price_scope.is_empty() or dataset is None:
        render_empty("No MPED production observations match the selected frequency and price basis.")
        return
    row2 = st.columns([2, 1])
    with row2[0]:
        sector_options = unique_values(price_scope, "sector")
        sectors = _multiselect(
            "Sector / activity",
            sector_options,
            key="mped_prod_sector",
            defaults=default_sectors(dataset, sector_options),
            help="Choose the activities or series shown in charts and tables.",
        )
    with row2[1]:
        year_range = _year_range(price_scope, key="mped_prod_year_range")

    filtered = apply_mped_filters(
        price_scope,
        frequency=frequency,
        price_basis=price_basis,
        sectors=sectors,
        year_range=year_range,
        mode=mode,
    )
    if filtered.is_empty():
        render_empty("No MPED production observations match the selected filters.")
        return
    _render_line(
        filtered,
        sectors,
        key="mped_prod_line_chart",
        title=f"{DATASET_LABELS.get(dataset, dataset)} — selected series",
    )
    _render_indexed(
        filtered,
        sectors,
        key_prefix="mped_prod",
        title=DATASET_LABELS.get(dataset, dataset),
    )
    latest_rows = latest_period_rows(filtered)
    ranking = ranking_frame(latest_rows, label_column="sector")
    latest_label = latest_rows[0].get("period_label", "") if latest_rows else ""
    _render_ranking(
        ranking,
        key="mped_prod_ranking_chart",
        title=f"Latest period ({latest_label}) — selected sectors",
        category_title="Sector / activity",
        color=PALETTE[2],
    )
    _render_provenance(filtered, label="Production & Growth")


def _investment_tab(mped: pl.DataFrame) -> None:
    st.subheader("Public Investment")
    st.caption(
        "Public investment at current prices by economic activity. Values are scaled to EGP "
        "from the source unit; aggregates are shown alongside activities."
    )
    base = mped.filter(pl.col("dataset") == "investment")
    if base.is_empty():
        render_empty("No MPED public investment observations are available in the published snapshot.")
        return
    row1 = st.columns(3)
    with row1[0]:
        frequency = _select(
            "Frequency",
            _frequency_options(base),
            key="mped_inv_frequency",
            default="ANNUAL",
            format_func=lambda value: FREQUENCY_LABELS.get(value, value),
        )
    frequency_scope = base.filter(pl.col("freq") == frequency) if frequency else base
    with row1[1]:
        price_basis = _select(
            "Price basis",
            _price_options(frequency_scope),
            key="mped_inv_price_basis",
            default="ALL",
            format_func=lambda value: (
                "All price bases"
                if value == "ALL"
                else PRICE_BASIS_LABELS.get(value, value)
            ),
        )
    with row1[2]:
        mode = _select(
            "Actual / forecast",
            list(MODES),
            key="mped_inv_mode",
            default="ACTUAL",
            format_func=_mode_label,
        ) or "ACTUAL"
    price_scope = apply_mped_filters(
        frequency_scope,
        frequency=frequency,
        price_basis=price_basis,
    )
    if price_scope.is_empty():
        render_empty(
            "No MPED public investment observations match the selected frequency and price basis."
        )
        return
    row2 = st.columns([2, 1])
    with row2[0]:
        sector_options = unique_values(price_scope, "sector")
        sectors = _multiselect(
            "Sector / activity",
            sector_options,
            key="mped_inv_sector",
            defaults=default_sectors("investment", sector_options),
            help="Choose the investment activities shown in charts and tables.",
        )
    with row2[1]:
        year_range = _year_range(price_scope, key="mped_inv_year_range")

    filtered = apply_mped_filters(
        price_scope,
        frequency=frequency,
        price_basis=price_basis,
        sectors=sectors,
        year_range=year_range,
        mode=mode,
    )
    if filtered.is_empty():
        render_empty("No MPED public investment observations match the selected filters.")
        return
    _render_line(
        filtered,
        sectors,
        key="mped_inv_line_chart",
        title="Public investment — selected activities",
    )
    _render_indexed(
        filtered,
        sectors,
        key_prefix="mped_inv",
        title="Public investment — selected activities",
    )
    _render_stacked(
        filtered,
        sectors,
        key="mped_inv_stacked_chart",
        title="Public investment activities — complete-period stacked bars",
        excluded=("Total Public Investments",),
    )
    latest_rows = latest_period_rows(filtered)
    ranking = ranking_frame(latest_rows, label_column="sector")
    latest_label = latest_rows[0].get("period_label", "") if latest_rows else ""
    _render_ranking(
        ranking,
        key="mped_inv_ranking_chart",
        title=f"Latest period ({latest_label}) — selected activities",
        category_title="Sector / activity",
        color=PALETTE[3],
    )
    _render_provenance(filtered, label="Public Investment")


def _governorate_tab(mped: pl.DataFrame) -> None:
    st.subheader("Governorate GDP")
    st.caption(
        "Regional accounts by governorate and economic activity for MPED fiscal years. "
        "Governorate totals include the source's custom-fees aggregate column."
    )
    base = mped.filter(pl.col("dataset") == "governorate")
    if base.is_empty():
        render_empty("No MPED governorate GDP observations are available in the published snapshot.")
        return
    row1 = st.columns(4)
    with row1[0]:
        frequency = _select(
            "Frequency",
            _frequency_options(base),
            key="mped_gov_frequency",
            default="ANNUAL",
            format_func=lambda value: FREQUENCY_LABELS.get(value, value),
        )
    frequency_scope = base.filter(pl.col("freq") == frequency) if frequency else base
    with row1[1]:
        price_basis = _select(
            "Price basis",
            _price_options(frequency_scope),
            key="mped_gov_price_basis",
            default="ALL",
            format_func=lambda value: (
                "All price bases"
                if value == "ALL"
                else PRICE_BASIS_LABELS.get(value, value)
            ),
        )
    price_scope = apply_mped_filters(
        frequency_scope,
        frequency=frequency,
        price_basis=price_basis,
    )
    if price_scope.is_empty():
        render_empty(
            "No MPED governorate observations match the selected frequency and price basis."
        )
        return
    with row1[2]:
        governorate_options = unique_values(price_scope, "governorate")
        governorate = _select(
            "Governorate",
            governorate_options,
            key="mped_gov_governorate",
            default=(
                "Total Egypt"
                if "Total Egypt" in governorate_options
                else governorate_options[0]
            ),
        )
    with row1[3]:
        mode = _select(
            "Actual / forecast",
            list(MODES),
            key="mped_gov_mode",
            default="ACTUAL",
            format_func=_mode_label,
        ) or "ACTUAL"

    row2 = st.columns([2, 1])
    with row2[0]:
        sector_options = unique_values(price_scope, "sector")
        sectors = _multiselect(
            "Sector / activity",
            sector_options,
            key="mped_gov_sector",
            defaults=default_sectors("governorate", sector_options),
            help="Choose the governorate activities shown in charts and tables.",
        )
    with row2[1]:
        year_range = _year_range(price_scope, key="mped_gov_year_range")

    filtered = apply_mped_filters(
        price_scope,
        frequency=frequency,
        price_basis=price_basis,
        sectors=sectors,
        governorate=governorate,
        year_range=year_range,
        mode=mode,
    )
    if filtered.is_empty():
        render_empty("No MPED governorate observations match the selected filters.")
        return
    _render_line(
        filtered,
        sectors,
        key="mped_gov_line_chart",
        title=f"Governorate GDP — {governorate or 'selected governorate'}",
    )
    _render_indexed(
        filtered,
        sectors,
        key_prefix="mped_gov",
        title=f"Governorate GDP — {governorate or 'selected governorate'}",
    )
    if sectors:
        ranking_sector = sectors[0]
        scope = apply_mped_filters(
            price_scope,
            frequency=frequency,
            price_basis=price_basis,
            sectors=[ranking_sector],
            year_range=year_range,
            mode=mode,
        )
        ranking = latest_ranking_frame(scope, group_column="governorate")
        if not ranking.is_empty():
            without_total = ranking.filter(pl.col("label") != "Total Egypt")
            if not without_total.is_empty():
                ranking = without_total
        latest_label = str(ranking["period_label"][0]) if ranking.height else ""
        _render_ranking(
            ranking,
            key="mped_gov_ranking_chart",
            title=f"Latest governorate GDP ({latest_label}) — {ranking_sector}",
            category_title="Governorate",
            color=PALETTE[4],
            top_n=15,
        )
    _render_provenance(filtered, label="Governorate GDP")


# ---------------------------------------------------------------------------
# Header and coverage
# ---------------------------------------------------------------------------


def _render_header(data: DashboardData) -> None:
    st.title("MPED Official Accounts")
    st.caption(
        "Official Ministry of Planning and Economic Development national accounts, public "
        "investment and governorate GDP, loaded read-only from the published snapshot."
    )
    manifest = data.manifest
    st.caption(
        f"Snapshot `{manifest.get('run_id', '—')}` · published {manifest.get('published_at', '—')} · "
        f"git `{manifest.get('git_commit', '—')}` · schema v{manifest.get('schema_version', '—')}"
    )
    st.caption(
        "MPED labels YYYY/YYYY map to the Egyptian fiscal year FY(first year) "
        "(2026/2025 = FY2026: 2025-07-01 to 2026-06-30); quarters are fiscal quarters Q1-Q4. "
        "Fiscal and calendar periods are never mixed. Missing source cells render as — and are "
        "never interpolated or treated as zero. Forecast flags are derived explicitly from "
        "period_end > vintage_date and forecasts are styled distinctly."
    )


def _render_source_section(mped: pl.DataFrame, data: DashboardData) -> None:
    source = data.sources.sources.get("mped")
    attribution = (
        source.attribution
        if source is not None and source.attribution
        else data.source_label("mped")
    )
    with st.expander("MPED source, coverage & vintage summary", expanded=False):
        st.caption(
            f"Source: {attribution}. Series are parsed from the MPED analytics reports; each "
            "observed and missing cell keeps its indicator label, source column, source period, "
            "vintage date and snapshot hash. Exact duplicate series/period rows are resolved to "
            "the latest vintage only."
        )
        coverage = coverage_summary(mped)
        if coverage.is_empty():
            render_empty("No MPED coverage rows are available in the published snapshot.")
        else:
            st.caption(
                f"{coverage.height} dataset/frequency/price-basis coverage group(s). "
                "Counts include explicit missing cells (—) and are not filled or zeroed."
            )
            st.dataframe(coverage, hide_index=True, width="stretch")
        st.caption(
            "Monetary values are scaled to EGP with the explicit scale factor "
            "(Billion EGP → 1e9, Million EGP → 1e6, One thousand EGP → 1e3); the raw source "
            "unit is preserved. Percentages use scale 1.0."
        )


def main() -> None:
    configure_page("MPED Official Accounts")
    data = require_data()
    _render_header(data)
    mped = prepare_mped_frame(data.snapshot.mped_series)
    if mped.is_empty():
        render_empty(
            "No MPED official accounts are available in the published snapshot. "
            "Ingest and publish the MPED source to populate this explorer."
        )
        _render_source_section(mped, data)
        return
    tabs = st.tabs(["Expenditure GDP", "Production & Growth", "Public Investment", "Governorate GDP"])
    with tabs[0]:
        _expenditure_tab(mped)
    with tabs[1]:
        _production_tab(mped)
    with tabs[2]:
        _investment_tab(mped)
    with tabs[3]:
        _governorate_tab(mped)
    _render_source_section(mped, data)


if __name__ == "__main__":
    main()
