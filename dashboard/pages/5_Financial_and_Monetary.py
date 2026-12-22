"""Financial & Monetary — monetary, credit, interest-rate and real-rate definitions page."""

from __future__ import annotations

import polars as pl
import streamlit as st

from egypt_macro.dashboard.charts import (
    PALETTE,
    ChartSeries,
    bar_figure,
    build_line_figure,
    indexed_figure,
    ranking_figure,
)
from egypt_macro.dashboard.data import DashboardData
from egypt_macro.dashboard.ui import (
    FilterContext,
    available_years,
    build_filter_context,
    configure_page,
    ensure_selectbox_option,
    indicator_chart_series,
    kpi_series_for,
    latest_indicator_frame,
    latest_kpi_for,
    macro_series_for,
    render_chart,
    render_empty,
    render_metric_row,
    render_page_header,
    render_page_indicator_slicer,
    render_page_year_slicer,
    render_quality_and_provenance,
    render_sidebar_filters,
    require_data,
)

FINANCIAL_PAGE_CODES = (
    "NOMINAL_INTEREST_RATE",
    "REAL_INTEREST_RATE",
    "LENDING_INTEREST_RATE",
    "DEPOSIT_INTEREST_RATE",
    "INTEREST_RATE_SPREAD",
    "REAL_LENDING_INTEREST_RATE",
    "MONEY_BROAD_GDP",
    "BROAD_MONEY_EGP",
    "DOMESTIC_CREDIT_PRIVATE_GDP",
    "BANK_CREDIT_PRIVATE_GDP",
    "PRIVATE_DEBT_GDP",
    "CPI_INFLATION",
)
FEATURED_CODES = FINANCIAL_PAGE_CODES
RATIO_CODES = (
    "MONEY_BROAD_GDP",
    "DOMESTIC_CREDIT_PRIVATE_GDP",
    "BANK_CREDIT_PRIVATE_GDP",
    "PRIVATE_DEBT_GDP",
)


def _kpi_chart_series(
    ctx: FilterContext,
    data: DashboardData,
    column: str,
    indicator_code: str,
    *,
    name: str,
    color: str,
    unit: str = "percent",
) -> ChartSeries | None:
    frame = kpi_series_for(ctx, column, indicator_code)
    if frame.is_empty() or column not in frame.columns:
        return None
    frame = frame.filter(pl.col(column).is_not_null())
    if frame.is_empty():
        return None
    return ChartSeries(
        frame=frame,
        name=name,
        value_column=column,
        unit=unit,
        color=color,
    )


def main() -> None:
    configure_page("Financial & Monetary")
    data = require_data()
    selection = render_sidebar_filters(data)
    financial_codes = tuple(
        sorted(
            code
            for code, indicator in data.indicators.indicators.items()
            if indicator.domain == "financial"
        )
    )
    page_codes = tuple(dict.fromkeys((*financial_codes, "CPI_INFLATION")))
    ctx = build_filter_context(data, selection, default_codes=page_codes)

    render_page_header(
        data,
        ctx,
        title="Financial & Monetary",
        subtitle=(
            "Interest rates, money and credit, and the two distinct real-interest-rate definitions"
        ),
    )

    slicer_left, slicer_right = st.columns([1, 2])
    with slicer_left:
        ctx = render_page_year_slicer(ctx, key="financial")
    with slicer_right:
        selected_codes = render_page_indicator_slicer(
            ctx,
            data,
            page_codes,
            key="financial",
            default_codes=FEATURED_CODES,
            help=(
                "Page-level slicer for financial indicators. The primary real rate and exact "
                "ex-post Fisher rate remain separately labelled regardless of selection."
            ),
        )
    selected = set(selected_codes)

    st.info(
        "**Real interest rate definitions (never merged):** "
        "the platform primary measure is "
        "`real_interest_rate = nominal_interest_rate - inflation` (percentage points). "
        "Separately labelled is the exact ex-post Fisher-style rate: "
        "`((1 + nominal/100) / (1 + inflation/100) - 1) * 100`. "
        "The World Bank real lending rate (GDP-deflator adjusted) is a third, distinct "
        "source series labelled separately."
    )

    nominal_metric = latest_kpi_for(
        ctx,
        "nominal_interest_rate",
        label="Nominal Interest Rate",
        unit="percent",
        indicator_code="NOMINAL_INTEREST_RATE",
    )
    inflation_metric = latest_kpi_for(
        ctx,
        "inflation",
        label="CPI Inflation",
        unit="percent",
        indicator_code="CPI_INFLATION",
    )
    primary_metric = latest_kpi_for(
        ctx,
        "real_interest_rate",
        label="Real Interest Rate (Nominal minus Inflation)",
        unit="percent",
        indicator_code="REAL_INTEREST_RATE",
    )
    exact_metric = latest_kpi_for(
        ctx,
        "exact_ex_post_real_rate",
        label="Exact Ex-Post Fisher Real Rate",
        unit="percent",
        indicator_code="REAL_INTEREST_RATE",
    )
    render_metric_row(
        [
            (nominal_metric, ctx.in_scope("NOMINAL_INTEREST_RATE")),
            (inflation_metric, ctx.in_scope("CPI_INFLATION")),
            (primary_metric, ctx.in_scope("REAL_INTEREST_RATE")),
            (exact_metric, ctx.in_scope("REAL_INTEREST_RATE")),
        ],
        data=data,
        notes=[
            None,
            None,
            "Broad definition: nominal minus inflation",
            "Exact ex-post Fisher formula; not the primary definition",
        ],
    )

    rates_tab, money_tab = st.tabs(["Interest Rates", "Money, Credit & Rankings"])

    with rates_tab:
        st.subheader("Nominal policy/market rates, inflation and lending/deposit rates")
        rates_series: list[ChartSeries] = []
        if "NOMINAL_INTEREST_RATE" in selected:
            nominal_series = _kpi_chart_series(
                ctx,
                data,
                "nominal_interest_rate",
                "NOMINAL_INTEREST_RATE",
                name="Nominal Interest Rate (%)",
                color=PALETTE[0],
            )
            if nominal_series is None:
                nominal_series = indicator_chart_series(
                    ctx, data, "NOMINAL_INTEREST_RATE", color=PALETTE[0]
                )
            if nominal_series is not None:
                rates_series.append(nominal_series)
        if "CPI_INFLATION" in selected:
            inflation_series = _kpi_chart_series(
                ctx,
                data,
                "inflation",
                "CPI_INFLATION",
                name="CPI Inflation (%)",
                color=PALETTE[1],
            )
            if inflation_series is None:
                inflation_series = indicator_chart_series(
                    ctx, data, "CPI_INFLATION", color=PALETTE[1]
                )
            if inflation_series is not None:
                rates_series.append(inflation_series)
        for code, color in (
            ("LENDING_INTEREST_RATE", PALETTE[2]),
            ("DEPOSIT_INTEREST_RATE", PALETTE[3]),
            ("REAL_LENDING_INTEREST_RATE", PALETTE[4]),
            ("INTEREST_RATE_SPREAD", PALETTE[5]),
        ):
            if code not in selected:
                continue
            series = indicator_chart_series(ctx, data, code, color=color)
            if series is not None:
                rates_series.append(series)
        if rates_series:
            render_chart(
                build_line_figure(
                    rates_series,
                    y_title="Percent",
                    height=360,
                ),
                key="financial_rates_chart",
            )
            st.caption(
                "Interest rates and inflation are annual percentages under the selected calendar "
                "basis; gaps are not bridged and forecasts are dashed."
            )
        else:
            render_empty(
                "No nominal, inflation or lending/deposit interest-rate observations match the "
                "current filters and page selection."
            )

        st.subheader("Primary real interest rate vs exact ex-post Fisher rate")
        real_series: list[ChartSeries] = []
        if "REAL_INTEREST_RATE" in selected:
            primary_series = _kpi_chart_series(
                ctx,
                data,
                "real_interest_rate",
                "REAL_INTEREST_RATE",
                name="Real Interest Rate (nominal - inflation)",
                color=PALETTE[2],
            )
            exact_series = _kpi_chart_series(
                ctx,
                data,
                "exact_ex_post_real_rate",
                "REAL_INTEREST_RATE",
                name="Exact Ex-Post Fisher Real Rate",
                color=PALETTE[3],
            )
            if primary_series is not None:
                real_series.append(primary_series)
            if exact_series is not None:
                real_series.append(exact_series)
        if real_series:
            render_chart(
                build_line_figure(
                    real_series,
                    y_title="Percent",
                    height=340,
                ),
                key="financial_real_rates_chart",
            )
            st.caption(
                "Primary real interest rate = nominal interest rate minus CPI inflation. "
                "Exact ex-post Fisher rate = ((1 + nominal/100) / (1 + inflation/100) - 1) * 100. "
                "The two series are distinct and are never merged into one definition."
            )
        else:
            render_empty(
                "No real-interest-rate observations match the current filters. The primary rate "
                "requires both nominal interest rate and CPI inflation observations."
            )

        spread_frame = (
            macro_series_for(ctx, "INTEREST_RATE_SPREAD")
            if "INTEREST_RATE_SPREAD" in selected
            else pl.DataFrame()
        )
        if not spread_frame.is_empty():
            render_chart(
                bar_figure(
                    spread_frame,
                    name="Interest Rate Spread",
                    unit="percent",
                    y_title="Percentage points",
                    color=PALETTE[4],
                    height=310,
                ),
                key="financial_spread_bar_chart",
            )
            st.caption(
                "Interest rate spread is the lending rate minus the deposit rate; forecast bars "
                "are hatched and missing periods are omitted."
            )

    with money_tab:
        st.subheader("Money, credit and private debt (% of GDP)")
        money_series: list[ChartSeries] = []
        for code, color in zip(RATIO_CODES, PALETTE, strict=False):
            if code not in selected:
                continue
            series = indicator_chart_series(ctx, data, code, color=color)
            if series is not None:
                money_series.append(series)
        if money_series:
            render_chart(
                build_line_figure(
                    money_series,
                    y_title="% of GDP",
                    height=340,
                ),
                key="financial_money_credit_chart",
            )
            st.caption(
                "Broad money and credit aggregates are scaled by GDP and share the selected "
                "calendar basis; they are never mixed with fiscal-year ratios."
            )
        elif any(code in selected for code in RATIO_CODES):
            render_empty("No money, credit or private-debt ratio observations match the current filters.")

        broad_money_frame = (
            macro_series_for(ctx, "BROAD_MONEY_EGP")
            if "BROAD_MONEY_EGP" in selected
            else pl.DataFrame()
        )
        if not broad_money_frame.is_empty():
            render_chart(
                bar_figure(
                    broad_money_frame,
                    name="Broad Money (Current EGP)",
                    unit="EGP",
                    y_title="EGP",
                    color=PALETTE[5],
                    height=320,
                ),
                key="financial_broad_money_bar_chart",
            )
            st.caption(
                "Broad money in current Egyptian pounds is a nominal stock; it is not comparable "
                "to ratios expressed as % of GDP."
            )

        st.subheader("Latest financial ratios — ranking")
        ratio_ranking_codes = [
            code for code in RATIO_CODES if code in selected and ctx.in_scope(code)
        ]
        ratio_latest = latest_indicator_frame(ctx, data, ratio_ranking_codes, unit="percent_gdp")
        if ratio_latest.is_empty():
            render_empty("No latest money/credit ratio observations are available to rank.")
        else:
            render_chart(
                ranking_figure(
                    ratio_latest,
                    name="Latest value",
                    unit="percent_gdp",
                    title="Latest money, credit and private-debt ratios (% of GDP)",
                    category_title="% of GDP",
                    top_n=10,
                    color=PALETTE[0],
                    label_column="label",
                    height=330,
                ),
                key="financial_ratio_ranking_chart",
            )

        st.subheader("Indexed money and credit comparison (base year = 100)")
        bounds = available_years(ctx)
        indexed_series: list[ChartSeries] = []
        for index, code in enumerate(RATIO_CODES):
            if code not in selected:
                continue
            series = indicator_chart_series(ctx, data, code, color=PALETTE[index % len(PALETTE)])
            if series is not None:
                indexed_series.append(series)
        if indexed_series and bounds is not None and bounds[0] < bounds[1]:
            base_year_options = list(range(bounds[0], bounds[1] + 1))
            ensure_selectbox_option("financial_index_base_year", base_year_options)
            base_year = st.selectbox(
                "Base year for indexed money/credit comparison",
                options=base_year_options,
                index=0,
                key="financial_index_base_year",
                help=(
                    "Each series is rebased to 100 at its own observed value in the base year; "
                    "series without an observed positive value in that year are omitted."
                ),
            )
            render_chart(
                indexed_figure(
                    indexed_series,
                    base_period=int(base_year),
                    title=f"Money and credit ratios indexed to {int(base_year)} = 100",
                    height=350,
                ),
                key="financial_indexed_chart",
            )
            st.caption(
                "Indexing rescales each ratio to 100 at one observed base year and never invents "
                "missing base values."
            )
        elif indexed_series:
            render_empty(
                "At least two years of data are required to draw an indexed comparison."
            )
        else:
            render_empty(
                "Select one or more money/credit ratio indicators to draw an indexed comparison."
            )

    render_quality_and_provenance(ctx, data)


if __name__ == "__main__":
    main()
