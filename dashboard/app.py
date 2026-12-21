"""Egypt Macro Overview — read-only Streamlit landing page (spec §5.2)."""

from __future__ import annotations

import streamlit as st

from egypt_macro.dashboard.charts import PALETTE, ChartSeries, build_line_figure
from egypt_macro.dashboard.ui import (
    build_filter_context,
    configure_page,
    kpi_series_for,
    latest_kpi_for,
    render_chart,
    render_coverage_badges,
    render_empty,
    render_metric_row,
    render_page_header,
    render_quality_and_provenance,
    render_sidebar_filters,
    require_data,
)


def main() -> None:
    configure_page("Overview")
    data = require_data()
    selection = render_sidebar_filters(data)
    ctx = build_filter_context(
        data,
        selection,
        default_codes=(
            "GDP_REAL_GROWTH",
            "CPI_INFLATION",
            "UNEMPLOYMENT_RATE",
            "EXCHANGE_RATE_EGP_USD",
            "REAL_INTEREST_RATE",
        ),
    )

    render_page_header(
        data,
        ctx,
        title="Egypt Macro Overview",
        subtitle="Core macroeconomic dashboard · read-only published DuckDB snapshot",
    )

    gdp_growth = latest_kpi_for(
        ctx,
        "real_gdp_growth",
        label="GDP Growth",
        unit="percent",
        indicator_code="GDP_REAL_GROWTH",
    )
    inflation = latest_kpi_for(
        ctx,
        "inflation",
        label="Inflation",
        unit="percent",
        indicator_code="CPI_INFLATION",
    )
    unemployment = latest_kpi_for(
        ctx,
        "unemployment_rate",
        label="Unemployment",
        unit="percent",
        indicator_code="UNEMPLOYMENT_RATE",
    )
    exchange_rate = latest_kpi_for(
        ctx,
        "exchange_rate_egp_usd",
        label="Exchange Rate",
        unit="EGP_per_USD",
        indicator_code="EXCHANGE_RATE_EGP_USD",
    )
    render_metric_row(
        [
            (gdp_growth, ctx.in_scope("GDP_REAL_GROWTH")),
            (inflation, ctx.in_scope("CPI_INFLATION")),
            (unemployment, ctx.in_scope("UNEMPLOYMENT_RATE")),
            (exchange_rate, ctx.in_scope("EXCHANGE_RATE_EGP_USD")),
        ],
        data=data,
    )

    st.subheader("GDP Growth & Inflation Trend")
    trend_series: list[ChartSeries] = []
    if ctx.in_scope("GDP_REAL_GROWTH"):
        growth_frame = kpi_series_for(ctx, "real_gdp_growth", "GDP_REAL_GROWTH")
        if not growth_frame.is_empty():
            trend_series.append(
                ChartSeries(
                    frame=growth_frame,
                    name="Real GDP Growth (%)",
                    value_column="real_gdp_growth",
                    unit="percent",
                    color=PALETTE[0],
                )
            )
    if ctx.in_scope("CPI_INFLATION"):
        inflation_frame = kpi_series_for(ctx, "inflation", "CPI_INFLATION")
        if not inflation_frame.is_empty():
            trend_series.append(
                ChartSeries(
                    frame=inflation_frame,
                    name="Inflation (%)",
                    value_column="inflation",
                    unit="percent",
                    color=PALETTE[1],
                )
            )
    if trend_series:
        render_chart(
            build_line_figure(
                trend_series,
                y_title="Percent",
                height=360,
            ),
            key="overview_trend_chart",
        )
        st.caption(
            "Actuals are solid; forecasts are dashed. Gaps are left unconnected, "
            "never interpolated."
        )
    else:
        render_empty("No GDP growth or inflation observations match the current filters.")

    st.subheader("Inflation | FX | Real Interest Rate")
    macro_series: list[ChartSeries] = []
    if ctx.in_scope("CPI_INFLATION"):
        frame = kpi_series_for(ctx, "inflation", "CPI_INFLATION")
        if not frame.is_empty():
            macro_series.append(
                ChartSeries(
                    frame=frame,
                    name="Inflation (%)",
                    value_column="inflation",
                    unit="percent",
                    color=PALETTE[1],
                )
            )
    if ctx.in_scope("REAL_INTEREST_RATE"):
        frame = kpi_series_for(ctx, "real_interest_rate", "REAL_INTEREST_RATE")
        if not frame.is_empty():
            macro_series.append(
                ChartSeries(
                    frame=frame,
                    name="Real Interest Rate (nominal - inflation)",
                    value_column="real_interest_rate",
                    unit="percent",
                    color=PALETTE[2],
                )
            )
    if ctx.in_scope("EXCHANGE_RATE_EGP_USD"):
        frame = kpi_series_for(ctx, "exchange_rate_egp_usd", "EXCHANGE_RATE_EGP_USD")
        if not frame.is_empty():
            macro_series.append(
                ChartSeries(
                    frame=frame,
                    name="Exchange Rate (EGP per USD)",
                    value_column="exchange_rate_egp_usd",
                    unit="EGP_per_USD",
                    color=PALETTE[3],
                    secondary=True,
                )
            )
    if macro_series:
        render_chart(
            build_line_figure(
                macro_series,
                y_title="Percent",
                secondary_y_title="EGP per USD",
                height=380,
            ),
            key="overview_macro_chart",
        )
    else:
        render_empty(
            "No inflation, exchange-rate or real-interest-rate observations match the current filters."
        )

    primary_real_rate = latest_kpi_for(
        ctx,
        "real_interest_rate",
        label="Real Interest Rate (nominal - inflation)",
        unit="percent",
        indicator_code="REAL_INTEREST_RATE",
    )
    exact_real_rate = latest_kpi_for(
        ctx,
        "exact_ex_post_real_rate",
        label="Exact Ex-Post Fisher Real Rate",
        unit="percent",
        indicator_code="REAL_INTEREST_RATE",
    )
    st.caption(
        "**Real interest rate definitions** - primary: "
        "`real_interest_rate = nominal_interest_rate - inflation` "
        f"(latest: {primary_real_rate.formatted}). "
        "Separately labelled exact ex-post Fisher-style rate: "
        "`((1 + nominal/100) / (1 + inflation/100) - 1) * 100` "
        f"(latest: {exact_real_rate.formatted}). The two measures are distinct and never merged."
    )

    render_coverage_badges(ctx, data)
    render_quality_and_provenance(ctx, data)


if __name__ == "__main__":
    main()
