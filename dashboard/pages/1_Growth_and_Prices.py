"""Growth & Prices — read-only Streamlit page (spec A15.2)."""

from __future__ import annotations

import polars as pl
import streamlit as st

from egypt_macro.dashboard.analytics import distribution_values, rolling_statistics
from egypt_macro.dashboard.charts import (
    PALETTE,
    ChartSeries,
    bar_figure,
    build_line_figure,
    histogram_figure,
    rolling_figure,
)
from egypt_macro.dashboard.ui import (
    build_filter_context,
    configure_page,
    ensure_selectbox_option,
    indicator_chart_series,
    kpi_series_for,
    macro_series_for,
    render_chart,
    render_empty,
    render_page_header,
    render_page_indicator_slicer,
    render_page_year_slicer,
    render_quality_and_provenance,
    render_sidebar_filters,
    require_data,
)

PAGE_CODES = (
    "GDP_REAL_GROWTH",
    "CPI_INFLATION",
    "GDP_CURRENT_USD",
    "GDP_PER_CAPITA_USD",
    "CPI_INDEX",
    "CPI_END_PERIOD_INFLATION",
    "GDP_DEFLATOR",
)


def main() -> None:
    configure_page("Growth & Prices")
    data = require_data()
    selection = render_sidebar_filters(data)
    ctx = build_filter_context(
        data,
        selection,
        default_codes=PAGE_CODES,
    )

    slicer_left, slicer_right = st.columns([1, 2])
    with slicer_left:
        ctx = render_page_year_slicer(ctx, key="growth_prices")
    with slicer_right:
        selected_codes = render_page_indicator_slicer(
            ctx,
            data,
            PAGE_CODES,
            key="growth_prices",
            default_codes=PAGE_CODES,
        )
    selected = set(selected_codes)

    render_page_header(
        data,
        ctx,
        title="Growth & Prices",
        subtitle="Real GDP growth, inflation and their joint dynamics",
    )

    # Real GDP Growth
    st.subheader("Real GDP Growth")
    growth_frame = (
        kpi_series_for(ctx, "real_gdp_growth", "GDP_REAL_GROWTH")
        if "GDP_REAL_GROWTH" in selected
        else pl.DataFrame()
    )
    if growth_frame.is_empty():
        render_empty("No real GDP growth observations match the current filters.")
    else:
        render_chart(
            build_line_figure(
                [
                    ChartSeries(
                        frame=growth_frame,
                        name="Real GDP Growth (%)",
                        value_column="real_gdp_growth",
                        unit="percent",
                        color=PALETTE[0],
                    )
                ],
                y_title="Percent",
                height=320,
            ),
            key="growth_line_chart",
        )
        latest = growth_frame.sort(["period_end", "is_forecast"]).tail(1).row(0, named=True)
        st.caption(
            f"Latest: {latest.get('period_label')} · "
            f"{latest.get('real_gdp_growth'):.2f}%"
            f"{' (forecast)' if latest.get('is_forecast') else ''}"
        )

    # Inflation
    st.subheader("Inflation")
    inflation_frame = (
        kpi_series_for(ctx, "inflation", "CPI_INFLATION")
        if "CPI_INFLATION" in selected
        else pl.DataFrame()
    )
    if inflation_frame.is_empty():
        render_empty("No inflation observations match the current filters.")
    else:
        render_chart(
            build_line_figure(
                [
                    ChartSeries(
                        frame=inflation_frame,
                        name="Inflation (%)",
                        value_column="inflation",
                        unit="percent",
                        color=PALETTE[1],
                    )
                ],
                y_title="Percent",
                height=320,
            ),
            key="inflation_line_chart",
        )
        latest = inflation_frame.sort(["period_end", "is_forecast"]).tail(1).row(0, named=True)
        st.caption(
            f"Latest: {latest.get('period_label')} · "
            f"{latest.get('inflation'):.2f}%"
            f"{' (forecast)' if latest.get('is_forecast') else ''}"
        )

    # GDP vs Inflation
    st.subheader("GDP vs Inflation")
    if growth_frame.is_empty() and inflation_frame.is_empty():
        render_empty("No GDP growth or inflation observations match the current filters.")
    else:
        comparison: list[ChartSeries] = []
        if not growth_frame.is_empty():
            comparison.append(
                ChartSeries(
                    frame=growth_frame,
                    name="Real GDP Growth (%)",
                    value_column="real_gdp_growth",
                    unit="percent",
                    color=PALETTE[0],
                )
            )
        if not inflation_frame.is_empty():
            comparison.append(
                ChartSeries(
                    frame=inflation_frame,
                    name="Inflation (%)",
                    value_column="inflation",
                    unit="percent",
                    color=PALETTE[1],
                    secondary=True,
                )
            )
        render_chart(
            build_line_figure(
                comparison,
                y_title="Real GDP Growth (%)",
                secondary_y_title="Inflation (%)",
                height=360,
            ),
            key="growth_inflation_comparison_chart",
        )
        st.caption(
            "Both series share the selected frequency and calendar basis; they are never "
            "mixed across calendar and fiscal periods."
        )

    # Growth distribution / rolling statistics
    st.subheader("Growth distribution / rolling statistics")
    metric_choices: list[tuple[str, str, str]] = []
    if ctx.in_scope("GDP_REAL_GROWTH") and "GDP_REAL_GROWTH" in selected:
        metric_choices.append(("real_gdp_growth", "GDP_REAL_GROWTH", "Real GDP Growth"))
    if ctx.in_scope("CPI_INFLATION") and "CPI_INFLATION" in selected:
        metric_choices.append(("inflation", "CPI_INFLATION", "Inflation"))
    if not metric_choices:
        render_empty("No distribution series are in scope for the current indicator filter.")
    else:
        labels = [choice[2] for choice in metric_choices]
        ensure_selectbox_option("growth_stats_metric", labels)
        selector_left, selector_right = st.columns([3, 1])
        with selector_left:
            metric_label = st.selectbox(
                "Series for distribution and rolling statistics",
                options=labels,
                index=0,
                key="growth_stats_metric",
            )
        with selector_right:
            rolling_window = st.selectbox(
                "Rolling window",
                options=[3, 5],
                index=0,
                key="growth_rolling_window",
            )
        value_column, indicator_code, metric_name = next(
            choice for choice in metric_choices if choice[2] == metric_label
        )
        metric_frame = kpi_series_for(ctx, value_column, indicator_code)
        if metric_frame.is_empty():
            render_empty(f"No {metric_name} observations match the current filters.")
        else:
            values = distribution_values(metric_frame, value_column)
            stats = rolling_statistics(metric_frame, value_column, window=int(rolling_window))
            left, right = st.columns(2)
            with left:
                st.markdown(f"**{metric_name} distribution (observed periods)**")
                render_chart(
                    histogram_figure(
                        values,
                        x_title=f"{metric_name} (%)",
                        height=330,
                    ),
                    key="distribution_histogram_chart",
                )
            with right:
                st.markdown(
                    f"**{metric_name} rolling statistics (window = {int(rolling_window)}, full windows)**"
                )
                if stats.is_empty() or stats["rolling_mean"].drop_nulls().is_empty():
                    render_empty(
                        f"Need at least {int(rolling_window)} observed periods for rolling "
                        f"statistics; {metric_frame.height} available."
                    )
                else:
                    render_chart(
                        rolling_figure(
                            stats,
                            value_column,
                            window=int(rolling_window),
                            unit="percent",
                            y_title="Percent",
                            height=330,
                        ),
                        key="rolling_statistics_chart",
                    )
            st.caption(
                "Distribution uses observed values only. Rolling mean/std require a complete "
                "window and never fill partial windows."
            )

    # Additional growth / price chart types
    st.subheader("Real GDP Growth — annual bars")
    render_chart(
        bar_figure(
            growth_frame,
            "real_gdp_growth",
            name="Real GDP Growth (%)",
            unit="percent",
            y_title="Percent",
            color=PALETTE[0],
            color_by_sign=False,
            height=330,
        )
        if not growth_frame.is_empty()
        else bar_figure(
            pl.DataFrame({"value": [], "period_label": []}),
            "value",
            unit="percent",
            height=330,
        ),
        key="growth_annual_bar_chart",
    )
    st.caption(
        "Annual bars show the same filtered observations as the line chart; forecast bars "
        "are hatched and lighter, and missing periods are omitted (never zero)."
    )

    st.subheader("Price level indicators")
    price_series: list[ChartSeries] = []
    if "CPI_INDEX" in selected:
        series = indicator_chart_series(ctx, data, "CPI_INDEX", color=PALETTE[2])
        if series is not None:
            price_series.append(series)
    if "GDP_DEFLATOR" in selected:
        series = indicator_chart_series(ctx, data, "GDP_DEFLATOR", color=PALETTE[3])
        if series is not None:
            price_series.append(series)
    if price_series:
        render_chart(
            build_line_figure(
                price_series,
                y_title="Index (base years differ; see legend/hover)",
                height=330,
            ),
            key="price_level_chart",
        )
        st.caption(
            "CPI index and GDP deflator are index levels with different reference years; "
            "hover text shows each observation's metadata. They are not inflation rates."
        )
    else:
        render_empty(
            "No Consumer Price Index or GDP deflator observations match the current filters."
        )

    end_period_frame = (
        macro_series_for(ctx, "CPI_END_PERIOD_INFLATION")
        if "CPI_END_PERIOD_INFLATION" in selected
        else pl.DataFrame()
    )
    if not end_period_frame.is_empty():
        render_chart(
            bar_figure(
                end_period_frame,
                name="End-of-Period Consumer Price Inflation",
                unit="percent",
                y_title="Percent",
                color=PALETTE[4],
                color_by_sign=True,
                height=320,
            ),
            key="end_period_inflation_bar_chart",
        )
        st.caption(
            "End-of-period (December-to-December) inflation is a distinct price measure "
            "from annual-average CPI inflation and is labelled separately."
        )

    render_quality_and_provenance(ctx, data)


if __name__ == "__main__":
    main()
