"""Prices & Inflation — read-only Streamlit page."""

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
    latest_macro_for,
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

PAGE_CODES = (
    "CPI_INFLATION",
    "CPI_INDEX",
    "CPI_END_PERIOD_INFLATION",
)


def main() -> None:
    configure_page("Prices & Inflation")
    data = require_data()
    selection = render_sidebar_filters(data)
    ctx = build_filter_context(
        data,
        selection,
        default_codes=PAGE_CODES,
    )

    render_page_header(
        data,
        ctx,
        title="Prices & Inflation",
        subtitle=(
            "Consumer price inflation, price level and end-of-period inflation from "
            "the Consumer Price Index"
        ),
    )

    slicer_left, slicer_right = st.columns([1, 2])
    with slicer_left:
        ctx = render_page_year_slicer(ctx, key="prices")
    with slicer_right:
        selected_codes = render_page_indicator_slicer(
            ctx,
            data,
            PAGE_CODES,
            key="prices",
            default_codes=PAGE_CODES,
            help=(
                "Page-level slicer for Consumer Price Index indicators. Quantities, "
                "basis and provenance are unchanged."
            ),
        )
    selected = set(selected_codes)

    inflation_metric = latest_macro_for(ctx, data, "CPI_INFLATION")
    price_index_metric = latest_macro_for(ctx, data, "CPI_INDEX")
    end_period_metric = latest_macro_for(ctx, data, "CPI_END_PERIOD_INFLATION")
    render_metric_row(
        [
            (inflation_metric, ctx.in_scope("CPI_INFLATION")),
            (price_index_metric, ctx.in_scope("CPI_INDEX")),
            (end_period_metric, ctx.in_scope("CPI_END_PERIOD_INFLATION")),
        ],
        data=data,
    )

    history_tab, level_tab, distribution_tab = st.tabs(
        ["Inflation History", "Price Level", "Distribution & Rolling"]
    )

    with history_tab:
        st.subheader("Consumer Price Inflation")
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
            render_chart(
                bar_figure(
                    inflation_frame,
                    "inflation",
                    name="Inflation (%)",
                    unit="percent",
                    y_title="Percent",
                    color=PALETTE[1],
                    color_by_sign=True,
                    height=330,
                ),
                key="inflation_annual_bar_chart",
            )
            st.caption(
                "Annual bars show the same filtered observations as the line chart; forecast bars "
                "are hatched and lighter, and missing periods are omitted (never zero)."
            )

        st.subheader("End-of-period inflation")
        end_period_frame = (
            macro_series_for(ctx, "CPI_END_PERIOD_INFLATION")
            if "CPI_END_PERIOD_INFLATION" in selected
            else pl.DataFrame()
        )
        if end_period_frame.is_empty():
            render_empty(
                "No end-of-period inflation observations match the current filters."
            )
        else:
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

    with level_tab:
        st.subheader("Price level index")
        price_series: list[ChartSeries] = []
        if "CPI_INDEX" in selected:
            series = indicator_chart_series(ctx, data, "CPI_INDEX", color=PALETTE[2])
            if series is not None:
                price_series.append(series)
        if price_series:
            render_chart(
                build_line_figure(
                    price_series,
                    y_title="Index (base year in legend/hover)",
                    height=330,
                ),
                key="price_level_chart",
            )
            st.caption(
                "The Consumer Price Index is an index level with its own reference year; "
                "hover text shows each observation's metadata. It is not an inflation rate."
            )
        else:
            render_empty(
                "No Consumer Price Index observations match the current filters."
            )

    with distribution_tab:
        st.subheader("Inflation distribution / rolling statistics")
        metric_choices: list[tuple[str, str, str]] = []
        if ctx.in_scope("CPI_INFLATION") and "CPI_INFLATION" in selected:
            metric_choices.append(
                ("inflation", "CPI_INFLATION", "Consumer Price Inflation")
            )
        if (
            ctx.in_scope("CPI_END_PERIOD_INFLATION")
            and "CPI_END_PERIOD_INFLATION" in selected
        ):
            metric_choices.append(
                (
                    "value",
                    "CPI_END_PERIOD_INFLATION",
                    "End-of-Period Consumer Price Inflation",
                )
            )
        if not metric_choices:
            render_empty("No CPI inflation series are in scope for the current indicator filter.")
        else:
            labels = [choice[2] for choice in metric_choices]
            ensure_selectbox_option("prices_stats_metric", labels)
            selector_left, selector_right = st.columns([3, 1])
            with selector_left:
                metric_label = st.selectbox(
                    "Series for distribution and rolling statistics",
                    options=labels,
                    index=0,
                    key="prices_stats_metric",
                )
            with selector_right:
                rolling_window = st.selectbox(
                    "Rolling window",
                    options=[3, 5],
                    index=0,
                    key="prices_rolling_window",
                )
            value_column, indicator_code, metric_name = next(
                choice for choice in metric_choices if choice[2] == metric_label
            )
            if indicator_code == "CPI_INFLATION":
                metric_frame = kpi_series_for(ctx, value_column, indicator_code)
            else:
                metric_frame = macro_series_for(ctx, indicator_code)
            metric_frame = metric_frame.filter(pl.col(value_column).is_not_null())
            if metric_frame.is_empty():
                render_empty(f"No {metric_name} observations match the current filters.")
            else:
                values = distribution_values(metric_frame, value_column)
                stats = rolling_statistics(
                    metric_frame, value_column, window=int(rolling_window)
                )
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

    render_quality_and_provenance(ctx, data)


if __name__ == "__main__":
    main()
