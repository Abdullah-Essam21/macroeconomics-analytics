"""Growth & Prices — read-only Streamlit page (spec §5.2)."""

from __future__ import annotations

import streamlit as st

from egypt_macro.dashboard.analytics import distribution_values, rolling_statistics
from egypt_macro.dashboard.charts import (
    PALETTE,
    ChartSeries,
    build_line_figure,
    histogram_figure,
    rolling_figure,
)
from egypt_macro.dashboard.ui import (
    build_filter_context,
    configure_page,
    kpi_series_for,
    render_chart,
    render_empty,
    render_page_header,
    render_quality_and_provenance,
    render_sidebar_filters,
    require_data,
)


def main() -> None:
    configure_page("Growth & Prices")
    data = require_data()
    selection = render_sidebar_filters(data)
    ctx = build_filter_context(
        data,
        selection,
        default_codes=(
            "GDP_REAL_GROWTH",
            "CPI_INFLATION",
            "GDP_CURRENT_USD",
            "GDP_PER_CAPITA_USD",
        ),
    )

    render_page_header(
        data,
        ctx,
        title="Growth & Prices",
        subtitle="Real GDP growth, inflation and their joint dynamics",
    )

    # Real GDP Growth
    st.subheader("Real GDP Growth")
    growth_frame = kpi_series_for(ctx, "real_gdp_growth", "GDP_REAL_GROWTH")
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
    inflation_frame = kpi_series_for(ctx, "inflation", "CPI_INFLATION")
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
    if ctx.in_scope("GDP_REAL_GROWTH"):
        metric_choices.append(("real_gdp_growth", "GDP_REAL_GROWTH", "Real GDP Growth"))
    if ctx.in_scope("CPI_INFLATION"):
        metric_choices.append(("inflation", "CPI_INFLATION", "Inflation"))
    if not metric_choices:
        render_empty("No distribution series are in scope for the current indicator filter.")
    else:
        labels = [choice[2] for choice in metric_choices]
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

    render_quality_and_provenance(ctx, data)


if __name__ == "__main__":
    main()
