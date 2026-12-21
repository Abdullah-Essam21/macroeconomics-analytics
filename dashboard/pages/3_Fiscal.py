"""Fiscal — read-only Streamlit page (spec §5.2)."""

from __future__ import annotations

import streamlit as st

from egypt_macro.dashboard.charts import PALETTE, ChartSeries, build_line_figure
from egypt_macro.dashboard.ui import (
    build_filter_context,
    configure_page,
    latest_macro_for,
    macro_series_for,
    render_chart,
    render_empty,
    render_metric_row,
    render_page_header,
    render_quality_and_provenance,
    render_sidebar_filters,
    require_data,
)


def main() -> None:
    configure_page("Fiscal")
    data = require_data()
    selection = render_sidebar_filters(data)
    ctx = build_filter_context(
        data,
        selection,
        default_codes=(
            "GOV_REVENUE_GDP",
            "GOV_EXPENDITURE_GDP",
            "GOV_BALANCE_GDP",
            "PUBLIC_DEBT_GDP",
        ),
    )

    render_page_header(
        data,
        ctx,
        title="Fiscal",
        subtitle="Government revenue, expenditure, fiscal balance and public debt (% of GDP)",
    )

    st.info(
        "**Fiscal balance sign convention:** fiscal balance = government revenue - government "
        "expenditure, expressed as % of GDP. Negative values indicate a fiscal deficit."
    )

    revenue = latest_macro_for(ctx, data, "GOV_REVENUE_GDP")
    expenditure = latest_macro_for(ctx, data, "GOV_EXPENDITURE_GDP")
    balance = latest_macro_for(ctx, data, "GOV_BALANCE_GDP")
    debt = latest_macro_for(ctx, data, "PUBLIC_DEBT_GDP")
    render_metric_row(
        [
            (revenue, ctx.in_scope("GOV_REVENUE_GDP")),
            (expenditure, ctx.in_scope("GOV_EXPENDITURE_GDP")),
            (balance, ctx.in_scope("GOV_BALANCE_GDP")),
            (debt, ctx.in_scope("PUBLIC_DEBT_GDP")),
        ],
        data=data,
    )

    st.subheader("Fiscal Balance (% GDP)")
    balance_frame = macro_series_for(ctx, "GOV_BALANCE_GDP")
    if balance_frame.is_empty():
        render_empty("No fiscal balance observations match the current filters.")
    else:
        render_chart(
            build_line_figure(
                [
                    ChartSeries(
                        frame=balance_frame,
                        name="Fiscal Balance (% of GDP)",
                        value_column="value",
                        unit="percent_gdp",
                        color=PALETTE[2],
                    )
                ],
                y_title="% of GDP",
                height=330,
            ),
            key="fiscal_balance_chart",
        )
        st.caption("Negative values are deficits under the documented sign convention.")

    st.subheader("Public Debt (% GDP)")
    debt_frame = macro_series_for(ctx, "PUBLIC_DEBT_GDP")
    if debt_frame.is_empty():
        render_empty("No public debt observations match the current filters.")
    else:
        render_chart(
            build_line_figure(
                [
                    ChartSeries(
                        frame=debt_frame,
                        name="Public Debt (% of GDP)",
                        value_column="value",
                        unit="percent_gdp",
                        color=PALETTE[4],
                    )
                ],
                y_title="% of GDP",
                height=330,
            ),
            key="fiscal_debt_chart",
        )

    st.subheader("Revenue / expenditure relationship")
    revenue_frame = macro_series_for(ctx, "GOV_REVENUE_GDP")
    expenditure_frame = macro_series_for(ctx, "GOV_EXPENDITURE_GDP")
    fiscal_series: list[ChartSeries] = []
    if not revenue_frame.is_empty():
        fiscal_series.append(
            ChartSeries(
                frame=revenue_frame,
                name="Revenue (% of GDP)",
                value_column="value",
                unit="percent_gdp",
                color=PALETTE[0],
            )
        )
    if not expenditure_frame.is_empty():
        fiscal_series.append(
            ChartSeries(
                frame=expenditure_frame,
                name="Expenditure (% of GDP)",
                value_column="value",
                unit="percent_gdp",
                color=PALETTE[1],
            )
        )
    if fiscal_series:
        render_chart(
            build_line_figure(
                fiscal_series,
                y_title="% of GDP",
                height=340,
            ),
            key="fiscal_revenue_expenditure_chart",
        )
        st.caption(
            "Revenue and expenditure are shown on their exact shared period identity; "
            "revenue minus expenditure equals the fiscal balance in % of GDP."
        )
    else:
        render_empty("No revenue or expenditure observations match the current filters.")

    render_quality_and_provenance(ctx, data)


if __name__ == "__main__":
    main()
