"""Fiscal & Public Debt — read-only Streamlit page."""

from __future__ import annotations

import polars as pl
import streamlit as st

from egypt_macro.dashboard.analytics import align_series_by_period
from egypt_macro.dashboard.charts import (
    PALETTE,
    ChartSeries,
    bar_figure,
    build_line_figure,
    ranking_figure,
    waterfall_figure,
)
from egypt_macro.dashboard.ui import (
    build_filter_context,
    configure_page,
    indicator_chart_series,
    latest_indicator_frame,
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
    "GOV_BALANCE_GDP",
    "GOV_CYCLICALLY_ADJUSTED_BALANCE_GDP",
    "GOV_CYCLICALLY_ADJUSTED_PRIMARY_BALANCE_GDP",
    "GOV_EXPENDITURE_GDP",
    "GOV_NET_DEBT_GDP",
    "GOV_PRIMARY_BALANCE_GDP",
    "GOV_REVENUE_GDP",
    "PUBLIC_DEBT_GDP",
)
FEATURED_CODES = (
    "GOV_REVENUE_GDP",
    "GOV_EXPENDITURE_GDP",
    "GOV_BALANCE_GDP",
    "PUBLIC_DEBT_GDP",
)
ADDITIONAL_BALANCE_CODES = (
    "GOV_PRIMARY_BALANCE_GDP",
    "GOV_CYCLICALLY_ADJUSTED_BALANCE_GDP",
    "GOV_CYCLICALLY_ADJUSTED_PRIMARY_BALANCE_GDP",
    "GOV_NET_DEBT_GDP",
)


def _waterfall_steps(
    revenue_frame: pl.DataFrame,
    expenditure_frame: pl.DataFrame,
    balance_frame: pl.DataFrame,
) -> list[dict[str, object]]:
    if revenue_frame.is_empty() or expenditure_frame.is_empty() or balance_frame.is_empty():
        return []
    aligned = align_series_by_period(
        {
            "revenue": revenue_frame,
            "expenditure": expenditure_frame,
            "balance": balance_frame,
        },
        value_column="value",
    )
    if aligned.is_empty():
        return []
    complete = aligned.filter(
        pl.col("revenue").is_not_null()
        & pl.col("expenditure").is_not_null()
        & pl.col("balance").is_not_null()
    )
    if complete.is_empty():
        return []
    complete = complete.sort(["period_end", "is_forecast"])
    row = complete.tail(1).row(0, named=True)
    label = str(row.get("period_label") or "")
    forecast = bool(row.get("is_forecast"))
    return [
        {
            "label": f"Revenue ({label})",
            "value": float(row["revenue"]),
            "measure": "absolute",
            "is_forecast": forecast,
            "unit": "percent_gdp",
        },
        {
            "label": "Expenditure",
            "value": -float(row["expenditure"]),
            "measure": "relative",
            "is_forecast": forecast,
            "unit": "percent_gdp",
        },
        {
            "label": "Fiscal balance",
            "value": float(row["balance"]),
            "measure": "total",
            "is_forecast": forecast,
            "unit": "percent_gdp",
        },
    ]


def main() -> None:
    configure_page("Fiscal & Public Debt")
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
        title="Fiscal & Public Debt",
        subtitle="Government revenue, expenditure, fiscal balance and public debt (% of GDP)",
    )

    slicer_left, slicer_right = st.columns([1, 2])
    with slicer_left:
        ctx = render_page_year_slicer(ctx, key="fiscal")
    with slicer_right:
        selected_codes = render_page_indicator_slicer(
            ctx,
            data,
            PAGE_CODES,
            key="fiscal",
            default_codes=FEATURED_CODES,
        )
    selected = set(selected_codes)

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

    headline_tab, additional_tab = st.tabs(
        ["Headline Fiscal Balance & Debt", "Additional Balances & Ranking"]
    )

    with headline_tab:
        st.subheader("Fiscal Balance (% GDP)")
        balance_frame = (
            macro_series_for(ctx, "GOV_BALANCE_GDP")
            if "GOV_BALANCE_GDP" in selected
            else pl.DataFrame()
        )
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
        debt_frame = (
            macro_series_for(ctx, "PUBLIC_DEBT_GDP")
            if "PUBLIC_DEBT_GDP" in selected
            else pl.DataFrame()
        )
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
        revenue_frame = (
            macro_series_for(ctx, "GOV_REVENUE_GDP")
            if "GOV_REVENUE_GDP" in selected
            else pl.DataFrame()
        )
        expenditure_frame = (
            macro_series_for(ctx, "GOV_EXPENDITURE_GDP")
            if "GOV_EXPENDITURE_GDP" in selected
            else pl.DataFrame()
        )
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

        st.subheader("Fiscal balance — annual bars")
        render_chart(
            bar_figure(
                balance_frame,
                name="Fiscal Balance (% of GDP)",
                unit="percent_gdp",
                y_title="% of GDP",
                color=PALETTE[2],
                color_by_sign=True,
                height=330,
            )
            if not balance_frame.is_empty()
            else bar_figure(
                pl.DataFrame({"value": [], "period_label": []}),
                "value",
                unit="percent_gdp",
                height=330,
            ),
            key="fiscal_balance_bar_chart",
        )
        st.caption(
            "Bars show observed fiscal years with deficits below zero. Forecast bars are hatched; "
            "resulting fiscal deficits are never filled or smoothed."
        )

        st.subheader("Revenue-to-balance waterfall (latest complete fiscal period)")
        steps = _waterfall_steps(revenue_frame, expenditure_frame, balance_frame)
        if not steps:
            render_empty(
                "A revenue-to-balance waterfall requires observed revenue, expenditure and "
                "fiscal balance values in the same fiscal period."
            )
        else:
            render_chart(
                waterfall_figure(
                    steps,
                    title="Government revenue, expenditure and fiscal balance (% of GDP)",
                    y_title="% of GDP",
                    unit="percent_gdp",
                    height=360,
                ),
                key="fiscal_waterfall_chart",
            )
            st.caption(
                "The waterfall starts from observed revenue, subtracts observed expenditure and "
                "ends at the reported fiscal balance; every step requires an observed value."
            )

    with additional_tab:
        st.subheader("Primary / cyclically adjusted balances and net debt")
        additional_series: list[ChartSeries] = []
        for code, color in zip(ADDITIONAL_BALANCE_CODES, PALETTE, strict=False):
            if code not in selected:
                continue
            series = indicator_chart_series(ctx, data, code, color=color)
            if series is not None:
                additional_series.append(series)
        if additional_series:
            render_chart(
                build_line_figure(
                    additional_series,
                    y_title="% of GDP or potential GDP",
                    height=340,
                ),
                key="fiscal_additional_balances_chart",
            )
            st.caption(
                "Primary balance excludes interest payments; cyclically adjusted balances are "
                "relative to potential GDP. These definitions are kept separate from the headline "
                "fiscal balance and gross debt."
            )
        else:
            render_empty(
                "Select primary balance, cyclically adjusted balance or net debt indicators to view them."
            )

        st.subheader("Latest fiscal indicators — ranking")
        selected_fiscal = [
            code for code in PAGE_CODES if code in selected and ctx.in_scope(code)
        ]
        latest_frame = latest_indicator_frame(ctx, data, selected_fiscal, unit="percent_gdp")
        if latest_frame.is_empty():
            render_empty("No latest fiscal observations are available to rank.")
        else:
            render_chart(
                ranking_figure(
                    latest_frame,
                    name="Latest value",
                    unit="percent_gdp",
                    title="Latest observed value (% of GDP)",
                    category_title="% of GDP",
                    top_n=10,
                    color=PALETTE[2],
                    label_column="label",
                    height=370,
                ),
                key="fiscal_ranking_chart",
            )
            st.caption(
                "Ranking uses each indicator's latest observed fiscal year under the current "
                "filters; indicators without observations are omitted, never ranked as zero."
            )

    render_quality_and_provenance(ctx, data)


if __name__ == "__main__":
    main()
