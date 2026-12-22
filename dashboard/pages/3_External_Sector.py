"""External Sector — read-only Streamlit page."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import polars as pl
import streamlit as st

from egypt_macro.dashboard.analytics import fx_regime_for_date, fx_regimes_overlapping
from egypt_macro.dashboard.charts import (
    PALETTE,
    ChartSeries,
    bar_figure,
    build_line_figure,
    fx_regime_figure,
    indexed_figure,
    ranking_figure,
    stacked_figure,
)
from egypt_macro.dashboard.formatting import format_date
from egypt_macro.dashboard.ui import (
    available_years,
    build_filter_context,
    configure_page,
    ensure_selectbox_option,
    indicator_chart_series,
    kpi_series_for,
    latest_indicator_frame,
    latest_kpi_for,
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
    "CURRENT_ACCOUNT_GDP",
    "CURRENT_ACCOUNT_USD",
    "EXCHANGE_RATE_EGP_USD",
    "EXPORTS_GDP",
    "EXPORTS_REAL_GROWTH",
    "EXPORTS_USD",
    "EXTERNAL_DEBT_SERVICE_EXPORTS",
    "EXTERNAL_DEBT_USD",
    "FDI_NET_INFLOW_GDP",
    "FDI_NET_INFLOW_USD",
    "FOREIGN_RESERVES_MONTHS_IMPORTS",
    "FOREIGN_RESERVES_USD",
    "GOODS_EXPORTS_USD",
    "GOODS_IMPORTS_USD",
    "IMPORTS_GDP",
    "IMPORTS_REAL_GROWTH",
    "IMPORTS_USD",
    "MERCHANDISE_TRADE_GDP",
    "REMITTANCES_GDP",
    "REMITTANCES_OUTFLOW_USD",
    "REMITTANCES_USD",
    "RESERVES_TO_ARA_METRIC",
    "RESERVES_TO_BROAD_MONEY",
    "RESERVES_TO_SHORT_TERM_DEBT",
    "SERVICES_EXPORTS_USD",
    "SERVICES_IMPORTS_USD",
    "SHORT_TERM_EXTERNAL_DEBT_USD",
    "TOTAL_RESERVES_EX_GOLD_USD",
    "TOTAL_RESERVES_USD",
)
FEATURED_CODES = (
    "EXCHANGE_RATE_EGP_USD",
    "FOREIGN_RESERVES_USD",
    "CURRENT_ACCOUNT_GDP",
    "EXPORTS_USD",
    "IMPORTS_USD",
    "FDI_NET_INFLOW_USD",
    "REMITTANCES_USD",
)
RATIO_CODES = (
    "CURRENT_ACCOUNT_GDP",
    "EXPORTS_GDP",
    "IMPORTS_GDP",
    "FDI_NET_INFLOW_GDP",
    "REMITTANCES_GDP",
    "TRADE_GDP",
    "MERCHANDISE_TRADE_GDP",
)
FLOW_CODES = (
    "EXPORTS_USD",
    "IMPORTS_USD",
    "FDI_NET_INFLOW_USD",
    "REMITTANCES_USD",
    "CURRENT_ACCOUNT_USD",
    "TOTAL_RESERVES_USD",
    "EXTERNAL_DEBT_USD",
    "GOODS_EXPORTS_USD",
    "GOODS_IMPORTS_USD",
)


def _as_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return None


def _regime_table(regimes: pl.DataFrame) -> pl.DataFrame:
    if regimes.is_empty():
        return pl.DataFrame()
    columns = ["Regime ID", "Start date", "End date", "Label", "Description"]
    rows: list[dict[str, str]] = []
    for row in regimes.iter_rows(named=True):
        end_date = row.get("end_date")
        rows.append(
            {
                "Regime ID": str(row.get("regime_id") or "—"),
                "Start date": format_date(row.get("start_date")),
                "End date": format_date(end_date) if end_date is not None else "present",
                "Label": str(row.get("label") or "—"),
                "Description": str(row.get("description") or "—"),
            }
        )
    return pl.DataFrame(rows, schema={column: pl.String for column in columns})


def main() -> None:
    configure_page("External Sector")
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
        title="External Sector",
        subtitle="Exchange rate, reserves, current account, trade and capital flows",
    )

    slicer_left, slicer_right = st.columns([1, 2])
    with slicer_left:
        ctx = render_page_year_slicer(ctx, key="external_sector")
    with slicer_right:
        selected_codes = render_page_indicator_slicer(
            ctx,
            data,
            PAGE_CODES,
            key="external_sector",
            default_codes=FEATURED_CODES,
        )
    selected = set(selected_codes)

    exchange_rate = latest_macro_for(ctx, data, "EXCHANGE_RATE_EGP_USD")
    reserves = latest_macro_for(ctx, data, "FOREIGN_RESERVES_USD")
    current_account = latest_macro_for(ctx, data, "CURRENT_ACCOUNT_GDP")
    render_metric_row(
        [
            (exchange_rate, ctx.in_scope("EXCHANGE_RATE_EGP_USD")),
            (reserves, ctx.in_scope("FOREIGN_RESERVES_USD")),
            (current_account, ctx.in_scope("CURRENT_ACCOUNT_GDP")),
        ],
        data=data,
        notes=[
            None,
            "Monthly indicator; switch Frequency to Monthly to view monthly reserves"
            if selection.frequency != "MONTHLY"
            else None,
            None,
        ],
    )

    trade_tab, flows_tab, fx_tab = st.tabs(
        ["Trade & Current Account", "Capital Flows & Reserves", "Exchange Rate & FX Regimes"]
    )

    with trade_tab:
        st.subheader("Exports vs Imports")
        exports_frame = (
            macro_series_for(ctx, "EXPORTS_USD")
            if "EXPORTS_USD" in selected
            else pl.DataFrame()
        )
        imports_frame = (
            macro_series_for(ctx, "IMPORTS_USD")
            if "IMPORTS_USD" in selected
            else pl.DataFrame()
        )
        trade_series: list[ChartSeries] = []
        if not exports_frame.is_empty():
            trade_series.append(
                ChartSeries(
                    frame=exports_frame,
                    name="Exports (USD)",
                    value_column="value",
                    unit="USD",
                    color=PALETTE[0],
                )
            )
        if not imports_frame.is_empty():
            trade_series.append(
                ChartSeries(
                    frame=imports_frame,
                    name="Imports (USD)",
                    value_column="value",
                    unit="USD",
                    color=PALETTE[1],
                )
            )
        if trade_series:
            render_chart(
                build_line_figure(trade_series, y_title="USD", height=340),
                key="external_trade_chart",
            )
        else:
            render_empty("No exports or imports observations match the current filters.")

        st.subheader("Current account balance — annual bars")
        current_account_frame = (
            macro_series_for(ctx, "CURRENT_ACCOUNT_GDP")
            if "CURRENT_ACCOUNT_GDP" in selected
            else pl.DataFrame()
        )
        if not current_account_frame.is_empty():
            render_chart(
                bar_figure(
                    current_account_frame,
                    name="Current Account Balance (% of GDP)",
                    unit="percent_gdp",
                    y_title="% of GDP",
                    color=PALETTE[2],
                    color_by_sign=True,
                    height=320,
                ),
                key="external_current_account_bar_chart",
            )
            st.caption(
                "Negative bars are current-account deficits; forecast bars are hatched. "
                "Bars are shown only for observed periods."
            )
        else:
            render_empty("No current account balance observations match the current filters.")

        st.subheader("Trade composition — goods vs services (stacked, complete periods)")
        export_components: list[ChartSeries] = []
        import_components: list[ChartSeries] = []
        for code, target, color in (
            ("GOODS_EXPORTS_USD", export_components, PALETTE[0]),
            ("SERVICES_EXPORTS_USD", export_components, PALETTE[3]),
            ("GOODS_IMPORTS_USD", import_components, PALETTE[1]),
            ("SERVICES_IMPORTS_USD", import_components, PALETTE[4]),
        ):
            if code not in selected:
                continue
            series = indicator_chart_series(ctx, data, code, color=color)
            if series is not None:
                target.append(series)
        if export_components:
            render_chart(
                stacked_figure(
                    export_components,
                    kind="area",
                    title="Exports of goods and services (current US$)",
                    y_title="USD",
                    height=340,
                ),
                key="external_exports_stacked_chart",
            )
        if import_components:
            render_chart(
                stacked_figure(
                    import_components,
                    kind="area",
                    title="Imports of goods and services (current US$)",
                    y_title="USD",
                    height=340,
                ),
                key="external_imports_stacked_chart",
            )
        if not export_components and not import_components:
            render_empty(
                "Select goods/services export or import indicators to view composition."
            )
        st.caption(
            "Stacked areas use only periods where every selected component is observed; "
            "a missing component is never treated as zero."
        )

        st.subheader("Trade openness (% of GDP)")
        openness_frame = kpi_series_for(ctx, "trade_openness_pct", "TRADE_OPENNESS_PCT")
        if openness_frame.is_empty():
            render_empty("No trade openness observations match the current filters.")
        else:
            render_chart(
                build_line_figure(
                    [
                        ChartSeries(
                            frame=openness_frame,
                            name="Trade Openness (% of GDP)",
                            value_column="trade_openness_pct",
                            unit="percent_gdp",
                            color=PALETTE[2],
                        )
                    ],
                    y_title="% of GDP",
                    height=320,
                ),
                key="external_openness_chart",
            )

        st.subheader("Latest ratio indicators — ranking")
        ratio_selection = [
            code for code in RATIO_CODES if code in selected and ctx.in_scope(code)
        ]
        ratio_frame = latest_indicator_frame(ctx, data, ratio_selection, unit="percent_gdp")
        if ratio_frame.is_empty():
            render_empty("No latest ratio observations are available to rank.")
        else:
            render_chart(
                ranking_figure(
                    ratio_frame,
                    name="Latest value",
                    unit="percent_gdp",
                    title="Latest observed value (% of GDP)",
                    category_title="% of GDP",
                    top_n=10,
                    color=PALETTE[0],
                    label_column="label",
                    height=360,
                ),
                key="external_ratio_ranking_chart",
            )
            st.caption(
                "Ranking shows each indicator's latest observed value in the current filters; "
                "missing indicators are omitted rather than ranked as zero."
            )

    with flows_tab:
        st.subheader("FDI | Remittances | Trade Openness")
        fdi = latest_kpi_for(
            ctx,
            "fdi_usd",
            label="FDI Net Inflows",
            unit="USD",
            indicator_code="FDI_NET_INFLOW_USD",
        )
        remittances = latest_kpi_for(
            ctx,
            "remittances_usd",
            label="Remittances",
            unit="USD",
            indicator_code="REMITTANCES_USD",
        )
        openness = latest_kpi_for(
            ctx,
            "trade_openness_pct",
            label="Trade Openness",
            unit="percent_gdp",
            indicator_code="TRADE_OPENNESS_PCT",
        )
        render_metric_row(
            [
                (fdi, ctx.in_scope("FDI_NET_INFLOW_USD")),
                (remittances, ctx.in_scope("REMITTANCES_USD")),
                (openness, ctx.in_scope("TRADE_OPENNESS_PCT")),
            ],
            data=data,
        )
        st.markdown("**FDI & Remittances (% of GDP)**")
        flow_series: list[ChartSeries] = []
        fdi_gdp_frame = kpi_series_for(ctx, "fdi_gdp", "FDI_GDP")
        remit_gdp_frame = kpi_series_for(ctx, "remittances_gdp", "REMITTANCES_GDP")
        if not fdi_gdp_frame.is_empty():
            flow_series.append(
                ChartSeries(
                    frame=fdi_gdp_frame,
                    name="FDI (% of GDP)",
                    value_column="fdi_gdp",
                    unit="percent_gdp",
                    color=PALETTE[3],
                )
            )
        if not remit_gdp_frame.is_empty():
            flow_series.append(
                ChartSeries(
                    frame=remit_gdp_frame,
                    name="Remittances (% of GDP)",
                    value_column="remittances_gdp",
                    unit="percent_gdp",
                    color=PALETTE[4],
                )
            )
        if flow_series:
            render_chart(
                build_line_figure(flow_series, y_title="% of GDP", height=320),
                key="external_flows_chart",
            )
        else:
            render_empty("No FDI or remittance ratio observations match the current filters.")

        st.subheader("Reserves adequacy")
        reserves_months = (
            macro_series_for(ctx, "FOREIGN_RESERVES_MONTHS_IMPORTS")
            if "FOREIGN_RESERVES_MONTHS_IMPORTS" in selected
            else pl.DataFrame()
        )
        if not reserves_months.is_empty():
            render_chart(
                bar_figure(
                    reserves_months,
                    name="Official Reserves (Months of Imports)",
                    unit="months",
                    y_title="Months of imports",
                    color=PALETTE[5],
                    height=320,
                ),
                key="external_reserves_months_chart",
            )
            st.caption(
                "Reserve months of imports is a flow-coverage metric; forecast bars are hatched."
            )
        reserves_ratio_series: list[ChartSeries] = []
        for code, color in (
            ("RESERVES_TO_ARA_METRIC", PALETTE[0]),
            ("RESERVES_TO_BROAD_MONEY", PALETTE[2]),
            ("RESERVES_TO_SHORT_TERM_DEBT", PALETTE[4]),
        ):
            if code not in selected:
                continue
            series = indicator_chart_series(ctx, data, code, color=color)
            if series is not None:
                reserves_ratio_series.append(series)
        if reserves_ratio_series:
            render_chart(
                build_line_figure(
                    reserves_ratio_series,
                    y_title="Ratio",
                    height=330,
                ),
                key="external_reserves_ratios_chart",
            )
            st.caption(
                "Reserve adequacy ratios are dimensionless ratios (for example reserves / short-term "
                "debt or reserves / broad money), kept separate from months of imports."
            )
        if reserves_months.is_empty() and not reserves_ratio_series:
            render_empty("No reserve adequacy observations match the current filters.")

        st.subheader("Selected external flows and stocks — indexed comparison")
        bounds = available_years(ctx)
        indexed_candidates: list[ChartSeries] = []
        for code in FLOW_CODES:
            if code not in selected:
                continue
            series = indicator_chart_series(ctx, data, code)
            if series is not None:
                indexed_candidates.append(series)
        if indexed_candidates and bounds is not None and bounds[0] < bounds[1]:
            base_year_options = list(range(bounds[0], bounds[1] + 1))
            ensure_selectbox_option("external_index_base_year", base_year_options)
            base_year = st.selectbox(
                "Base year for indexed comparison (base = 100)",
                options=base_year_options,
                index=0,
                key="external_index_base_year",
                help=(
                    "Each series is rebased to 100 at its own observed value in the base year. "
                    "A series without an observed positive value in that year is omitted."
                ),
            )
            render_chart(
                indexed_figure(
                    indexed_candidates,
                    base_period=int(base_year),
                    title=f"External indicators indexed to {int(base_year)} = 100",
                    height=360,
                ),
                key="external_indexed_chart",
            )
            st.caption(
                "Indexed series are rebased to 100 at one observed base year; negative or missing "
                "base values are never fabricated or sign-flipped."
            )
        elif indexed_candidates:
            render_empty(
                "At least two years of data are required to draw an indexed comparison."
            )
        else:
            render_empty(
                "Select one or more external flow/stock indicators to view an indexed comparison."
            )

    with fx_tab:
        st.subheader("FX regime annotations")
        fx_regimes = data.snapshot.fx_regimes
        fx_macro = (
            macro_series_for(ctx, "EXCHANGE_RATE_EGP_USD")
            if "EXCHANGE_RATE_EGP_USD" in selected
            else pl.DataFrame()
        )
        fx_chart: list[ChartSeries] = []
        latest_fx_date: date | None = None
        if not fx_macro.is_empty():
            fx_chart.append(
                ChartSeries(
                    frame=fx_macro,
                    name="Exchange Rate (EGP per USD)",
                    value_column="value",
                    unit="EGP_per_USD",
                    color=PALETTE[5],
                )
            )
            latest_fx_date = _as_date(
                fx_macro.sort(["period_end", "is_forecast"]).tail(1)["period_end"][0]
            )
        else:
            fx_kpi = kpi_series_for(ctx, "exchange_rate_egp_usd", "EXCHANGE_RATE_EGP_USD")
            if not fx_kpi.is_empty():
                fx_chart.append(
                    ChartSeries(
                        frame=fx_kpi,
                        name="Exchange Rate (EGP per USD)",
                        value_column="exchange_rate_egp_usd",
                        unit="EGP_per_USD",
                        color=PALETTE[5],
                    )
                )
                latest_fx_date = _as_date(
                    fx_kpi.sort(["period_end", "is_forecast"]).tail(1)["period_end"][0]
                )

        if fx_chart and not fx_regimes.is_empty():
            render_chart(
                fx_regime_figure(
                    fx_chart,
                    fx_regimes,
                    y_title="EGP per USD",
                    height=380,
                ),
                key="external_fx_chart",
            )
            st.caption(
                "Shaded bands mark the analytical FX regimes from config/app.yaml; "
                "regimes never alter or split the underlying observations."
            )
        elif not fx_chart:
            render_empty(
                "No exchange-rate observations are available for the current filters to annotate with FX regimes."
            )
        else:
            render_empty("No FX regime metadata is available in the published snapshot.")

        if not fx_regimes.is_empty():
            if latest_fx_date is not None:
                current_regime = fx_regime_for_date(fx_regimes, latest_fx_date)
                if current_regime is not None:
                    end_text = (
                        format_date(current_regime.get("end_date"))
                        if current_regime.get("end_date") is not None
                        else "present"
                    )
                    st.caption(
                        f"Latest observed FX period ends {latest_fx_date.isoformat()}, inside regime "
                        f"**{current_regime.get('label')}** "
                        f"({format_date(current_regime.get('start_date'))} → {end_text})."
                    )
            overlapping = fx_regimes_overlapping(
                fx_regimes, selection.date_start, selection.date_end
            )
            st.markdown("**FX regimes overlapping the selected date range**")
            table = _regime_table(overlapping)
            if table.is_empty():
                render_empty("No FX regime overlaps the selected date range.")
            else:
                st.dataframe(table, hide_index=True, width="stretch")
        else:
            render_empty("No FX regime metadata is available in the published snapshot.")

    render_quality_and_provenance(ctx, data)


if __name__ == "__main__":
    main()
