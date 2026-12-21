"""External Sector — read-only Streamlit page (spec §5.2)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import polars as pl
import streamlit as st

from egypt_macro.dashboard.analytics import fx_regime_for_date, fx_regimes_overlapping
from egypt_macro.dashboard.charts import (
    PALETTE,
    ChartSeries,
    build_line_figure,
    fx_regime_figure,
)
from egypt_macro.dashboard.formatting import format_date
from egypt_macro.dashboard.ui import (
    build_filter_context,
    configure_page,
    kpi_series_for,
    latest_kpi_for,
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
        default_codes=(
            "EXCHANGE_RATE_EGP_USD",
            "FOREIGN_RESERVES_USD",
            "CURRENT_ACCOUNT_GDP",
            "EXPORTS_USD",
            "IMPORTS_USD",
            "FDI_NET_INFLOW_USD",
            "REMITTANCES_USD",
        ),
    )

    render_page_header(
        data,
        ctx,
        title="External Sector",
        subtitle="Exchange rate, reserves, current account, trade and capital flows",
    )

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

    st.subheader("Exports vs Imports")
    exports_frame = macro_series_for(ctx, "EXPORTS_USD")
    imports_frame = macro_series_for(ctx, "IMPORTS_USD")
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

    left, right = st.columns(2)
    with left:
        st.markdown("**Trade Openness (% of GDP)**")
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
    with right:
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

    st.subheader("FX regime annotations")
    fx_regimes = data.snapshot.fx_regimes
    fx_macro = macro_series_for(ctx, "EXCHANGE_RATE_EGP_USD")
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
        latest_fx_date = _as_date(fx_macro.sort(["period_end", "is_forecast"]).tail(1)["period_end"][0])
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
            latest_fx_date = _as_date(fx_kpi.sort(["period_end", "is_forecast"]).tail(1)["period_end"][0])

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
