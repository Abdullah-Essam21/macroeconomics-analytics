"""GDP & National Accounts — read-only Streamlit page."""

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
    stacked_figure,
)
from egypt_macro.dashboard.data import DashboardData
from egypt_macro.dashboard.formatting import (
    MISSING_DISPLAY,
    format_date,
    format_value,
)
from egypt_macro.dashboard.mped import (
    apply_mped_filters,
    latest_mped_row,
    prepare_mped_frame,
)
from egypt_macro.dashboard.ui import (
    FilterContext,
    available_years,
    build_filter_context,
    configure_page,
    ensure_selectbox_option,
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

FEATURED_CODES = (
    "GDP_REAL_GROWTH",
    "GDP_CURRENT_USD",
    "GDP_REAL_USD",
    "GDP_CURRENT_EGP",
    "GDP_REAL_EGP",
    "GDP_PER_CAPITA_USD",
    "GDP_PER_CAPITA_REAL_USD",
    "GDP_PER_CAPITA_PPP",
    "GDP_PER_CAPITA_PPP_CONSTANT",
    "GDP_PPP",
    "GDP_DEFLATOR",
    "GDP_PER_CAPITA_GROWTH",
    "HOUSEHOLD_CONSUMPTION_GDP",
    "GOVT_CONSUMPTION_GDP",
    "GROSS_CAPITAL_FORMATION_GDP",
    "NET_EXPORTS_GDP",
    "GROSS_SAVINGS_GDP",
    "GROSS_FIXED_CAPITAL_FORMATION_GDP",
    "AGRICULTURE_VA_GDP",
    "INDUSTRY_VA_GDP",
    "SERVICES_VA_GDP",
    "MANUFACTURING_VA_GDP",
    "AGRICULTURE_VA_GROWTH",
    "INDUSTRY_VA_GROWTH",
    "SERVICES_VA_GROWTH",
    "MANUFACTURING_VA_GROWTH",
)

LEVEL_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("GDP in current and constant US$", ("GDP_CURRENT_USD", "GDP_REAL_USD", "GNI_CURRENT_USD")),
    ("GDP in current and constant EGP", ("GDP_CURRENT_EGP", "GDP_REAL_EGP")),
    ("GDP per capita in US$", ("GDP_PER_CAPITA_USD", "GDP_PER_CAPITA_REAL_USD")),
    (
        "GDP per capita in PPP international $",
        ("GDP_PER_CAPITA_PPP", "GDP_PER_CAPITA_PPP_CONSTANT"),
    ),
    ("GDP in PPP international $", ("GDP_PPP",)),
)

EXPENDITURE_COMPONENTS = (
    "HOUSEHOLD_CONSUMPTION_GDP",
    "GOVT_CONSUMPTION_GDP",
    "GROSS_CAPITAL_FORMATION_GDP",
)
SECTOR_COMPONENTS = (
    "AGRICULTURE_VA_GDP",
    "INDUSTRY_VA_GDP",
    "SERVICES_VA_GDP",
)
SECTOR_GROWTH_CODES = (
    "AGRICULTURE_VA_GROWTH",
    "INDUSTRY_VA_GROWTH",
    "SERVICES_VA_GROWTH",
    "MANUFACTURING_VA_GROWTH",
)
SECTOR_SHARE_CODES = (*SECTOR_COMPONENTS, "MANUFACTURING_VA_GDP")
GROWTH_RATE_CODES = ("GDP_REAL_GROWTH", "GDP_PER_CAPITA_GROWTH", *SECTOR_GROWTH_CODES)
MPED_HEADLINES: tuple[tuple[str, str, str, str, str], ...] = (
    (
        "MPED GDP at Market Prices (Current)",
        "gross_domestic_expenditure",
        "gdp_expenditure",
        "current",
        "Gross Domestic Product at market prices",
    ),
    (
        "MPED Real GDP Growth",
        "gross_domestic_growth",
        "real_gdp_growth",
        "constant",
        "Real Growth Rate",
    ),
    (
        "MPED Public Investment (Current)",
        "investment",
        "public_investment",
        "current",
        "Total Public Investments",
    ),
)


def _render_mped_headline(ctx: FilterContext, data: DashboardData) -> None:
    """Compact MPED headline cards, only when the published mart has rows."""
    mped = prepare_mped_frame(data.snapshot.mped_series)
    if mped.is_empty():
        render_empty(
            "No MPED official accounts are included in the published snapshot. "
            "Ingest and publish the MPED source to populate the MPED headline section."
        )
        return
    mode = ctx.selection.mode
    scoped = apply_mped_filters(mped, frequency="ANNUAL", mode=mode)
    st.subheader("MPED official accounts — headline")
    st.caption(
        "Official Ministry of Planning and Economic Development annual headline series "
        "from the published snapshot (latest observed vintage). Missing values render as —; "
        "forecasts are labelled and shown only when the sidebar actual/forecast mode includes them."
    )
    columns = st.columns(len(MPED_HEADLINES))
    for column, (label, dataset, metric, price_basis, sector) in zip(
        columns, MPED_HEADLINES, strict=False
    ):
        row = latest_mped_row(
            scoped,
            dataset=dataset,
            metric=metric,
            sector=sector,
            price_basis=price_basis,
            frequency="ANNUAL",
        )
        with column:
            if row is None:
                st.metric(label, "—")
                st.caption("No MPED observation matches the current actual/forecast filter")
                continue
            st.metric(label, format_value(row.get("value"), row.get("unit")))
            parts: list[str] = []
            period = row.get("period_label") or row.get("source_period")
            if period:
                parts.append(
                    f"{period} ({'forecast' if row.get('is_forecast') else 'actual'})"
                )
            parts.append(data.source_label(str(row.get("source_id") or "mped")))
            if row.get("vintage_date") is not None:
                parts.append(f"vintage {format_date(row.get('vintage_date'))}")
            base_year = row.get("base_year")
            parts.append(
                f"base year {base_year if base_year is not None else MISSING_DISPLAY}"
            )
            parts.append(
                f"missingness {row.get('missingness_code') or ('MISSING_SOURCE' if row.get('value') is None else 'OBSERVED')}"
            )
            st.caption(" · ".join(parts))
    st.page_link(
        "pages/9_MPED_Official_Accounts.py",
        label="Open MPED Official Accounts explorer",
        icon="🏛️",
    )


LEVEL_CODES_FOR_INDEX = (
    "GDP_CURRENT_USD",
    "GDP_REAL_USD",
    "GDP_CURRENT_EGP",
    "GDP_REAL_EGP",
    "GDP_PER_CAPITA_USD",
    "GDP_PER_CAPITA_PPP",
    "GDP_PPP",
    "GNI_CURRENT_USD",
)


def _series_list(
    ctx: FilterContext,
    data: DashboardData,
    codes: tuple[str, ...] | list[str],
    selected: set[str],
) -> list[ChartSeries]:
    result: list[ChartSeries] = []
    for index, code in enumerate(codes):
        if code not in selected:
            continue
        series = indicator_chart_series(
            ctx,
            data,
            code,
            color=PALETTE[index % len(PALETTE)],
        )
        if series is not None:
            result.append(series)
    return result


def main() -> None:
    configure_page("GDP & National Accounts")
    data = require_data()
    selection = render_sidebar_filters(data)
    page_codes = tuple(
        sorted(
            code
            for code, indicator in data.indicators.indicators.items()
            if indicator.domain == "growth"
        )
    )
    ctx = build_filter_context(data, selection, default_codes=page_codes)

    render_page_header(
        data,
        ctx,
        title="GDP & National Accounts",
        subtitle=(
            "GDP levels, growth, per-capita measures, expenditure and sector composition "
            "from World Bank WDI and IMF WEO"
        ),
    )

    slicer_left, slicer_right = st.columns([1, 2])
    with slicer_left:
        ctx = render_page_year_slicer(ctx, key="gdp")
    with slicer_right:
        selected_codes = render_page_indicator_slicer(
            ctx,
            data,
            page_codes,
            key="gdp",
            default_codes=FEATURED_CODES,
            help=(
                "Page-level slicer for GDP and national-accounts indicators. "
                "Choose indicators to add them to the charts below."
            ),
        )
    selected = set(selected_codes)

    gdp_current = latest_macro_for(ctx, data, "GDP_CURRENT_USD")
    gdp_growth = latest_macro_for(ctx, data, "GDP_REAL_GROWTH")
    gdp_pc_ppp = latest_macro_for(ctx, data, "GDP_PER_CAPITA_PPP")
    deflator = latest_macro_for(ctx, data, "GDP_DEFLATOR")
    render_metric_row(
        [
            (gdp_current, ctx.in_scope("GDP_CURRENT_USD")),
            (gdp_growth, ctx.in_scope("GDP_REAL_GROWTH")),
            (gdp_pc_ppp, ctx.in_scope("GDP_PER_CAPITA_PPP")),
            (deflator, ctx.in_scope("GDP_DEFLATOR")),
        ],
        data=data,
    )
    _render_mped_headline(ctx, data)

    levels_tab, structure_tab, comparisons_tab = st.tabs(
        ["Levels & Growth", "Structure", "Comparisons & Rankings"]
    )

    with levels_tab:
        st.subheader("GDP levels and per-capita measures")
        rendered_level = False
        for group_index, (title, codes) in enumerate(LEVEL_GROUPS, start=1):
            chosen = [code for code in codes if code in selected]
            if not chosen:
                continue
            series_list = _series_list(ctx, data, codes, selected)
            if not series_list:
                render_empty(f"No observations for {title} match the current filters.")
                continue
            rendered_level = True
            render_chart(
                build_line_figure(
                    series_list,
                    title=title,
                    y_title=series_list[0].unit,
                    height=340,
                ),
                key=f"gdp_level_chart_{group_index}",
            )
        if not rendered_level and any(code in selected for _, codes in LEVEL_GROUPS for code in codes):
            render_empty("No selected GDP level observations match the current filters.")
        st.caption(
            "Current-price (nominal) and constant-price (real) GDP are never mixed in the same "
            "definition: each series keeps its own units and reference year. Forecasts are dashed."
        )

        st.subheader("Real GDP growth and per-capita growth")
        growth_series = _series_list(
            ctx, data, ("GDP_REAL_GROWTH", "GDP_PER_CAPITA_GROWTH"), selected
        )
        if growth_series:
            render_chart(
                build_line_figure(
                    growth_series,
                    title="Real GDP growth and real GDP per-capita growth",
                    y_title="Percent",
                    height=330,
                ),
                key="gdp_growth_line_chart",
            )
            if "GDP_REAL_GROWTH" in selected:
                growth_frame = macro_series_for(ctx, "GDP_REAL_GROWTH")
                if not growth_frame.is_empty():
                    latest = growth_frame.sort(["period_end", "is_forecast"]).tail(1).row(0, named=True)
                    st.caption(
                        f"Latest real GDP growth: {latest.get('period_label')} · "
                        f"{float(latest.get('value')):.2f}%"
                        f"{' (forecast)' if latest.get('is_forecast') else ''}"
                    )
        elif any(code in selected for code in ("GDP_REAL_GROWTH", "GDP_PER_CAPITA_GROWTH")):
            render_empty("No GDP growth observations match the current filters.")

        if "GDP_REAL_GROWTH" in selected:
            growth_frame = macro_series_for(ctx, "GDP_REAL_GROWTH")
            if not growth_frame.is_empty():
                bar_col, pc_col = st.columns(2)
                with bar_col:
                    st.markdown("**Real GDP growth (%) — annual bars**")
                    render_chart(
                        bar_figure(
                            growth_frame,
                            name="Real GDP Growth (%)",
                            unit="percent",
                            y_title="Percent",
                            color=PALETTE[0],
                            color_by_sign=True,
                            height=320,
                        ),
                        key="gdp_growth_bar_chart",
                    )
                with pc_col:
                    pc_frame = (
                        macro_series_for(ctx, "GDP_PER_CAPITA_GROWTH")
                        if "GDP_PER_CAPITA_GROWTH" in selected
                        else pl.DataFrame()
                    )
                    st.markdown("**GDP per-capita growth (%) — annual bars**")
                    if pc_frame.is_empty():
                        render_empty("No GDP per-capita growth observations match the current filters.")
                    else:
                        render_chart(
                            bar_figure(
                                pc_frame,
                                name="GDP per Capita Growth (%)",
                                unit="percent",
                                y_title="Percent",
                                color=PALETTE[3],
                                color_by_sign=True,
                                height=320,
                            ),
                            key="gdp_pc_growth_bar_chart",
                        )
            else:
                render_empty("No real GDP growth observations match the current filters.")

        st.subheader("GDP deflator")
        deflator_frame = (
            macro_series_for(ctx, "GDP_DEFLATOR") if "GDP_DEFLATOR" in selected else pl.DataFrame()
        )
        if not deflator_frame.is_empty():
            render_chart(
                bar_figure(
                    deflator_frame,
                    name="GDP Deflator (Index)",
                    unit="index",
                    y_title="Index",
                    color=PALETTE[3],
                    height=320,
                ),
                key="gdp_deflator_bar_chart",
            )
            st.caption(
                "The GDP deflator is a price index covering all domestically produced goods and "
                "services; it is not the same measure as CPI inflation."
            )
        elif "GDP_DEFLATOR" in selected:
            render_empty("No GDP deflator observations match the current filters.")

    with structure_tab:
        st.subheader("GDP expenditure structure (% of GDP)")
        expenditure_components = _series_list(ctx, data, EXPENDITURE_COMPONENTS, selected)
        if expenditure_components:
            render_chart(
                stacked_figure(
                    expenditure_components,
                    kind="bar",
                    title="Domestic expenditure components (stacked bars, complete periods)",
                    y_title="% of GDP",
                    height=360,
                ),
                key="gdp_expenditure_stacked_chart",
            )
            st.caption(
                "Household consumption, government consumption and gross capital formation are "
                "stacked using only years where all selected components are observed. Net exports "
                "are shown separately in the next chart because they can be negative."
            )
        elif any(code in selected for code in EXPENDITURE_COMPONENTS):
            render_empty("No selected expenditure component observations match the current filters.")

        flow_ratio_series = _series_list(
            ctx,
            data,
            (
                "NET_EXPORTS_GDP",
                "TRADE_GDP",
                "GROSS_SAVINGS_GDP",
                "GROSS_FIXED_CAPITAL_FORMATION_GDP",
                "GROSS_CAPITAL_FORMATION_GDP",
                "TOTAL_CONSUMPTION_GDP",
                "PRIVATE_FIXED_INVESTMENT_GDP",
            ),
            selected,
        )
        if flow_ratio_series:
            render_chart(
                build_line_figure(
                    flow_ratio_series,
                    title="Net exports, trade, savings and investment (% of GDP)",
                    y_title="% of GDP",
                    height=350,
                ),
                key="gdp_savings_trade_chart",
            )

        st.subheader("Sector value added (% of GDP)")
        sector_components = _series_list(ctx, data, SECTOR_COMPONENTS, selected)
        if sector_components:
            render_chart(
                stacked_figure(
                    sector_components,
                    kind="area",
                    title="Sector value added shares (stacked area, complete periods)",
                    y_title="% of GDP",
                    height=350,
                ),
                key="gdp_sector_stacked_chart",
            )
            st.caption(
                "Agriculture, industry and services shares are stacked on complete shared years; "
                "a missing component is never treated as zero."
            )
        elif any(code in selected for code in SECTOR_COMPONENTS):
            render_empty("No selected sector value-added observations match the current filters.")

        sector_growth_series = _series_list(ctx, data, SECTOR_GROWTH_CODES, selected)
        if sector_growth_series:
            render_chart(
                build_line_figure(
                    sector_growth_series,
                    title="Sector real value-added growth",
                    y_title="Percent",
                    height=340,
                ),
                key="gdp_sector_growth_chart",
            )

    with comparisons_tab:
        st.subheader("Indexed GDP comparison (base year = 100)")
        bounds = available_years(ctx)
        index_series = _series_list(ctx, data, LEVEL_CODES_FOR_INDEX, selected)
        if index_series and bounds is not None and bounds[0] < bounds[1]:
            base_year_options = list(range(bounds[0], bounds[1] + 1))
            ensure_selectbox_option("gdp_index_base_year", base_year_options)
            base_year = st.selectbox(
                "Base year for indexed GDP comparison",
                options=base_year_options,
                index=0,
                key="gdp_index_base_year",
                help=(
                    "Each series is rebased to 100 at its own observed value in the base year; "
                    "series without an observed positive value in that year are omitted."
                ),
            )
            indexed_codes = [
                code
                for code in LEVEL_CODES_FOR_INDEX
                if code in selected and ctx.in_scope(code)
            ]
            indexed_input: list[ChartSeries] = []
            for index, code in enumerate(indexed_codes):
                series = indicator_chart_series(ctx, data, code, color=PALETTE[index % len(PALETTE)])
                if series is not None:
                    indexed_input.append(series)
            render_chart(
                indexed_figure(
                    indexed_input,
                    base_period=int(base_year),
                    title=f"GDP measures indexed to {int(base_year)} = 100",
                    height=360,
                ),
                key="gdp_indexed_chart",
            )
            st.caption(
                "Indexing is a descriptive rescaling at one observed base year; missing or "
                "non-positive base values are never interpolated or fabricated."
            )
        elif index_series:
            render_empty("At least two years are required to draw an indexed GDP comparison.")
        else:
            render_empty("Select one or more GDP level indicators to draw an indexed comparison.")

        st.subheader("Latest expenditure shares — ranking")
        expenditure_ranking_codes = [
            code
            for code in (
                *EXPENDITURE_COMPONENTS,
                "NET_EXPORTS_GDP",
                "TOTAL_CONSUMPTION_GDP",
                "GROSS_FIXED_CAPITAL_FORMATION_GDP",
                "GROSS_SAVINGS_GDP",
            )
            if code in selected and ctx.in_scope(code)
        ]
        expenditure_latest = latest_indicator_frame(
            ctx, data, expenditure_ranking_codes, unit="percent_gdp"
        )
        if expenditure_latest.is_empty():
            render_empty("No latest expenditure share observations are available to rank.")
        else:
            render_chart(
                ranking_figure(
                    expenditure_latest,
                    name="Latest value",
                    unit="percent_gdp",
                    title="Latest expenditure and savings ratios (% of GDP)",
                    category_title="% of GDP",
                    top_n=10,
                    color=PALETTE[1],
                    label_column="label",
                    height=380,
                ),
                key="gdp_expenditure_ranking_chart",
            )
            st.caption(
                "Each bar is the latest observed value in the current filters; missing indicators "
                "are omitted, not treated as zero."
            )

        st.subheader("Latest sector shares — ranking")
        sector_ranking_codes = [
            code
            for code in SECTOR_SHARE_CODES
            if code in selected and ctx.in_scope(code)
        ]
        sector_latest = latest_indicator_frame(ctx, data, sector_ranking_codes, unit="percent_gdp")
        if not sector_latest.is_empty():
            render_chart(
                ranking_figure(
                    sector_latest,
                    name="Latest value",
                    unit="percent_gdp",
                    title="Latest sector shares (% of GDP)",
                    category_title="% of GDP",
                    top_n=8,
                    color=PALETTE[2],
                    label_column="label",
                    height=330,
                ),
                key="gdp_sector_ranking_chart",
            )
        else:
            render_empty("No latest sector share observations are available to rank.")

        st.subheader("Latest growth rates — ranking")
        growth_ranking_codes = [
            code for code in GROWTH_RATE_CODES if code in selected and ctx.in_scope(code)
        ]
        growth_latest = latest_indicator_frame(ctx, data, growth_ranking_codes, unit="percent")
        if growth_latest.is_empty():
            render_empty("No latest growth-rate observations are available to rank.")
        else:
            render_chart(
                ranking_figure(
                    growth_latest,
                    name="Latest value",
                    unit="percent",
                    title="Latest observed growth rates (%)",
                    category_title="Percent",
                    top_n=10,
                    color=PALETTE[0],
                    label_column="label",
                    height=330,
                ),
                key="gdp_growth_ranking_chart",
            )
            st.caption(
                "Latest observed growth rates across GDP, per-capita GDP and sectors in the "
                "current filters; forecasts remain explicitly labelled in hover text."
            )

    render_quality_and_provenance(ctx, data)


if __name__ == "__main__":
    main()
