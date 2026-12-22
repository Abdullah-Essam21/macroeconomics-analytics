"""Egypt Macro Overview — concise read-only country snapshot landing page."""

from __future__ import annotations

import streamlit as st

from egypt_macro.dashboard.ui import (
    build_filter_context,
    configure_page,
    latest_macro_for,
    page_indicator_options,
    render_coverage_badges,
    render_empty,
    render_metric_row,
    render_page_header,
    render_page_indicator_slicer,
    render_page_year_slicer,
    render_quality_and_provenance,
    render_sidebar_filters,
    require_data,
)

OVERVIEW_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Output & population",
        (
            "GDP_CURRENT_USD",
            "GDP_REAL_GROWTH",
            "GDP_PER_CAPITA_PPP",
            "POPULATION",
        ),
    ),
    (
        "Prices, labor & external balances",
        (
            "CPI_INFLATION",
            "UNEMPLOYMENT_RATE",
            "EXCHANGE_RATE_EGP_USD",
            "CURRENT_ACCOUNT_GDP",
        ),
    ),
    (
        "External flows & buffers",
        (
            "FDI_NET_INFLOW_USD",
            "REMITTANCES_USD",
            "FOREIGN_RESERVES_MONTHS_IMPORTS",
            "TRADE_GDP",
        ),
    ),
)
OVERVIEW_CODES = tuple(code for _title, codes in OVERVIEW_GROUPS for code in codes)

PAGE_GROUPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = (
    (
        "Macro accounts",
        (
            ("pages/1_GDP_and_National_Accounts.py", "GDP & National Accounts"),
            ("pages/2_Prices_and_Inflation.py", "Prices & Inflation"),
            ("pages/9_MPED_Official_Accounts.py", "MPED Official Accounts"),
        ),
    ),
    (
        "External & fiscal",
        (
            ("pages/3_External_Sector.py", "External Sector"),
            ("pages/4_Fiscal_and_Public_Debt.py", "Fiscal & Public Debt"),
        ),
    ),
    (
        "Monetary & society",
        (
            ("pages/5_Financial_and_Monetary.py", "Financial & Monetary"),
            ("pages/6_Labor_and_Society.py", "Labor & Society"),
        ),
    ),
    (
        "Analysis tools",
        (
            ("pages/7_Relationships.py", "Relationships"),
            ("pages/8_Indicator_Explorer.py", "Indicator Explorer"),
        ),
    ),
)


def main() -> None:
    configure_page("Overview")
    data = require_data()
    selection = render_sidebar_filters(data)
    ctx = build_filter_context(
        data,
        selection,
        default_codes=OVERVIEW_CODES,
    )

    render_page_header(
        data,
        ctx,
        title="Egypt Macro Overview",
        subtitle=(
            "Country snapshot of headline indicators · open a domain page for "
            "detailed charts, analysis and provenance"
        ),
    )

    slicer_left, slicer_right = st.columns([1, 2])
    with slicer_left:
        ctx = render_page_year_slicer(ctx, key="overview")
    with slicer_right:
        selected_codes = render_page_indicator_slicer(
            ctx,
            data,
            OVERVIEW_CODES,
            key="overview",
            default_codes=OVERVIEW_CODES,
            help=(
                "Page-level slicer for the overview snapshot cards. Values, basis "
                "and provenance are unchanged."
            ),
        )
    selected_set = set(selected_codes)
    options = page_indicator_options(ctx, OVERVIEW_CODES)

    if not options:
        render_empty(
            "No overview indicators are in scope for the current sidebar filters. "
            "Clear the sidebar indicator/domain filter or open a domain page for that scope."
        )
    elif not selected_set:
        render_empty(
            "Select at least one indicator to show overview snapshot cards."
        )
    else:
        for group_title, codes in OVERVIEW_GROUPS:
            chosen = [
                code
                for code in codes
                if code in selected_set and ctx.in_scope(code)
            ]
            if not chosen:
                continue
            st.subheader(group_title)
            render_metric_row(
                [
                    (latest_macro_for(ctx, data, code), True)
                    for code in chosen
                ],
                data=data,
            )

    st.subheader("Explore detailed pages")
    page_columns = st.columns(len(PAGE_GROUPS))
    for column, (group_title, links) in zip(page_columns, PAGE_GROUPS, strict=False):
        with column:
            st.markdown(f"**{group_title}**")
            for page, label in links:
                st.page_link(page, label=label)

    with st.expander("Coverage & freshness badges", expanded=False):
        render_coverage_badges(ctx, data)
    render_quality_and_provenance(ctx, data)


if __name__ == "__main__":
    main()
