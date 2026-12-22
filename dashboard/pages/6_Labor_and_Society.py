"""Labor & Society — labor market, demographics and social indicators page."""

from __future__ import annotations

import polars as pl
import streamlit as st

from egypt_macro.dashboard.charts import (
    PALETTE,
    ChartSeries,
    bar_figure,
    build_line_figure,
    ranking_figure,
    stacked_figure,
)
from egypt_macro.dashboard.data import DashboardData
from egypt_macro.dashboard.formatting import format_date, format_value
from egypt_macro.dashboard.ui import (
    FilterContext,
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

FEATURED_CODES = (
    "UNEMPLOYMENT_RATE",
    "YOUTH_UNEMPLOYMENT_RATE",
    "FEMALE_UNEMPLOYMENT_RATE",
    "MALE_UNEMPLOYMENT_RATE",
    "LABOR_FORCE_PARTICIPATION_RATE",
    "FEMALE_LABOR_FORCE_PARTICIPATION",
    "MALE_LABOR_FORCE_PARTICIPATION",
    "EMPLOYMENT_TO_POPULATION_RATIO",
    "LABOR_FORCE_TOTAL",
    "POPULATION",
    "POPULATION_GROWTH",
    "POPULATION_AGES_0_14",
    "POPULATION_AGES_15_64",
    "POPULATION_AGES_65_UP",
    "URBAN_POPULATION_SHARE",
    "RURAL_POPULATION_SHARE",
    "LIFE_EXPECTANCY",
    "LIFE_EXPECTANCY_FEMALE",
    "LIFE_EXPECTANCY_MALE",
    "FERTILITY_RATE",
    "INTERNET_USERS",
    "ELECTRICITY_ACCESS",
)

UNEMPLOYMENT_CODES = (
    "UNEMPLOYMENT_RATE",
    "YOUTH_UNEMPLOYMENT_RATE",
    "FEMALE_UNEMPLOYMENT_RATE",
    "MALE_UNEMPLOYMENT_RATE",
)
PARTICIPATION_CODES = (
    "LABOR_FORCE_PARTICIPATION_RATE",
    "FEMALE_LABOR_FORCE_PARTICIPATION",
    "MALE_LABOR_FORCE_PARTICIPATION",
    "EMPLOYMENT_TO_POPULATION_RATIO",
    "FEMALE_EMPLOYMENT_RATIO",
    "MALE_EMPLOYMENT_RATIO",
)
AGE_STRUCTURE_CODES = (
    "POPULATION_AGES_0_14",
    "POPULATION_AGES_15_64",
    "POPULATION_AGES_65_UP",
)
PERCENT_ACCESS_CODES = (
    "INTERNET_USERS",
    "ELECTRICITY_ACCESS",
    "URBAN_ELECTRICITY_ACCESS",
)
SOCIETY_RANKING_CODES = (
    "INTERNET_USERS",
    "ELECTRICITY_ACCESS",
    "URBAN_ELECTRICITY_ACCESS",
    "URBAN_POPULATION_SHARE",
    "RURAL_POPULATION_SHARE",
    "RENEWABLE_ENERGY_SHARE",
    "AGRICULTURAL_LAND_SHARE",
    *AGE_STRUCTURE_CODES,
)
HEALTH_GROUPS: tuple[tuple[str, tuple[str, ...], str, str], ...] = (
    (
        "Life expectancy at birth (years)",
        ("LIFE_EXPECTANCY", "LIFE_EXPECTANCY_FEMALE", "LIFE_EXPECTANCY_MALE"),
        "years",
        "Years",
    ),
    (
        "Demographic and mortality rates",
        ("BIRTH_RATE", "DEATH_RATE", "UNDER_5_MORTALITY_RATE"),
        "per_1000",
        "Per 1,000 people",
    ),
    (
        "Fertility rate (births per woman)",
        ("FERTILITY_RATE",),
        "births_per_woman",
        "Births per woman",
    ),
    (
        "Maternal mortality ratio",
        ("MATERNAL_MORTALITY_RATIO",),
        "per_100000",
        "Per 100,000 live births",
    ),
    (
        "Health expenditure (% of GDP)",
        ("HEALTH_EXPENDITURE_GDP",),
        "percent_gdp",
        "% of GDP",
    ),
    (
        "Health expenditure per capita (current US$)",
        ("HEALTH_EXPENDITURE_PER_CAPITA",),
        "USD_per_person",
        "USD per person",
    ),
    (
        "Mobile and fixed broadband subscriptions",
        ("MOBILE_SUBSCRIPTIONS", "FIXED_BROADBAND"),
        "per_100_people",
        "Per 100 people",
    ),
    (
        "Electric power consumption per capita",
        ("ELECTRICITY_USE_PER_CAPITA",),
        "kWh_per_person",
        "kWh per person",
    ),
    (
        "Energy use per capita",
        ("ENERGY_USE_PER_CAPITA",),
        "kg_oil_equivalent_per_person",
        "kg oil equivalent per person",
    ),
    (
        "Renewable energy and land use",
        ("RENEWABLE_ENERGY_SHARE", "AGRICULTURAL_LAND_SHARE"),
        "percent",
        "Percent",
    ),
)


def _series_for(
    ctx: FilterContext,
    data: DashboardData,
    codes: tuple[str, ...],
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
    configure_page("Labor & Society")
    data = require_data()
    selection = render_sidebar_filters(data)
    page_codes = tuple(
        sorted(
            code
            for code, indicator in data.indicators.indicators.items()
            if indicator.domain in {"labor", "demographics"}
        )
    )
    ctx = build_filter_context(data, selection, default_codes=page_codes)

    render_page_header(
        data,
        ctx,
        title="Labor & Society",
        subtitle=(
            "Unemployment, labor-force participation, population structure, health and "
            "infrastructure access from World Bank WDI"
        ),
    )

    slicer_left, slicer_right = st.columns([1, 2])
    with slicer_left:
        ctx = render_page_year_slicer(ctx, key="labor_society")
    with slicer_right:
        selected_codes = render_page_indicator_slicer(
            ctx,
            data,
            page_codes,
            key="labor_society",
            default_codes=FEATURED_CODES,
            help=(
                "Page-level slicer for labor-market, demographic and social indicators."
            ),
        )
    selected = set(selected_codes)

    unemployment = latest_macro_for(ctx, data, "UNEMPLOYMENT_RATE")
    participation = latest_macro_for(ctx, data, "LABOR_FORCE_PARTICIPATION_RATE")
    population = latest_macro_for(ctx, data, "POPULATION")
    life_expectancy = latest_macro_for(ctx, data, "LIFE_EXPECTANCY")
    render_metric_row(
        [
            (unemployment, ctx.in_scope("UNEMPLOYMENT_RATE")),
            (participation, ctx.in_scope("LABOR_FORCE_PARTICIPATION_RATE")),
            (population, ctx.in_scope("POPULATION")),
            (life_expectancy, ctx.in_scope("LIFE_EXPECTANCY")),
        ],
        data=data,
    )

    labor_tab, population_tab, society_tab = st.tabs(
        ["Labor Market", "Population & Demographics", "Health, Infrastructure & Society"]
    )

    with labor_tab:
        st.subheader("Unemployment by group")
        unemployment_series = _series_for(ctx, data, UNEMPLOYMENT_CODES, selected)
        if unemployment_series:
            render_chart(
                build_line_figure(
                    unemployment_series,
                    title="Unemployment rates by group (% of labor force)",
                    y_title="Percent",
                    height=340,
                ),
                key="labor_unemployment_line_chart",
            )
            st.caption(
                "Unemployment rates are percentages of the relevant labor force; they share the "
                "selected basis and frequency and are never interpolated."
            )
        elif any(code in selected for code in UNEMPLOYMENT_CODES):
            render_empty("No unemployment observations match the current filters.")
        if "UNEMPLOYMENT_RATE" in selected:
            unemployment_frame = macro_series_for(ctx, "UNEMPLOYMENT_RATE")
            if not unemployment_frame.is_empty():
                render_chart(
                    bar_figure(
                        unemployment_frame,
                        name="Unemployment Rate",
                        unit="percent",
                        y_title="Percent",
                        color=PALETTE[1],
                        height=320,
                    ),
                    key="labor_unemployment_bar_chart",
                )
                st.caption(
                    "Unemployment rate bars show observed periods only; forecast bars are hatched."
                )

        st.subheader("Labor-force participation and employment")
        participation_series = _series_for(ctx, data, PARTICIPATION_CODES, selected)
        if participation_series:
            render_chart(
                build_line_figure(
                    participation_series,
                    title="Participation and employment-to-population ratios",
                    y_title="Percent",
                    height=340,
                ),
                key="labor_participation_line_chart",
            )
        elif any(code in selected for code in PARTICIPATION_CODES):
            render_empty("No labor-force participation observations match the current filters.")

        labor_force_frame = (
            macro_series_for(ctx, "LABOR_FORCE_TOTAL")
            if "LABOR_FORCE_TOTAL" in selected
            else None
        )
        if labor_force_frame is not None and not labor_force_frame.is_empty():
            render_chart(
                bar_figure(
                    labor_force_frame,
                    name="Labor Force",
                    unit="persons",
                    y_title="Persons",
                    color=PALETTE[0],
                    height=320,
                ),
                key="labor_force_bar_chart",
            )
            st.caption(
                "Total labor force is a headcount stock; participation rates are percentages and "
                "are never mixed onto the same axis."
            )

    with population_tab:
        st.subheader("Population age structure (% of total population)")
        age_series: list[ChartSeries] = []
        for index, code in enumerate(AGE_STRUCTURE_CODES):
            if code not in selected:
                continue
            series = indicator_chart_series(ctx, data, code, color=PALETTE[index])
            if series is not None:
                age_series.append(series)
        if age_series:
            render_chart(
                stacked_figure(
                    age_series,
                    kind="area",
                    title="Population share by age group (stacked area, complete periods)",
                    y_title="% of total population",
                    height=350,
                ),
                key="labor_age_structure_chart",
            )
            st.caption(
                "Age-group shares are stacked only on years where every selected age group is "
                "observed; missing components are never treated as zero."
            )
        elif any(code in selected for code in AGE_STRUCTURE_CODES):
            render_empty("No population age-structure observations match the current filters.")

        st.subheader("Population size, growth and urbanization")
        population_frame = (
            macro_series_for(ctx, "POPULATION") if "POPULATION" in selected else None
        )
        if population_frame is not None and not population_frame.is_empty():
            render_chart(
                bar_figure(
                    population_frame,
                    name="Population",
                    unit="persons",
                    y_title="Persons",
                    color=PALETTE[4],
                    height=320,
                ),
                key="labor_population_bar_chart",
            )
            st.caption(
                "Population is a headcount stock; growth and urbanization shares are shown "
                "separately as percentages."
            )
        population_rate_series = _series_for(
            ctx,
            data,
            (
                "POPULATION_GROWTH",
                "URBAN_POPULATION_SHARE",
                "RURAL_POPULATION_SHARE",
            ),
            selected,
        )
        if population_rate_series:
            render_chart(
                build_line_figure(
                    population_rate_series,
                    title="Population growth and urban/rural shares",
                    y_title="Percent",
                    height=330,
                ),
                key="labor_population_rates_chart",
            )

    with society_tab:
        st.subheader("Health, demographics and infrastructure")
        for title, codes, _unit, y_title in HEALTH_GROUPS:
            chosen = [code for code in codes if code in selected]
            if not chosen:
                continue
            series_list = _series_for(ctx, data, codes, selected)
            if not series_list:
                render_empty(f"No observations for {title} match the current filters.")
                continue
            render_chart(
                build_line_figure(
                    series_list,
                    title=title,
                    y_title=y_title,
                    height=320,
                ),
                key=f"labor_society_chart_{codes[0].lower()}",
            )
        access_series = _series_for(ctx, data, PERCENT_ACCESS_CODES, selected)
        if access_series:
            render_chart(
                build_line_figure(
                    access_series,
                    title="Electricity and internet access (% of population)",
                    y_title="Percent",
                    height=320,
                ),
                key="labor_access_line_chart",
            )
            st.caption(
                "Urban electricity access is labelled explicitly; it is not the national access rate."
            )

        st.subheader("Latest access and society indicators — ranking")
        ranking_codes = [
            code for code in SOCIETY_RANKING_CODES if code in selected and ctx.in_scope(code)
        ]
        ranking_frame = latest_indicator_frame(ctx, data, ranking_codes, unit="percent")
        if ranking_frame.is_empty():
            render_empty("No latest percent-based society indicators are available to rank.")
        else:
            render_chart(
                ranking_figure(
                    ranking_frame,
                    name="Latest value",
                    unit="percent",
                    title="Latest observed access and society shares (%)",
                    category_title="Percent",
                    top_n=12,
                    color=PALETTE[2],
                    label_column="label",
                    height=430,
                ),
                key="labor_society_ranking_chart",
            )
            st.caption(
                "Only indicators expressed in percent are ranked together; missing indicators "
                "are omitted, never ranked as zero."
            )

        st.subheader("Latest observed labor and society indicators")
        table_codes = [
            code
            for code in page_codes
            if code in selected and ctx.in_scope(code)
        ]
        table_frame = latest_indicator_frame(ctx, data, table_codes)
        if table_frame.is_empty():
            render_empty("No latest labor or society observations match the current filters.")
        else:
            rows = []
            for row in table_frame.sort("label").iter_rows(named=True):
                rows.append(
                    {
                        "Indicator": str(row["label"]),
                        "Code": str(row["indicator_code"]),
                        "Period": str(row["period_label"]),
                        "Value": format_value(row["value"], row["unit"]),
                        "Actual/Forecast": "Forecast" if row["is_forecast"] else "Actual",
                        "Source": data.source_label(str(row["source_id"]))
                        if row.get("source_id") is not None
                        else "—",
                        "Vintage": format_date(row["vintage_date"]),
                    }
                )
            st.dataframe(
                pl.DataFrame(rows),
                hide_index=True,
                width="stretch",
            )

    render_quality_and_provenance(ctx, data)


if __name__ == "__main__":
    main()
