"""Indicator Explorer — slicer-driven multi-chart explorer over published indicators."""

from __future__ import annotations

from collections import defaultdict

import polars as pl
import streamlit as st

from egypt_macro.dashboard.analytics import (
    add_period_labels,
    correlation_matrix,
    distribution_values,
)
from egypt_macro.dashboard.charts import (
    PALETTE,
    ChartSeries,
    bar_figure,
    build_line_figure,
    heatmap_figure,
    histogram_figure,
    indexed_figure,
    ranking_figure,
    stacked_figure,
)
from egypt_macro.dashboard.data import DashboardData
from egypt_macro.dashboard.formatting import format_date, format_value, unit_label
from egypt_macro.dashboard.ui import (
    FilterContext,
    available_years,
    build_filter_context,
    configure_page,
    ensure_selectbox_option,
    indicator_chart_series,
    latest_indicator_frame,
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

FEATURED_CODES = (
    "GDP_REAL_GROWTH",
    "GDP_CURRENT_USD",
    "CPI_INFLATION",
    "UNEMPLOYMENT_RATE",
    "EXCHANGE_RATE_EGP_USD",
)
CHART_TYPES: dict[str, str] = {
    "Line chart": "line",
    "Bar chart (one indicator)": "bar",
    "Stacked bar (complete periods)": "stacked_bar",
    "Stacked area (complete periods)": "stacked_area",
    "Indexed comparison (base year = 100)": "indexed",
    "Latest-value ranking (grouped by unit)": "ranking",
    "Distribution / histogram (one indicator)": "distribution",
    "Correlation heatmap": "heatmap",
}


def _present_observed_codes(frame: pl.DataFrame) -> tuple[str, ...]:
    if frame.is_empty() or "indicator_code" not in frame.columns:
        return ()
    if "value" not in frame.columns:
        return ()
    observed = frame.filter(pl.col("value").is_not_null())
    if observed.is_empty():
        return ()
    return tuple(
        sorted(str(code) for code in observed["indicator_code"].unique().to_list())
    )


def _series_for_codes(
    ctx: FilterContext,
    data: DashboardData,
    codes: list[str] | tuple[str, ...],
) -> dict[str, list[ChartSeries]]:
    groups: dict[str, list[ChartSeries]] = defaultdict(list)
    for index, code in enumerate(codes):
        unit = data.indicator_unit(code) or ""
        series = indicator_chart_series(
            ctx,
            data,
            code,
            color=PALETTE[index % len(PALETTE)],
        )
        if series is not None:
            groups[unit].append(series)
    return dict(groups)


def main() -> None:
    configure_page("Indicator Explorer")
    data = require_data()
    selection = render_sidebar_filters(data)
    all_codes = tuple(sorted(data.indicators.indicators))
    ctx = build_filter_context(data, selection, default_codes=all_codes)

    render_page_header(
        data,
        ctx,
        title="Indicator Explorer",
        subtitle=(
            "Analysis tool · choose indicators and a chart type to explore any published "
            "macro series on one calendar basis without interpolation"
        ),
    )

    slicer_left, slicer_right = st.columns([1, 2])
    with slicer_left:
        ctx = render_page_year_slicer(ctx, key="indicator_explorer")
    with slicer_right:
        present_codes = _present_observed_codes(ctx.macro)
        featured_present = [code for code in FEATURED_CODES if code in present_codes]
        if not featured_present and present_codes:
            featured_present = list(present_codes[:6])
        selected_codes = render_page_indicator_slicer(
            ctx,
            data,
            present_codes,
            key="indicator_explorer",
            default_codes=featured_present,
            help=(
                "Options are indicators with at least one observed value in the current "
                "frequency, calendar basis, date range, mode and source filters."
            ),
        )
    selected = list(selected_codes)

    chart_type_label = st.selectbox(
        "Chart type",
        options=list(CHART_TYPES),
        index=0,
        key="explorer_chart_type",
        help=(
            "All chart types respect the current filters and never bridge gaps, fabricate "
            "values or mix calendar and fiscal periods."
        ),
    )
    chart_type = CHART_TYPES[str(chart_type_label)]

    if not selected:
        render_empty(
            "No observed indicators match the current filters. Widen the date range, change "
            "frequency/basis or clear the sidebar indicator/domain filter."
        )
    else:
        label_map = {code: data.indicator_label(code) for code in selected}

        if chart_type == "line":
            groups = _series_for_codes(ctx, data, selected)
            if not groups:
                render_empty("No observations for the selected indicators match the current filters.")
            for unit, series_list in groups.items():
                render_chart(
                    build_line_figure(
                        series_list,
                        title=f"Selected indicators — {unit_label(unit) or unit}",
                        y_title=unit_label(unit) or unit,
                        height=360,
                    ),
                    key=f"explorer_line_chart_{unit or 'default'}",
                )
            st.caption(
                "Line charts group indicators by unit so unlike quantities are not put on "
                "one axis. Actuals are solid, forecasts dashed and gaps remain unconnected."
            )

        elif chart_type in {"bar", "distribution"}:
            single_key = "explorer_single_indicator"
            state = st.session_state
            if single_key in state and state[single_key] not in selected:
                del state[single_key]
            single_code = st.selectbox(
                "Indicator for this chart",
                options=selected,
                index=0,
                format_func=lambda code: f"{label_map.get(code, code)} ({code})",
                key=single_key,
            )
            single_code = str(single_code)
            frame = macro_series_for(ctx, single_code)
            unit = data.indicator_unit(single_code)
            if chart_type == "bar":
                if frame.is_empty():
                    render_empty("No observations for the selected indicator match the current filters.")
                else:
                    render_chart(
                        bar_figure(
                            frame,
                            name=data.indicator_label(single_code),
                            unit=unit,
                            y_title=unit_label(unit) or unit,
                            color=PALETTE[0],
                            height=350,
                        ),
                        key="explorer_bar_chart",
                    )
                    st.caption(
                        "Bars show observed periods only; forecast bars are hatched and "
                        "missing periods are omitted rather than drawn as zero."
                    )
            else:
                values = distribution_values(frame, "value")
                if not values:
                    render_empty("No observed values are available for a distribution.")
                else:
                    render_chart(
                        histogram_figure(
                            values,
                            x_title=f"{data.indicator_label(single_code)} ({unit_label(unit) or unit})",
                            height=350,
                        ),
                        key="explorer_histogram_chart",
                    )
                    st.caption(
                        "The histogram summarizes observed values only; null values are never "
                        "filled or included as zero."
                    )

        elif chart_type in {"stacked_bar", "stacked_area"}:
            groups = _series_for_codes(ctx, data, selected)
            if not groups:
                render_empty("No observations for the selected indicators match the current filters.")
            kind = "bar" if chart_type == "stacked_bar" else "area"
            for unit, series_list in groups.items():
                if len(series_list) < 2:
                    render_empty(
                        f"Choose at least two indicators with the same unit ({unit_label(unit) or unit}) "
                        "for a stacked chart."
                    )
                    continue
                render_chart(
                    stacked_figure(
                        series_list,
                        kind=kind,
                        title=f"Stacked {kind} — {unit_label(unit) or unit}",
                        y_title=unit_label(unit) or unit,
                        height=380,
                    ),
                    key=f"explorer_stacked_{kind}_{unit or 'default'}",
                )
            st.caption(
                "Stacked charts use complete shared periods only and are grouped by unit; "
                "a missing component is never treated as zero."
            )

        elif chart_type == "indexed":
            bounds = available_years(ctx)
            series_list = [
                series
                for unit_series in _series_for_codes(ctx, data, selected).values()
                for series in unit_series
            ]
            if not series_list or bounds is None or bounds[0] >= bounds[1]:
                render_empty(
                    "At least two years and one observed series are required for an indexed chart."
                )
            else:
                base_year_options = list(range(bounds[0], bounds[1] + 1))
                ensure_selectbox_option("explorer_index_base_year", base_year_options)
                base_year = st.selectbox(
                    "Base year (each series = 100 at its observed base-year value)",
                    options=base_year_options,
                    index=0,
                    key="explorer_index_base_year",
                )
                render_chart(
                    indexed_figure(
                        series_list,
                        base_period=int(base_year),
                        title=f"Selected indicators indexed to {int(base_year)} = 100",
                        height=370,
                    ),
                    key="explorer_indexed_chart",
                )
                st.caption(
                    "Indexing is a descriptive rescaling to 100 at one observed base year; "
                    "series without an observed positive base value are omitted, never imputed."
                )

        elif chart_type == "ranking":
            latest = latest_indicator_frame(ctx, data, selected)
            if latest.is_empty():
                render_empty("No latest observations are available to rank.")
            else:
                units = [
                    str(value)
                    for value in latest["unit"].drop_nulls().unique().to_list()
                ]
                for unit in sorted(units):
                    unit_frame = latest.filter(pl.col("unit") == unit)
                    if unit_frame.is_empty():
                        continue
                    render_chart(
                        ranking_figure(
                            unit_frame,
                            name="Latest value",
                            unit=unit,
                            title=(
                                "Latest observed values — "
                                f"{unit_label(unit) or unit}"
                            ),
                            category_title=unit_label(unit) or unit,
                            top_n=15,
                            color=PALETTE[0],
                            label_column="label",
                            height=max(260, 42 * min(unit_frame.height, 15) + 120),
                        ),
                        key=f"explorer_ranking_chart_{unit or 'default'}",
                    )
                st.caption(
                    "Rankings are grouped by unit and use each indicator's latest observed "
                    "value; missing indicators are omitted rather than ranked as zero."
                )

        elif chart_type == "heatmap":
            if len(selected) < 1:
                render_empty("Select at least one indicator to draw a correlation heatmap.")
            else:
                matrix = correlation_matrix(ctx.macro, selected)
                render_chart(
                    heatmap_figure(
                        matrix,
                        labels=label_map,
                        title="Pairwise-complete Pearson correlation matrix",
                        height=max(320, 42 * len(selected) + 160),
                    ),
                    key="explorer_heatmap_chart",
                )
                st.caption(
                    "Correlations are pairwise-complete Pearson correlations on the selected "
                    "calendar basis and filters; blank cells indicate no common observations."
                )

        st.subheader("Observation table (selected indicators)")
        table_codes = [
            code for code in selected if ctx.in_scope(code)
        ]
        if not ctx.macro.is_empty() and table_codes:
            table_frame = ctx.macro.filter(pl.col("indicator_code").is_in(table_codes))
            table_frame = add_period_labels(table_frame)
            sort_columns = [
                column
                for column in ("indicator_code", "period_end", "is_forecast")
                if column in table_frame.columns
            ]
            if sort_columns:
                table_frame = table_frame.sort(sort_columns)
            total_rows = table_frame.height
            shown = table_frame.head(300)
            rows: list[dict[str, str]] = []
            for row in shown.iter_rows(named=True):
                code = str(row.get("indicator_code"))
                value = row.get("value")
                unit = data.indicator_unit(code)
                source_id = row.get("source_id")
                rows.append(
                    {
                        "Indicator": data.indicator_label(code),
                        "Code": code,
                        "Period": str(row.get("period_label") or "—"),
                        "Value": format_value(float(value), unit)
                        if value is not None
                        else "—",
                        "Actual/Forecast": "Forecast" if row.get("is_forecast") else "Actual",
                        "Source": data.source_label(str(source_id))
                        if source_id is not None
                        else "—",
                        "Vintage": format_date(row.get("vintage_date")),
                    }
                )
            if rows:
                st.dataframe(pl.DataFrame(rows), hide_index=True, width="stretch")
                if total_rows > 300:
                    st.caption(
                        f"Showing the first 300 of {total_rows} matching observations."
                    )
            else:
                render_empty("No observation rows match the current filters.")
        else:
            render_empty("No observation rows match the current filters.")

    render_quality_and_provenance(ctx, data)


if __name__ == "__main__":
    main()
