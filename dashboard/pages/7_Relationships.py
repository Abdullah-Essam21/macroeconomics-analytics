"""Relationships — read-only Streamlit page."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime

import polars as pl
import streamlit as st

from egypt_macro.dashboard.analytics import (
    DERIVED_RELATIONSHIP_INDICATORS,
    build_relationship_long_frame,
    correlation_matrix,
    pair_analysis,
    relationship_indicator_options,
    relationship_label,
    rolling_pair_correlation,
)
from egypt_macro.dashboard.charts import (
    heatmap_figure,
    relationship_scatter_figure,
    relationship_scatter_trendline_figure,
    relationship_time_figure,
    rolling_correlation_figure,
)
from egypt_macro.dashboard.data import DashboardData
from egypt_macro.dashboard.filters import MODE_ACTUAL, MODE_FORECAST, filter_frame
from egypt_macro.dashboard.formatting import BASIS_LABELS, FREQUENCY_LABELS, format_date
from egypt_macro.dashboard.ui import (
    FilterContext,
    build_filter_context,
    configure_page,
    render_chart,
    render_empty,
    render_page_header,
    render_page_year_slicer,
    render_quality_and_provenance,
    render_sidebar_filters,
    require_data,
)


def _unit_for(data: DashboardData, indicator_code: str) -> str | None:
    indicator = data.indicators.indicators.get(indicator_code)
    if indicator is not None:
        return indicator.unit
    derived = DERIVED_RELATIONSHIP_INDICATORS.get(indicator_code)
    return derived[2] if derived else None


def _source_label(data: DashboardData, source_id: str) -> str:
    if source_id == "derived_kpi":
        return "Derived (KPI engine)"
    return data.source_label(source_id)


def _source_list(data: DashboardData, source_ids: tuple[str, ...]) -> str:
    if not source_ids:
        return "—"
    return ", ".join(_source_label(data, source_id) for source_id in source_ids)


def _as_iso(value: date | datetime | None) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return "—"


def _mode_filter(frame: pl.DataFrame, mode: str) -> pl.DataFrame:
    if frame.is_empty() or "is_forecast" not in frame.columns:
        return frame
    forecast = pl.col("is_forecast").cast(pl.Boolean).fill_null(False)
    if mode == MODE_ACTUAL:
        return frame.filter(~forecast)
    if mode == MODE_FORECAST:
        return frame.filter(forecast)
    return frame


def _correlation_table(
    frame: pl.DataFrame,
    data: DashboardData,
) -> pl.DataFrame:
    if frame.is_empty():
        return pl.DataFrame()
    columns = [
        "Relationship",
        "X",
        "Y",
        "Frequency",
        "Basis",
        "Actual/Forecast",
        "Date range",
        "Paired N",
        "Correlation",
        "Missingness treatment",
        "Source resolution",
    ]
    rows: list[dict[str, str]] = []
    for row in frame.iter_rows(named=True):
        correlation = row.get("correlation")
        rows.append(
            {
                "Relationship": str(row.get("relationship_name") or "—"),
                "X": relationship_label(str(row.get("indicator_x")), data.indicators),
                "Y": relationship_label(str(row.get("indicator_y")), data.indicators),
                "Frequency": FREQUENCY_LABELS.get(str(row.get("freq")), str(row.get("freq"))),
                "Basis": BASIS_LABELS.get(str(row.get("calendar_basis")), str(row.get("calendar_basis"))),
                "Actual/Forecast": "Forecast" if row.get("is_forecast") else "Actual",
                "Date range": (
                    f"{format_date(row.get('date_range_start'))} → "
                    f"{format_date(row.get('date_range_end'))}"
                ),
                "Paired N": str(row.get("paired_observation_count", "—")),
                "Correlation": f"{float(correlation):.3f}" if correlation is not None else "—",
                "Missingness treatment": str(row.get("missingness_treatment") or "—"),
                "Source resolution": str(row.get("source_resolution") or "—"),
            }
        )
    return pl.DataFrame(rows, schema={column: pl.String for column in columns})


def _rolling_table(frame: pl.DataFrame, data: DashboardData) -> pl.DataFrame:
    if frame.is_empty():
        return pl.DataFrame()
    columns = [
        "Relationship",
        "X",
        "Y",
        "Actual/Forecast",
        "Window",
        "Window end",
        "Paired N",
        "Rolling correlation",
    ]
    rows: list[dict[str, str]] = []
    for row in frame.iter_rows(named=True):
        correlation = row.get("rolling_correlation")
        rows.append(
            {
                "Relationship": str(row.get("relationship_name") or "—"),
                "X": relationship_label(str(row.get("indicator_x")), data.indicators),
                "Y": relationship_label(str(row.get("indicator_y")), data.indicators),
                "Actual/Forecast": "Forecast" if row.get("is_forecast") else "Actual",
                "Window": str(row.get("window_periods", "—")),
                "Window end": format_date(row.get("window_end")),
                "Paired N": str(row.get("paired_observation_count", "—")),
                "Rolling correlation": (
                    f"{float(correlation):.3f}" if correlation is not None else "—"
                ),
            }
        )
    return pl.DataFrame(rows, schema={column: pl.String for column in columns})


def _stored_outputs(data: DashboardData, ctx: FilterContext) -> None:
    with st.expander(
        "Stored Gold relationship outputs (relationship_correlations / rolling)",
        expanded=False,
    ):
        selection = ctx.selection
        correlations = data.snapshot.relationship_correlations
        rolling = data.snapshot.relationship_rolling
        if not correlations.is_empty():
            correlations = correlations.filter(
                (pl.col("freq") == selection.frequency)
                & (pl.col("calendar_basis") == ctx.basis)
            )
            correlations = _mode_filter(correlations, selection.mode)
        if not rolling.is_empty():
            rolling = rolling.filter(
                (pl.col("freq") == selection.frequency)
                & (pl.col("calendar_basis") == ctx.basis)
            )
            rolling = _mode_filter(rolling, selection.mode)
        st.markdown("**Stored correlations**")
        corr_table = _correlation_table(correlations, data)
        if corr_table.is_empty():
            st.caption("None for the current frequency, basis and mode.")
        else:
            st.dataframe(corr_table, hide_index=True, width="stretch")
        st.markdown("**Stored rolling correlations**")
        rolling_table = _rolling_table(rolling, data)
        if rolling_table.is_empty():
            st.caption("None for the current frequency, basis and mode.")
        else:
            st.dataframe(rolling_table, hide_index=True, width="stretch")
        st.caption(
            "The stored Gold pairs are fixed at transform time; the X/Y analysis above "
            "computes arbitrary pairs from the same Gold observations on demand."
        )


def main() -> None:
    configure_page("Relationships")
    data = require_data()
    sidebar_selection = render_sidebar_filters(data)
    # The X/Y selectors supersede the sidebar indicator/domain filter; all other
    # global controls (frequency, basis, date range, mode, source) still apply.
    relationship_selection = replace(sidebar_selection, domain=None, indicators=())
    ctx = build_filter_context(data, relationship_selection)
    render_page_header(
        data,
        ctx,
        title="Relationships",
        subtitle=(
            "Analysis tool · pairwise-complete X/Y analysis · paired N reported · "
            "descriptive correlation, not causation"
        ),
    )
    ctx = render_page_year_slicer(ctx, key="relationships")
    relationship_selection = ctx.selection
    st.caption(
        "The X and Y selectors below choose the pair; the sidebar indicator/domain filter "
        "does not restrict them. Frequency, calendar basis, date range, actual/forecast and "
        "source filters still apply."
    )

    long_frame = build_relationship_long_frame(data.snapshot)
    options = relationship_indicator_options(long_frame, data.indicators)
    if not options:
        render_empty("No Gold observations are available for relationship analysis.")
        return
    labels = dict(options)
    codes = [code for code, _label in options]

    default_x = "CPI_INFLATION" if "CPI_INFLATION" in codes else codes[0]
    candidate_y = next(
        (code for code in ("REAL_INTEREST_RATE", "NOMINAL_INTEREST_RATE") if code in codes and code != default_x),
        None,
    )
    if candidate_y is None:
        candidate_y = next((code for code in codes if code != default_x), default_x)
    default_y = candidate_y

    state = st.session_state
    for widget_key in ("relationship_x", "relationship_y"):
        if widget_key in state and state[widget_key] not in codes:
            del state[widget_key]

    left_selector, right_selector = st.columns(2)
    with left_selector:
        x_code = st.selectbox(
            "X",
            options=codes,
            index=codes.index(default_x),
            format_func=lambda code: f"{labels.get(code, code)} ({code})",
            key="relationship_x",
        )
    with right_selector:
        y_code = st.selectbox(
            "Y",
            options=codes,
            index=codes.index(default_y),
            format_func=lambda code: f"{labels.get(code, code)} ({code})",
            key="relationship_y",
        )
    x_code = str(x_code)
    y_code = str(y_code)

    x_label = relationship_label(x_code, data.indicators)
    y_label = relationship_label(y_code, data.indicators)
    x_unit = _unit_for(data, x_code)
    y_unit = _unit_for(data, y_code)

    result = pair_analysis(
        long_frame,
        x_code,
        y_code,
        selection=relationship_selection,
        basis=ctx.basis,
    )

    metric_columns = st.columns(5)
    metric_columns[0].metric("Paired observations (N)", f"{result.paired_observation_count}")
    metric_columns[1].metric(
        "Pearson correlation",
        f"{result.correlation:.3f}" if result.correlation is not None else "—",
    )
    metric_columns[2].metric("X observations", f"{result.x_observation_count}")
    metric_columns[3].metric("Y observations", f"{result.y_observation_count}")
    metric_columns[4].metric(
        "Date range",
        f"{_as_iso(result.date_range_start)} → {_as_iso(result.date_range_end)}",
    )

    scatter_tab, heatmap_tab, rolling_tab = st.tabs(
        ["Scatter & Time", "Correlation Heatmap", "Rolling Correlation"]
    )

    with scatter_tab:
        st.subheader("Scatter / time-aware relationship chart")
        scatter_col, time_col = st.columns(2)
        with scatter_col:
            st.markdown("**Scatter (coloured by period)**")
            render_chart(
                relationship_scatter_figure(
                    result.pairs,
                    x_label=x_label,
                    y_label=y_label,
                    x_unit=x_unit,
                    y_unit=y_unit,
                    height=340,
                ),
                key="relationship_scatter_chart",
            )
        with time_col:
            st.markdown("**Time-aware view (dual axis)**")
            render_chart(
                relationship_time_figure(
                    result.pairs,
                    x_label=x_label,
                    y_label=y_label,
                    x_unit=x_unit,
                    y_unit=y_unit,
                    height=340,
                ),
                key="relationship_time_chart",
            )

        st.subheader("Scatter with descriptive OLS trendline")
        render_chart(
            relationship_scatter_trendline_figure(
                result.pairs,
                x_label=x_label,
                y_label=y_label,
                x_unit=x_unit,
                y_unit=y_unit,
                height=350,
            ),
            key="relationship_trendline_chart",
        )
        st.caption(
            "The dashed OLS line is a descriptive linear fit over pairwise-complete observations; "
            "R² and N are reported on the chart. It is not a causal model or a forecast."
        )

        st.subheader("Correlation | N paired observations | Missingness / source resolution")
        st.caption(
            f"**Paired N:** {result.paired_observation_count} · "
            f"**Pearson r:** {f'{result.correlation:.4f}' if result.correlation is not None else '— (needs N ≥ 2 and non-zero variance)'} · "
            f"**X:** {result.x_observation_count} observed, {result.unpaired_x} unpaired, "
            f"{result.x_missing_values} explicit null value(s) · "
            f"**Y:** {result.y_observation_count} observed, {result.unpaired_y} unpaired, "
            f"{result.y_missing_values} explicit null value(s)"
        )
        st.caption(
            f"X sources: {_source_list(data, result.sources_x)} · latest vintage "
            f"{format_date(result.latest_vintage_x)}  \n"
            f"Y sources: {_source_list(data, result.sources_y)} · latest vintage "
            f"{format_date(result.latest_vintage_y)}"
        )
        st.caption(
            f"Missingness treatment: `{result.missingness_treatment}` · "
            f"Source resolution: `{result.source_resolution}` · "
            f"Frequency: {FREQUENCY_LABELS.get(result.freq, result.freq)} · "
            f"Basis: {BASIS_LABELS.get(result.calendar_basis, result.calendar_basis)}"
        )
        st.caption(
            "Pairs are joined on the full time identity "
            "(period_start, period_end, freq, calendar_basis, fiscal_year, is_forecast) and "
            "pairwise-complete observations only. Missing periods are never interpolated or "
            "forward-filled; calendar and fiscal periods are never joined by year alone."
        )
        if result.paired_observation_count == 0:
            st.warning(
                "No paired observations exist for this selection. Check the frequency, calendar "
                "basis, date range and actual/forecast mode; calendar and fiscal periods are not "
                "merged to create pairs."
            )

    with heatmap_tab:
        st.subheader("Correlation heatmap (pairwise-complete)")
        filtered_long = filter_frame(
            long_frame,
            relationship_selection,
            basis=ctx.basis,
        )
        if filtered_long.is_empty() or "indicator_code" not in filtered_long.columns:
            render_empty("No observations are available for a correlation heatmap.")
        else:
            observed_codes = {
                str(value)
                for value in filtered_long.filter(pl.col("value").is_not_null())[
                    "indicator_code"
                ].unique().to_list()
            }
            heatmap_options = [code for code in codes if code in observed_codes]
            if not heatmap_options:
                render_empty("No observed indicators are available for a correlation heatmap.")
            else:
                heatmap_label_map = dict(labels)
                featured_heatmap = [
                    code
                    for code in (
                        "CPI_INFLATION",
                        "NOMINAL_INTEREST_RATE",
                        "REAL_INTEREST_RATE",
                        "EXACT_EX_POST_REAL_RATE",
                        "GDP_REAL_GROWTH",
                        "UNEMPLOYMENT_RATE",
                        "EXCHANGE_RATE_EGP_USD",
                        "GOV_BALANCE_GDP",
                    )
                    if code in heatmap_options
                ]
                if not featured_heatmap:
                    featured_heatmap = heatmap_options[:6]
                heatmap_key = "relationship_heatmap_indicators"
                state = st.session_state
                if heatmap_key not in state:
                    state[heatmap_key] = featured_heatmap
                else:
                    current = state[heatmap_key]
                    if not isinstance(current, (list, tuple)):
                        state[heatmap_key] = featured_heatmap
                    else:
                        kept = [code for code in current if code in heatmap_options]
                        if kept != list(current):
                            if not kept and list(current):
                                kept = featured_heatmap
                            state[heatmap_key] = kept
                heatmap_codes = st.multiselect(
                    "Indicators in correlation heatmap",
                    options=heatmap_options,
                    format_func=lambda code: f"{heatmap_label_map.get(code, code)} ({code})",
                    key=heatmap_key,
                    help=(
                        "Page-level slicer for the correlation heatmap. Correlations are "
                        "pairwise-complete Pearson correlations on the current basis and filters."
                    ),
                )
                heatmap_codes = [str(code) for code in heatmap_codes]
                if not heatmap_codes:
                    render_empty("Select at least one indicator to draw the correlation heatmap.")
                else:
                    matrix = correlation_matrix(
                        filtered_long,
                        heatmap_codes,
                    )
                    render_chart(
                        heatmap_figure(
                            matrix,
                            labels=heatmap_label_map,
                            title="Pairwise-complete Pearson correlation matrix",
                            height=max(320, 42 * len(heatmap_codes) + 160),
                        ),
                        key="relationship_correlation_heatmap_chart",
                    )
                    st.caption(
                        "Values range from -1 to +1; blank cells indicate no overlapping "
                        "pairwise-complete observations (never zero). Heatmap colours are descriptive."
                    )

    with rolling_tab:
        st.subheader("Rolling correlation")
        if result.paired_observation_count >= 3:
            rolling_window = st.selectbox(
                "Rolling window (paired periods)",
                options=[3, 5, 8],
                index=0,
                key="relationship_rolling_window",
                help="Full windows only; partial windows are never filled.",
            )
            window = int(rolling_window)
            rolling_frame = rolling_pair_correlation(result.pairs, window=window)
            if rolling_frame.is_empty() or rolling_frame["rolling_correlation"].drop_nulls().is_empty():
                render_empty(
                    f"Need at least {window} paired observations for a rolling correlation; "
                    f"{result.paired_observation_count} paired observation(s) available."
                )
            else:
                render_chart(
                    rolling_correlation_figure(
                        rolling_frame,
                        window=window,
                        height=300,
                    ),
                    key="relationship_rolling_correlation_chart",
                )
                st.caption(
                    f"Rolling Pearson correlation over full windows of {window} paired observation(s); "
                    "partial windows are not shown."
                )
        else:
            render_empty(
                "At least 3 paired observations are required for a rolling correlation "
                f"(currently {result.paired_observation_count})."
            )

    _stored_outputs(data, ctx)
    render_quality_and_provenance(ctx, data)


if __name__ == "__main__":
    main()
