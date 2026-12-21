"""Plotly chart builders for the read-only Streamlit pages (spec §5.2).

Every chart is built from the already-filtered Gold frames.  Rules enforced
here:

* missing periods are *not* bridged: series are split into contiguous
  segments and each trace uses ``connectgaps=False``;
* forecasts are dashed and actuals solid, rendered as separate traces;
* period labels come from ``period_label`` so ``FY2024`` never renders as
  ``2024``;
* nothing interpolates, forward-fills or fabricates a value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import plotly.graph_objects as go
import polars as pl

from egypt_macro.dashboard.analytics import (
    align_series_by_period,
    fx_regimes_overlapping,
    index_to_base,
    ols_trendline,
)
from egypt_macro.dashboard.formatting import format_value, period_label

__all__ = [
    "PALETTE",
    "ChartSeries",
    "bar_figure",
    "build_line_figure",
    "empty_figure",
    "fx_regime_figure",
    "heatmap_figure",
    "histogram_figure",
    "indexed_figure",
    "ranking_figure",
    "relationship_scatter_figure",
    "relationship_scatter_trendline_figure",
    "relationship_time_figure",
    "rolling_correlation_figure",
    "rolling_figure",
    "stacked_figure",
    "waterfall_figure",
]

PALETTE: tuple[str, ...] = (
    "#1f77b4",
    "#d62728",
    "#2ca02c",
    "#ff7f0e",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#17becf",
    "#bcbd22",
    "#7f7f7f",
)


@dataclass(frozen=True)
class ChartSeries:
    """One logical line series plotted by :func:`build_line_figure`."""

    frame: pl.DataFrame
    name: str
    value_column: str = "value"
    unit: str | None = None
    label_column: str = "period_label"
    source_column: str = "source_id"
    secondary: bool = False
    color: str | None = None
    show_legend: bool = True


def _as_date(value: Any) -> date | None:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return None


def _hover_date(value: Any) -> str:
    day = _as_date(value)
    return day.isoformat() if day is not None else "—"


def _row_period(row: dict[str, Any], label_column: str) -> str:
    label = row.get(label_column) if label_column else None
    if label:
        return str(label)
    try:
        return period_label(row)
    except Exception:
        return _hover_date(row.get("period_end"))


def _segments(
    frame: pl.DataFrame,
    *,
    value_column: str,
    label_column: str,
    source_column: str,
    unit: str | None,
) -> list[dict[str, Any]]:
    """Split observed rows into contiguous, style-homogeneous segments."""
    if frame.is_empty() or value_column not in frame.columns:
        return []
    if "period_end" not in frame.columns:
        return []

    usable = frame.filter(pl.col(value_column).is_not_null())
    if usable.is_empty():
        return []
    sort_columns = [column for column in ("period_end", "period_start") if column in usable.columns]
    if "is_forecast" in usable.columns:
        sort_columns.append("is_forecast")
    if sort_columns:
        usable = usable.sort(sort_columns, nulls_last=True)

    segments: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    previous_end: date | None = None
    previous_start: date | None = None

    for row in usable.iter_rows(named=True):
        value = row.get(value_column)
        if value is None:
            continue
        x_date = _as_date(row.get("period_end")) or _as_date(row.get("period_start"))
        if x_date is None:
            continue
        start = _as_date(row.get("period_start")) or x_date
        forecast = bool(row.get("is_forecast")) if row.get("is_forecast") is not None else False
        source = row.get(source_column) if source_column else None
        label = _row_period(row, label_column)
        numeric = float(value)
        formatted = format_value(numeric, unit)
        vintage = row.get("vintage_date")
        point = {
            "x": x_date,
            "x_text": _hover_date(x_date),
            "y": numeric,
            "label": label,
            "formatted": formatted,
            "status": "Forecast" if forecast else "Actual",
            "source": str(source) if source is not None else "—",
            "vintage": _hover_date(vintage) if vintage is not None else "—",
            "forecast": forecast,
            "start": start,
            "end": x_date,
        }

        is_gap = False
        if previous_end is not None and current is not None:
            if start > previous_end + timedelta(days=1):
                is_gap = True
            elif previous_start is not None and previous_end is not None and start == previous_start:
                # Duplicate period coordinates must not be merged silently.
                is_gap = True
        style_changed = current is not None and forecast != bool(current["forecast"])

        if current is None or is_gap or style_changed:
            current = {
                "forecast": forecast,
                "points": [],
            }
            segments.append(current)
        current["points"].append(point)
        previous_end = x_date
        previous_start = start

    return segments


def _add_series_traces(
    fig: go.Figure,
    series: ChartSeries,
    *,
    color: str,
    legend_seen: set[tuple[str, bool]],
) -> None:
    segments = _segments(
        series.frame,
        value_column=series.value_column,
        label_column=series.label_column,
        source_column=series.source_column,
        unit=series.unit,
    )
    if not segments:
        return
    yaxis = "y2" if series.secondary else "y"

    for segment in segments:
        points = segment["points"]
        forecast = bool(segment["forecast"])
        trace_name = f"{series.name} (forecast)" if forecast else series.name
        legend_key = (series.name, forecast)
        show = bool(series.show_legend) and legend_key not in legend_seen
        legend_seen.add(legend_key)
        xs = [point["x"] for point in points]
        customdata = [
            [
                point["label"],
                point["formatted"],
                point["status"],
                point["source"],
                point["vintage"],
            ]
            for point in points
        ]
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=[point["y"] for point in points],
                mode="lines+markers",
                name=trace_name,
                legendgroup=f"{series.name}:{'forecast' if forecast else 'actual'}",
                showlegend=show,
                connectgaps=False,
                line=dict(
                    color=color,
                    width=2.0 if forecast else 2.4,
                    dash="dash" if forecast else "solid",
                ),
                marker=dict(color=color, size=4),
                customdata=customdata,
                hovertemplate=(
                    "%{customdata[0]}"
                    "<br><b>%{customdata[1]}</b>"
                    " · %{customdata[2]}"
                    "<br>Source: %{customdata[3]}"
                    " · Vintage: %{customdata[4]}"
                    "<extra></extra>"
                ),
                yaxis=yaxis,
            )
        )


def _data_bounds(series_list: list[ChartSeries]) -> tuple[date | None, date | None]:
    starts: list[date] = []
    ends: list[date] = []
    for series in series_list:
        frame = series.frame
        if frame.is_empty():
            continue
        for column, bucket in (("period_start", starts), ("period_end", ends)):
            if column not in frame.columns:
                continue
            for value in frame[column].to_list():
                day = _as_date(value)
                if day is not None:
                    bucket.append(day)
    if not starts or not ends:
        return None, None
    return min(starts), max(ends)


def _add_regime_overlays(
    fig: go.Figure,
    fx_regimes: pl.DataFrame,
    *,
    x_start: date | None,
    x_end: date | None,
) -> None:
    if fx_regimes.is_empty() or "start_date" not in fx_regimes.columns:
        return
    regimes = fx_regimes_overlapping(fx_regimes, x_start, x_end)
    if regimes.is_empty():
        return
    data_start = x_start or min(_as_date(value) for value in regimes["start_date"].to_list() if _as_date(value))
    ends = [_as_date(value) for value in regimes["end_date"].to_list() if _as_date(value)]
    data_end = x_end or (max(ends) if ends else date.today())

    shapes: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    for index, row in enumerate(regimes.iter_rows(named=True)):
        start = _as_date(row.get("start_date"))
        if start is None:
            continue
        end = _as_date(row.get("end_date")) or data_end
        clip_start = max(start, data_start) if data_start is not None else start
        clip_end = min(end, data_end) if data_end is not None else end
        if clip_end < clip_start:
            continue
        fill = "#64748b" if index % 2 == 0 else "#94a3b8"
        shapes.append(
            dict(
                type="rect",
                xref="x",
                yref="paper",
                x0=clip_start,
                x1=clip_end,
                y0=0.0,
                y1=1.0,
                fillcolor=fill,
                opacity=0.10,
                layer="below",
                line_width=0,
            )
        )
        midpoint = clip_start + (clip_end - clip_start) / 2
        label = str(row.get("label") or row.get("regime_id") or "").replace("_", " ")
        annotations.append(
            dict(
                x=midpoint,
                y=1.07,
                xref="x",
                yref="paper",
                text=label,
                showarrow=False,
                font=dict(size=8, color="#475569"),
                yanchor="bottom",
            )
        )
    if shapes:
        fig.update_layout(shapes=shapes)
    if annotations:
        fig.update_layout(annotations=annotations)


def build_line_figure(
    series_list: list[ChartSeries] | tuple[ChartSeries, ...],
    *,
    title: str | None = None,
    y_title: str | None = None,
    secondary_y_title: str | None = None,
    height: int = 360,
    fx_regimes: pl.DataFrame | None = None,
    show_legend: bool | None = None,
) -> go.Figure:
    """Build a gap-aware line chart with forecast styling and optional regimes."""
    fig = go.Figure()
    legend_seen: set[tuple[str, bool]] = set()
    has_secondary = False
    for index, series in enumerate(series_list):
        color = series.color or PALETTE[index % len(PALETTE)]
        _add_series_traces(
            fig,
            series,
            color=color,
            legend_seen=legend_seen,
        )
        if series.secondary:
            has_secondary = True

    if not fig.data:
        return empty_figure("No observations match the current filters.", height=height)

    show = True if show_legend is None else show_legend
    layout: dict[str, Any] = dict(
        title=dict(text=title or "", x=0.0, font=dict(size=15)),
        height=height,
        margin=dict(l=48, r=48 if has_secondary else 20, t=64 if fx_regimes is not None else 48, b=40),
        template="plotly_white",
        hovermode="closest",
        showlegend=show and len(legend_seen) > 0,
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, x=0.0, font=dict(size=11)),
        yaxis=dict(title=y_title, zeroline=True, zerolinecolor="#e2e8f0"),
        xaxis=dict(title=None),
    )
    if has_secondary:
        layout["yaxis2"] = dict(
            title=secondary_y_title,
            overlaying="y",
            side="right",
            showgrid=False,
            zeroline=False,
        )
    fig.update_layout(**layout)

    if fx_regimes is not None and not fx_regimes.is_empty():
        data_start, data_end = _data_bounds(list(series_list))
        _add_regime_overlays(fig, fx_regimes, x_start=data_start, x_end=data_end)
    return fig


def empty_figure(message: str, *, height: int = 240) -> go.Figure:
    """Return a chart placeholder that states why there is nothing to draw."""
    fig = go.Figure()
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=20, b=20),
        template="plotly_white",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        annotations=[
            dict(
                text=message,
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=13, color="#64748b"),
            )
        ],
    )
    return fig


def fx_regime_figure(
    series_list: list[ChartSeries] | tuple[ChartSeries, ...],
    fx_regimes: pl.DataFrame,
    *,
    title: str | None = None,
    y_title: str | None = None,
    secondary_y_title: str | None = None,
    height: int = 380,
) -> go.Figure:
    """Line chart with FX regime background bands and annotations."""
    return build_line_figure(
        series_list,
        title=title,
        y_title=y_title,
        secondary_y_title=secondary_y_title,
        height=height,
        fx_regimes=fx_regimes,
    )


def histogram_figure(
    values: list[float] | tuple[float, ...],
    *,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str = "Observed periods",
    nbins: int = 12,
    color: str = PALETTE[0],
    height: int = 320,
) -> go.Figure:
    """Histogram of observed values only (no synthetic bins/values)."""
    clean = [float(value) for value in values if value is not None]
    if not clean:
        return empty_figure("No observed values to summarise.", height=height)
    fig = go.Figure(
        go.Histogram(
            x=clean,
            nbinsx=max(1, nbins),
            marker=dict(color=color, line=dict(color="white", width=1)),
            name="Observed periods",
        )
    )
    fig.update_layout(
        title=dict(text=title or "", x=0.0, font=dict(size=15)),
        height=height,
        margin=dict(l=48, r=20, t=48, b=44),
        template="plotly_white",
        showlegend=False,
        xaxis=dict(title=x_title or ""),
        yaxis=dict(title=y_title, rangemode="tozero"),
        bargap=0.08,
    )
    return fig


def rolling_figure(
    frame: pl.DataFrame,
    value_column: str,
    *,
    window: int,
    unit: str | None = None,
    title: str | None = None,
    y_title: str | None = None,
    color: str = PALETTE[0],
    height: int = 340,
) -> go.Figure:
    """Observed series with full-window rolling mean and standard deviation."""
    if frame.is_empty() or value_column not in frame.columns:
        return empty_figure("No observations for rolling statistics.", height=height)
    series = [
        ChartSeries(
            frame=frame,
            name="Observed",
            value_column=value_column,
            unit=unit,
            color=color,
        ),
        ChartSeries(
            frame=frame,
            name=f"Rolling mean ({window})",
            value_column="rolling_mean",
            unit=unit,
            color=PALETTE[3],
            show_legend=True,
        ),
        ChartSeries(
            frame=frame,
            name=f"Rolling std ({window})",
            value_column="rolling_std",
            unit=unit,
            color=PALETTE[4],
            show_legend=True,
        ),
    ]
    return build_line_figure(
        series,
        title=title,
        y_title=y_title,
        height=height,
    )


def relationship_scatter_figure(
    pairs: pl.DataFrame,
    *,
    x_label: str,
    y_label: str,
    x_unit: str | None = None,
    y_unit: str | None = None,
    title: str | None = None,
    height: int = 360,
) -> go.Figure:
    """Scatter of pairwise-complete X/Y observations coloured by period."""
    if pairs.is_empty():
        return empty_figure("No paired observations for the current selection.", height=height)
    rows = pairs.filter(
        pl.col("x_value").is_not_null() & pl.col("y_value").is_not_null()
    )
    if rows.is_empty():
        return empty_figure("No paired observations for the current selection.", height=height)

    xs: list[float] = []
    ys: list[float] = []
    customdata: list[list[str]] = []
    years: list[float] = []
    for row in rows.iter_rows(named=True):
        x_value = float(row["x_value"])
        y_value = float(row["y_value"])
        period_end = _as_date(row.get("period_end"))
        period_name = row.get("period_label") or (
            period_end.isoformat() if period_end is not None else "—"
        )
        xs.append(x_value)
        ys.append(y_value)
        years.append(float(period_end.year) if period_end is not None else 0.0)
        customdata.append(
            [
                str(period_name),
                format_value(x_value, x_unit),
                format_value(y_value, y_unit),
                str(row.get("source_x") or "—"),
                str(row.get("source_y") or "—"),
            ]
        )

    marker: dict[str, Any] = dict(
        size=9,
        color=years,
        colorscale="Viridis",
        showscale=True,
        colorbar=dict(title=dict(text="Period"), thickness=12),
        line=dict(color="white", width=1),
    )
    fig = go.Figure(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers",
            marker=marker,
            customdata=customdata,
            hovertemplate=(
                "%{customdata[0]}"
                f"<br>{x_label}: %{{customdata[1]}}"
                f"<br>{y_label}: %{{customdata[2]}}"
                "<br>Sources: %{customdata[3]} / %{customdata[4]}"
                "<extra></extra>"
            ),
            name="Paired observations",
        )
    )
    fig.update_layout(
        title=dict(text=title or "", x=0.0, font=dict(size=15)),
        height=height,
        margin=dict(l=56, r=20, t=48, b=48),
        template="plotly_white",
        showlegend=False,
        xaxis=dict(title=x_label, zeroline=True, zerolinecolor="#e2e8f0"),
        yaxis=dict(title=y_label, zeroline=True, zerolinecolor="#e2e8f0"),
    )
    return fig


def relationship_time_figure(
    pairs: pl.DataFrame,
    *,
    x_label: str,
    y_label: str,
    x_unit: str | None = None,
    y_unit: str | None = None,
    title: str | None = None,
    height: int = 360,
) -> go.Figure:
    """Time-aware dual-axis view of paired X and Y observations."""
    if pairs.is_empty():
        return empty_figure("No paired observations for the current selection.", height=height)
    series = [
        ChartSeries(
            frame=pairs,
            name=x_label,
            value_column="x_value",
            unit=x_unit,
            source_column="source_x",
            secondary=False,
            color=PALETTE[0],
        ),
        ChartSeries(
            frame=pairs,
            name=y_label,
            value_column="y_value",
            unit=y_unit,
            source_column="source_y",
            secondary=True,
            color=PALETTE[1],
        ),
    ]
    return build_line_figure(
        series,
        title=title,
        y_title=x_label,
        secondary_y_title=y_label,
        height=height,
    )


def rolling_correlation_figure(
    pairs: pl.DataFrame,
    *,
    window: int,
    title: str | None = None,
    height: int = 320,
) -> go.Figure:
    """Rolling Pearson correlation over paired observations (full windows only)."""
    if pairs.is_empty() or "rolling_correlation" not in pairs.columns:
        return empty_figure(
            f"Not enough paired observations for a {window}-period rolling correlation.",
            height=height,
        )
    series = [
        ChartSeries(
            frame=pairs,
            name=f"Rolling correlation ({window})",
            value_column="rolling_correlation",
            unit="ratio",
            color=PALETTE[4],
            show_legend=True,
        )
    ]
    fig = build_line_figure(
        series,
        title=title,
        y_title="Correlation",
        height=height,
        show_legend=False,
    )
    if fig.data:
        fig.update_yaxes(range=[-1.05, 1.05], zeroline=True)
    return fig


def _hex_to_rgba(color: str, alpha: float) -> str:
    value = color.lstrip("#")
    if len(value) == 3:
        value = "".join(character * 2 for character in value)
    try:
        red, green, blue = (int(value[index : index + 2], 16) for index in (0, 2, 4))
    except ValueError:
        return color
    return f"rgba({red}, {green}, {blue}, {alpha})"


def bar_figure(
    frame: pl.DataFrame,
    value_column: str = "value",
    *,
    name: str = "Observed",
    unit: str | None = None,
    title: str | None = None,
    x_title: str | None = None,
    y_title: str | None = None,
    color: str = PALETTE[0],
    negative_color: str = PALETTE[1],
    height: int = 340,
    horizontal: bool = False,
    sort_descending: bool = False,
    top_n: int | None = None,
    color_by_sign: bool = False,
    label_column: str = "period_label",
    show_values: bool = False,
) -> go.Figure:
    """Bar chart of observed periods with explicit forecast styling.

    Forecast bars keep the same colour family but use a hatched pattern and
    reduced opacity; null values are omitted (never drawn as zero).  Missing
    periods are simply absent.  Period labels remain basis-aware.
    """
    if frame.is_empty() or value_column not in frame.columns:
        return empty_figure("No observed values to chart.", height=height)
    usable = frame.filter(pl.col(value_column).is_not_null())
    if usable.is_empty():
        return empty_figure("No observed values to chart.", height=height)
    if "period_end" in usable.columns:
        usable = usable.sort(["period_end"], nulls_last=True)
    rows: list[dict[str, Any]] = []
    for row in usable.iter_rows(named=True):
        numeric = float(row[value_column])
        if not math.isfinite(numeric):
            continue
        label_value = row.get(label_column) if label_column else None
        label = str(label_value) if label_value else _row_period(row, label_column or "")
        forecast = bool(row.get("is_forecast")) if row.get("is_forecast") is not None else False
        source = row.get("source_id")
        vintage = row.get("vintage_date")
        rows.append(
            {
                "label": label,
                "value": numeric,
                "formatted": format_value(numeric, unit),
                "forecast": forecast,
                "source": str(source) if source is not None else "—",
                "vintage": _hover_date(vintage) if vintage is not None else "—",
            }
        )
    if not rows:
        return empty_figure("No observed values to chart.", height=height)
    if sort_descending:
        rows = sorted(rows, key=lambda item: item["value"], reverse=True)
        if top_n is not None:
            rows = rows[: max(0, int(top_n))]
        if horizontal:
            rows = list(reversed(rows))
    rows = list(reversed(rows)) if horizontal and not sort_descending else rows
    actual = [row for row in rows if not row["forecast"]]
    forecast_rows = [row for row in rows if row["forecast"]]
    fig = go.Figure()

    def _add(selected: list[dict[str, Any]], *, forecast: bool) -> None:
        if not selected:
            return
        if color_by_sign:
            colors = [
                color if row["value"] >= 0 else negative_color for row in selected
            ]
        else:
            colors = [color] * len(selected)
        customdata = [
            [row["label"], row["formatted"], "Forecast" if forecast else "Actual", row["source"], row["vintage"]]
            for row in selected
        ]
        marker: dict[str, Any] = dict(color=colors, line=dict(color="white", width=1))
        if forecast:
            marker["pattern"] = dict(shape="/", fgcolor="white", size=6)
            marker["opacity"] = 0.65
        kwargs: dict[str, Any] = dict(
            name=f"{name} (forecast)" if forecast else name,
            marker=marker,
            customdata=customdata,
            hovertemplate=(
                "%{customdata[0]}"
                "<br><b>%{customdata[1]}</b>"
                " · %{customdata[2]}"
                "<br>Source: %{customdata[3]}"
                " · Vintage: %{customdata[4]}"
                "<extra></extra>"
            ),
            showlegend=bool(forecast_rows),
        )
        if show_values:
            kwargs["text"] = [row["formatted"] for row in selected]
            kwargs["textposition"] = "outside"
        if horizontal:
            kwargs["x"] = [row["value"] for row in selected]
            kwargs["y"] = [row["label"] for row in selected]
            kwargs["orientation"] = "h"
        else:
            kwargs["x"] = [row["label"] for row in selected]
            kwargs["y"] = [row["value"] for row in selected]
        fig.add_trace(go.Bar(**kwargs))

    _add(actual, forecast=False)
    _add(forecast_rows, forecast=True)
    if not fig.data:
        return empty_figure("No observed values to chart.", height=height)
    category_title = x_title
    value_title = y_title
    if horizontal:
        xaxis = dict(title=value_title, zeroline=True, zerolinecolor="#e2e8f0")
        yaxis = dict(title=category_title, type="category", automargin=True)
    else:
        xaxis = dict(title=category_title, type="category")
        yaxis = dict(title=value_title, zeroline=True, zerolinecolor="#e2e8f0")
    fig.update_layout(
        title=dict(text=title or "", x=0.0, font=dict(size=15)),
        height=height,
        margin=dict(l=56 if horizontal else 48, r=24, t=48, b=48),
        template="plotly_white",
        showlegend=bool(forecast_rows),
        legend=dict(orientation="h", yanchor="bottom", y=-0.25, x=0.0, font=dict(size=11)),
        xaxis=xaxis,
        yaxis=yaxis,
        bargap=0.18,
    )
    return fig


def ranking_figure(
    frame: pl.DataFrame,
    value_column: str = "value",
    *,
    name: str = "Latest value",
    unit: str | None = None,
    title: str | None = None,
    category_title: str | None = None,
    value_title: str | None = None,
    top_n: int | None = 10,
    color: str = PALETTE[0],
    label_column: str = "period_label",
    height: int = 340,
) -> go.Figure:
    """Horizontal ranking bar chart (largest at the top)."""
    if frame.is_empty() or value_column not in frame.columns:
        return empty_figure("No observed values to rank.", height=height)
    if frame.filter(pl.col(value_column).is_not_null()).is_empty():
        return empty_figure("No observed values to rank.", height=height)
    return bar_figure(
        frame,
        value_column,
        name=name,
        unit=unit,
        title=title,
        x_title=category_title,
        y_title=value_title,
        color=color,
        height=height,
        horizontal=True,
        sort_descending=True,
        top_n=top_n,
        label_column=label_column,
    )


def stacked_figure(
    series_list: list[ChartSeries] | tuple[ChartSeries, ...],
    *,
    kind: str = "area",
    title: str | None = None,
    y_title: str | None = None,
    height: int = 380,
    require_complete: bool = True,
) -> go.Figure:
    """Stacked area or bar chart over complete shared periods.

    Components are aligned on the full period identity.  With
    ``require_complete=True`` only periods where every component is observed
    are shown, so a missing component is never silently treated as zero.
    Gaps are not bridged; forecast segments are dashed / hatched and labelled.
    """
    if kind not in {"area", "bar"}:
        raise ValueError("kind must be 'area' or 'bar'")
    if not series_list:
        return empty_figure("No observations match the current filters.", height=height)
    names: list[str] = []
    inputs: dict[str, pl.DataFrame] = {}
    unit_by_name: dict[str, str | None] = {}
    for index, series in enumerate(series_list):
        if series.frame.is_empty() or series.value_column not in series.frame.columns:
            continue
        unique_name = series.name if series.name not in inputs else f"{series.name} ({index + 1})"
        frame = series.frame
        if series.value_column != "value":
            frame = frame.with_columns(pl.col(series.value_column).alias("value"))
        inputs[unique_name] = frame
        names.append(unique_name)
        unit_by_name[unique_name] = series.unit
    if not inputs:
        return empty_figure("No observations match the current filters.", height=height)
    aligned = align_series_by_period(inputs, value_column="value")
    if aligned.is_empty():
        return empty_figure("No observations match the current filters.", height=height)
    if require_complete:
        condition = pl.lit(True)
        for name in names:
            condition = condition & pl.col(name).is_not_null()
        aligned = aligned.filter(condition)
        if aligned.is_empty():
            return empty_figure(
                "No complete periods with all components observed.",
                height=height,
            )
    aligned = aligned.sort(["period_end", "is_forecast"])
    labels = []
    for row in aligned.iter_rows(named=True):
        label = str(row.get("period_label") or _hover_date(row.get("period_end")))
        if row.get("is_forecast"):
            label = f"{label} (forecast)"
        labels.append(label)
    dates = [row.get("period_end") for row in aligned.iter_rows(named=True)]
    tickvals = [day for day in dates if day is not None]
    ticktext = [labels[index] for index, day in enumerate(dates) if day is not None]
    fig = go.Figure()
    legend_seen: set[str] = set()
    for index, name in enumerate(names):
        color = PALETTE[index % len(PALETTE)]
        if kind == "bar":
            for forecast in (False, True):
                selected_rows = [
                    row
                    for row in aligned.iter_rows(named=True)
                    if bool(row.get("is_forecast")) is forecast
                ]
                if not selected_rows:
                    continue
                xs = [row.get("period_end") for row in selected_rows]
                ys = [row.get(name) for row in selected_rows]
                customdata = [
                    [
                        f"{row.get('period_label')}"
                        f"{' (forecast)' if row.get('is_forecast') else ''}",
                        format_value(row.get(name), unit_by_name.get(name)),
                        "Forecast" if row.get("is_forecast") else "Actual",
                    ]
                    for row in selected_rows
                ]
                trace_name = f"{name} (forecast)" if forecast else name
                show = trace_name not in legend_seen
                legend_seen.add(trace_name)
                marker: dict[str, Any] = dict(color=color, line=dict(color="white", width=1))
                if forecast:
                    marker["pattern"] = dict(shape="/", fgcolor="white", size=6)
                    marker["opacity"] = 0.65
                fig.add_trace(
                    go.Bar(
                        x=xs,
                        y=ys,
                        name=trace_name,
                        marker=marker,
                        customdata=customdata,
                        hovertemplate=(
                            "%{customdata[0]}"
                            f"<br>{name}: <b>%{{customdata[1]}}</b>"
                            " · %{customdata[2]}"
                            "<extra></extra>"
                        ),
                        showlegend=show,
                    )
                )
        else:
            component_frame = aligned.select(
                "period_start",
                "period_end",
                "freq",
                "calendar_basis",
                "fiscal_year",
                "is_forecast",
                "period_label",
                pl.col(name).alias("component_value"),
            )
            segments = _segments(
                component_frame,
                value_column="component_value",
                label_column="period_label",
                source_column="",
                unit=unit_by_name.get(name),
            )
            for segment in segments:
                points = segment["points"]
                if not points:
                    continue
                forecast = bool(segment["forecast"])
                trace_name = f"{name} (forecast)" if forecast else name
                show = trace_name not in legend_seen
                legend_seen.add(trace_name)
                fig.add_trace(
                    go.Scatter(
                        x=[point["x"] for point in points],
                        y=[point["y"] for point in points],
                        mode="lines",
                        name=trace_name,
                        legendgroup=f"{name}:{'forecast' if forecast else 'actual'}",
                        showlegend=show,
                        stackgroup="one",
                        connectgaps=False,
                        line=dict(
                            color=color,
                            width=2.0 if forecast else 2.2,
                            dash="dash" if forecast else "solid",
                        ),
                        fillcolor=_hex_to_rgba(color, 0.25 if forecast else 0.45),
                        customdata=[
                            [point["label"], point["formatted"], point["status"]]
                            for point in points
                        ],
                        hovertemplate=(
                            "%{customdata[0]}"
                            f"<br>{name}: <b>%{{customdata[1]}}</b>"
                            " · %{customdata[2]}"
                            "<extra></extra>"
                        ),
                    )
                )
    if not fig.data:
        return empty_figure("No observations match the current filters.", height=height)
    fig.update_layout(
        title=dict(text=title or "", x=0.0, font=dict(size=15)),
        height=height,
        margin=dict(l=48, r=20, t=48, b=64),
        template="plotly_white",
        barmode="stack",
        hovermode="closest",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, x=0.0, font=dict(size=11)),
        xaxis=dict(
            title=None,
            type="date",
            tickmode="array",
            tickvals=tickvals,
            ticktext=ticktext,
        ),
        yaxis=dict(title=y_title, zeroline=True, zerolinecolor="#e2e8f0"),
    )
    return fig


def indexed_figure(
    series_list: list[ChartSeries] | tuple[ChartSeries, ...],
    *,
    base_period: str | int,
    title: str | None = None,
    y_title: str = "Index (base = 100)",
    height: int = 360,
) -> go.Figure:
    """Indexed line chart rebased to 100 at one observed period per series."""
    indexed: list[ChartSeries] = []
    for index, series in enumerate(series_list):
        frame = index_to_base(series.frame, series.value_column, base_period=base_period)
        if frame.is_empty() or "indexed_value" not in frame.columns:
            continue
        if frame["indexed_value"].drop_nulls().is_empty():
            continue
        indexed.append(
            ChartSeries(
                frame=frame,
                name=f"{series.name} (index)",
                value_column="indexed_value",
                unit="index",
                label_column=series.label_column,
                source_column=series.source_column,
                color=series.color or PALETTE[index % len(PALETTE)],
            )
        )
    if not indexed:
        return empty_figure(
            f"No series has an observed value for the base period {base_period}.",
            height=height,
        )
    return build_line_figure(indexed, title=title, y_title=y_title, height=height)


def heatmap_figure(
    matrix: pl.DataFrame,
    *,
    labels: dict[str, str] | None = None,
    title: str | None = None,
    height: int = 420,
    colorscale: str = "RdBu",
    zmin: float = -1.0,
    zmax: float = 1.0,
) -> go.Figure:
    """Correlation-matrix heatmap; null correlations render blank."""
    if matrix.is_empty() or "indicator_code" not in matrix.columns:
        return empty_figure("No correlation matrix is available for this selection.", height=height)
    codes = [column for column in matrix.columns if column != "indicator_code"]
    if not codes:
        return empty_figure("No correlation matrix is available for this selection.", height=height)
    row_codes = [str(code) for code in matrix["indicator_code"].to_list()]
    lookup = labels or {}
    x_labels = [lookup.get(code, code) for code in codes]
    y_labels = [lookup.get(code, code) for code in row_codes]
    z: list[list[float]] = []
    text: list[list[str]] = []
    has_value = False
    for row_code in row_codes:
        row_values: list[float] = []
        row_text: list[str] = []
        matching = matrix.filter(pl.col("indicator_code") == row_code)
        row = matching.row(0, named=True) if matching.height else {}
        for column in codes:
            value = row.get(column)
            if value is None or not math.isfinite(float(value)):
                row_values.append(float("nan"))
                row_text.append("")
            else:
                numeric = float(value)
                row_values.append(numeric)
                row_text.append(f"{numeric:.2f}")
                has_value = True
        z.append(row_values)
        text.append(row_text)
    if not has_value:
        return empty_figure("No pairwise-complete correlations are available.", height=height)
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=x_labels,
            y=y_labels,
            text=text,
            texttemplate="%{text}",
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            zmid=0.0,
            reversescale=True,
            colorbar=dict(title=dict(text="Correlation"), thickness=12),
            hovertemplate="%{y} x %{x}: %{z:.3f}<extra></extra>",
            hoverongaps=False,
        )
    )
    fig.update_layout(
        title=dict(text=title or "", x=0.0, font=dict(size=15)),
        height=height,
        margin=dict(l=120, r=24, t=56, b=120),
        template="plotly_white",
        xaxis=dict(tickangle=-35, side="bottom"),
        yaxis=dict(autorange="reversed", automargin=True),
    )
    return fig


def waterfall_figure(
    steps: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    *,
    title: str | None = None,
    y_title: str | None = None,
    unit: str | None = None,
    height: int = 360,
) -> go.Figure:
    """Waterfall / bridge chart; every step must have an observed value."""
    if not steps:
        return empty_figure("No complete period is available for the waterfall.", height=height)
    labels: list[str] = []
    values: list[float] = []
    measures: list[str] = []
    texts: list[str] = []
    has_forecast = False
    for step in steps:
        value = step.get("value")
        if value is None:
            return empty_figure(
                "A waterfall requires observed values for every step.",
                height=height,
            )
        numeric = float(value)
        if not math.isfinite(numeric):
            return empty_figure(
                "A waterfall requires observed values for every step.",
                height=height,
            )
        label = str(step.get("label") or "")
        forecast = bool(step.get("is_forecast"))
        if forecast:
            label = f"{label} (forecast)"
            has_forecast = True
        measure = str(step.get("measure") or "relative")
        labels.append(label)
        values.append(numeric)
        measures.append(measure)
        texts.append(format_value(numeric, step.get("unit", unit)))
    fig = go.Figure(
        go.Waterfall(
            name="Waterfall",
            orientation="v",
            measure=measures,
            x=labels,
            y=values,
            text=texts,
            textposition="outside",
            connector=dict(line=dict(color="#94a3b8", width=1)),
            increasing=dict(marker=dict(color=PALETTE[2])),
            decreasing=dict(marker=dict(color=PALETTE[1])),
            totals=dict(marker=dict(color=PALETTE[0])),
        )
    )
    annotations = list(fig.layout.annotations or [])
    if has_forecast:
        annotations.append(
            dict(
                text="Steps marked (forecast) are projections.",
                xref="paper",
                yref="paper",
                x=0.0,
                y=1.02,
                showarrow=False,
                font=dict(size=10, color="#64748b"),
            )
        )
    fig.update_layout(
        title=dict(text=title or "", x=0.0, font=dict(size=15)),
        height=height,
        margin=dict(l=48, r=24, t=64 if has_forecast else 48, b=48),
        template="plotly_white",
        showlegend=False,
        xaxis=dict(title=None),
        yaxis=dict(title=y_title, zeroline=True, zerolinecolor="#e2e8f0"),
        annotations=annotations,
    )
    return fig


def relationship_scatter_trendline_figure(
    pairs: pl.DataFrame,
    *,
    x_label: str,
    y_label: str,
    x_unit: str | None = None,
    y_unit: str | None = None,
    title: str | None = None,
    height: int = 360,
) -> go.Figure:
    """Scatter of paired observations with a descriptive OLS trendline."""
    base = relationship_scatter_figure(
        pairs,
        x_label=x_label,
        y_label=y_label,
        x_unit=x_unit,
        y_unit=y_unit,
        title=title,
        height=height,
    )
    if not base.data:
        return base
    rows = pairs.filter(
        pl.col("x_value").is_not_null() & pl.col("y_value").is_not_null()
    )
    if rows.is_empty():
        return base
    xs = [float(value) for value in rows["x_value"].to_list()]
    ys = [float(value) for value in rows["y_value"].to_list()]
    trend = ols_trendline(xs, ys)
    if not trend.available:
        return base
    min_x = min(xs)
    max_x = max(xs)
    if min_x == max_x:
        return base
    line_x = [min_x, max_x]
    line_y = [trend.predict(point) for point in line_x]
    base.add_trace(
        go.Scatter(
            x=line_x,
            y=line_y,
            mode="lines",
            name="OLS trendline",
            line=dict(color=PALETTE[3], dash="dash", width=2),
            hovertemplate=(
                f"OLS trendline<br>{x_label}: %{{x:.4g}}<br>"
                f"{y_label}: %{{y:.4g}}<extra></extra>"
            ),
        )
    )
    r_squared = f"{trend.r_squared:.3f}" if trend.r_squared is not None else "—"
    base.add_annotation(
        xref="paper",
        yref="paper",
        x=0.01,
        y=0.99,
        xanchor="left",
        yanchor="top",
        showarrow=False,
        align="left",
        font=dict(size=10, color="#475569"),
        text=(
            f"OLS: y = {trend.intercept:.4g} + {trend.slope:.4g}·x"
            f"<br>R² = {r_squared} · N = {trend.n}"
        ),
    )
    base.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.22,
            x=0.0,
            font=dict(size=11),
        ),
        margin=dict(l=56, r=20, t=48, b=64),
    )
    return base
