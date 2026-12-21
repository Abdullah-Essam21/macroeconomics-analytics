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

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import plotly.graph_objects as go
import polars as pl

from egypt_macro.dashboard.analytics import fx_regimes_overlapping
from egypt_macro.dashboard.formatting import format_value, period_label

__all__ = [
    "PALETTE",
    "ChartSeries",
    "build_line_figure",
    "empty_figure",
    "fx_regime_figure",
    "histogram_figure",
    "relationship_scatter_figure",
    "relationship_time_figure",
    "rolling_correlation_figure",
    "rolling_figure",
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
