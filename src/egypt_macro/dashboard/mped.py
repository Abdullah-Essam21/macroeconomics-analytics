"""Pure helpers for the MPED official accounts dashboard explorer.

MPED rows are dimensional (dataset, frequency, price basis, sector,
governorate, base year) and live in their own Gold mart.  These helpers keep
the page logic testable without Streamlit: they only filter, select latest
periods and format provenance-aware display tables.  Missing values stay
explicit (``—``) and are never interpolated or treated as zero.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import date, datetime
from typing import Any

import polars as pl

from egypt_macro.dashboard.formatting import (
    MISSING_DISPLAY,
    format_date,
    format_value,
    period_label,
    unit_label,
)

__all__ = [
    "DATASET_LABELS",
    "DATASET_ORDER",
    "EXPENDITURE_COMPONENTS",
    "EXPENDITURE_STACK_COMPONENTS",
    "EXPENDITURE_WATERFALL_COMPONENTS",
    "GOVERNORATE_DATASETS",
    "PRICE_BASIS_LABELS",
    "PRODUCTION_DATASETS",
    "apply_mped_filters",
    "coverage_summary",
    "default_sectors",
    "display_table",
    "expenditure_waterfall_steps",
    "latest_complete_period",
    "latest_mped_row",
    "latest_period_rows",
    "latest_ranking_frame",
    "ordered_unique",
    "prepare_mped_frame",
    "ranking_frame",
    "unique_values",
]

DATASET_LABELS: dict[str, str] = {
    "gross_domestic_expenditure": "GDP by expenditure",
    "gross_domestic_activity": "Gross value added by activity",
    "gross_domestic_growth": "Real GDP growth",
    "gross_domestic_sector_growth": "Real sector GVA growth",
    "investment": "Public investment",
    "governorate": "Governorate GDP",
}

DATASET_ORDER: tuple[str, ...] = (
    "gross_domestic_expenditure",
    "gross_domestic_activity",
    "gross_domestic_growth",
    "gross_domestic_sector_growth",
    "investment",
    "governorate",
)

PRODUCTION_DATASETS: tuple[str, ...] = (
    "gross_domestic_activity",
    "gross_domestic_growth",
    "gross_domestic_sector_growth",
)

EXPENDITURE_DATASETS: tuple[str, ...] = ("gross_domestic_expenditure",)
INVESTMENT_DATASETS: tuple[str, ...] = ("investment",)
GOVERNORATE_DATASETS: tuple[str, ...] = ("governorate",)

PRICE_BASIS_LABELS: dict[str, str] = {
    "current": "Current prices",
    "constant": "Constant prices",
}

_DEFAULT_SECTORS: dict[str, tuple[str, ...]] = {
    "gross_domestic_expenditure": (
        "Gross Domestic Product at market prices",
        "Private consumption",
        "Government consumption",
        "Gross capital formation",
        "Exports of goods and services",
        "Imports of goods and services",
    ),
    "gross_domestic_activity": ("Total GDP (Total Gross Value Added)",),
    "gross_domestic_growth": ("Real Growth Rate",),
    "gross_domestic_sector_growth": ("Real GDP Growth rate at factor cost",),
    "investment": ("Total Public Investments",),
    "governorate": (
        "Total GDP Egypt With CustomFees",
        "Total Governorate GDP",
    ),
}

EXPENDITURE_COMPONENTS: tuple[str, ...] = (
    "Private consumption",
    "Government consumption",
    "Gross capital formation",
    "Exports of goods and services",
    "Imports of goods and services",
)
EXPENDITURE_WATERFALL_COMPONENTS: tuple[str, ...] = (
    *EXPENDITURE_COMPONENTS,
    "Gross Domestic Product at market prices",
)
EXPENDITURE_STACK_COMPONENTS: tuple[str, ...] = (
    "Private consumption",
    "Government consumption",
    "Gross capital formation",
    "Exports of goods and services",
)

_FREQUENCY_ORDER: tuple[str, ...] = ("ANNUAL", "QUARTERLY", "MONTHLY")


def ordered_unique(
    values: Iterable[Any],
    *,
    preferred: Sequence[str] | None = None,
) -> list[str]:
    """Return non-empty unique string values in a deterministic order."""
    seen: list[str] = []
    for value in values:
        if value is None:
            continue
        text = str(value)
        if text == "" or text in seen:
            continue
        seen.append(text)
    if preferred:
        rank = {value: index for index, value in enumerate(preferred)}
        return sorted(seen, key=lambda value: (rank.get(value, len(rank)), seen.index(value)))
    return seen


def unique_values(frame: pl.DataFrame, column: str) -> list[str]:
    """Unique non-null strings from ``column`` in first-seen order."""
    if frame.is_empty() or column not in frame.columns:
        return []
    return ordered_unique(frame[column].to_list())


def prepare_mped_frame(frame: pl.DataFrame) -> pl.DataFrame:
    """Attach basis-aware period labels without changing any values."""
    if frame.is_empty():
        return frame
    if "period_label" not in frame.columns:
        labels = [period_label(row) for row in frame.iter_rows(named=True)]
        frame = frame.with_columns(pl.Series("period_label", labels, dtype=pl.String))
    return frame


def default_sectors(dataset: str, options: Sequence[str]) -> list[str]:
    """Preferred default sector selection for a dataset, present in ``options``."""
    available = list(options)
    defaults = [sector for sector in _DEFAULT_SECTORS.get(dataset, ()) if sector in available]
    if defaults:
        return defaults
    return available[:1]


def apply_mped_filters(
    frame: pl.DataFrame,
    *,
    datasets: Iterable[str] | None = None,
    frequency: str | None = None,
    price_basis: str | None = None,
    sectors: Iterable[str] | None = None,
    governorate: str | None = None,
    year_range: tuple[int, int] | None = None,
    mode: str = "BOTH",
) -> pl.DataFrame:
    """Filter an MPED frame on its own dimensions without merging anything."""
    if frame.is_empty():
        return frame
    condition = pl.lit(True)
    if datasets is not None:
        wanted = list(datasets)
        condition = condition & pl.col("dataset").is_in(wanted)
    if frequency and frequency != "ALL":
        condition = condition & (pl.col("freq") == frequency)
    if price_basis and price_basis not in ("ALL", "All", "all"):
        condition = condition & (pl.col("price_basis") == price_basis)
    if sectors is not None:
        wanted_sectors = list(sectors)
        if not wanted_sectors:
            condition = pl.lit(False)
        else:
            condition = condition & pl.col("sector").is_in(wanted_sectors)
    if governorate and governorate not in ("ALL", "All", "all"):
        condition = condition & (pl.col("governorate") == governorate)
    if year_range is not None:
        low, high = int(year_range[0]), int(year_range[1])
        condition = condition & pl.col("fiscal_year").is_between(low, high)
    normalized_mode = str(mode).upper()
    if normalized_mode == "ACTUAL":
        condition = condition & (~pl.col("is_forecast"))
    elif normalized_mode == "FORECAST":
        condition = condition & pl.col("is_forecast")
    elif normalized_mode != "BOTH":
        raise ValueError(f"Unknown MPED actual/forecast mode: {mode!r}")
    return frame.filter(condition)


def latest_mped_row(
    frame: pl.DataFrame,
    *,
    dataset: str | None = None,
    metric: str | None = None,
    sector: str | None = None,
    price_basis: str | None = None,
    frequency: str | None = None,
) -> dict[str, Any] | None:
    """Latest period row for one MPED series (actual preferred on ties)."""
    if frame.is_empty():
        return None
    condition = pl.lit(True)
    if dataset is not None:
        condition = condition & (pl.col("dataset") == dataset)
    if metric is not None:
        condition = condition & (pl.col("metric") == metric)
    if sector is not None:
        condition = condition & (pl.col("sector") == sector)
    if price_basis is not None:
        condition = condition & (pl.col("price_basis") == price_basis)
    if frequency is not None:
        condition = condition & (pl.col("freq") == frequency)
    selected = frame.filter(condition)
    if selected.is_empty():
        return None
    selected = selected.sort(
        ["period_end", "is_forecast", "vintage_date"],
        descending=[True, False, True],
        nulls_last=True,
    )
    return selected.row(0, named=True)


def _period_group_key(row: Mapping[str, Any]) -> tuple[Any, ...]:
    return (
        row.get("freq"),
        row.get("calendar_basis"),
        row.get("period_start"),
        row.get("period_end"),
        row.get("fiscal_year"),
        row.get("quarter"),
        bool(row.get("is_forecast")),
    )


def _period_rank(row: Mapping[str, Any]) -> tuple[Any, ...]:
    period_end = row.get("period_end")
    end_key = period_end.toordinal() if isinstance(period_end, date) else 0
    # Prefer actual rows when an actual and forecast share the same period.
    return (end_key, 0 if bool(row.get("is_forecast")) else 1)


def latest_period_rows(frame: pl.DataFrame) -> list[dict[str, Any]]:
    """Rows from the latest period that has at least one observed value.

    Missing rows are not filled; rows with null values are omitted from the
    returned *observed* snapshot because callers rank observed values.
    """
    if frame.is_empty():
        return []
    observed = frame.filter(pl.col("value").is_not_null())
    if observed.is_empty():
        return []
    rows = [dict(row) for row in observed.iter_rows(named=True)]
    best_key = max(_period_group_key(row) for row in rows)
    best_rank = max(_period_rank(row) for row in rows if _period_group_key(row) == best_key)
    chosen = [
        row
        for row in rows
        if _period_group_key(row) == best_key and _period_rank(row) == best_rank
    ]
    return chosen


def ranking_frame(
    rows: Sequence[Mapping[str, Any]],
    *,
    label_column: str,
) -> pl.DataFrame:
    """Build a ranking-ready frame from already selected latest rows."""
    if not rows:
        return pl.DataFrame()
    records = [
        {
            "label": str(row.get(label_column) or MISSING_DISPLAY),
            "value": row.get("value"),
            "period_label": row.get("period_label") or row.get("source_period") or "",
            "unit": row.get("unit"),
            "is_forecast": bool(row.get("is_forecast")),
            "source_id": row.get("source_id"),
            "vintage_date": row.get("vintage_date"),
            "period_end": row.get("period_end"),
        }
        for row in rows
        if row.get("value") is not None
    ]
    if not records:
        return pl.DataFrame()
    return pl.DataFrame(
        records,
        schema={
            "label": pl.String,
            "value": pl.Float64,
            "period_label": pl.String,
            "unit": pl.String,
            "is_forecast": pl.Boolean,
            "source_id": pl.String,
            "vintage_date": pl.Date,
            "period_end": pl.Date,
        },
    )


def latest_ranking_frame(
    frame: pl.DataFrame,
    *,
    group_column: str = "sector",
) -> pl.DataFrame:
    """One latest observed value per group (e.g. sector or governorate)."""
    if frame.is_empty() or group_column not in frame.columns:
        return pl.DataFrame()
    rows: list[dict[str, Any]] = []
    groups = ordered_unique(frame[group_column].to_list())
    for group in groups:
        subset = frame.filter(pl.col(group_column) == group)
        observed = subset.filter(pl.col("value").is_not_null())
        if observed.is_empty():
            continue
        ranked = observed.sort(
            ["period_end", "is_forecast", "vintage_date"],
            descending=[True, False, True],
            nulls_last=True,
        )
        rows.append(dict(ranked.row(0, named=True)))
    return ranking_frame(rows, label_column=group_column)


def latest_complete_period(
    frame: pl.DataFrame,
    required_sectors: Sequence[str],
) -> dict[str, dict[str, Any]] | None:
    """Return rows for the latest period where every required sector is observed."""
    if frame.is_empty() or not required_sectors:
        return None
    required = list(required_sectors)
    observed = frame.filter(
        pl.col("sector").is_in(required)
        & pl.col("value").is_not_null()
        & (pl.col("missingness_code") == "OBSERVED")
    )
    if observed.is_empty():
        return None
    groups: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    row_ranks: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    for row in observed.iter_rows(named=True):
        key = _period_group_key(row)
        record = dict(row)
        groups.setdefault(key, {})[str(record["sector"])] = record
        rank = _period_rank(record)
        if key not in row_ranks or rank > row_ranks[key]:
            row_ranks[key] = rank
    candidates = [
        key
        for key, sector_rows in groups.items()
        if all(sector in sector_rows for sector in required)
    ]
    if not candidates:
        return None
    winner = max(candidates, key=lambda key: (row_ranks[key], str(groups[key])))
    return groups[winner]


def expenditure_waterfall_steps(
    period_rows: Mapping[str, Mapping[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    """Build the GDP expenditure bridge from one complete period's rows.

    MPED reports imports as a positive magnitude, so the imports step is
    presented with a negative sign and an explicit label.
    """
    if not period_rows:
        return None
    if any(sector not in period_rows for sector in EXPENDITURE_WATERFALL_COMPONENTS):
        return None
    steps: list[dict[str, Any]] = []
    for sector in EXPENDITURE_COMPONENTS:
        row = period_rows[sector]
        value = row.get("value")
        if value is None:
            return None
        numeric = float(value)
        if sector == "Imports of goods and services":
            label = "Imports of goods and services (subtracted)"
            numeric = -abs(numeric)
        else:
            label = sector
        steps.append(
            {
                "label": label,
                "value": numeric,
                "measure": "relative",
                "is_forecast": bool(row.get("is_forecast")),
                "unit": row.get("unit"),
            }
        )
    total = period_rows["Gross Domestic Product at market prices"]
    total_value = total.get("value")
    if total_value is None:
        return None
    steps.append(
        {
            "label": "Gross Domestic Product at market prices",
            "value": float(total_value),
            "measure": "total",
            "is_forecast": bool(total.get("is_forecast")),
            "unit": total.get("unit"),
        }
    )
    return steps


def coverage_summary(frame: pl.DataFrame) -> pl.DataFrame:
    """Coverage and vintage summary grouped by MPED dimensions."""
    columns = [
        "Dataset",
        "Metric",
        "Frequency",
        "Price basis",
        "Series",
        "Rows",
        "Observed",
        "Missing",
        "Actual",
        "Forecast",
        "Earliest period",
        "Latest period",
        "Latest vintage",
        "Source",
    ]
    if frame.is_empty():
        return pl.DataFrame(schema={column: pl.String for column in columns})
    prepared = prepare_mped_frame(frame)
    records: list[dict[str, str]] = []
    keys = ordered_unique(
        f"{row['dataset']}|{row['metric']}|{row['freq']}|{row['price_basis']}"
        for row in prepared.iter_rows(named=True)
    )
    for key in keys:
        dataset, metric, freq, price_basis = key.split("|", 3)
        subset = prepared.filter(
            (pl.col("dataset") == dataset)
            & (pl.col("metric") == metric)
            & (pl.col("freq") == freq)
            & (pl.col("price_basis") == price_basis)
        )
        ordered = subset.sort(
            ["period_end", "is_forecast"],
            descending=[False, False],
            nulls_last=True,
        )
        earliest = ordered.row(0, named=True)
        latest = ordered.row(ordered.height - 1, named=True)
        vintages = [
            value
            for value in subset["vintage_date"].to_list()
            if isinstance(value, (date, datetime))
        ]
        latest_vintage = max(
            (value.date() if isinstance(value, datetime) else value for value in vintages),
            default=None,
        )
        sources = ", ".join(unique_values(subset, "source_id")) or MISSING_DISPLAY
        obs = int(subset.filter(pl.col("value").is_not_null()).height)
        actual = int(subset.filter(~pl.col("is_forecast")).height)
        forecast = int(subset.filter(pl.col("is_forecast")).height)
        records.append(
            {
                "Dataset": str(dataset),
                "Metric": str(metric),
                "Frequency": str(freq),
                "Price basis": str(price_basis),
                "Series": str(subset["series_code"].n_unique()),
                "Rows": str(subset.height),
                "Observed": str(obs),
                "Missing": str(subset.height - obs),
                "Actual": str(actual),
                "Forecast": str(forecast),
                "Earliest period": str(
                    earliest.get("period_label") or earliest.get("source_period") or "—"
                ),
                "Latest period": str(
                    latest.get("period_label") or latest.get("source_period") or "—"
                ),
                "Latest vintage": format_date(latest_vintage),
                "Source": sources,
            }
        )
    return pl.DataFrame(records, schema={column: pl.String for column in columns})


def display_table(
    frame: pl.DataFrame,
    *,
    limit: int = 200,
) -> tuple[pl.DataFrame, int]:
    """Display-ready provenance table (latest ``limit`` rows) and total count."""
    columns = [
        "Period",
        "Dataset",
        "Frequency",
        "Price basis",
        "Metric",
        "Sector",
        "Governorate",
        "Region",
        "Value",
        "Unit",
        "Source unit",
        "Scale factor",
        "Actual/Forecast",
        "Missingness",
        "Source",
        "Vintage",
        "Source period",
        "Indicator label",
        "Source column",
        "Series code",
    ]
    if frame.is_empty():
        return pl.DataFrame(schema={column: pl.String for column in columns}), 0
    prepared = prepare_mped_frame(frame)
    ordered = prepared.sort(
        ["dataset", "metric", "sector", "freq", "period_start", "is_forecast"],
        nulls_last=True,
    )
    total = ordered.height
    if total > limit:
        ordered = ordered.tail(limit)
    records: list[dict[str, str]] = []
    for row in ordered.iter_rows(named=True):
        source_unit = row.get("source_unit")
        display_unit = (
            str(source_unit).replace("\r", "").replace("\n", "").strip()
            if source_unit is not None
            else MISSING_DISPLAY
        )
        scale = row.get("scale_factor")
        scale_text = (
            f"{float(scale):,.0f}"
            if isinstance(scale, (int, float))
            else MISSING_DISPLAY
        )
        records.append(
            {
                "Period": str(row.get("period_label") or row.get("source_period") or MISSING_DISPLAY),
                "Dataset": str(row.get("dataset") or MISSING_DISPLAY),
                "Frequency": str(row.get("freq") or MISSING_DISPLAY),
                "Price basis": str(row.get("price_basis") or MISSING_DISPLAY),
                "Metric": str(row.get("metric") or MISSING_DISPLAY),
                "Sector": str(row.get("sector") or MISSING_DISPLAY),
                "Governorate": str(row.get("governorate") or MISSING_DISPLAY),
                "Region": str(row.get("region") or MISSING_DISPLAY),
                "Value": format_value(row.get("value"), row.get("unit")),
                "Unit": unit_label(row.get("unit")) or MISSING_DISPLAY,
                "Source unit": display_unit,
                "Scale factor": scale_text,
                "Actual/Forecast": "Forecast" if row.get("is_forecast") else "Actual",
                "Missingness": str(row.get("missingness_code") or MISSING_DISPLAY),
                "Source": str(row.get("source_id") or MISSING_DISPLAY),
                "Vintage": format_date(row.get("vintage_date")),
                "Source period": str(row.get("source_period") or MISSING_DISPLAY),
                "Indicator label": str(row.get("indicator_label") or MISSING_DISPLAY),
                "Source column": str(row.get("source_column_name") or MISSING_DISPLAY),
                "Series code": str(row.get("series_code") or MISSING_DISPLAY),
            }
        )
    return pl.DataFrame(records, schema={column: pl.String for column in columns}), total
