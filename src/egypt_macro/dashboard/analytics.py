"""Pure analytical helpers behind the Streamlit pages (spec §5.2).

Everything here works on copies of the in-memory Gold frames.  Missing values
are preserved: correlations use pairwise-complete observations only, rolling
statistics require a full window, and no function interpolates or forward-fills.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

import polars as pl

from egypt_macro.catalog import IndicatorCatalog
from egypt_macro.dashboard.data import PublishedSnapshot
from egypt_macro.dashboard.filters import (
    FilterSelection,
    filter_frame,
    filter_kpi,
    filter_macro_series,
)
from egypt_macro.dashboard.formatting import format_value, period_label

__all__ = [
    "DERIVED_RELATIONSHIP_INDICATORS",
    "LatestValue",
    "PairResult",
    "TrendlineResult",
    "add_period_labels",
    "align_series_by_period",
    "build_relationship_long_frame",
    "correlation_matrix",
    "distribution_values",
    "filter_year_window",
    "fx_regime_for_date",
    "fx_regimes_overlapping",
    "index_to_base",
    "latest_kpi_value",
    "latest_macro_value",
    "latest_observation_row",
    "metric_series",
    "ols_trendline",
    "pair_analysis",
    "relationship_indicator_options",
    "relationship_label",
    "rolling_pair_correlation",
    "rolling_statistics",
    "series_from_macro",
]

_PERIOD_KEYS: tuple[str, ...] = (
    "period_start",
    "period_end",
    "freq",
    "calendar_basis",
    "fiscal_year",
    "is_forecast",
)

# Derived/computed indicators exposed by gold.kpi_macro but not present in the
# raw Gold macro series.  They are kept as their own codes so the relationship
# page can pair them clearly with source-backed indicators.
DERIVED_RELATIONSHIP_INDICATORS: dict[str, tuple[str, str, str]] = {
    "REAL_INTEREST_RATE": (
        "real_interest_rate",
        "Real Interest Rate (Nominal minus Inflation)",
        "percent",
    ),
    "GDP_PER_CAPITA_USD": (
        "gdp_per_capita_usd",
        "GDP per Capita",
        "USD_per_person",
    ),
    "TRADE_BALANCE_USD": (
        "trade_balance_usd",
        "Trade Balance (Exports minus Imports)",
        "USD",
    ),
    "TRADE_OPENNESS_PCT": (
        "trade_openness_pct",
        "Trade Openness",
        "percent",
    ),
    "FDI_GDP": (
        "fdi_gdp",
        "FDI Net Inflow (% of GDP)",
        "percent_gdp",
    ),
    "REMITTANCES_GDP": (
        "remittances_gdp",
        "Remittances (% of GDP)",
        "percent_gdp",
    ),
    "EXACT_EX_POST_REAL_RATE": (
        "exact_ex_post_real_rate",
        "Exact Ex-Post Fisher Real Rate",
        "percent",
    ),
    "EXCHANGE_RATE_CHANGE_PCT": (
        "exchange_rate_change_pct",
        "Exchange Rate Change (%)",
        "percent",
    ),
}

_RELATIONSHIP_COLUMNS: list[str] = [
    "indicator_code",
    "period_start",
    "period_end",
    "freq",
    "calendar_basis",
    "fiscal_year",
    "is_forecast",
    "value",
    "unit",
    "source_id",
    "vintage_date",
    "base_year",
]

_RELATIONSHIP_SCHEMA: dict[str, Any] = {
    "indicator_code": pl.String,
    "period_start": pl.Date,
    "period_end": pl.Date,
    "freq": pl.String,
    "calendar_basis": pl.String,
    "fiscal_year": pl.Int64,
    "is_forecast": pl.Boolean,
    "value": pl.Float64,
    "unit": pl.String,
    "source_id": pl.String,
    "vintage_date": pl.Date,
    "base_year": pl.Int64,
}


@dataclass(frozen=True)
class LatestValue:
    """Latest non-null observation for one metric after global filters."""

    column: str
    label: str
    value: float | None
    unit: str | None
    period_label: str | None
    period_end: date | None
    is_forecast: bool | None
    source_id: str | None = None
    vintage_date: date | None = None
    base_year: int | None = None

    @property
    def formatted(self) -> str:
        return format_value(self.value, self.unit)

    @property
    def source_attribution(self) -> str | None:
        if self.source_id is None:
            return None
        return "Derived (KPI engine)" if self.source_id == "derived_kpi" else self.source_id


@dataclass(frozen=True)
class PairResult:
    """Pairwise-complete result for an arbitrary X/Y indicator pair."""

    indicator_x: str
    indicator_y: str
    freq: str
    calendar_basis: str
    mode: str
    paired_observation_count: int
    correlation: float | None
    x_observation_count: int
    y_observation_count: int
    unpaired_x: int
    unpaired_y: int
    x_missing_values: int
    y_missing_values: int
    date_range_start: date | None
    date_range_end: date | None
    missingness_treatment: str
    source_resolution: str
    pairs: pl.DataFrame
    sources_x: tuple[str, ...]
    sources_y: tuple[str, ...]
    latest_vintage_x: date | None
    latest_vintage_y: date | None


@dataclass(frozen=True)
class TrendlineResult:
    """Ordinary least squares trendline fitted to observed (x, y) pairs."""

    slope: float | None
    intercept: float | None
    r_squared: float | None
    n: int

    @property
    def available(self) -> bool:
        return self.slope is not None and self.intercept is not None

    def predict(self, x: float) -> float | None:
        if not self.available:
            return None
        return float(self.slope) * float(x) + float(self.intercept)  # type: ignore[arg-type]


def latest_observation_row(
    frame: pl.DataFrame, value_column: str = "value"
) -> Mapping[str, Any] | None:
    """Return the latest non-null represented row of a frame (or ``None``)."""
    return _latest_row(frame, value_column)


def add_period_labels(frame: pl.DataFrame) -> pl.DataFrame:
    """Attach basis-aware ``period_label`` values without altering any data."""
    if frame.is_empty():
        return frame.with_columns(pl.lit(None, dtype=pl.String).alias("period_label"))
    labels = [
        period_label(row)
        for row in frame.iter_rows(named=True)
    ]
    return frame.with_columns(pl.Series("period_label", labels, dtype=pl.String))


def _latest_row(frame: pl.DataFrame, value_col: str) -> Mapping[str, Any] | None:
    if frame.is_empty() or value_col not in frame.columns:
        return None
    valid = frame.filter(pl.col(value_col).is_not_null())
    if valid.is_empty():
        return None
    sort_columns = ["period_end"] if "period_end" in valid.columns else []
    descending = [True]
    if "is_forecast" in valid.columns and sort_columns:
        sort_columns.append("is_forecast")
        descending.append(False)
    if sort_columns:
        valid = valid.sort(sort_columns, descending=descending, nulls_last=True)
    return valid.row(0, named=True)


def latest_kpi_value(
    frame: pl.DataFrame,
    column: str,
    *,
    label: str,
    unit: str,
) -> LatestValue:
    """Return the latest non-null KPI value from a pre-filtered KPI frame."""
    row = _latest_row(frame, column)
    if row is None:
        return LatestValue(
            column=column,
            label=label,
            value=None,
            unit=unit,
            period_label=None,
            period_end=None,
            is_forecast=None,
        )
    value = row.get(column)
    return LatestValue(
        column=column,
        label=label,
        value=float(value) if value is not None else None,
        unit=unit,
        period_label=period_label(row),
        period_end=row.get("period_end"),
        is_forecast=bool(row["is_forecast"]) if row.get("is_forecast") is not None else None,
    )


def latest_macro_value(
    frame: pl.DataFrame,
    indicator_code: str,
    *,
    label: str | None = None,
    unit: str | None = None,
) -> LatestValue:
    """Return the latest non-null macro observation for ``indicator_code``."""
    resolved_label = label or indicator_code
    if frame.is_empty() or "indicator_code" not in frame.columns:
        return LatestValue(
            column=indicator_code,
            label=resolved_label,
            value=None,
            unit=unit,
            period_label=None,
            period_end=None,
            is_forecast=None,
        )
    subset = frame.filter(pl.col("indicator_code") == indicator_code)
    row = _latest_row(subset, "value")
    if row is None:
        return LatestValue(
            column=indicator_code,
            label=resolved_label,
            value=None,
            unit=unit,
            period_label=None,
            period_end=None,
            is_forecast=None,
        )
    value = row.get("value")
    return LatestValue(
        column=indicator_code,
        label=resolved_label,
        value=float(value) if value is not None else None,
        unit=unit or row.get("unit"),
        period_label=period_label(row),
        period_end=row.get("period_end"),
        is_forecast=bool(row["is_forecast"]) if row.get("is_forecast") is not None else None,
        source_id=row.get("source_id"),
        vintage_date=row.get("vintage_date"),
        base_year=row.get("base_year"),
    )


def series_from_macro(
    frame: pl.DataFrame,
    indicator_code: str,
    selection: FilterSelection,
    *,
    basis: str,
) -> pl.DataFrame:
    """Filtered single-indicator macro series with basis-aware period labels."""
    if frame.is_empty() or "indicator_code" not in frame.columns:
        return frame
    subset = filter_macro_series(
        frame,
        selection,
        basis=basis,
        indicator_codes=(indicator_code,),
    )
    if subset.is_empty():
        return add_period_labels(subset) if subset.columns else subset
    subset = add_period_labels(subset)
    return subset.sort(["period_end", "is_forecast"])


def metric_series(
    frame: pl.DataFrame,
    value_column: str,
    selection: FilterSelection,
    *,
    basis: str,
) -> pl.DataFrame:
    """Filtered KPI metric rows (non-null only) with period labels."""
    subset = filter_kpi(frame, selection, basis=basis)
    if subset.is_empty() or value_column not in subset.columns:
        return pl.DataFrame()
    subset = subset.filter(pl.col(value_column).is_not_null())
    if subset.is_empty():
        return pl.DataFrame()
    subset = add_period_labels(subset)
    return subset.sort(["period_end", "is_forecast"])


def rolling_statistics(
    frame: pl.DataFrame,
    value_column: str,
    *,
    window: int = 3,
) -> pl.DataFrame:
    """Rolling mean/std over observed periods only (full windows; nulls kept)."""
    if frame.is_empty() or value_column not in frame.columns:
        return frame
    if window < 1:
        raise ValueError("window must be >= 1")
    ordered = frame.sort(["period_end", "is_forecast"])
    return ordered.with_columns(
        pl.col(value_column)
        .rolling_mean(window_size=window, min_samples=window)
        .alias("rolling_mean"),
        pl.col(value_column)
        .rolling_std(window_size=window, min_samples=window)
        .alias("rolling_std"),
    )


def distribution_values(frame: pl.DataFrame, value_column: str) -> list[float]:
    """Return non-null observed values for a distribution view."""
    if frame.is_empty() or value_column not in frame.columns:
        return []
    values = frame.filter(pl.col(value_column).is_not_null())[value_column].to_list()
    return [float(value) for value in values]


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        return None
    return number


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    denominator = math.sqrt(var_x * var_y)
    if denominator == 0.0:
        return None
    return _safe_float(covariance / denominator)


def _empty_relationship_frame() -> pl.DataFrame:
    return pl.DataFrame({name: [] for name in _RELATIONSHIP_COLUMNS}, schema=_RELATIONSHIP_SCHEMA)


def _standardize_relationship_frame(frame: pl.DataFrame) -> pl.DataFrame:
    if frame.is_empty():
        return _empty_relationship_frame()
    columns = {name: pl.col(name).cast(_RELATIONSHIP_SCHEMA[name], strict=False) for name in _RELATIONSHIP_COLUMNS}
    return frame.select([columns[name].alias(name) for name in _RELATIONSHIP_COLUMNS])


def build_relationship_long_frame(snapshot: PublishedSnapshot) -> pl.DataFrame:
    """Long-form Gold series for dynamic pairwise relationship analysis.

    Raw indicator observations come from ``gold.macro_series``.  Derived KPI
    columns from ``gold.kpi_macro`` are appended as separate indicator codes
    (never mixed into source-backed rows).
    """
    macro = snapshot.macro_series
    if macro.is_empty():
        raw = _empty_relationship_frame()
    else:
        raw = _standardize_relationship_frame(macro)

    kpi = snapshot.kpi_macro
    derived_frames: list[pl.DataFrame] = []
    existing_codes = set(raw["indicator_code"].to_list()) if not raw.is_empty() else set()
    if not kpi.is_empty():
        kpi = kpi.sort(["freq", "calendar_basis", "is_forecast", "period_end"])
        if "exchange_rate_egp_usd" in kpi.columns:
            previous_fx = pl.col("exchange_rate_egp_usd").shift(1).over(
                ["freq", "calendar_basis", "is_forecast"]
            )
            kpi = kpi.with_columns(
                pl.when(previous_fx > 0)
                .then((pl.col("exchange_rate_egp_usd") / previous_fx - 1.0) * 100.0)
                .otherwise(None)
                .alias("exchange_rate_change_pct")
            )
        for code, (kpi_column, _label, unit) in DERIVED_RELATIONSHIP_INDICATORS.items():
            if code in existing_codes or kpi_column not in kpi.columns:
                continue
            if kpi_column == "exchange_rate_change_pct":
                pass
            derived = kpi.select(
                pl.lit(code).alias("indicator_code"),
                pl.col("period_start"),
                pl.col("period_end"),
                pl.col("freq"),
                pl.col("calendar_basis"),
                pl.col("fiscal_year") if "fiscal_year" in kpi.columns else pl.lit(None, dtype=pl.Int64).alias("fiscal_year"),
                pl.col("is_forecast"),
                pl.col(kpi_column).cast(pl.Float64).alias("value"),
                pl.lit(unit).alias("unit"),
                pl.lit("derived_kpi").alias("source_id"),
                pl.lit(None, dtype=pl.Date).alias("vintage_date"),
                pl.lit(None, dtype=pl.Int64).alias("base_year"),
            )
            derived_frames.append(_standardize_relationship_frame(derived))

    combined = (
        pl.concat([raw, *derived_frames], how="vertical") if derived_frames else raw
    )
    return combined


def relationship_label(indicator_code: str, catalog: IndicatorCatalog | None = None) -> str:
    """Human label for a relationship variable (catalog or derived pseudo)."""
    if catalog is not None and indicator_code in catalog.indicators:
        return catalog.indicators[indicator_code].label
    if indicator_code in DERIVED_RELATIONSHIP_INDICATORS:
        return DERIVED_RELATIONSHIP_INDICATORS[indicator_code][1]
    return indicator_code


def relationship_indicator_options(
    long_frame: pl.DataFrame,
    catalog: IndicatorCatalog | None = None,
) -> list[tuple[str, str]]:
    """Return ordered ``(code, label)`` options present in the long Gold frame."""
    if long_frame.is_empty() or "indicator_code" not in long_frame.columns:
        return []
    if "value" in long_frame.columns:
        present_frame = long_frame.filter(pl.col("value").is_not_null())
    else:
        present_frame = long_frame
    present = set(present_frame["indicator_code"].drop_nulls().to_list())
    ordered: list[str] = []
    if catalog is not None:
        ordered.extend(code for code in catalog.codes() if code in present)
    ordered.extend(
        code for code in DERIVED_RELATIONSHIP_INDICATORS if code in present and code not in ordered
    )
    ordered.extend(sorted(present - set(ordered)))
    return [(code, relationship_label(code, catalog)) for code in ordered]


def _series_for_pair(
    long_frame: pl.DataFrame,
    indicator_code: str,
    selection: FilterSelection,
    basis: str,
) -> tuple[pl.DataFrame, int, int]:
    """Return (non-null series, non-null count, null-value count) for one code."""
    if long_frame.is_empty():
        empty = pl.DataFrame(
            {
                name: [] for name in [*_PERIOD_KEYS, "value", "source_id", "vintage_date"]
            }
        )
        return empty, 0, 0
    subset = filter_frame(
        long_frame,
        selection,
        basis=basis,
        indicator_codes=(indicator_code,),
    )
    if subset.is_empty():
        empty = subset.select(
            [*_PERIOD_KEYS, "value", "source_id", "vintage_date"]
        ).head(0)
        return empty, 0, 0
    missing_values = subset.filter(pl.col("value").is_null()).height
    non_null = subset.filter(pl.col("value").is_not_null())
    empty = non_null.head(0)
    return non_null, non_null.height, missing_values


def pair_analysis(
    long_frame: pl.DataFrame,
    indicator_x: str,
    indicator_y: str,
    *,
    selection: FilterSelection,
    basis: str,
) -> PairResult:
    """Compute pairwise-complete correlation and provenance for X and Y.

    Rows are joined on the full time identity ``(period_start, period_end,
    freq, calendar_basis, fiscal_year, is_forecast)``.  Missing values are
    dropped pairwise; nothing is interpolated or forward-filled.
    """
    x_series, x_count, x_missing = _series_for_pair(
        long_frame, indicator_x, selection, basis
    )
    y_series, y_count, y_missing = _series_for_pair(
        long_frame, indicator_y, selection, basis
    )

    sources_x = tuple(
        sorted(str(value) for value in x_series["source_id"].drop_nulls().unique().to_list())
    ) if not x_series.is_empty() else ()
    sources_y = tuple(
        sorted(str(value) for value in y_series["source_id"].drop_nulls().unique().to_list())
    ) if not y_series.is_empty() else ()

    def _latest_vintage(series: pl.DataFrame) -> date | None:
        if series.is_empty() or "vintage_date" not in series.columns:
            return None
        values = [value for value in series["vintage_date"].to_list() if value is not None]
        return max(values) if values else None

    pair_columns = [*_PERIOD_KEYS, "value"]
    if x_series.is_empty() or y_series.is_empty():
        pairs = pl.DataFrame()
    else:
        left = x_series.select(
            [*pair_columns, pl.col("source_id").alias("source_x")]
        ).rename({"value": "x_value"})
        right = y_series.select(
            [*pair_columns, pl.col("source_id").alias("source_y")]
        ).rename({"value": "y_value"})
        pairs = left.join(
            right,
            on=list(_PERIOD_KEYS),
            how="inner",
            nulls_equal=True,
        ).sort(["period_end", "freq", "calendar_basis", "is_forecast"])
        pairs = pairs.with_columns(
            pl.col("x_value").cast(pl.Float64),
            pl.col("y_value").cast(pl.Float64),
        )
        if not pairs.is_empty():
            pairs = add_period_labels(pairs)

    paired_count = pairs.height
    paired_x = pairs["x_value"].to_list() if paired_count else []
    paired_y = pairs["y_value"].to_list() if paired_count else []
    correlation = _pearson(
        [float(value) for value in paired_x],
        [float(value) for value in paired_y],
    )

    if paired_count:
        start = pairs["period_start"].min()
        end = pairs["period_end"].max()
    else:
        start = None
        end = None

    return PairResult(
        indicator_x=indicator_x,
        indicator_y=indicator_y,
        freq=selection.frequency,
        calendar_basis=basis,
        mode=selection.mode,
        paired_observation_count=paired_count,
        correlation=correlation,
        x_observation_count=x_count,
        y_observation_count=y_count,
        unpaired_x=x_count - paired_count,
        unpaired_y=y_count - paired_count,
        x_missing_values=x_missing,
        y_missing_values=y_missing,
        date_range_start=start if isinstance(start, date) else None,
        date_range_end=end if isinstance(end, date) else None,
        missingness_treatment="PAIRWISE_COMPLETE_NO_INTERPOLATION",
        source_resolution="GLOBAL_CURRENT_PRECEDENCE_WITH_DERIVED_KPIS",
        pairs=pairs,
        sources_x=sources_x,
        sources_y=sources_y,
        latest_vintage_x=_latest_vintage(x_series),
        latest_vintage_y=_latest_vintage(y_series),
    )


def rolling_pair_correlation(pairs: pl.DataFrame, *, window: int = 3) -> pl.DataFrame:
    """Attach rolling correlation over paired observations (full windows only)."""
    if pairs.is_empty() or "x_value" not in pairs.columns or "y_value" not in pairs.columns:
        return pairs
    if window < 2:
        raise ValueError("window must be >= 2")
    ordered = pairs.sort(["period_end", "is_forecast"])
    xs = [float(value) for value in ordered["x_value"].to_list()]
    ys = [float(value) for value in ordered["y_value"].to_list()]
    values: list[float | None] = []
    for index in range(len(xs)):
        if index + 1 < window:
            values.append(None)
        else:
            values.append(_pearson(xs[index + 1 - window : index + 1], ys[index + 1 - window : index + 1]))
    return ordered.with_columns(
        pl.Series("rolling_correlation", values, dtype=pl.Float64)
    )


def fx_regimes_overlapping(
    fx_regimes: pl.DataFrame,
    start_date: date | None,
    end_date: date | None,
) -> pl.DataFrame:
    """Return FX regime annotations whose intervals overlap the requested range."""
    if fx_regimes.is_empty() or "start_date" not in fx_regimes.columns:
        return fx_regimes
    filtered = fx_regimes
    if start_date is not None:
        if "end_date" in filtered.columns:
            filtered = filtered.filter(
                pl.col("end_date").is_null()
                | (pl.col("end_date") >= pl.lit(start_date))
            )
        else:
            filtered = filtered.filter(pl.col("start_date") >= pl.lit(start_date))
    if end_date is not None:
        filtered = filtered.filter(pl.col("start_date") <= pl.lit(end_date))
    return filtered.sort("start_date")


def filter_year_window(
    frame: pl.DataFrame,
    start_year: int,
    end_year: int,
    *,
    date_column: str = "period_end",
) -> pl.DataFrame:
    """Filter rows to an inclusive period-end year window (never fills gaps)."""
    if frame.is_empty() or date_column not in frame.columns:
        return frame
    if end_year < start_year:
        start_year, end_year = end_year, start_year
    dates = pl.col(date_column).cast(pl.Date, strict=False)
    return frame.filter(
        dates.is_not_null()
        & (dates.dt.year() >= int(start_year))
        & (dates.dt.year() <= int(end_year))
    )


def index_to_base(
    frame: pl.DataFrame,
    value_column: str = "value",
    *,
    base_period: str | int,
) -> pl.DataFrame:
    """Add an ``indexed_value`` column rebased to 100 at one observed period.

    The base period must resolve to exactly one positive observed value;
    otherwise every ``indexed_value`` is null (nothing is guessed or filled).
    Existing nulls remain null.
    """
    if frame.is_empty():
        return frame
    if value_column not in frame.columns:
        return frame.with_columns(pl.lit(None, dtype=pl.Float64).alias("indexed_value"))
    work = frame if "period_label" in frame.columns else add_period_labels(frame)
    if isinstance(base_period, int):
        if "period_end" in work.columns:
            dates = pl.col("period_end").cast(pl.Date, strict=False)
            mask = dates.is_not_null() & (dates.dt.year() == base_period)
        else:
            mask = pl.lit(False)
    else:
        mask = pl.col("period_label") == str(base_period)
    base_rows = work.filter(mask & pl.col(value_column).is_not_null())
    base_value: float | None = None
    if base_rows.height == 1:
        candidate = base_rows[value_column][0]
        if candidate is not None:
            number = _safe_float(candidate)
            if number is not None and number > 0:
                base_value = number
    if base_value is None:
        return work.with_columns(pl.lit(None, dtype=pl.Float64).alias("indexed_value"))
    return work.with_columns(
        pl.when(pl.col(value_column).is_not_null())
        .then((pl.col(value_column).cast(pl.Float64) / base_value) * 100.0)
        .otherwise(None)
        .alias("indexed_value")
    )


def ols_trendline(
    xs: Sequence[float | None],
    ys: Sequence[float | None],
) -> TrendlineResult:
    """Fit an OLS line to finite pairwise-complete observations."""
    pairs: list[tuple[float, float]] = []
    for x, y in zip(xs, ys, strict=False):
        if x is None or y is None:
            continue
        fx = _safe_float(x)
        fy = _safe_float(y)
        if fx is None or fy is None:
            continue
        pairs.append((fx, fy))
    n = len(pairs)
    if n < 2:
        return TrendlineResult(None, None, None, n)
    mean_x = sum(x for x, _ in pairs) / n
    mean_y = sum(y for _, y in pairs) / n
    sxx = sum((x - mean_x) ** 2 for x, _ in pairs)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in pairs)
    syy = sum((y - mean_y) ** 2 for _, y in pairs)
    if sxx == 0.0:
        return TrendlineResult(None, None, None, n)
    slope = sxy / sxx
    intercept = mean_y - slope * mean_x
    r_squared = _safe_float((sxy * sxy) / (sxx * syy)) if syy > 0.0 else None
    return TrendlineResult(
        _safe_float(slope),
        _safe_float(intercept),
        r_squared,
        n,
    )


def align_series_by_period(
    series: Mapping[str, pl.DataFrame],
    *,
    value_column: str = "value",
) -> pl.DataFrame:
    """Align several single-indicator frames on the full period identity.

    The result has one column per series name plus the period identity and
    ``period_label``.  Missing series/period combinations stay null; nothing
    is filled or interpolated.
    """
    names = list(series.keys())
    schema: dict[str, Any] = {
        "period_start": pl.Date,
        "period_end": pl.Date,
        "freq": pl.String,
        "calendar_basis": pl.String,
        "fiscal_year": pl.Int64,
        "is_forecast": pl.Boolean,
        "period_label": pl.String,
        **{name: pl.Float64 for name in names},
    }
    if not names:
        return pl.DataFrame(schema=schema)
    records: dict[tuple[Any, ...], dict[str, Any]] = {}
    for name, frame in series.items():
        if frame.is_empty() or "period_end" not in frame.columns:
            continue
        for row in frame.iter_rows(named=True):
            key = tuple(row.get(column) for column in _PERIOD_KEYS)
            record = records.get(key)
            if record is None:
                record = {column: row.get(column) for column in _PERIOD_KEYS}
                for other in names:
                    record[other] = None
                records[key] = record
            value = row.get(value_column)
            record[name] = _safe_float(value) if value is not None else None
    if not records:
        return pl.DataFrame(schema=schema)
    ordered = sorted(
        records.values(),
        key=lambda item: (
            item.get("period_end") or date.min,
            bool(item.get("is_forecast")),
        ),
    )
    data: dict[str, list[Any]] = {
        column: [record.get(column) for record in ordered]
        for column in schema
        if column != "period_label"
    }
    frame = pl.DataFrame(data, schema={k: v for k, v in schema.items() if k != "period_label"}, strict=False)
    return add_period_labels(frame)


def correlation_matrix(
    frame: pl.DataFrame,
    codes: Sequence[str],
) -> pl.DataFrame:
    """Pairwise-complete Pearson correlation matrix for ``codes``.

    ``frame`` must already be filtered to one frequency, basis, date window,
    forecast mode and source; rows are joined on the full period identity.
    Missing pairs return null (never zero).
    """
    code_list = list(dict.fromkeys(str(code) for code in codes))
    schema: dict[str, Any] = {
        "indicator_code": pl.String,
        **{code: pl.Float64 for code in code_list},
    }
    if not code_list:
        return pl.DataFrame(schema=schema)
    if frame.is_empty() or "indicator_code" not in frame.columns or "value" not in frame.columns:
        return pl.DataFrame(
            [{"indicator_code": code, **{other: None for other in code_list}} for code in code_list],
            schema=schema,
            strict=False,
        )
    series: dict[str, pl.DataFrame] = {}
    for code in code_list:
        subset = frame.filter(
            (pl.col("indicator_code") == code) & pl.col("value").is_not_null()
        )
        series[code] = subset
    rows: list[dict[str, Any]] = []
    for row_code in code_list:
        row: dict[str, Any] = {"indicator_code": row_code}
        for col_code in code_list:
            if row_code == col_code:
                row[col_code] = 1.0 if series[row_code].height > 0 else None
                continue
            left_frame = series[row_code]
            right_frame = series[col_code]
            if left_frame.is_empty() or right_frame.is_empty():
                row[col_code] = None
                continue
            key_columns = [
                column
                for column in _PERIOD_KEYS
                if column in left_frame.columns and column in right_frame.columns
            ]
            if not key_columns:
                key_columns = [
                    column
                    for column in ("period_start", "period_end")
                    if column in left_frame.columns and column in right_frame.columns
                ]
            if not key_columns:
                row[col_code] = None
                continue
            left = left_frame.select(
                [*key_columns, pl.col("value").cast(pl.Float64).alias("__x")]
            )
            right = right_frame.select(
                [*key_columns, pl.col("value").cast(pl.Float64).alias("__y")]
            )
            joined = left.join(right, on=key_columns, how="inner", nulls_equal=True)
            row[col_code] = _pearson(
                [float(value) for value in joined["__x"].to_list()],
                [float(value) for value in joined["__y"].to_list()],
            )
        rows.append(row)
    return pl.DataFrame(rows, schema=schema, strict=False)


def fx_regime_for_date(fx_regimes: pl.DataFrame, day: date) -> Mapping[str, Any] | None:
    """Return the annotated FX regime containing ``day``, if any."""
    if fx_regimes.is_empty():
        return None
    matches = fx_regimes.filter(
        (pl.col("start_date") <= pl.lit(day))
        & (pl.col("end_date").is_null() | (pl.col("end_date") >= pl.lit(day)))
    )
    if matches.is_empty():
        return None
    return matches.sort("start_date").row(0, named=True)
