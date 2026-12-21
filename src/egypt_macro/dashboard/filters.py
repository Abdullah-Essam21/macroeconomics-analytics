"""Global dashboard filters and period-basis resolution (spec §5.1).

The filters never merge frequencies or calendar bases.  When the UI choice is
``SOURCE_DEFAULT`` the basis is resolved deterministically to a *single*
basis for the current frequency/indicator selection; calendar and fiscal rows
are never plotted together.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import polars as pl

from egypt_macro.catalog import IndicatorCatalog
from egypt_macro.periods import Frequency, allowed_bases

__all__ = [
    "BOTH",
    "DEFAULT_DATE_END",
    "DEFAULT_DATE_START",
    "FILTER_MODES",
    "FORECAST",
    "FREQUENCIES",
    "MODE_ACTUAL",
    "MODE_BOTH",
    "MODE_FORECAST",
    "SOURCE_DEFAULT",
    "SOURCE_RESOLUTIONS",
    "FilterSelection",
    "apply_filters",
    "basis_choices",
    "filter_coverage",
    "filter_frame",
    "filter_kpi",
    "filter_macro_series",
    "resolve_basis",
    "selected_indicator_codes",
]

DEFAULT_DATE_START = date(2000, 1, 1)
DEFAULT_DATE_END = date.today()

FREQUENCIES: tuple[str, ...] = ("ANNUAL", "QUARTERLY", "MONTHLY")
FILTER_MODES: tuple[str, ...] = ("ACTUAL", "FORECAST", "BOTH")
MODE_ACTUAL = "ACTUAL"
MODE_FORECAST = "FORECAST"
MODE_BOTH = "BOTH"
ACTUAL = MODE_ACTUAL
FORECAST = MODE_FORECAST
BOTH = MODE_BOTH

SOURCE_DEFAULT = "SOURCE_DEFAULT"
SOURCE_RESOLUTIONS: tuple[str, ...] = ("PREFERRED_CURRENT",)
PREFERRED_CURRENT = "PREFERRED_CURRENT"


@dataclass(frozen=True)
class FilterSelection:
    """Serializable global dashboard filter state."""

    date_start: date = field(default_factory=lambda: DEFAULT_DATE_START)
    date_end: date = field(default_factory=date.today)
    frequency: str = "ANNUAL"
    basis_choice: str = SOURCE_DEFAULT
    mode: str = MODE_ACTUAL
    domain: str | None = None
    indicators: tuple[str, ...] = ()
    source_resolution: str = PREFERRED_CURRENT
    source_id: str | None = None

    def __post_init__(self) -> None:
        if self.date_end < self.date_start:
            raise ValueError("date_end must be on or after date_start")
        if self.frequency not in FREQUENCIES:
            raise ValueError(
                f"Unknown frequency {self.frequency!r}; expected one of {FREQUENCIES}"
            )
        if self.mode not in FILTER_MODES:
            raise ValueError(f"Unknown mode {self.mode!r}; expected one of {FILTER_MODES}")
        if self.source_resolution not in SOURCE_RESOLUTIONS:
            raise ValueError(
                f"Unknown source resolution {self.source_resolution!r}; "
                f"expected one of {SOURCE_RESOLUTIONS}"
            )


def basis_choices(frequency: Frequency | str) -> tuple[str, ...]:
    """Return the basis choices valid for ``frequency`` (source default first)."""
    freq = Frequency.parse(frequency)
    calendar_first = sorted(allowed_bases(freq), key=lambda basis: basis.is_fiscal)
    return (SOURCE_DEFAULT, *(basis.value for basis in calendar_first))


def resolve_basis(
    frame: pl.DataFrame,
    frequency: Frequency | str,
    basis_choice: str = SOURCE_DEFAULT,
    *,
    indicator_codes: Sequence[str] | None = None,
) -> str:
    """Resolve a filter choice to exactly one canonical calendar basis.

    ``SOURCE_DEFAULT`` picks the most common basis present for the selected
    frequency and indicator codes (ties prefer the calendar basis).  The
    returned value is a single basis label so callers can never accidentally
    combine calendar and fiscal rows.
    """
    freq = Frequency.parse(frequency)
    choices = basis_choices(freq)
    allowed = choices[1:]
    if basis_choice != SOURCE_DEFAULT:
        if basis_choice not in allowed:
            raise ValueError(
                f"calendar_basis {basis_choice!r} is not valid for {freq.value}; "
                f"allowed: {', '.join(allowed)}"
            )
        return basis_choice

    if frame.is_empty() or "freq" not in frame.columns or "calendar_basis" not in frame.columns:
        return allowed[0]

    filtered = frame.filter(
        (pl.col("freq") == freq.value) & pl.col("calendar_basis").is_in(list(allowed))
    )
    if indicator_codes is not None and "indicator_code" in filtered.columns:
        codes = list(dict.fromkeys(indicator_codes))
        restricted = filtered.filter(pl.col("indicator_code").is_in(codes))
        if not restricted.is_empty():
            filtered = restricted
    if filtered.is_empty():
        fallback = frame.filter(
            (pl.col("freq") == freq.value)
            & pl.col("calendar_basis").is_in(list(allowed))
        )
        if fallback.is_empty():
            return allowed[0]
        filtered = fallback

    counts = (
        filtered.group_by("calendar_basis")
        .len()
        .sort(["len", "calendar_basis"], descending=[True, False])
    )
    return str(counts.row(0, named=True)["calendar_basis"])


def selected_indicator_codes(
    selection: FilterSelection,
    catalog: IndicatorCatalog,
    *,
    default_codes: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Resolve global indicator/domain filters to one ordered tuple of codes."""
    known = catalog.indicators
    domain_codes: list[str] | None = None
    if selection.domain is not None:
        domain_codes = sorted(
            code for code, indicator in known.items() if indicator.domain == selection.domain
        )
        domain_set = set(domain_codes)
    else:
        domain_set = set(known)

    if selection.indicators:
        return tuple(code for code in selection.indicators if code in domain_set)
    if domain_codes is not None:
        return tuple(domain_codes)
    if default_codes is not None:
        return tuple(default_codes)
    return tuple(sorted(known))


def _mode_expression(mode: str) -> pl.Expr:
    forecast = pl.col("is_forecast").cast(pl.Boolean).fill_null(False)
    if mode == MODE_ACTUAL:
        return ~forecast
    if mode == MODE_FORECAST:
        return forecast
    return pl.lit(True)


def filter_frame(
    frame: pl.DataFrame,
    selection: FilterSelection,
    *,
    basis: str | None = None,
    indicator_codes: Sequence[str] | None = None,
    source_column: str = "source_id",
    apply_source: bool = True,
) -> pl.DataFrame:
    """Apply global filters to a time-indexed Gold frame without altering values."""
    if frame.is_empty():
        return frame
    columns = set(frame.columns)
    out = frame

    if "freq" in columns:
        out = out.filter(pl.col("freq") == selection.frequency)
    if basis is not None and "calendar_basis" in columns:
        out = out.filter(pl.col("calendar_basis") == basis)
    if "is_forecast" in columns:
        out = out.filter(_mode_expression(selection.mode))
    if "period_end" in columns:
        out = out.filter(pl.col("period_end") >= pl.lit(selection.date_start))
    if "period_start" in columns:
        out = out.filter(pl.col("period_start") <= pl.lit(selection.date_end))

    if (
        apply_source
        and selection.source_id is not None
        and source_column in columns
    ):
        out = out.filter(pl.col(source_column) == selection.source_id)

    if (
        indicator_codes is not None
        and "indicator_code" in columns
    ):
        codes = list(dict.fromkeys(indicator_codes))
        if not codes:
            return out.head(0)
        out = out.filter(pl.col("indicator_code").is_in(codes))
    return out


def filter_macro_series(
    frame: pl.DataFrame,
    selection: FilterSelection,
    *,
    basis: str | None = None,
    indicator_codes: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Filter ``gold.macro_series`` by all global controls."""
    return filter_frame(
        frame,
        selection,
        basis=basis,
        indicator_codes=indicator_codes,
    )


def filter_kpi(
    frame: pl.DataFrame,
    selection: FilterSelection,
    *,
    basis: str | None = None,
) -> pl.DataFrame:
    """Filter ``gold.kpi_macro`` by time/frequency/basis/forecast controls."""
    return filter_frame(frame, selection, basis=basis, indicator_codes=None)


def filter_coverage(
    frame: pl.DataFrame,
    selection: FilterSelection,
    *,
    basis: str | None = None,
    indicator_codes: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Filter ``gold.coverage`` by frequency/basis/indicator; not by date range."""
    if frame.is_empty():
        return frame
    columns = set(frame.columns)
    out = frame
    if "freq" in columns:
        out = out.filter(pl.col("freq") == selection.frequency)
    if basis is not None and "calendar_basis" in columns:
        out = out.filter(pl.col("calendar_basis") == basis)
    if indicator_codes is not None and "indicator_code" in columns:
        codes = list(dict.fromkeys(indicator_codes))
        if not codes:
            return out.head(0)
        out = out.filter(pl.col("indicator_code").is_in(codes))
    return out


def apply_filters(
    frame: pl.DataFrame,
    selection: FilterSelection,
    *,
    basis: str | None = None,
    indicator_codes: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Small convenience wrapper returning filter metadata and filtered frame."""
    filtered = filter_frame(
        frame,
        selection,
        basis=basis,
        indicator_codes=indicator_codes,
    )
    return {
        "frame": filtered,
        "frequency": selection.frequency,
        "calendar_basis": basis,
        "mode": selection.mode,
        "date_start": selection.date_start,
        "date_end": selection.date_end,
    }
