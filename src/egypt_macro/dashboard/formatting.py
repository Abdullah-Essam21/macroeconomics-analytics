"""Display formatting that preserves period basis and missingness.

All labels are basis-aware: a calendar-year observation renders as ``2024``
while an Egyptian fiscal-year observation renders as ``FY2024``.  Missing
values render as an explicit em dash and are never converted to zero.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime
from typing import Any

from egypt_macro.periods import CalendarBasis, Frequency, Period

__all__ = [
    "BASIS_LABELS",
    "FREQUENCY_LABELS",
    "MODE_LABELS",
    "badge_display",
    "format_date",
    "format_value",
    "period_label",
    "period_labels",
    "unit_label",
]

FREQUENCY_LABELS: dict[str, str] = {
    "ANNUAL": "Annual",
    "QUARTERLY": "Quarterly",
    "MONTHLY": "Monthly",
}

BASIS_LABELS: dict[str, str] = {
    "CALENDAR_YEAR": "Calendar year (CY)",
    "CALENDAR_QUARTER": "Calendar quarter (CQ)",
    "CALENDAR_MONTH": "Calendar month",
    "FISCAL_YEAR": "Fiscal year (Jul-Jun)",
    "FISCAL_QUARTER": "Fiscal quarter (Jul-Jun)",
}

MODE_LABELS: dict[str, str] = {
    "ACTUAL": "Actual",
    "FORECAST": "Forecast",
    "BOTH": "Both",
}

_BADGE_ICONS: dict[str, str] = {
    "GREEN": "🟢",
    "YELLOW": "🟡",
    "RED": "🔴",
    "GRAY": "⚪",
}

_UNIT_LABELS: dict[str, str] = {
    "percent": "%",
    "percent_gdp": "% of GDP",
    "USD": "USD",
    "USD_per_person": "USD per person",
    "persons": "persons",
    "EGP_per_USD": "EGP per USD",
    "EGP": "EGP",
    "index": "index",
    "ratio": "ratio",
    "count": "count",
    "intl_dollar": "international $",
    "intl_dollar_per_person": "international $ per person",
    "EGP_per_intl_dollar": "EGP per international $",
    "years": "years",
    "per_1000": "per 1,000",
    "per_100000": "per 100,000 live births",
    "births_per_woman": "births per woman",
    "kWh_per_person": "kWh per person",
    "kg_oil_equivalent_per_person": "kg oil eq. per person",
    "per_100_people": "per 100 people",
    "months": "months of imports",
}

MISSING_DISPLAY = "—"


def period_label(value: Mapping[str, Any] | Period) -> str:
    """Return a basis-aware label for a period row or :class:`Period`."""
    if isinstance(value, Period):
        return value.label
    try:
        return Period.from_row(value).label
    except Exception:
        # Defensive fallback that still refuses to hide the basis.
        freq = str(value.get("freq", ""))
        basis = str(value.get("calendar_basis", ""))
        fiscal_year = value.get("fiscal_year")
        period_end = value.get("period_end")
        if isinstance(period_end, datetime):
            period_end = period_end.date()
        if freq == Frequency.ANNUAL.value:
            if basis == CalendarBasis.FISCAL_YEAR.value and fiscal_year is not None:
                return f"FY{fiscal_year}"
            if isinstance(period_end, date):
                return str(period_end.year)
        if freq == Frequency.QUARTERLY.value:
            if basis == CalendarBasis.FISCAL_QUARTER.value and fiscal_year is not None:
                return f"FY{fiscal_year}"
            if isinstance(period_end, date):
                return f"Q{(period_end.month - 1) // 3 + 1} {period_end.year}"
        if isinstance(period_end, date):
            return f"{period_end:%b %Y}"
        return f"{freq}/{basis}"


def period_labels(rows: list[Mapping[str, Any]] | Any) -> list[str]:
    """Return basis-aware labels for a sequence of row mappings."""
    return [period_label(row) for row in rows]


def unit_label(unit: str | None) -> str:
    """Return a human-readable label for a canonical unit."""
    if unit is None:
        return ""
    return _UNIT_LABELS.get(unit, unit)


def badge_display(badge: str | None) -> str:
    """Return a badge with a visual indicator while keeping the raw name."""
    if badge is None:
        return MISSING_DISPLAY
    icon = _BADGE_ICONS.get(badge.upper())
    return f"{icon} {badge}" if icon else str(badge)


def format_date(value: date | datetime | str | None) -> str:
    """Format a date for tables and captions; ``None`` stays explicit."""
    if value is None:
        return MISSING_DISPLAY
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    return str(value)


def _format_number(value: float, decimals: int) -> str:
    return f"{value:,.{decimals}f}"


def format_value(value: float | int | None, unit: str | None, *, decimals: int | None = None) -> str:
    """Format a numeric value for its unit without ever inventing a value."""
    if value is None:
        return MISSING_DISPLAY
    number = float(value)

    if unit == "percent":
        places = 2 if decimals is None else decimals
        return f"{_format_number(number, places)}%"
    if unit == "percent_gdp":
        places = 2 if decimals is None else decimals
        return f"{_format_number(number, places)}% of GDP"
    if unit == "USD":
        sign = "-" if number < 0 else ""
        magnitude = abs(number)
        if magnitude >= 1e12:
            return f"{sign}${magnitude / 1e12:,.2f}T"
        if magnitude >= 1e9:
            return f"{sign}${magnitude / 1e9:,.2f}B"
        if magnitude >= 1e6:
            return f"{sign}${magnitude / 1e6:,.2f}M"
        if magnitude >= 1e3:
            return f"{sign}${magnitude / 1e3:,.2f}K"
        return f"{sign}${magnitude:,.2f}"
    if unit == "USD_per_person":
        return f"${_format_number(number, 2 if decimals is None else decimals)}"
    if unit == "persons":
        magnitude = abs(number)
        sign = "-" if number < 0 else ""
        if magnitude >= 1e9:
            return f"{sign}{magnitude / 1e9:,.2f}B"
        if magnitude >= 1e6:
            return f"{sign}{magnitude / 1e6:,.2f}M"
        if magnitude >= 1e3:
            return f"{sign}{magnitude / 1e3:,.2f}K"
        return f"{sign}{magnitude:,.0f}"
    if unit == "EGP_per_USD":
        return f"{_format_number(number, 2 if decimals is None else decimals)} EGP/USD"
    if unit == "EGP":
        return f"EGP {_format_number(number, 2 if decimals is None else decimals)}"
    if unit == "index":
        return _format_number(number, 1 if decimals is None else decimals)
    if unit == "ratio":
        return _format_number(number, 2 if decimals is None else decimals)
    if unit == "count":
        return _format_number(number, 0 if decimals is None else decimals)
    if unit == "intl_dollar":
        sign = "-" if number < 0 else ""
        magnitude = abs(number)
        if magnitude >= 1e12:
            return f"{sign}Int'l ${magnitude / 1e12:,.2f}T"
        if magnitude >= 1e9:
            return f"{sign}Int'l ${magnitude / 1e9:,.2f}B"
        if magnitude >= 1e6:
            return f"{sign}Int'l ${magnitude / 1e6:,.2f}M"
        if magnitude >= 1e3:
            return f"{sign}Int'l ${magnitude / 1e3:,.2f}K"
        return f"{sign}Int'l ${magnitude:,.2f}"
    if unit == "intl_dollar_per_person":
        sign = "-" if number < 0 else ""
        return f"{sign}Int'l ${_format_number(abs(number), 2 if decimals is None else decimals)}"
    if unit == "EGP_per_intl_dollar":
        return f"{_format_number(number, 2 if decimals is None else decimals)} EGP/Int'l $"
    if unit == "years":
        return f"{_format_number(number, 1 if decimals is None else decimals)} years"
    if unit == "per_1000":
        return f"{_format_number(number, 1 if decimals is None else decimals)} per 1,000"
    if unit == "per_100000":
        return f"{_format_number(number, 1 if decimals is None else decimals)} per 100,000"
    if unit == "births_per_woman":
        return f"{_format_number(number, 2 if decimals is None else decimals)} births per woman"
    if unit == "kWh_per_person":
        return f"{_format_number(number, 0 if decimals is None else decimals)} kWh per person"
    if unit == "kg_oil_equivalent_per_person":
        return (
            f"{_format_number(number, 1 if decimals is None else decimals)} "
            "kg oil eq. per person"
        )
    if unit == "per_100_people":
        return f"{_format_number(number, 1 if decimals is None else decimals)} per 100 people"
    if unit == "months":
        return f"{_format_number(number, 1 if decimals is None else decimals)} months of imports"
    places = 2 if decimals is None else decimals
    return _format_number(number, places)
