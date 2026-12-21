"""Canonical period arithmetic for the Egypt Macroeconomics Data Platform.

Every observation in this platform is anchored to an explicit *period*, never to a
bare year number.  A period is uniquely identified by the combination of::

    freq, calendar_basis, period_start, period_end

This module enforces the discipline described in the specification:

* ``calendar_basis`` is mandatory; calendar-year and fiscal-year observations are
  never silently merged or relabelled (spec §1.3, §2.3, §4.8).
* Egypt's fiscal year runs from 1 July to 30 June, so ``FY2024`` is the period
  ``2023-07-01 .. 2024-06-30`` (spec §2.3).
* Period boundaries are canonical: a monthly period starts on the first day of a
  month and ends on the last day of the same month, a quarterly period spans
  exactly three months, and an annual period spans exactly twelve months.
* Missing periods are *missing*; nothing here interpolates or fills gaps.

The module is pure standard library and deterministic: identical inputs always
produce identical periods, which is required for reproducible hashing and
observation identity.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import Enum
from typing import Any

__all__ = [
    "FISCAL_YEAR_START_MONTH",
    "CalendarBasis",
    "Frequency",
    "Period",
    "PeriodError",
    "allowed_bases",
    "annual",
    "enumerate_periods",
    "fiscal_year_of",
    "format_period",
    "is_valid_frequency_basis",
    "month",
    "next_period",
    "parse_period",
    "period_containing",
    "periods_between",
    "previous_period",
    "quarter",
]

# Egypt's fiscal year starts on 1 July (spec §2.3).  Kept as a module constant so
# that every code path derives fiscal boundaries from the same value.
FISCAL_YEAR_START_MONTH = 7

_ONE_DAY = timedelta(days=1)


class PeriodError(ValueError):
    """Raised when a period is malformed, ambiguous, or internally inconsistent."""


class _StringEnum(str, Enum):
    """``str`` enum that stringifies to its value (``str, Enum`` is not enough)."""

    def __str__(self) -> str:
        return str(self.value)

    @classmethod
    def parse(cls, value: Any) -> Any:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise PeriodError(f"{cls.__name__} must be a string, got {type(value).__name__}")
        key = value.strip().upper().replace("-", "_").replace(" ", "_")
        try:
            return cls(key)
        except ValueError as exc:
            allowed = ", ".join(member.value for member in cls)
            raise PeriodError(f"Unknown {cls.__name__} {value!r}; expected one of: {allowed}") from exc


class Frequency(_StringEnum):
    """Observation frequency.  Only the three MVP frequencies are supported."""

    MONTHLY = "MONTHLY"
    QUARTERLY = "QUARTERLY"
    ANNUAL = "ANNUAL"

    @classmethod
    def parse(cls, value: Any) -> Frequency:
        if isinstance(value, Frequency):
            return value
        if isinstance(value, str):
            aliases = {
                "M": cls.MONTHLY,
                "MONTH": cls.MONTHLY,
                "MONTHLY": cls.MONTHLY,
                "Q": cls.QUARTERLY,
                "QUARTER": cls.QUARTERLY,
                "QUARTERLY": cls.QUARTERLY,
                "A": cls.ANNUAL,
                "Y": cls.ANNUAL,
                "YEAR": cls.ANNUAL,
                "YEARLY": cls.ANNUAL,
                "ANNUAL": cls.ANNUAL,
            }
            key = value.strip().upper().replace("-", "_").replace(" ", "_")
            if key in aliases:
                return aliases[key]
        return super().parse(value)  # type: ignore[return-value]

    @property
    def months(self) -> int:
        """Number of calendar months covered by one period of this frequency."""
        return {Frequency.MONTHLY: 1, Frequency.QUARTERLY: 3, Frequency.ANNUAL: 12}[self]


class CalendarBasis(_StringEnum):
    """The calendar convention a period is expressed in.

    ``CALENDAR_*`` bases are Gregorian; ``FISCAL_*`` bases follow Egypt's
    July-June fiscal year.  A calendar basis is never inferred from a year
    number alone.
    """

    CALENDAR_YEAR = "CALENDAR_YEAR"
    CALENDAR_QUARTER = "CALENDAR_QUARTER"
    CALENDAR_MONTH = "CALENDAR_MONTH"
    FISCAL_YEAR = "FISCAL_YEAR"
    FISCAL_QUARTER = "FISCAL_QUARTER"

    @classmethod
    def parse(cls, value: Any) -> CalendarBasis:
        if isinstance(value, CalendarBasis):
            return value
        if isinstance(value, str):
            aliases = {
                "CY": cls.CALENDAR_YEAR,
                "CALENDAR": cls.CALENDAR_YEAR,
                "CALENDAR_YEAR": cls.CALENDAR_YEAR,
                "CQ": cls.CALENDAR_QUARTER,
                "CALENDAR_QUARTER": cls.CALENDAR_QUARTER,
                "CM": cls.CALENDAR_MONTH,
                "CALENDAR_MONTH": cls.CALENDAR_MONTH,
                "FY": cls.FISCAL_YEAR,
                "FISCAL": cls.FISCAL_YEAR,
                "FISCAL_YEAR": cls.FISCAL_YEAR,
                "FQ": cls.FISCAL_QUARTER,
                "FISCAL_QUARTER": cls.FISCAL_QUARTER,
            }
            key = value.strip().upper().replace("-", "_").replace(" ", "_")
            if key in aliases:
                return aliases[key]
        return super().parse(value)  # type: ignore[return-value]

    @property
    def is_fiscal(self) -> bool:
        return self.value.startswith("FISCAL")


_ALLOWED_BASES: Mapping[Frequency, frozenset[CalendarBasis]] = {
    Frequency.MONTHLY: frozenset({CalendarBasis.CALENDAR_MONTH}),
    Frequency.QUARTERLY: frozenset(
        {CalendarBasis.CALENDAR_QUARTER, CalendarBasis.FISCAL_QUARTER}
    ),
    Frequency.ANNUAL: frozenset({CalendarBasis.CALENDAR_YEAR, CalendarBasis.FISCAL_YEAR}),
}


def allowed_bases(freq: Frequency | str) -> frozenset[CalendarBasis]:
    """Return the calendar bases that are valid for ``freq``."""
    return _ALLOWED_BASES[Frequency.parse(freq)]


def is_valid_frequency_basis(freq: Frequency | str, basis: CalendarBasis | str) -> bool:
    """Return ``True`` if ``basis`` can describe a period of frequency ``freq``."""
    try:
        return CalendarBasis.parse(basis) in _ALLOWED_BASES[Frequency.parse(freq)]
    except PeriodError:
        return False


# ---------------------------------------------------------------------------
# Low-level date helpers
# ---------------------------------------------------------------------------


def _last_day_of_month(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


def _add_months(anchor: date, months: int) -> date:
    """Return the first day of the month ``months`` months after ``anchor``."""
    total = anchor.year * 12 + (anchor.month - 1) + months
    year, month_index = divmod(total, 12)
    return date(year, month_index + 1, 1)


def _coerce_date(value: Any, field: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        try:
            return date.fromisoformat(value.strip())
        except ValueError as exc:
            raise PeriodError(f"{field} must be an ISO date (YYYY-MM-DD), got {value!r}") from exc
    raise PeriodError(f"{field} must be a date or ISO date string, got {type(value).__name__}")


def fiscal_year_of(day: date) -> int:
    """Return the Egyptian fiscal year that contains ``day``.

    ``2023-07-01`` .. ``2024-06-30`` -> ``2024``.  The fiscal year is named after
    the calendar year in which it ends.
    """
    day = _coerce_date(day, "day")
    return day.year + 1 if day.month >= FISCAL_YEAR_START_MONTH else day.year


def _canonical_bounds(
    start: date, freq: Frequency, basis: CalendarBasis
) -> tuple[date, date]:
    """Return the canonical ``(start, end)`` for the period containing ``start``."""
    if freq is Frequency.ANNUAL:
        if basis is CalendarBasis.CALENDAR_YEAR:
            return date(start.year, 1, 1), date(start.year, 12, 31)
        fiscal_start_year = (
            start.year if start.month >= FISCAL_YEAR_START_MONTH else start.year - 1
        )
        fiscal_start = date(fiscal_start_year, FISCAL_YEAR_START_MONTH, 1)
        return fiscal_start, _add_months(fiscal_start, 12) - _ONE_DAY

    if freq is Frequency.QUARTERLY:
        if basis is CalendarBasis.CALENDAR_QUARTER:
            quarter_start_month = ((start.month - 1) // 3) * 3 + 1
            quarter_start = date(start.year, quarter_start_month, 1)
        else:
            fiscal_start_year = (
                start.year if start.month >= FISCAL_YEAR_START_MONTH else start.year - 1
            )
            fiscal_anchor = date(fiscal_start_year, FISCAL_YEAR_START_MONTH, 1)
            months_since = (start.year - fiscal_anchor.year) * 12 + (
                start.month - fiscal_anchor.month
            )
            quarter_start = _add_months(fiscal_anchor, (months_since // 3) * 3)
        return quarter_start, _add_months(quarter_start, 3) - _ONE_DAY

    if freq is Frequency.MONTHLY:
        month_start = date(start.year, start.month, 1)
        return month_start, _last_day_of_month(start.year, start.month)

    raise PeriodError(f"Unsupported frequency: {freq!r}")


# ---------------------------------------------------------------------------
# Period value object
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Period:
    """A canonical, validated observation period.

    Construction validates that the boundaries are canonical for the requested
    frequency and basis, and derives ``fiscal_year`` for fiscal bases.  Calendar
    periods deliberately carry ``fiscal_year = None`` so that a calendar period
    can never masquerade as a fiscal one.
    """

    freq: Frequency
    calendar_basis: CalendarBasis
    period_start: date
    period_end: date
    fiscal_year: int | None = None

    def __post_init__(self) -> None:
        freq = Frequency.parse(self.freq)
        basis = CalendarBasis.parse(self.calendar_basis)
        start = _coerce_date(self.period_start, "period_start")
        end = _coerce_date(self.period_end, "period_end")

        if basis not in _ALLOWED_BASES[freq]:
            allowed = ", ".join(sorted(b.value for b in _ALLOWED_BASES[freq]))
            raise PeriodError(
                f"calendar_basis {basis.value} is not valid for freq {freq.value}; "
                f"allowed: {allowed}"
            )
        if end < start:
            raise PeriodError(f"period_end {end} precedes period_start {start}")

        canonical_start, canonical_end = _canonical_bounds(start, freq, basis)
        if (start, end) != (canonical_start, canonical_end):
            raise PeriodError(
                f"{start}..{end} is not a canonical {freq.value}/{basis.value} period; "
                f"expected {canonical_start}..{canonical_end}"
            )

        fiscal_year = self.fiscal_year
        if basis.is_fiscal:
            expected_fy = fiscal_year_of(end)
            if fiscal_year is None:
                fiscal_year = expected_fy
            elif int(fiscal_year) != expected_fy:
                raise PeriodError(
                    f"fiscal_year {fiscal_year} does not match period_end {end} "
                    f"(expected FY{expected_fy})"
                )
        elif fiscal_year is not None:
            raise PeriodError(
                f"calendar periods must not carry fiscal_year (got {fiscal_year}); "
                "calendar and fiscal bases must stay distinguishable"
            )

        object.__setattr__(self, "freq", freq)
        object.__setattr__(self, "calendar_basis", basis)
        object.__setattr__(self, "period_start", start)
        object.__setattr__(self, "period_end", end)
        object.__setattr__(self, "fiscal_year", fiscal_year)

    # -- identity ---------------------------------------------------------

    @property
    def identity(self) -> tuple[str, str, date, date]:
        """The ``(freq, calendar_basis, period_start, period_end)`` identity tuple."""
        return (self.freq.value, self.calendar_basis.value, self.period_start, self.period_end)

    @property
    def sort_key(self) -> tuple[date, str, str]:
        return (self.period_end, self.freq.value, self.calendar_basis.value)

    @property
    def year(self) -> int:
        """The named year: calendar year, or fiscal year for fiscal periods."""
        if self.fiscal_year is not None:
            return self.fiscal_year
        return self.period_end.year

    @property
    def quarter(self) -> int | None:
        """Quarter number (1-4) for quarterly periods, else ``None``.

        Fiscal quarters are numbered from the July start of the fiscal year
        (Q1 = Jul-Sep), not from January.
        """
        if self.freq is not Frequency.QUARTERLY:
            return None
        if self.calendar_basis is CalendarBasis.FISCAL_QUARTER:
            assert self.fiscal_year is not None  # guaranteed by __post_init__
            months_since_fy_start = (self.period_end.year - (self.fiscal_year - 1)) * 12 + (
                self.period_end.month - FISCAL_YEAR_START_MONTH
            )
            return months_since_fy_start // 3 + 1
        return (self.period_end.month - 1) // 3 + 1

    @property
    def label(self) -> str:
        """Human label that never hides the period basis.

        ``CY2024 -> "2024"``, ``FY2024 -> "FY2024"``, ``Q4 2024``,
        ``FY2024 Q2``, ``Dec 2024``.
        """
        if self.freq is Frequency.ANNUAL:
            if self.calendar_basis is CalendarBasis.FISCAL_YEAR:
                return f"FY{self.fiscal_year}"
            return str(self.period_end.year)
        if self.freq is Frequency.QUARTERLY:
            quarter = self.quarter
            if self.calendar_basis is CalendarBasis.FISCAL_QUARTER:
                return f"FY{self.fiscal_year} Q{quarter}"
            return f"Q{quarter} {self.period_end.year}"
        return f"{self.period_end:%b} {self.period_end.year}"

    def to_dict(self) -> dict[str, Any]:
        """Serializable representation (ISO dates) used in Parquet/JSON payloads."""
        return {
            "freq": self.freq.value,
            "calendar_basis": self.calendar_basis.value,
            "period_start": self.period_start.isoformat(),
            "period_end": self.period_end.isoformat(),
            "fiscal_year": self.fiscal_year,
        }

    def as_row(self) -> dict[str, Any]:
        """Row shaped for ``silver.dim_period`` (spec §3.3)."""
        return {
            "period_end": self.period_end,
            "freq": self.freq.value,
            "calendar_basis": self.calendar_basis.value,
            "period_start": self.period_start,
            "fiscal_year": self.fiscal_year,
        }

    @classmethod
    def from_row(cls, row: Mapping[str, Any]) -> Period:
        """Rebuild a period from a DuckDB/Parquet row."""
        fiscal_year = row.get("fiscal_year")
        if fiscal_year is not None:
            fiscal_year = int(fiscal_year)
        return cls(
            freq=row["freq"],
            calendar_basis=row["calendar_basis"],
            period_start=_coerce_date(row["period_start"], "period_start"),
            period_end=_coerce_date(row["period_end"], "period_end"),
            fiscal_year=fiscal_year,
        )

    def __str__(self) -> str:
        return self.label


# ---------------------------------------------------------------------------
# Constructors
# ---------------------------------------------------------------------------


def annual(year: int, basis: CalendarBasis | str = CalendarBasis.CALENDAR_YEAR) -> Period:
    """Build an annual period.

    ``annual(2024)`` -> ``2024-01-01 .. 2024-12-31`` (CALENDAR_YEAR)
    ``annual(2024, FISCAL_YEAR)`` -> ``2023-07-01 .. 2024-06-30`` (FY2024)
    """
    basis = CalendarBasis.parse(basis)
    if basis is CalendarBasis.CALENDAR_YEAR:
        start = date(int(year), 1, 1)
    elif basis is CalendarBasis.FISCAL_YEAR:
        start = date(int(year) - 1, FISCAL_YEAR_START_MONTH, 1)
    else:
        raise PeriodError(f"basis {basis.value} is not valid for an annual period")
    start, end = _canonical_bounds(start, Frequency.ANNUAL, basis)
    return Period(Frequency.ANNUAL, basis, start, end)


def quarter(
    year: int,
    quarter_number: int,
    basis: CalendarBasis | str = CalendarBasis.CALENDAR_QUARTER,
) -> Period:
    """Build a quarterly period.

    For ``CALENDAR_QUARTER`` ``year`` is the calendar year.  For
    ``FISCAL_QUARTER`` ``year`` is the *fiscal* year, so ``quarter(2024, 1,
    FISCAL_QUARTER)`` is ``2023-07-01 .. 2023-09-30`` (FY2024 Q1).
    """
    basis = CalendarBasis.parse(basis)
    quarter_number = int(quarter_number)
    if quarter_number not in (1, 2, 3, 4):
        raise PeriodError(f"quarter must be 1-4, got {quarter_number}")
    if basis is CalendarBasis.CALENDAR_QUARTER:
        start = date(int(year), 3 * (quarter_number - 1) + 1, 1)
    elif basis is CalendarBasis.FISCAL_QUARTER:
        fiscal_start = date(int(year) - 1, FISCAL_YEAR_START_MONTH, 1)
        start = _add_months(fiscal_start, 3 * (quarter_number - 1))
    else:
        raise PeriodError(f"basis {basis.value} is not valid for a quarterly period")
    start, end = _canonical_bounds(start, Frequency.QUARTERLY, basis)
    return Period(Frequency.QUARTERLY, basis, start, end)


def month(year: int, month_number: int) -> Period:
    """Build a calendar month period."""
    month_number = int(month_number)
    if month_number not in range(1, 13):
        raise PeriodError(f"month must be 1-12, got {month_number}")
    start, end = _canonical_bounds(
        date(int(year), month_number, 1), Frequency.MONTHLY, CalendarBasis.CALENDAR_MONTH
    )
    return Period(Frequency.MONTHLY, CalendarBasis.CALENDAR_MONTH, start, end)


def period_containing(
    day: date | datetime | str,
    freq: Frequency | str,
    basis: CalendarBasis | str,
) -> Period:
    """Return the canonical period of ``freq``/``basis`` that contains ``day``.

    This is the only sanctioned way to map a source date onto a period.  The
    caller must state the frequency and basis; nothing is inferred.
    """
    day = _coerce_date(day, "day")
    freq = Frequency.parse(freq)
    basis = CalendarBasis.parse(basis)
    if basis not in _ALLOWED_BASES[freq]:
        allowed = ", ".join(sorted(b.value for b in _ALLOWED_BASES[freq]))
        raise PeriodError(
            f"calendar_basis {basis.value} is not valid for freq {freq.value}; "
            f"allowed: {allowed}"
        )
    start, end = _canonical_bounds(day, freq, basis)
    return Period(freq, basis, start, end)


def next_period(period: Period) -> Period:
    """Return the period immediately after ``period`` on the same series."""
    start = _add_months(period.period_start, period.freq.months)
    end = _add_months(start, period.freq.months) - _ONE_DAY
    return Period(period.freq, period.calendar_basis, start, end)


def previous_period(period: Period) -> Period:
    """Return the period immediately before ``period`` on the same series."""
    start = _add_months(period.period_start, -period.freq.months)
    end = _add_months(start, period.freq.months) - _ONE_DAY
    return Period(period.freq, period.calendar_basis, start, end)


def enumerate_periods(start: Period, end: Period) -> list[Period]:
    """Return every expected period from ``start`` to ``end`` inclusive.

    Used by continuity/completeness checks (spec §1.4, §4.2).  Frequencies and
    calendar bases must match: mixing them would produce a meaningless grid.
    """
    if start.freq is not end.freq or start.calendar_basis is not end.calendar_basis:
        raise PeriodError(
            "enumerate_periods requires the same freq and calendar_basis "
            f"(got {start.freq.value}/{start.calendar_basis.value} and "
            f"{end.freq.value}/{end.calendar_basis.value})"
        )
    if end.period_start < start.period_start:
        raise PeriodError(f"end period {end} precedes start period {start}")

    periods: list[Period] = []
    cursor = start
    while cursor.period_start <= end.period_start:
        periods.append(cursor)
        cursor = next_period(cursor)
    return periods


def periods_between(
    start_date: date | str,
    end_date: date | str,
    freq: Frequency | str,
    basis: CalendarBasis | str,
) -> list[Period]:
    """Enumerate all periods of a series between two dates (inclusive)."""
    return enumerate_periods(
        period_containing(start_date, freq, basis),
        period_containing(end_date, freq, basis),
    )


# ---------------------------------------------------------------------------
# Parsing and formatting of source period labels
# ---------------------------------------------------------------------------

_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_FY_RE = re.compile(r"^FY\s*(\d{4})(?:\s*[-_/]?\s*Q([1-4]))?$", re.IGNORECASE)
_YEAR_QUARTER_RE = re.compile(r"^(\d{4})\s*[-_/]?\s*Q([1-4])$", re.IGNORECASE)
_QUARTER_YEAR_RE = re.compile(r"^Q([1-4])\s*[-_/]?\s*(\d{4})$", re.IGNORECASE)
_YEAR_MONTH_RE = re.compile(r"^(\d{4})[-/](\d{1,2})$")
_MONTH_NAME_RE = re.compile(r"^([A-Za-z]{3,9})[\s\-/]+(\d{4})$")
_YEAR_RE = re.compile(r"^(\d{4})$")

_MONTH_LOOKUP: dict[str, int] = {}
for _index, _name in enumerate(calendar.month_name):
    if _name:
        _MONTH_LOOKUP[_name.lower()] = _index
for _index, _name in enumerate(calendar.month_abbr):
    if _name:
        _MONTH_LOOKUP[_name.lower()] = _index


def _require_compatible(period: Period, freq: Frequency | None, basis: CalendarBasis | None) -> Period:
    if freq is not None and period.freq is not freq:
        raise PeriodError(f"parsed period {period.label} has freq {period.freq.value}, expected {freq.value}")
    if basis is not None and period.calendar_basis is not basis:
        raise PeriodError(
            f"parsed period {period.label} has calendar_basis {period.calendar_basis.value}, "
            f"expected {basis.value}"
        )
    return period


def parse_period(
    text: str,
    freq: Frequency | str | None = None,
    basis: CalendarBasis | str | None = None,
) -> Period:
    """Parse a period label emitted by a source or a human.

    Supported forms (case-insensitive)::

        2024                annual (calendar by default)
        FY2024              fiscal year (Egypt: 2023-07-01 .. 2024-06-30)
        2024Q4, Q4 2024     calendar quarter
        FY2024 Q2           fiscal quarter
        2024-12             calendar month
        Dec 2024            calendar month
        2024-12-31          ISO date (requires explicit freq and basis)

    ``freq``/``basis`` are optional for self-describing labels and act as
    assertions when provided.  A bare year is **never** silently treated as a
    fiscal year: pass ``basis=FISCAL_YEAR`` to opt in.
    """
    if not isinstance(text, str) or not text.strip():
        raise PeriodError(f"period label must be a non-empty string, got {text!r}")

    raw = text.strip()
    freq_opt = Frequency.parse(freq) if freq is not None else None
    basis_opt = CalendarBasis.parse(basis) if basis is not None else None

    match = _ISO_DATE_RE.match(raw)
    if match:
        if freq_opt is None or basis_opt is None:
            raise PeriodError(
                f"ISO date {raw!r} is ambiguous without explicit freq and calendar_basis"
            )
        try:
            day = date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
        except ValueError as exc:
            raise PeriodError(f"Invalid ISO date {raw!r}: {exc}") from exc
        return _require_compatible(period_containing(day, freq_opt, basis_opt), freq_opt, basis_opt)

    match = _FY_RE.match(raw)
    if match:
        fiscal_year = int(match.group(1))
        quarter_number = match.group(2)
        period = (
            quarter(fiscal_year, int(quarter_number), CalendarBasis.FISCAL_QUARTER)
            if quarter_number
            else annual(fiscal_year, CalendarBasis.FISCAL_YEAR)
        )
        return _require_compatible(period, freq_opt, basis_opt)

    match = _YEAR_QUARTER_RE.match(raw) or _QUARTER_YEAR_RE.match(raw)
    if match:
        if _YEAR_QUARTER_RE.match(raw):
            year, quarter_number = int(match.group(1)), int(match.group(2))
        else:
            quarter_number, year = int(match.group(1)), int(match.group(2))
        period_basis = basis_opt or CalendarBasis.CALENDAR_QUARTER
        if period_basis not in (CalendarBasis.CALENDAR_QUARTER, CalendarBasis.FISCAL_QUARTER):
            raise PeriodError(f"quarter label {raw!r} is incompatible with basis {period_basis.value}")
        period = quarter(year, quarter_number, period_basis)
        return _require_compatible(period, freq_opt, basis_opt)

    match = _YEAR_MONTH_RE.match(raw)
    if match:
        period = month(int(match.group(1)), int(match.group(2)))
        return _require_compatible(period, freq_opt, basis_opt)

    match = _MONTH_NAME_RE.match(raw)
    if match:
        month_number = _MONTH_LOOKUP.get(match.group(1).lower())
        if month_number is None:
            raise PeriodError(f"unknown month name in {raw!r}")
        period = month(int(match.group(2)), month_number)
        return _require_compatible(period, freq_opt, basis_opt)

    match = _YEAR_RE.match(raw)
    if match:
        year = int(match.group(1))
        period_basis = basis_opt or CalendarBasis.CALENDAR_YEAR
        if period_basis not in (CalendarBasis.CALENDAR_YEAR, CalendarBasis.FISCAL_YEAR):
            raise PeriodError(f"bare year {raw!r} is incompatible with basis {period_basis.value}")
        period = annual(year, period_basis)
        return _require_compatible(period, freq_opt, basis_opt)

    raise PeriodError(f"Unrecognized period label: {raw!r}")


def format_period(period: Period) -> str:
    """Format a period using its basis-aware label."""
    return period.label


def iter_periods(periods: Iterable[Period]) -> Iterator[Period]:
    """Yield periods sorted by period end (stable helper for builders)."""
    yield from sorted(periods, key=lambda p: p.sort_key)


# Keep ``Sequence`` imported for type-checking of external callers' convenience.
_ = Sequence
