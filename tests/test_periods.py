"""Tests for canonical period arithmetic (spec §1.3, §2.3, §4.8)."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from egypt_macro.periods import (
    FISCAL_YEAR_START_MONTH,
    CalendarBasis,
    Frequency,
    Period,
    PeriodError,
    annual,
    enumerate_periods,
    fiscal_year_of,
    format_period,
    month,
    next_period,
    parse_period,
    period_containing,
    periods_between,
    previous_period,
    quarter,
)

FY = CalendarBasis.FISCAL_YEAR
CY = CalendarBasis.CALENDAR_YEAR
FQ = CalendarBasis.FISCAL_QUARTER
CQ = CalendarBasis.CALENDAR_QUARTER
CM = CalendarBasis.CALENDAR_MONTH


# ---------------------------------------------------------------------------
# Constructors and boundaries
# ---------------------------------------------------------------------------


def test_fiscal_year_starts_in_july() -> None:
    assert FISCAL_YEAR_START_MONTH == 7


def test_calendar_year_bounds() -> None:
    p = annual(2024)
    assert (p.period_start, p.period_end) == (date(2024, 1, 1), date(2024, 12, 31))
    assert p.freq is Frequency.ANNUAL
    assert p.calendar_basis is CY
    assert p.fiscal_year is None
    assert p.year == 2024


def test_fiscal_year_2024_is_july_2023_to_june_2024() -> None:
    p = annual(2024, FY)
    assert (p.period_start, p.period_end) == (date(2023, 7, 1), date(2024, 6, 30))
    assert p.freq is Frequency.ANNUAL
    assert p.calendar_basis is FY
    assert p.fiscal_year == 2024
    assert p.year == 2024


def test_fiscal_and_calendar_2024_are_never_equal() -> None:
    cy = annual(2024, CY)
    fy = annual(2024, FY)
    assert cy != fy
    assert cy.identity != fy.identity
    assert cy.period_start != fy.period_start
    assert cy.period_end != fy.period_end
    assert len({cy, fy}) == 2


@pytest.mark.parametrize(
    ("day", "expected"),
    [
        (date(2023, 7, 1), 2024),
        (date(2024, 6, 30), 2024),
        (date(2024, 7, 1), 2025),
        (date(2023, 6, 30), 2023),
        (date(2024, 1, 1), 2024),
        (date(2024, 12, 31), 2025),
    ],
)
def test_fiscal_year_of(day: date, expected: int) -> None:
    assert fiscal_year_of(day) == expected


def test_month_bounds_handle_leap_years() -> None:
    feb_leap = month(2024, 2)
    assert (feb_leap.period_start, feb_leap.period_end) == (
        date(2024, 2, 1),
        date(2024, 2, 29),
    )
    feb_common = month(2023, 2)
    assert feb_common.period_end == date(2023, 2, 28)
    dec = month(2024, 12)
    assert dec.period_end == date(2024, 12, 31)
    assert dec.freq is Frequency.MONTHLY
    assert dec.calendar_basis is CM


@pytest.mark.parametrize(
    ("q", "start", "end"),
    [
        (1, date(2024, 1, 1), date(2024, 3, 31)),
        (2, date(2024, 4, 1), date(2024, 6, 30)),
        (3, date(2024, 7, 1), date(2024, 9, 30)),
        (4, date(2024, 10, 1), date(2024, 12, 31)),
    ],
)
def test_calendar_quarters(q: int, start: date, end: date) -> None:
    p = quarter(2024, q)
    assert (p.period_start, p.period_end) == (start, end)
    assert p.freq is Frequency.QUARTERLY
    assert p.calendar_basis is CQ
    assert p.quarter == q
    assert p.fiscal_year is None


@pytest.mark.parametrize(
    ("fy", "q", "start", "end"),
    [
        (2024, 1, date(2023, 7, 1), date(2023, 9, 30)),
        (2024, 2, date(2023, 10, 1), date(2023, 12, 31)),
        (2024, 3, date(2024, 1, 1), date(2024, 3, 31)),
        (2024, 4, date(2024, 4, 1), date(2024, 6, 30)),
    ],
)
def test_fiscal_quarters(fy: int, q: int, start: date, end: date) -> None:
    p = quarter(fy, q, FQ)
    assert (p.period_start, p.period_end) == (start, end)
    assert p.calendar_basis is FQ
    assert p.fiscal_year == fy
    assert p.quarter == q


@pytest.mark.parametrize("bad", [0, 5, -1])
def test_quarter_number_range(bad: int) -> None:
    with pytest.raises(PeriodError):
        quarter(2024, bad)


@pytest.mark.parametrize("bad", [0, 13])
def test_month_number_range(bad: int) -> None:
    with pytest.raises(PeriodError):
        month(2024, bad)


# ---------------------------------------------------------------------------
# period_containing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("day", "expected_label"),
    [
        (date(2023, 7, 1), "FY2024"),
        (date(2024, 6, 30), "FY2024"),
        (date(2024, 7, 1), "FY2025"),
        (date(2023, 6, 30), "FY2023"),
    ],
)
def test_period_containing_fiscal_year(day: date, expected_label: str) -> None:
    p = period_containing(day, Frequency.ANNUAL, FY)
    assert p.label == expected_label
    assert p.period_start <= day <= p.period_end


def test_period_containing_accepts_strings_and_datetimes() -> None:
    assert period_containing("2024-06-30", "annual", "fiscal_year") == annual(2024, FY)
    assert period_containing(datetime(2024, 6, 30, 23, 59), "ANNUAL", "FY") == annual(2024, FY)
    assert period_containing("2024-12-15", "monthly", "calendar_month") == month(2024, 12)
    assert period_containing("2023-11-15", "quarterly", "fiscal_quarter") == quarter(2024, 2, FQ)
    assert period_containing("2024-08-15", "quarterly", "fiscal_quarter") == quarter(2025, 1, FQ)
    assert period_containing("2024-08-15", "quarterly", "calendar_quarter") == quarter(2024, 3, CQ)


def test_period_containing_rejects_incompatible_basis() -> None:
    with pytest.raises(PeriodError):
        period_containing(date(2024, 1, 1), Frequency.MONTHLY, FY)


# ---------------------------------------------------------------------------
# next / previous
# ---------------------------------------------------------------------------


def test_next_previous_monthly_crosses_year_boundary() -> None:
    dec = month(2024, 12)
    jan = next_period(dec)
    assert (jan.period_start, jan.period_end) == (date(2025, 1, 1), date(2025, 1, 31))
    assert previous_period(jan) == dec


def test_next_previous_quarterly() -> None:
    q4 = quarter(2024, 4)
    assert next_period(q4) == quarter(2025, 1)
    assert previous_period(quarter(2025, 1)) == q4


def test_next_previous_fiscal_quarter_crosses_fy() -> None:
    q4 = quarter(2024, 4, FQ)
    q_next = next_period(q4)
    assert q_next == quarter(2025, 1, FQ)
    assert q_next.period_start == date(2024, 7, 1)
    assert q_next.fiscal_year == 2025
    assert q_next.quarter == 1
    assert q_next.label == "FY2025 Q1"
    assert previous_period(q_next) == q4
    assert previous_period(q4).label == "FY2024 Q3"
    assert previous_period(q4).quarter == 3


def test_next_previous_fiscal_year() -> None:
    fy = annual(2024, FY)
    assert next_period(fy) == annual(2025, FY)
    assert previous_period(fy) == annual(2023, FY)
    assert previous_period(fy).period_start == date(2022, 7, 1)


# ---------------------------------------------------------------------------
# enumerate_periods / periods_between
# ---------------------------------------------------------------------------


def test_enumerate_calendar_annual() -> None:
    periods = enumerate_periods(annual(2000), annual(2024))
    assert len(periods) == 25
    assert periods[0] == annual(2000)
    assert periods[-1] == annual(2024)
    assert all(p.calendar_basis is CY and p.fiscal_year is None for p in periods)


def test_enumerate_fiscal_annual() -> None:
    periods = enumerate_periods(annual(2000, FY), annual(2024, FY))
    assert len(periods) == 25
    assert periods[0].period_start == date(1999, 7, 1)
    assert periods[-1].period_end == date(2024, 6, 30)
    assert [p.fiscal_year for p in periods] == list(range(2000, 2025))


def test_enumerate_monthly_and_quarterly_counts() -> None:
    months = enumerate_periods(month(2024, 1), month(2024, 12))
    assert len(months) == 12
    assert months[-1].period_end == date(2024, 12, 31)

    quarters = enumerate_periods(quarter(2024, 1), quarter(2024, 4))
    assert len(quarters) == 4

    fiscal_quarters = enumerate_periods(quarter(2024, 1, FQ), quarter(2024, 4, FQ))
    assert len(fiscal_quarters) == 4
    assert fiscal_quarters[-1].period_end == date(2024, 6, 30)


def test_enumerate_single_period() -> None:
    p = month(2024, 5)
    assert enumerate_periods(p, p) == [p]


def test_enumerate_rejects_mixed_frequencies_or_bases() -> None:
    with pytest.raises(PeriodError):
        enumerate_periods(annual(2024, CY), quarter(2024, 1))
    with pytest.raises(PeriodError):
        # Same frequency, different calendar basis: still illegal to mix.
        enumerate_periods(quarter(2024, 1, CQ), quarter(2024, 4, FQ))
    with pytest.raises(PeriodError):
        enumerate_periods(annual(2024, CY), annual(2024, FY))


def test_enumerate_rejects_reversed_range() -> None:
    with pytest.raises(PeriodError):
        enumerate_periods(annual(2024), annual(2020))


def test_periods_between_dates() -> None:
    periods = periods_between("2000-01-01", "2024-12-31", "ANNUAL", "CALENDAR_YEAR")
    assert len(periods) == 25
    assert periods[0].label == "2000"
    assert periods[-1].label == "2024"

    monthly = periods_between("2024-01-15", "2024-03-02", "MONTHLY", "CALENDAR_MONTH")
    assert [p.label for p in monthly] == ["Jan 2024", "Feb 2024", "Mar 2024"]


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_non_canonical_boundaries_are_rejected() -> None:
    with pytest.raises(PeriodError):
        Period(Frequency.ANNUAL, CY, date(2024, 1, 1), date(2024, 12, 30))
    with pytest.raises(PeriodError):
        Period(Frequency.MONTHLY, CM, date(2024, 2, 2), date(2024, 2, 29))
    with pytest.raises(PeriodError):
        Period(Frequency.QUARTERLY, CQ, date(2024, 1, 1), date(2024, 4, 30))
    with pytest.raises(PeriodError):
        # A fiscal year starting in January is not a canonical Egyptian FY.
        Period(Frequency.ANNUAL, FY, date(2024, 1, 1), date(2024, 12, 31))


def test_end_before_start_is_rejected() -> None:
    with pytest.raises(PeriodError):
        Period(Frequency.MONTHLY, CM, date(2024, 2, 1), date(2024, 1, 31))


def test_fiscal_year_mismatch_is_rejected() -> None:
    with pytest.raises(PeriodError):
        Period(Frequency.ANNUAL, FY, date(2023, 7, 1), date(2024, 6, 30), fiscal_year=2023)


def test_fiscal_year_is_auto_derived() -> None:
    p = Period(Frequency.ANNUAL, FY, date(2023, 7, 1), date(2024, 6, 30))
    assert p.fiscal_year == 2024


def test_calendar_period_must_not_carry_fiscal_year() -> None:
    with pytest.raises(PeriodError):
        Period(Frequency.ANNUAL, CY, date(2024, 1, 1), date(2024, 12, 31), fiscal_year=2024)


def test_incompatible_basis_for_frequency_is_rejected() -> None:
    with pytest.raises(PeriodError):
        Period(Frequency.MONTHLY, FY, date(2024, 1, 1), date(2024, 1, 31))
    with pytest.raises(PeriodError):
        Period(Frequency.ANNUAL, CQ, date(2024, 1, 1), date(2024, 3, 31))
    with pytest.raises(PeriodError):
        Period(Frequency.QUARTERLY, CM, date(2024, 1, 1), date(2024, 1, 31))


def test_unknown_frequency_or_basis_is_rejected() -> None:
    with pytest.raises(PeriodError):
        Frequency.parse("WEEKLY")
    with pytest.raises(PeriodError):
        CalendarBasis.parse("LUNAR_MONTH")
    with pytest.raises(PeriodError):
        Period("DAILY", "CALENDAR_DAY", date(2024, 1, 1), date(2024, 1, 1))  # type: ignore[arg-type]


def test_coercion_from_strings_happens_in_post_init() -> None:
    p = Period("annual", "fiscal_year", "2023-07-01", "2024-06-30")  # type: ignore[arg-type]
    assert p == annual(2024, FY)


# ---------------------------------------------------------------------------
# Labels, parsing, serialization
# ---------------------------------------------------------------------------


def test_labels_never_hide_basis() -> None:
    assert annual(2024, CY).label == "2024"
    assert annual(2024, FY).label == "FY2024"
    assert quarter(2024, 4, CQ).label == "Q4 2024"
    assert quarter(2024, 2, FQ).label == "FY2024 Q2"
    assert month(2024, 12).label == "Dec 2024"
    assert format_period(annual(2024, FY)) == "FY2024"
    assert str(annual(2024, FY)) == "FY2024"


def test_parse_self_describing_labels() -> None:
    assert parse_period("FY2024") == annual(2024, FY)
    assert parse_period("fy 2024") == annual(2024, FY)
    assert parse_period("2024") == annual(2024, CY)  # bare year is never fiscal
    assert parse_period("2024Q4") == quarter(2024, 4, CQ)
    assert parse_period("Q4 2024") == quarter(2024, 4, CQ)
    assert parse_period("2024-Q3") == quarter(2024, 3, CQ)
    assert parse_period("FY2024 Q2") == quarter(2024, 2, FQ)
    assert parse_period("FY2024Q4") == quarter(2024, 4, FQ)
    assert parse_period("2024-12") == month(2024, 12)
    assert parse_period("Dec 2024") == month(2024, 12)
    assert parse_period("December-2024") == month(2024, 12)


def test_parse_respects_explicit_basis_and_freq() -> None:
    assert parse_period("2024", basis="FISCAL_YEAR") == annual(2024, FY)
    assert parse_period("2024", basis="CY", freq="annual") == annual(2024, CY)
    assert parse_period("Q4 2024", basis="FISCAL_QUARTER") == quarter(2024, 4, FQ)
    assert (
        parse_period("2024-06-30", freq="ANNUAL", basis="FISCAL_YEAR") == annual(2024, FY)
    )
    assert parse_period("2024-06-30", freq="ANNUAL", basis="CALENDAR_YEAR") == annual(2024, CY)
    assert parse_period("2024-06-30", freq="MONTHLY", basis="CALENDAR_MONTH") == month(2024, 6)


@pytest.mark.parametrize(
    ("text", "kwargs"),
    [
        ("FY2024", {"basis": "CALENDAR_YEAR"}),
        ("FY2024", {"freq": "QUARTERLY"}),
        ("2024", {"freq": "QUARTERLY"}),
        ("2024Q4", {"basis": "CALENDAR_YEAR"}),
        ("2024-12", {"freq": "QUARTERLY"}),
        ("2024-06-30", {}),  # ISO date requires explicit freq + basis
        ("2024-06-30", {"freq": "ANNUAL"}),  # and both of them
        ("garbage", {}),
        ("", {}),
        ("2024-13", {}),
        ("2024Q5", {}),
        ("2024-02-30", {"freq": "MONTHLY", "basis": "CALENDAR_MONTH"}),
    ],
)
def test_parse_rejects_ambiguous_or_invalid_labels(text: str, kwargs: dict) -> None:
    with pytest.raises(PeriodError):
        parse_period(text, **kwargs)


def test_to_dict_and_from_row_roundtrip() -> None:
    for p in (
        annual(2024, CY),
        annual(2024, FY),
        quarter(2024, 4, CQ),
        quarter(2024, 2, FQ),
        month(2024, 12),
    ):
        as_dict = p.to_dict()
        assert all(isinstance(v, str) for k, v in as_dict.items() if k != "fiscal_year")
        rebuilt = Period.from_row(as_dict)
        assert rebuilt == p

        row = p.as_row()
        assert set(row) == {
            "period_end",
            "freq",
            "calendar_basis",
            "period_start",
            "fiscal_year",
        }
        assert Period.from_row(row) == p


def test_periods_are_hashable_and_ordered_by_sort_key() -> None:
    periods = {annual(2024, FY), annual(2024, CY), annual(2024, FY)}
    assert len(periods) == 2
    ordered = sorted(
        [annual(2024, FY), annual(2024, CY)], key=lambda p: p.sort_key
    )
    assert ordered[0] == annual(2024, FY)  # ends 2024-06-30 before 2024-12-31
