from __future__ import annotations

from datetime import date

import pytest

from egypt_macro.align import (
    AggregatedPoint,
    AggregationError,
    AggregationRule,
    DatedValue,
    aggregate_to_annual,
    year_to_period,
)
from egypt_macro.periods import CalendarBasis, Frequency, month, quarter


def _months(start_year: int, start_month: int, count: int, *, value=None) -> list[DatedValue]:
    points: list[DatedValue] = []
    year, mon = start_year, start_month
    for index in range(count):
        points.append(
            DatedValue(month(year, mon), float(index + 1) if value is None else value(index))
        )
        mon += 1
        if mon > 12:
            mon = 1
            year += 1
    return points


def test_monthly_to_calendar_year_average() -> None:
    points = _months(2024, 1, 12)
    results = aggregate_to_annual(points, rule="average", semantic_type="rate")
    assert len(results) == 1
    result = results[0]
    assert isinstance(result, AggregatedPoint)
    assert result.period.period_start == date(2024, 1, 1)
    assert result.period.period_end == date(2024, 12, 31)
    assert result.period.calendar_basis is CalendarBasis.CALENDAR_YEAR
    assert result.value == pytest.approx(6.5)
    assert result.missingness_code == "OBSERVED"
    assert result.expected_sub_periods == 12
    assert result.observed_sub_periods == 12
    assert result.is_complete is True


def test_monthly_to_calendar_year_sum_for_flow() -> None:
    points = _months(2024, 1, 12, value=lambda i: 10.0)
    result = aggregate_to_annual(points, rule=AggregationRule.SUM, semantic_type="flow")[0]
    assert result.value == pytest.approx(120.0)
    assert result.missingness_code == "OBSERVED"


def test_monthly_to_calendar_year_period_end_for_stock() -> None:
    points = _months(2024, 1, 12, value=lambda i: float(i + 1))
    result = aggregate_to_annual(points, rule="period_end", semantic_type="stock")[0]
    assert result.value == 12.0


def test_quarterly_to_calendar_year() -> None:
    points = [DatedValue(quarter(2024, q), float(q * 10)) for q in range(1, 5)]
    mean = aggregate_to_annual(points, rule="average", semantic_type="rate")[0]
    assert mean.value == pytest.approx(25.0)
    assert mean.expected_sub_periods == 4
    total = aggregate_to_annual(points, rule="sum", semantic_type="flow")[0]
    assert total.value == pytest.approx(100.0)


def test_fiscal_year_grouping_of_calendar_months() -> None:
    points = _months(2023, 7, 12, value=lambda i: float(i + 1))
    results = aggregate_to_annual(
        points, basis=CalendarBasis.FISCAL_YEAR, rule="average", semantic_type="rate"
    )
    assert len(results) == 1
    result = results[0]
    assert result.period.period_start == date(2023, 7, 1)
    assert result.period.period_end == date(2024, 6, 30)
    assert result.period.fiscal_year == 2024
    assert result.period.calendar_basis is CalendarBasis.FISCAL_YEAR
    assert result.value == pytest.approx(6.5)


def test_fiscal_quarters_to_fiscal_year() -> None:
    points = [
        DatedValue(quarter(2024, q, CalendarBasis.FISCAL_QUARTER), float(q))
        for q in range(1, 5)
    ]
    result = aggregate_to_annual(
        points, basis="FISCAL_YEAR", rule="sum", semantic_type="flow"
    )[0]
    assert result.period.fiscal_year == 2024
    assert result.value == pytest.approx(10.0)


def test_fiscal_quarters_cannot_roll_into_calendar_year() -> None:
    points = [
        DatedValue(quarter(2024, q, CalendarBasis.FISCAL_QUARTER), 1.0) for q in range(1, 5)
    ]
    with pytest.raises(AggregationError, match="must share a calendar/fiscal family"):
        aggregate_to_annual(points, rule="average", semantic_type="rate")


def test_calendar_quarters_cannot_roll_into_fiscal_year() -> None:
    points = [DatedValue(quarter(2024, q), 1.0) for q in range(1, 5)]
    with pytest.raises(AggregationError, match="must share a calendar/fiscal family"):
        aggregate_to_annual(
            points, basis="FISCAL_YEAR", rule="average", semantic_type="rate"
        )


def test_incomplete_year_returns_missing_source_not_partial_sum() -> None:
    points = _months(2024, 1, 11)  # missing December
    result = aggregate_to_annual(points, rule="sum", semantic_type="flow")[0]
    assert result.value is None
    assert result.missingness_code == "MISSING_SOURCE"
    assert result.observed_sub_periods == 11
    assert result.expected_sub_periods == 12
    assert result.is_complete is False


def test_missing_value_inside_year_makes_it_incomplete() -> None:
    points = _months(2024, 1, 12)
    points[5] = DatedValue(points[5].period, None, missingness="MISSING_SOURCE")
    result = aggregate_to_annual(points, rule="average", semantic_type="rate")[0]
    assert result.value is None
    assert result.missingness_code == "MISSING_SOURCE"
    assert result.observed_sub_periods == 11


def test_require_complete_false_uses_observed_subperiods_only() -> None:
    points = _months(2024, 1, 6, value=lambda i: 2.0)
    result = aggregate_to_annual(
        points, rule="average", semantic_type="rate", require_complete=False
    )[0]
    assert result.value == pytest.approx(2.0)
    assert result.observed_sub_periods == 6
    assert result.expected_sub_periods == 12
    # Never interpolate or fill unobserved months as zero for SUM.
    flow = aggregate_to_annual(
        points, rule="sum", semantic_type="flow", require_complete=False
    )[0]
    assert flow.value == pytest.approx(12.0)


def test_fiscal_month_split_years_are_flagged_incomplete() -> None:
    points = _months(2024, 1, 12)  # calendar 2024 -> 6 months in FY2024 and FY2025
    results = aggregate_to_annual(
        points, basis="FISCAL_YEAR", rule="average", semantic_type="rate"
    )
    assert [result.period.fiscal_year for result in results] == [2024, 2025]
    for result in results:
        assert result.value is None
        assert result.missingness_code == "MISSING_SOURCE"
        assert result.observed_sub_periods == 6


def test_source_defined_rule_returns_aggregation_not_defined() -> None:
    points = _months(2024, 1, 12)
    result = aggregate_to_annual(points, rule="source_defined", semantic_type="rate")[0]
    assert result.value is None
    assert result.missingness_code == "AGGREGATION_NOT_DEFINED"
    assert result.rule is AggregationRule.SOURCE_DEFINED


def test_semantic_rule_guard() -> None:
    points = _months(2024, 1, 12)
    with pytest.raises(AggregationError, match="not allowed for semantic type RATE"):
        aggregate_to_annual(points, rule="sum", semantic_type="rate")
    with pytest.raises(AggregationError, match="not allowed for semantic type FLOW"):
        aggregate_to_annual(points, rule="period_end", semantic_type="flow")
    with pytest.raises(AggregationError, match="not allowed for semantic type DERIVED"):
        aggregate_to_annual(points, rule="average", semantic_type="derived")


def test_multiple_years_sorted_and_isolated() -> None:
    points = _months(2023, 1, 24, value=lambda i: float((i % 12) + 1))
    results = aggregate_to_annual(points, rule="average", semantic_type="rate")
    assert [result.period.period_end.year for result in results] == [2023, 2024]
    assert all(result.value == pytest.approx(6.5) for result in results)


def test_duplicate_and_mixed_frequency_and_annual_inputs_rejected() -> None:
    p1 = DatedValue(month(2024, 1), 1.0)
    with pytest.raises(AggregationError, match="duplicate sub-period"):
        aggregate_to_annual([p1, DatedValue(month(2024, 1), 2.0)], rule="average")

    with pytest.raises(AggregationError, match="share one sub-annual frequency"):
        aggregate_to_annual(
            [p1, DatedValue(quarter(2024, 1), 1.0)], rule="average"
        )

    from egypt_macro.periods import annual

    with pytest.raises(AggregationError, match="expects MONTHLY or QUARTERLY"):
        aggregate_to_annual([DatedValue(annual(2024), 1.0)], rule="average")

    assert aggregate_to_annual([], rule="average") == []


def test_invalid_target_basis_rejected() -> None:
    points = _months(2024, 1, 12)
    with pytest.raises(AggregationError, match="target basis must be a calendar or fiscal year"):
        aggregate_to_annual(points, basis="CALENDAR_QUARTER", rule="average")


def test_year_to_period_labels() -> None:
    cy = year_to_period(2024, "annual", "CALENDAR_YEAR")
    assert (cy.period_start, cy.period_end) == (date(2024, 1, 1), date(2024, 12, 31))
    assert cy.calendar_basis is CalendarBasis.CALENDAR_YEAR

    fy_end = year_to_period(2024, Frequency.ANNUAL, CalendarBasis.FISCAL_YEAR, "end_year")
    assert (fy_end.period_start, fy_end.period_end) == (
        date(2023, 7, 1),
        date(2024, 6, 30),
    )
    assert fy_end.fiscal_year == 2024

    fy_start = year_to_period(2023, "annual", "FISCAL_YEAR", "start_year")
    assert fy_start.fiscal_year == 2024
    assert fy_start.period_start == date(2023, 7, 1)

    fq = year_to_period(2024, "quarterly", "FISCAL_QUARTER")
    assert fq.fiscal_year == 2024
    assert (fq.period_start, fq.period_end) == (date(2023, 7, 1), date(2023, 9, 30))

    with pytest.raises(AggregationError, match="START_YEAR is only valid for fiscal"):
        year_to_period(2024, "annual", "CALENDAR_YEAR", "start_year")
    with pytest.raises(AggregationError, match="cannot build a QUARTERLY period"):
        year_to_period(2024, "quarterly", "CALENDAR_QUARTER")
    with pytest.raises(AggregationError, match="year must be an integer"):
        year_to_period(2024.0, "annual", "CALENDAR_YEAR")  # type: ignore[arg-type]
    with pytest.raises(AggregationError, match="cannot build a monthly period"):
        year_to_period(2024, "monthly", "FISCAL_YEAR")
