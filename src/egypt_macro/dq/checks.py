"""Coverage, completeness and freshness helpers (spec §4.2 - §4.4).

These pure-Python helpers mirror the SQL rules in ``sql/30_gold/030_coverage.sql``
so the CLI, tests and dashboard share one definition of coverage badges and
reporting lag.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date

from egypt_macro.periods import Frequency

__all__ = [
    "COVERAGE_BADGES",
    "FRESHNESS_BADGES",
    "coverage_badge",
    "coverage_pct",
    "expected_period_count",
    "freshness_badge",
    "max_gap",
    "reporting_lag_days",
]

COVERAGE_BADGES: tuple[str, ...] = ("GREEN", "YELLOW", "RED", "GRAY")
FRESHNESS_BADGES: tuple[str, ...] = ("GREEN", "YELLOW", "RED", "GRAY")


def expected_period_count(
    first_period_start: date,
    last_period_end: date,
    freq: Frequency | str,
) -> int:
    """Return the number of expected periods between two dates inclusive.

    Mirrors the SQL formula: ``CAST(date_diff('month', start, end) / step AS
    BIGINT) + 1``.  Returns ``0`` when ``last_period_end < first_period_start``.
    """
    if last_period_end < first_period_start:
        return 0
    months = (last_period_end.year - first_period_start.year) * 12 + (
        last_period_end.month - first_period_start.month
    )
    step = Frequency.parse(freq).months
    return months // step + 1


def max_gap(period_starts: Iterable[date], freq: Frequency | str) -> int:
    """Largest run of missing consecutive periods (``0`` when none)."""
    step = Frequency.parse(freq).months
    ordered = sorted(set(period_starts))
    if len(ordered) < 2:
        return 0
    anchor = ordered[0]
    previous_index: int | None = None
    largest = 0
    for current in ordered:
        months = (current.year - anchor.year) * 12 + (current.month - anchor.month)
        index = months // step
        if previous_index is not None:
            gap = index - previous_index - 1
            if gap > largest:
                largest = gap
        previous_index = index
    return largest


def coverage_pct(observed_periods: int, expected_periods: int | None) -> float | None:
    """Return ``100 * observed / expected`` or ``None`` when expected is absent."""
    if expected_periods is None or expected_periods <= 0:
        return None
    return 100.0 * observed_periods / expected_periods


def coverage_badge(
    *,
    observed_periods: int | None,
    expected_periods: int | None,
    coverage_pct_value: float | None = None,
    max_gap_value: int = 0,
) -> str:
    """Classify completeness using the spec §4.3 thresholds."""
    if observed_periods is None or expected_periods is None or expected_periods <= 0:
        return "GRAY"
    if observed_periods == 0:
        return "GRAY"
    pct = (
        coverage_pct_value
        if coverage_pct_value is not None
        else coverage_pct(observed_periods, expected_periods)
    )
    if pct is None:
        return "GRAY"
    if pct >= 95.0 and max_gap_value <= 1:
        return "GREEN"
    if pct >= 80.0 or max_gap_value <= 3:
        return "YELLOW"
    return "RED"


def freshness_badge(
    reporting_lag_days_value: int | None,
    green_max_days: int | None,
    yellow_max_days: int | None,
) -> str:
    """Classify reporting lag against per-frequency green/yellow thresholds."""
    if (
        reporting_lag_days_value is None
        or green_max_days is None
        or yellow_max_days is None
    ):
        return "GRAY"
    if reporting_lag_days_value <= green_max_days:
        return "GREEN"
    if reporting_lag_days_value <= yellow_max_days:
        return "YELLOW"
    return "RED"


def reporting_lag_days(
    latest_observation_period_end: date | None,
    as_of_date: date | None,
) -> int | None:
    """Return ``as_of_date - latest_observation_period_end`` in days."""
    if latest_observation_period_end is None or as_of_date is None:
        return None
    return (as_of_date - latest_observation_period_end).days
