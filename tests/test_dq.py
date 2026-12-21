"""Tests for Python DQ helpers mirroring the Phase 4 SQL rules."""

from __future__ import annotations

from datetime import date

import pytest

from egypt_macro.dq import (
    COVERAGE_BADGES,
    FRESHNESS_BADGES,
    REVISION_CLASSES,
    classify_revision,
    coverage_badge,
    coverage_pct,
    expected_period_count,
    freshness_badge,
    max_gap,
    relative_change,
    reporting_lag_days,
)
from egypt_macro.periods import Frequency


def test_badge_vocabularies() -> None:
    assert COVERAGE_BADGES == ("GREEN", "YELLOW", "RED", "GRAY")
    assert FRESHNESS_BADGES == ("GREEN", "YELLOW", "RED", "GRAY")
    assert set(REVISION_CLASSES) == {
        "NEGLIGIBLE",
        "MINOR",
        "MATERIAL",
        "MAJOR",
        "UNCLASSIFIED",
    }


def test_expected_period_count_uses_frequency_step() -> None:
    assert expected_period_count(date(2024, 1, 1), date(2024, 12, 31), Frequency.ANNUAL) == 1
    assert expected_period_count(date(2020, 1, 1), date(2024, 12, 31), "ANNUAL") == 5
    assert expected_period_count(date(2024, 1, 1), date(2024, 6, 30), "QUARTERLY") == 2
    assert expected_period_count(date(2024, 1, 1), date(2024, 3, 31), "MONTHLY") == 3
    # Reversed span has zero expected periods, never a negative count.
    assert expected_period_count(date(2024, 12, 31), date(2024, 1, 1), "ANNUAL") == 0


def test_max_gap_handles_duplicates_unordered_and_single_periods() -> None:
    assert max_gap([], "MONTHLY") == 0
    assert max_gap([date(2024, 1, 1)], "ANNUAL") == 0
    # Duplicate and unordered inputs collapse; consecutive periods have no gap.
    assert max_gap(
        [date(2024, 3, 1), date(2024, 1, 1), date(2024, 2, 1), date(2024, 2, 1)],
        "MONTHLY",
    ) == 0
    # Missing March and April (two missing periods between Feb and May).
    assert max_gap(
        [date(2024, 1, 1), date(2024, 2, 1), date(2024, 5, 1), date(2024, 6, 1)],
        "MONTHLY",
    ) == 2
    # Annual gap of one missing year.
    assert max_gap(
        [date(2020, 1, 1), date(2021, 1, 1), date(2023, 1, 1)],
        "ANNUAL",
    ) == 1


def test_coverage_pct_and_badges_follow_thresholds() -> None:
    assert coverage_pct(3, 4) == pytest.approx(75.0)
    assert coverage_pct(3, None) is None
    assert coverage_pct(3, 0) is None

    # GRAY when there is no expected span / no observations.
    assert coverage_badge(observed_periods=None, expected_periods=4) == "GRAY"
    assert coverage_badge(observed_periods=3, expected_periods=None) == "GRAY"
    assert coverage_badge(observed_periods=0, expected_periods=4) == "GRAY"
    assert coverage_badge(observed_periods=3, expected_periods=0) == "GRAY"

    # GREEN requires >= 95% coverage and at most one missing period in a gap.
    assert (
        coverage_badge(observed_periods=20, expected_periods=20, max_gap_value=0)
        == "GREEN"
    )
    assert (
        coverage_badge(observed_periods=19, expected_periods=20, max_gap_value=1)
        == "GREEN"
    )
    # 100% average coverage with a two-period gap is only YELLOW.
    assert (
        coverage_badge(observed_periods=18, expected_periods=20, max_gap_value=2)
        == "YELLOW"
    )
    # Under 95%, still YELLOW while >= 80%.
    assert (
        coverage_badge(observed_periods=8, expected_periods=10, max_gap_value=4)
        == "YELLOW"
    )
    # Under 80% but gap <= 3 stays YELLOW.
    assert (
        coverage_badge(observed_periods=1, expected_periods=5, max_gap_value=3)
        == "YELLOW"
    )
    # Below 80% and gap > 3 is RED.
    assert (
        coverage_badge(observed_periods=2, expected_periods=6, max_gap_value=4)
        == "RED"
    )


def test_freshness_badge_and_reporting_lag() -> None:
    assert reporting_lag_days(date(2024, 6, 30), date(2024, 7, 15)) == 15
    assert reporting_lag_days(None, date(2024, 7, 15)) is None
    assert reporting_lag_days(date(2024, 6, 30), None) is None

    assert freshness_badge(None, 45, 90) == "GRAY"
    assert freshness_badge(10, None, 90) == "GRAY"
    assert freshness_badge(10, 45, None) == "GRAY"
    assert freshness_badge(45, 45, 90) == "GREEN"
    assert freshness_badge(46, 45, 90) == "YELLOW"
    assert freshness_badge(90, 45, 90) == "YELLOW"
    assert freshness_badge(91, 45, 90) == "RED"


def test_relative_change_and_revision_classification() -> None:
    assert relative_change(100.0, 102.0) == pytest.approx(0.02)
    assert relative_change(-100.0, -90.0) == pytest.approx(0.10)
    assert relative_change(None, 5.0) is None
    assert relative_change(5.0, None) is None
    assert relative_change(0.0, 5.0) is None

    assert classify_revision(None) == "UNCLASSIFIED"
    assert classify_revision(0.0) == "NEGLIGIBLE"
    assert classify_revision(0.0099) == "NEGLIGIBLE"
    assert classify_revision(-0.0099) == "NEGLIGIBLE"
    assert classify_revision(0.01) == "MINOR"
    assert classify_revision(0.0499) == "MINOR"
    assert classify_revision(-0.0499) == "MINOR"
    assert classify_revision(0.05) == "MATERIAL"
    assert classify_revision(0.0999) == "MATERIAL"
    assert classify_revision(0.10) == "MAJOR"
    assert classify_revision(-0.25) == "MAJOR"

    # Custom thresholds are respected.
    assert (
        classify_revision(
            0.02,
            minor_relative=0.02,
            material_relative=0.02,
            major_relative=0.02,
        )
        == "MAJOR"
    )
    assert (
        classify_revision(
            0.019,
            minor_relative=0.02,
            material_relative=0.03,
            major_relative=0.04,
        )
        == "NEGLIGIBLE"
    )

    with pytest.raises(ValueError, match="ordered"):
        classify_revision(0.02, minor_relative=0.05, material_relative=0.01)
