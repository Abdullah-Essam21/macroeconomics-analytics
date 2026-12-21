"""Period alignment and explicit sub-annual -> annual aggregation (spec §2.3).

Egypt's fiscal year runs 1 July - 30 June.  Alignment is always *period based*:
a sub-annual observation is placed into the annual period that contains it
under the requested calendar basis.  Calendar and fiscal years are never merged
by bare year number.

Aggregation is deliberately conservative:

* the rule must be explicit (``SUM``, ``AVERAGE``, ``PERIOD_END``, ``YEAR_END``,
  ``FIRST``); ``SOURCE_DEFINED`` means "do not aggregate here" and yields an
  explicit ``AGGREGATION_NOT_DEFINED`` missingness code rather than a guess;
* ``SUM`` is only accepted for additive semantics (``FLOW``, ``COUNT``);
* by default a year must be complete (all 12 months or all 4 quarters
  present and observed); incomplete years produce a ``MISSING_SOURCE`` point
  with ``value = None`` — never interpolation or partial sums;
* no gaps are filled and no zeroes are substituted for missing values.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from egypt_macro.catalog import AnnualConvention, SemanticType, YearLabel
from egypt_macro.periods import (
    CalendarBasis,
    Frequency,
    Period,
    annual,
    enumerate_periods,
    period_containing,
)

__all__ = [
    "AggregatedPoint",
    "AggregationError",
    "AggregationRule",
    "DatedValue",
    "aggregate_to_annual",
    "year_to_period",
]


class AggregationError(ValueError):
    """Raised when aggregation input is inconsistent or the rule is unsafe."""


class AggregationRule(str, Enum):
    """Explicit rule for rolling sub-annual observations into an annual value."""

    SUM = "SUM"
    AVERAGE = "AVERAGE"
    PERIOD_END = "PERIOD_END"
    YEAR_END = "YEAR_END"
    FIRST = "FIRST"
    SOURCE_DEFINED = "SOURCE_DEFINED"

    def __str__(self) -> str:
        return str(self.value)

    @classmethod
    def parse(cls, value: Any) -> AggregationRule:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise AggregationError(
                f"AggregationRule must be a string, got {type(value).__name__}"
            )
        key = value.strip().upper().replace("-", "_").replace(" ", "_")
        try:
            return cls(key)
        except ValueError as exc:
            allowed = ", ".join(member.value for member in cls)
            raise AggregationError(
                f"Unknown aggregation rule {value!r}; expected one of: {allowed}"
            ) from exc


# Which rules are meaningful for each semantic type.  ``SOURCE_DEFINED`` is
# always accepted here but handled as "cannot aggregate" below.
_ALLOWED_RULES: Mapping[SemanticType, frozenset[AggregationRule]] = {
    SemanticType.FLOW: frozenset(
        {AggregationRule.SUM, AggregationRule.AVERAGE, AggregationRule.SOURCE_DEFINED}
    ),
    SemanticType.COUNT: frozenset(
        {AggregationRule.SUM, AggregationRule.AVERAGE, AggregationRule.SOURCE_DEFINED}
    ),
    SemanticType.STOCK: frozenset(
        {
            AggregationRule.PERIOD_END,
            AggregationRule.YEAR_END,
            AggregationRule.AVERAGE,
            AggregationRule.FIRST,
            AggregationRule.SOURCE_DEFINED,
        }
    ),
    SemanticType.RATE: frozenset(
        {
            AggregationRule.AVERAGE,
            AggregationRule.PERIOD_END,
            AggregationRule.YEAR_END,
            AggregationRule.SOURCE_DEFINED,
        }
    ),
    SemanticType.RATIO: frozenset(
        {
            AggregationRule.AVERAGE,
            AggregationRule.PERIOD_END,
            AggregationRule.YEAR_END,
            AggregationRule.SOURCE_DEFINED,
        }
    ),
    SemanticType.INDEX: frozenset(
        {
            AggregationRule.AVERAGE,
            AggregationRule.PERIOD_END,
            AggregationRule.YEAR_END,
            AggregationRule.SOURCE_DEFINED,
        }
    ),
    SemanticType.DERIVED: frozenset({AggregationRule.SOURCE_DEFINED}),
}


def _resolve_semantic(semantic_type: SemanticType | str | None) -> SemanticType | None:
    if semantic_type is None:
        return None
    if isinstance(semantic_type, SemanticType):
        return semantic_type
    return SemanticType.parse(semantic_type)


def _resolve_rule(rule: AggregationRule | AnnualConvention | str) -> AggregationRule:
    if isinstance(rule, AggregationRule):
        return rule
    if isinstance(rule, AnnualConvention):
        return AggregationRule.parse(rule.value)
    return AggregationRule.parse(rule)


def year_to_period(
    year: int,
    freq: Frequency | str,
    basis: CalendarBasis | str,
    year_label: YearLabel | str = YearLabel.END_YEAR,
) -> Period:
    """Map a source year label onto a canonical :class:`Period`.

    * Calendar bases: the year is the calendar year (``year_label`` must be
      the default ``END_YEAR``).
    * Fiscal annual, ``end_year`` label: ``2024 -> FY2024`` (2023-07-01 ..
      2024-06-30), matching Egypt's naming convention.
    * Fiscal annual, ``start_year`` label: the fiscal year that *starts* in
      ``year`` is ``FY(year + 1)``.
    * Fiscal quarterly, ``start_year``: quarters belong to ``FY(year + 1)``
      (``start_year`` is only meaningful with an explicit quarter suffix;
      this function maps the year to the first quarter of that fiscal year).
    """
    if isinstance(year, bool) or not isinstance(year, int):
        raise AggregationError(f"year must be an integer, got {year!r}")
    freq_parsed = Frequency.parse(freq)
    basis_parsed = CalendarBasis.parse(basis)
    label = year_label if isinstance(year_label, YearLabel) else YearLabel.parse(year_label)

    if not basis_parsed.is_fiscal:
        if label is YearLabel.START_YEAR:
            raise AggregationError(
                f"year_label START_YEAR is only valid for fiscal periods, not {basis_parsed.value}"
            )
        if freq_parsed is Frequency.ANNUAL:
            return annual(year, basis_parsed)
        # Non-annual calendar labels without quarter/month detail are ambiguous.
        raise AggregationError(
            f"year_to_period cannot build a {freq_parsed.value} period from a bare year "
            f"on basis {basis_parsed.value}"
        )

    fiscal_year = year + 1 if label is YearLabel.START_YEAR else year
    if freq_parsed is Frequency.ANNUAL:
        return annual(fiscal_year, CalendarBasis.FISCAL_YEAR)
    if freq_parsed is Frequency.QUARTERLY:
        from egypt_macro.periods import quarter as _quarter

        return _quarter(fiscal_year, 1, CalendarBasis.FISCAL_QUARTER)
    raise AggregationError(
        "year_to_period cannot build a monthly period from a bare year on a fiscal basis"
    )


@dataclass(frozen=True)
class DatedValue:
    """One sub-annual observation candidate."""

    period: Period
    value: float | None
    missingness: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.period, Period):
            raise AggregationError(
                f"period must be a Period, got {type(self.period).__name__}"
            )
        if self.value is not None and self.missingness not in (None, "OBSERVED"):
            raise AggregationError(
                f"a value is present but missingness is {self.missingness!r}"
            )


@dataclass(frozen=True)
class AggregatedPoint:
    """One annual result produced by :func:`aggregate_to_annual`."""

    period: Period
    value: float | None
    missingness_code: str
    rule: AggregationRule
    expected_sub_periods: int
    observed_sub_periods: int

    @property
    def is_complete(self) -> bool:
        return self.observed_sub_periods == self.expected_sub_periods


def _check_period_compatible(point: Period, basis: CalendarBasis) -> None:
    if point.freq is Frequency.MONTHLY:
        # Calendar months may roll up into either a calendar or fiscal year.
        if point.calendar_basis is not CalendarBasis.CALENDAR_MONTH:
            raise AggregationError(f"unexpected monthly calendar_basis {point.calendar_basis}")
        return
    if point.freq is Frequency.QUARTERLY:
        expected = (
            CalendarBasis.FISCAL_QUARTER
            if basis is CalendarBasis.FISCAL_YEAR
            else CalendarBasis.CALENDAR_QUARTER
        )
        if point.calendar_basis is not expected:
            raise AggregationError(
                f"cannot aggregate {point.calendar_basis.value} quarters into "
                f"{basis.value}; quarters and target year must share a calendar/fiscal family"
            )
        return
    raise AggregationError(
        f"aggregate_to_annual expects MONTHLY or QUARTERLY points, got {point.freq.value}"
    )


def _sub_period_basis(sub_freq: Frequency, target_basis: CalendarBasis) -> CalendarBasis:
    if sub_freq is Frequency.MONTHLY:
        return CalendarBasis.CALENDAR_MONTH
    if target_basis is CalendarBasis.FISCAL_YEAR:
        return CalendarBasis.FISCAL_QUARTER
    return CalendarBasis.CALENDAR_QUARTER


def _expected_periods(
    annual_period: Period, sub_freq: Frequency
) -> list[Period]:
    sub_basis = _sub_period_basis(sub_freq, annual_period.calendar_basis)
    first = period_containing(annual_period.period_start, sub_freq, sub_basis)
    last = period_containing(annual_period.period_end, sub_freq, sub_basis)
    return enumerate_periods(first, last)


def aggregate_to_annual(
    points: Iterable[DatedValue],
    *,
    basis: CalendarBasis | str = CalendarBasis.CALENDAR_YEAR,
    rule: AggregationRule | AnnualConvention | str,
    semantic_type: SemanticType | str | None = None,
    require_complete: bool = True,
) -> list[AggregatedPoint]:
    """Aggregate monthly/quarterly points into annual periods on ``basis``.

    Returns one :class:`AggregatedPoint` per annual period that has at least
    one input point, sorted chronologically.  Years with no input at all are
    not emitted (continuity checks derive them).  Incomplete or unaggregatable
    years are emitted with ``value = None`` and an explicit missingness code.
    """
    basis_parsed = CalendarBasis.parse(basis)
    if basis_parsed not in (CalendarBasis.CALENDAR_YEAR, CalendarBasis.FISCAL_YEAR):
        raise AggregationError(
            f"aggregate_to_annual target basis must be a calendar or fiscal year, "
            f"got {basis_parsed.value}"
        )
    resolved_rule = _resolve_rule(rule)
    semantic = _resolve_semantic(semantic_type)
    if semantic is not None and resolved_rule not in _ALLOWED_RULES[semantic]:
        raise AggregationError(
            f"aggregation rule {resolved_rule.value} is not allowed for semantic type "
            f"{semantic.value}"
        )

    point_list = list(points)
    if not point_list:
        return []

    sub_freqs = {point.period.freq for point in point_list}
    if len(sub_freqs) != 1:
        raise AggregationError(
            "all points must share one sub-annual frequency, got "
            + ", ".join(sorted(freq.value for freq in sub_freqs))
        )
    sub_freq = next(iter(sub_freqs))

    # Validate compatibility and group by annual period.
    grouped: dict[tuple[Any, ...], dict[tuple[Any, ...], DatedValue]] = {}
    annual_periods: dict[tuple[Any, ...], Period] = {}
    for point in point_list:
        _check_period_compatible(point.period, basis_parsed)
        target = period_containing(point.period.period_end, Frequency.ANNUAL, basis_parsed)
        key = target.identity
        annual_periods[key] = target
        bucket = grouped.setdefault(key, {})
        sub_key = point.period.identity
        if sub_key in bucket:
            raise AggregationError(
                f"duplicate sub-period {point.period.label} for annual period {target.label}"
            )
        bucket[sub_key] = point

    results: list[AggregatedPoint] = []
    for key in sorted(annual_periods, key=lambda item: annual_periods[item].period_start):
        target = annual_periods[key]
        expected = _expected_periods(target, sub_freq)
        expected_count = len(expected)
        bucket = grouped[key]

        observed_values: list[float] = []
        for sub in expected:
            item = bucket.get(sub.identity)
            if item is not None and item.value is not None:
                observed_values.append(float(item.value))
        observed_count = len(observed_values)
        complete = observed_count == expected_count

        if resolved_rule is AggregationRule.SOURCE_DEFINED:
            results.append(
                AggregatedPoint(
                    period=target,
                    value=None,
                    missingness_code="AGGREGATION_NOT_DEFINED",
                    rule=resolved_rule,
                    expected_sub_periods=expected_count,
                    observed_sub_periods=observed_count,
                )
            )
            continue

        if not complete and require_complete:
            results.append(
                AggregatedPoint(
                    period=target,
                    value=None,
                    missingness_code="MISSING_SOURCE",
                    rule=resolved_rule,
                    expected_sub_periods=expected_count,
                    observed_sub_periods=observed_count,
                )
            )
            continue

        if not observed_values:
            results.append(
                AggregatedPoint(
                    period=target,
                    value=None,
                    missingness_code="MISSING_SOURCE",
                    rule=resolved_rule,
                    expected_sub_periods=expected_count,
                    observed_sub_periods=0,
                )
            )
            continue

        if resolved_rule is AggregationRule.SUM:
            value: float | None = sum(observed_values)
        elif resolved_rule is AggregationRule.AVERAGE:
            value = sum(observed_values) / len(observed_values)
        elif resolved_rule is AggregationRule.FIRST:
            value = observed_values[0]
        elif resolved_rule in (AggregationRule.PERIOD_END, AggregationRule.YEAR_END):
            value = observed_values[-1]
        else:  # pragma: no cover - enum is exhaustive
            raise AggregationError(f"Unsupported aggregation rule {resolved_rule!r}")

        results.append(
            AggregatedPoint(
                period=target,
                value=value,
                missingness_code="OBSERVED" if value is not None else "MISSING_SOURCE",
                rule=resolved_rule,
                expected_sub_periods=expected_count,
                observed_sub_periods=observed_count,
            )
        )
    return results
