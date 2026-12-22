"""Typed source and indicator catalogs.

Loads and validates:

* ``config/sources.yaml`` - the source catalog, conflict policy, and manual
  file-drop specifications (spec §2.1, §2.2, §2.5).
* ``config/indicators/*.yaml`` - the indicator universe with per-indicator
  source precedence, aggregation rules, validation ranges, presentation hints,
  formulas, and source-to-indicator mappings (spec §2.4, §2.6, §2.8).

Both indicator file shapes shown in the spec are supported: a single indicator
at the document root (``inflation.yaml``) and an ``indicators:`` list
(``gdp.yaml``).

Validation is strict and cross-referential: unknown sources, duplicate codes,
frequency/basis mismatches, derived-indicator cycles, invalid units, and
unwired real-rate dependencies are hard errors.  Missing coverage (an indicator
whose preferred source has no active mapping yet) is reported as a warning.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from egypt_macro.config import AppConfig, ConfigError, get_paths, load_yaml
from egypt_macro.periods import (
    CalendarBasis,
    Frequency,
    allowed_bases,
    is_valid_frequency_basis,
)

__all__ = [
    "CANONICAL_UNITS",
    "AnnualConvention",
    "CatalogError",
    "ConflictPolicy",
    "FileSpec",
    "ForecastPolicy",
    "Formula",
    "IndicatorCatalog",
    "IndicatorConfig",
    "Redistribution",
    "SemanticType",
    "SourceCatalog",
    "SourceConfig",
    "SourceMapping",
    "Transform",
    "TransformKind",
    "YearLabel",
    "canonical_unit",
    "parse_formula",
    "parse_transform",
]


class CatalogError(ConfigError):
    """Raised when source/indicator configuration is invalid or inconsistent."""


class _StringEnum(str, Enum):
    def __str__(self) -> str:
        return str(self.value)

    @classmethod
    def parse(cls, value: Any) -> Any:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise CatalogError(f"{cls.__name__} must be a string, got {type(value).__name__}")
        key = value.strip().upper().replace("-", "_").replace(" ", "_")
        try:
            return cls(key)
        except ValueError as exc:
            allowed = ", ".join(member.value for member in cls)
            raise CatalogError(
                f"Unknown {cls.__name__} {value!r}; expected one of: {allowed}"
            ) from exc


class SemanticType(_StringEnum):
    STOCK = "STOCK"
    FLOW = "FLOW"
    RATE = "RATE"
    RATIO = "RATIO"
    INDEX = "INDEX"
    COUNT = "COUNT"
    DERIVED = "DERIVED"


class Redistribution(_StringEnum):
    ALLOWED = "ALLOWED"
    ALLOWED_WITH_ATTRIBUTION = "ALLOWED_WITH_ATTRIBUTION"
    RESTRICTED = "RESTRICTED"
    UNKNOWN = "UNKNOWN"


class ForecastPolicy(_StringEnum):
    NONE = "NONE"
    WEO_PROJECTION = "WEO_PROJECTION"


class YearLabel(_StringEnum):
    END_YEAR = "END_YEAR"
    START_YEAR = "START_YEAR"


class AnnualConvention(_StringEnum):
    """What a source's annual value represents (spec §2.3)."""

    SOURCE_DEFINED = "SOURCE_DEFINED"
    AVERAGE = "AVERAGE"
    YEAR_END = "YEAR_END"
    SUM = "SUM"
    PERIOD_END = "PERIOD_END"


class TransformKind(_StringEnum):
    IDENTITY = "IDENTITY"
    SCALE = "SCALE"
    SIGN_FLIP = "SIGN_FLIP"
    PERCENT_TO_RATIO = "PERCENT_TO_RATIO"
    RATIO_TO_PERCENT = "RATIO_TO_PERCENT"


CANONICAL_UNITS: dict[str, str] = {
    "percent": "percent",
    "%": "percent",
    "pct": "percent",
    "percentage": "percent",
    "percent_gdp": "percent_gdp",
    "%_gdp": "percent_gdp",
    "pct_gdp": "percent_gdp",
    "percent_of_gdp": "percent_gdp",
    "usd": "USD",
    "us_dollar": "USD",
    "usdollar": "USD",
    "usd_per_person": "USD_per_person",
    "usd_per_capita": "USD_per_person",
    "persons": "persons",
    "person": "persons",
    "people": "persons",
    "egp_per_usd": "EGP_per_USD",
    "egp/usd": "EGP_per_USD",
    "egp": "EGP",
    "index": "index",
    "ratio": "ratio",
    "count": "count",
    "intl_dollar": "intl_dollar",
    "international_dollar": "intl_dollar",
    "intl_dollar_per_person": "intl_dollar_per_person",
    "international_dollar_per_person": "intl_dollar_per_person",
    "egp_per_intl_dollar": "EGP_per_intl_dollar",
    "egp_per_international_dollar": "EGP_per_intl_dollar",
    "years": "years",
    "year": "years",
    "per_1000": "per_1000",
    "per_100000": "per_100000",
    "births_per_woman": "births_per_woman",
    "kwh_per_person": "kWh_per_person",
    "kg_oil_equivalent_per_person": "kg_oil_equivalent_per_person",
    "per_100_people": "per_100_people",
    "months": "months",
}

DOMAINS = frozenset({"growth", "prices", "labor", "financial", "external", "fiscal", "demographics"})

SUPPORTED_ADAPTERS = frozenset({"world_bank", "imf", "fred", "file_drop", "mped"})


def canonical_unit(value: Any, *, context: str = "unit") -> str:
    """Resolve a unit alias to its canonical unit name."""
    if not isinstance(value, str) or not value.strip():
        raise CatalogError(f"{context} must be a non-empty string, got {value!r}")
    raw = value.strip()
    if raw in CANONICAL_UNITS:
        return CANONICAL_UNITS[raw]
    key = raw.lower().replace(" ", "_").replace("-", "_")
    if key in CANONICAL_UNITS:
        return CANONICAL_UNITS[key]
    raise CatalogError(
        f"{context}: unknown unit {value!r}; expected one of: "
        + ", ".join(sorted(set(CANONICAL_UNITS.values())))
    )


# ---------------------------------------------------------------------------
# Transform / formula value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Transform:
    """Value normalization applied to a raw source number before Silver."""

    kind: TransformKind = TransformKind.IDENTITY
    factor: float = 1.0

    def apply(self, value: float | None) -> float | None:
        if value is None:
            return None
        if self.kind is TransformKind.IDENTITY:
            return value
        if self.kind is TransformKind.SCALE:
            return value * self.factor
        if self.kind is TransformKind.SIGN_FLIP:
            return -value
        if self.kind is TransformKind.PERCENT_TO_RATIO:
            return value / 100.0
        if self.kind is TransformKind.RATIO_TO_PERCENT:
            return value * 100.0
        raise CatalogError(f"Unsupported transform kind: {self.kind!r}")


def parse_transform(value: Any, *, context: str = "transform") -> Transform:
    """Parse ``identity`` or ``{kind: scale, factor: 1e9}`` style config."""
    if value is None:
        return Transform()
    if isinstance(value, str):
        kind = TransformKind.parse(value)
        if kind is TransformKind.SCALE:
            raise CatalogError(f"{context}: scale transform requires an explicit factor")
        return Transform(kind=kind, factor=1.0)
    if isinstance(value, Mapping):
        kind = TransformKind.parse(value.get("kind", "identity"))
        factor = value.get("factor", 1.0)
        if isinstance(factor, bool) or not isinstance(factor, (int, float)):
            raise CatalogError(f"{context}: factor must be a number")
        factor = float(factor)
        if kind is TransformKind.SCALE:
            if factor <= 0:
                raise CatalogError(f"{context}: scale factor must be > 0, got {factor}")
        elif factor not in (0.0, 1.0):
            raise CatalogError(f"{context}: factor is only valid for scale transforms")
        else:
            factor = 1.0
        allowed_keys = {"kind", "factor"}
        unknown = set(value) - allowed_keys
        if unknown:
            raise CatalogError(f"{context}: unknown keys {sorted(unknown)}")
        return Transform(kind=kind, factor=factor)
    raise CatalogError(f"{context}: must be a string or mapping, got {type(value).__name__}")


_FORMULA_RE = re.compile(r"^\s*([A-Z][A-Z0-9_]*)\s*([/\-])\s*([A-Z][A-Z0-9_]*)\s*$")


@dataclass(frozen=True)
class Formula:
    """A binary derived-indicator formula such as ``A / B`` or ``A - B``."""

    operation: str  # "divide" | "subtract"
    left: str
    right: str
    raw: str

    @property
    def dependencies(self) -> frozenset[str]:
        return frozenset({self.left, self.right})

    def evaluate(self, left: float | None, right: float | None) -> float | None:
        if left is None or right is None:
            return None
        if self.operation == "divide":
            if right == 0:
                return None
            return left / right
        if self.operation == "subtract":
            return left - right
        raise CatalogError(f"Unsupported formula operation: {self.operation!r}")


def parse_formula(text: Any, *, context: str = "formula") -> Formula:
    """Parse ``LEFT / RIGHT`` or ``LEFT - RIGHT``; nothing more general."""
    if not isinstance(text, str):
        raise CatalogError(f"{context} must be a string, got {type(text).__name__}")
    match = _FORMULA_RE.match(text)
    if not match:
        raise CatalogError(
            f"{context}: unsupported formula {text!r}; expected 'CODE / CODE' or 'CODE - CODE'"
        )
    left, operator, right = match.group(1), match.group(2), match.group(3)
    if left == right:
        raise CatalogError(f"{context}: formula references {left} twice")
    operation = "divide" if operator == "/" else "subtract"
    return Formula(operation=operation, left=left, right=right, raw=text.strip())


# ---------------------------------------------------------------------------
# Small parsing helpers
# ---------------------------------------------------------------------------


def _require_str(mapping: Mapping[str, Any], key: str, ctx: str) -> str:
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        raise CatalogError(f"{ctx}: '{key}' is required and must be a non-empty string")
    return value.strip()


def _optional_str(mapping: Mapping[str, Any], key: str, ctx: str) -> str | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise CatalogError(f"{ctx}: '{key}' must be a string")
    return value.strip() or None


def _require_bool(mapping: Mapping[str, Any], key: str, ctx: str, default: bool) -> bool:
    value = mapping.get(key, default)
    if not isinstance(value, bool):
        raise CatalogError(f"{ctx}: '{key}' must be true or false")
    return value


def _require_number(
    mapping: Mapping[str, Any],
    key: str,
    ctx: str,
    *,
    required: bool = True,
    default: float | None = None,
    minimum: float | None = None,
) -> float | None:
    value = mapping.get(key, default)
    if value is None:
        if required:
            raise CatalogError(f"{ctx}: '{key}' is required")
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CatalogError(f"{ctx}: '{key}' must be a number, got {value!r}")
    number = float(value)
    if minimum is not None and number < minimum:
        raise CatalogError(f"{ctx}: '{key}' must be >= {minimum}, got {number}")
    return number


def _require_int(
    mapping: Mapping[str, Any], key: str, ctx: str, *, default: int, minimum: int = 0
) -> int:
    value = mapping.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise CatalogError(f"{ctx}: '{key}' must be an integer, got {value!r}")
    if value < minimum:
        raise CatalogError(f"{ctx}: '{key}' must be >= {minimum}, got {value}")
    return value


def _optional_mapping(mapping: Mapping[str, Any], key: str, ctx: str) -> Mapping[str, Any]:
    value = mapping.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise CatalogError(f"{ctx}: '{key}' must be a mapping")
    return value


def _optional_list(mapping: Mapping[str, Any], key: str, ctx: str) -> list[Any]:
    value = mapping.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise CatalogError(f"{ctx}: '{key}' must be a list")
    return value


def _allowed_conventions_for_semantic(semantic: SemanticType) -> frozenset[AnnualConvention]:
    if semantic in (SemanticType.FLOW, SemanticType.COUNT):
        return frozenset(
            {
                AnnualConvention.SUM,
                AnnualConvention.AVERAGE,
                AnnualConvention.SOURCE_DEFINED,
            }
        )
    if semantic is SemanticType.STOCK:
        return frozenset(
            {
                AnnualConvention.PERIOD_END,
                AnnualConvention.YEAR_END,
                AnnualConvention.AVERAGE,
                AnnualConvention.SOURCE_DEFINED,
            }
        )
    if semantic in (SemanticType.RATE, SemanticType.RATIO, SemanticType.INDEX):
        return frozenset(
            {
                AnnualConvention.AVERAGE,
                AnnualConvention.YEAR_END,
                AnnualConvention.PERIOD_END,
                AnnualConvention.SOURCE_DEFINED,
            }
        )
    return frozenset({AnnualConvention.SOURCE_DEFINED})


# ---------------------------------------------------------------------------
# File-drop specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FileSpec:
    """How to parse one manual CSV/XLSX file into a canonical indicator."""

    name: str
    source_id: str
    indicator_code: str
    path_glob: str
    period_column: str
    value_column: str
    frequency: Frequency
    calendar_basis: CalendarBasis
    unit: str
    enabled: bool = False
    sheet: str | int | None = None
    sheets: tuple[str | int, ...] = ()
    header_row: int = 0
    encoding: str = "utf-8-sig"
    delimiter: str | None = None
    decimal_separator: str = "."
    thousands_separator: str = ","
    arabic_digits: bool = True
    strip_chars: tuple[str, ...] = ()
    column_aliases: Mapping[str, str] = field(default_factory=dict)
    annual_convention: AnnualConvention = AnnualConvention.SOURCE_DEFINED
    forecast_policy: ForecastPolicy = ForecastPolicy.NONE
    year_label: YearLabel = YearLabel.END_YEAR
    base_year: int | None = None
    notes: str | None = None

    def to_mapping(self) -> SourceMapping:
        return SourceMapping(
            source_id=self.source_id,
            source_series_code=self.name,
            source_unit=self.unit,
            source_frequency=self.frequency,
            calendar_basis=self.calendar_basis,
            transform=Transform(),
            forecast_policy=self.forecast_policy,
            annual_convention=self.annual_convention,
            year_label=self.year_label,
            base_year=self.base_year,
        )


# ---------------------------------------------------------------------------
# Source config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceConfig:
    source_id: str
    name: str
    tier: int
    adapter: str
    enabled: bool
    country_code: str | None = None
    base_url: str | None = None
    format: str | None = None
    dataset: str | None = None
    rate_limit_per_second: float | None = None
    retry_attempts: int = 5
    retry_backoff_seconds: float = 1.0
    api_key_env: str | None = None
    incoming_glob: str | None = None
    files: tuple[FileSpec, ...] = ()
    homepage_url: str | None = None
    license_url: str | None = None
    terms_url: str | None = None
    attribution: str | None = None
    attribution_required: bool = False
    redistribution: Redistribution = Redistribution.UNKNOWN
    notes: str | None = None


@dataclass(frozen=True)
class ConflictPolicy:
    absolute_tolerance: float = 1e-6
    relative_tolerance: float = 0.005
    status: str = "REVIEW"

    def is_conflict(self, left: float, right: float) -> bool:
        """True when two source values disagree beyond both configured tolerances."""
        absolute = abs(left - right)
        if absolute <= self.absolute_tolerance:
            return False
        scale = max(abs(left), abs(right))
        relative = absolute / scale if scale > 0 else absolute
        return relative > self.relative_tolerance


def _parse_file_spec(raw: Any, source_id: str, ctx: str) -> FileSpec:
    if not isinstance(raw, Mapping):
        raise CatalogError(f"{ctx}: file specification must be a mapping")
    ctx = f"{ctx}[{raw.get('name', '?')}]"
    name = _require_str(raw, "name", ctx)
    indicator_code = _require_str(raw, "indicator_code", ctx)
    path_glob = _require_str(raw, "path_glob", ctx)

    frequency = Frequency.parse(_require_str(raw, "frequency", ctx))
    basis = CalendarBasis.parse(_require_str(raw, "calendar_basis", ctx))
    if not is_valid_frequency_basis(frequency, basis):
        allowed = ", ".join(sorted(b.value for b in allowed_bases(frequency)))
        raise CatalogError(
            f"{ctx}: calendar_basis {basis.value} is not valid for frequency {frequency.value}; "
            f"allowed: {allowed}"
        )
    unit = canonical_unit(_require_str(raw, "unit", ctx), context=f"{ctx}.unit")

    sheet = raw.get("sheet")
    if sheet is not None and (isinstance(sheet, bool) or not isinstance(sheet, (str, int))):
        raise CatalogError(f"{ctx}: 'sheet' must be a string name or integer index")

    sheets_raw = raw.get("sheets")
    sheets: tuple[str | int, ...] = ()
    if sheets_raw is not None:
        if sheet is not None:
            raise CatalogError(
                f"{ctx}: specify either 'sheet' or 'sheets', not both"
            )
        if not isinstance(sheets_raw, list) or not sheets_raw:
            raise CatalogError(f"{ctx}: 'sheets' must be a non-empty list")
        parsed_sheets: list[str | int] = []
        for item in sheets_raw:
            if isinstance(item, bool) or not isinstance(item, (str, int)):
                raise CatalogError(
                    f"{ctx}: 'sheets' entries must be string names or integer indices"
                )
            if isinstance(item, str) and not item.strip():
                raise CatalogError(f"{ctx}: 'sheets' entries must not be blank")
            parsed_sheets.append(item)
        sheets = tuple(parsed_sheets)

    base_year_raw = raw.get("base_year")
    base_year: int | None = None
    if base_year_raw is not None:
        if (
            isinstance(base_year_raw, bool)
            or not isinstance(base_year_raw, int)
            or base_year_raw < 1900
            or base_year_raw > 2200
        ):
            raise CatalogError(
                f"{ctx}: 'base_year' must be a plausible four-digit year"
            )
        base_year = base_year_raw

    encoding = raw.get("encoding", "utf-8-sig")
    if not isinstance(encoding, str) or not encoding.strip():
        raise CatalogError(f"{ctx}: 'encoding' must be a non-empty string")
    delimiter = raw.get("delimiter")
    if delimiter is not None and (not isinstance(delimiter, str) or len(delimiter) != 1):
        raise CatalogError(f"{ctx}: 'delimiter' must be a single character")
    decimal_separator = raw.get("decimal_separator", ".")
    thousands_separator = raw.get("thousands_separator", ",")
    if decimal_separator not in (".", ","):
        raise CatalogError(f"{ctx}: 'decimal_separator' must be '.' or ','")
    if thousands_separator not in (",", ".", " ", "\u00a0", "\u202f", ""):
        raise CatalogError(f"{ctx}: unsupported 'thousands_separator'")
    if thousands_separator and thousands_separator == decimal_separator:
        raise CatalogError(f"{ctx}: decimal and thousands separators must differ")

    strip_chars_raw = raw.get("strip_chars", [])
    if not isinstance(strip_chars_raw, list) or not all(
        isinstance(item, str) for item in strip_chars_raw
    ):
        raise CatalogError(f"{ctx}: 'strip_chars' must be a list of strings")

    aliases_raw = _optional_mapping(raw, "column_aliases", ctx)
    aliases: dict[str, str] = {}
    for alias, canonical in aliases_raw.items():
        if not isinstance(alias, str) or not isinstance(canonical, str) or not canonical.strip():
            raise CatalogError(f"{ctx}: column_aliases must map strings to strings")
        aliases[alias] = canonical.strip()

    return FileSpec(
        name=name,
        source_id=source_id,
        indicator_code=indicator_code,
        path_glob=path_glob,
        period_column=_require_str(raw, "period_column", ctx),
        value_column=_require_str(raw, "value_column", ctx),
        frequency=frequency,
        calendar_basis=basis,
        unit=unit,
        enabled=_require_bool(raw, "enabled", ctx, False),
        sheet=sheet,
        sheets=sheets,
        header_row=_require_int(raw, "header_row", ctx, default=0),
        encoding=encoding,
        delimiter=delimiter,
        decimal_separator=decimal_separator,
        thousands_separator=thousands_separator,
        arabic_digits=_require_bool(raw, "arabic_digits", ctx, True),
        strip_chars=tuple(strip_chars_raw),
        column_aliases=aliases,
        annual_convention=AnnualConvention.parse(raw.get("annual_convention", "source_defined")),
        forecast_policy=ForecastPolicy.parse(raw.get("forecast_policy", "none")),
        year_label=YearLabel.parse(raw.get("year_label", "end_year")),
        base_year=base_year,
        notes=_optional_str(raw, "notes", ctx),
    )


def _parse_source(raw: Any, ctx: str) -> SourceConfig:
    if not isinstance(raw, Mapping):
        raise CatalogError(f"{ctx}: source definition must be a mapping")
    adapter = _require_str(raw, "adapter", ctx)
    if adapter not in SUPPORTED_ADAPTERS:
        raise CatalogError(
            f"{ctx}: unknown adapter {adapter!r}; expected one of: "
            + ", ".join(sorted(SUPPORTED_ADAPTERS))
        )
    tier = raw.get("tier")
    if isinstance(tier, bool) or not isinstance(tier, int) or tier not in (1, 2, 3):
        raise CatalogError(f"{ctx}: 'tier' must be 1, 2 or 3")
    retry_raw = _optional_mapping(raw, "retry", ctx)
    retry_ctx = f"{ctx}.retry"
    attempts = retry_raw.get("attempts", 5)
    backoff = retry_raw.get("backoff_seconds", 1.0)
    if isinstance(attempts, bool) or not isinstance(attempts, int) or attempts < 1:
        raise CatalogError(f"{retry_ctx}: 'attempts' must be an integer >= 1")
    if isinstance(backoff, bool) or not isinstance(backoff, (int, float)) or backoff < 0:
        raise CatalogError(f"{retry_ctx}: 'backoff_seconds' must be a number >= 0")

    rate_limit = raw.get("rate_limit_per_second")
    if rate_limit is not None and (
        isinstance(rate_limit, bool) or not isinstance(rate_limit, (int, float)) or rate_limit <= 0
    ):
        raise CatalogError(f"{ctx}: 'rate_limit_per_second' must be > 0")

    source_id = raw.get("source_id", "")
    files_raw = _optional_list(raw, "files", ctx)
    files = tuple(_parse_file_spec(item, source_id, f"{ctx}.files") for item in files_raw)
    names = [spec.name for spec in files]
    if len(names) != len(set(names)):
        raise CatalogError(f"{ctx}: duplicate file specification names: {names}")

    return SourceConfig(
        source_id=source_id,
        name=_require_str(raw, "name", ctx),
        tier=tier,
        adapter=adapter,
        enabled=_require_bool(raw, "enabled", ctx, True),
        country_code=_optional_str(raw, "country_code", ctx),
        base_url=_optional_str(raw, "base_url", ctx),
        format=_optional_str(raw, "format", ctx),
        dataset=_optional_str(raw, "dataset", ctx),
        rate_limit_per_second=float(rate_limit) if rate_limit is not None else None,
        retry_attempts=attempts,
        retry_backoff_seconds=float(backoff),
        api_key_env=_optional_str(raw, "api_key_env", ctx),
        incoming_glob=_optional_str(raw, "incoming_glob", ctx),
        files=files,
        homepage_url=_optional_str(raw, "homepage_url", ctx),
        license_url=_optional_str(raw, "license_url", ctx),
        terms_url=_optional_str(raw, "terms_url", ctx),
        attribution=_optional_str(raw, "attribution", ctx),
        attribution_required=_require_bool(raw, "attribution_required", ctx, False),
        redistribution=Redistribution.parse(raw.get("redistribution", "unknown")),
        notes=_optional_str(raw, "notes", ctx),
    )


@dataclass(frozen=True)
class SourceCatalog:
    sources: Mapping[str, SourceConfig]
    conflict_policy: ConflictPolicy = ConflictPolicy()
    version: int = 1

    @classmethod
    def load(cls, path: str | Path | None = None) -> SourceCatalog:
        """Load and validate ``config/sources.yaml``."""
        source_path = Path(path) if path is not None else get_paths().sources_config
        raw = load_yaml(source_path)
        if not isinstance(raw, Mapping):
            raise CatalogError(f"{source_path}: root must be a mapping")
        if "sources" not in raw or not isinstance(raw["sources"], Mapping):
            raise CatalogError(f"{source_path}: 'sources' mapping is required")

        version = raw.get("version", 1)
        if version != 1:
            raise CatalogError(f"{source_path}: unsupported version {version!r}")

        sources: dict[str, SourceConfig] = {}
        for source_id, definition in raw["sources"].items():
            if not isinstance(source_id, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", source_id):
                raise CatalogError(
                    f"{source_path}: source id {source_id!r} must be lower_snake_case"
                )
            ctx = f"source[{source_id}]"
            definition = dict(definition) if isinstance(definition, Mapping) else definition
            if isinstance(definition, Mapping):
                definition["source_id"] = source_id
            sources[source_id] = _parse_source(definition, ctx)

        if not sources:
            raise CatalogError(f"{source_path}: at least one source is required")

        policy_raw = _optional_mapping(raw, "conflict_policy", str(source_path))
        numeric = _optional_mapping(policy_raw, "numeric", "conflict_policy")
        policy_ctx = "conflict_policy.numeric"
        conflict_policy = ConflictPolicy(
            absolute_tolerance=float(
                _require_number(
                    numeric, "absolute_tolerance", policy_ctx, default=1e-6, minimum=0
                )
            ),
            relative_tolerance=float(
                _require_number(
                    numeric, "relative_tolerance", policy_ctx, default=0.005, minimum=0
                )
            ),
            status=str(policy_raw.get("status", "REVIEW")),
        )
        return cls(sources=sources, conflict_policy=conflict_policy, version=int(version))

    def get(self, source_id: str) -> SourceConfig:
        try:
            return self.sources[source_id]
        except KeyError as exc:
            raise CatalogError(f"Unknown source_id: {source_id!r}") from exc

    def enabled_sources(self) -> list[SourceConfig]:
        return [source for source in self.sources.values() if source.enabled]

    def by_tier(self, tier: int) -> list[SourceConfig]:
        return [source for source in self.sources.values() if source.tier == tier]

    def api_sources(self) -> list[SourceConfig]:
        return [source for source in self.sources.values() if source.adapter != "file_drop"]


# ---------------------------------------------------------------------------
# Indicator config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SourceMapping:
    """One source's binding for an indicator (spec §2.8)."""

    source_id: str
    source_series_code: str
    source_unit: str
    source_frequency: Frequency
    calendar_basis: CalendarBasis
    transform: Transform = Transform()
    forecast_policy: ForecastPolicy = ForecastPolicy.NONE
    annual_convention: AnnualConvention = AnnualConvention.SOURCE_DEFINED
    year_label: YearLabel = YearLabel.END_YEAR
    emit_missing: bool = False
    base_year: int | None = None


@dataclass(frozen=True)
class IndicatorConfig:
    indicator_code: str
    label: str
    domain: str
    frequency: Frequency
    unit: str
    semantic_type: SemanticType
    source_priority: tuple[str, ...] = ()
    description: str | None = None
    aggregation: Mapping[str, Any] = field(default_factory=dict)
    validation: Mapping[str, Any] = field(default_factory=dict)
    presentation: Mapping[str, Any] = field(default_factory=dict)
    role_for_real_rate: bool = False
    formula: Formula | None = None
    mappings: tuple[SourceMapping, ...] = ()
    source_file: str = ""

    @property
    def preferred_source(self) -> str | None:
        return self.source_priority[0] if self.source_priority else None

    def dependencies(self) -> frozenset[str]:
        return self.formula.dependencies if self.formula is not None else frozenset()

    def mapping_for(self, source_id: str) -> SourceMapping | None:
        for mapping in self.mappings:
            if mapping.source_id == source_id:
                return mapping
        return None

    def monthly_to_annual(self) -> AnnualConvention | None:
        value = self.aggregation.get("monthly_to_annual")
        return AnnualConvention.parse(value) if value is not None else None


def _parse_mapping(raw: Any, indicator: IndicatorConfig, ctx: str) -> SourceMapping:
    if not isinstance(raw, Mapping):
        raise CatalogError(f"{ctx}: mapping must be a mapping")
    source_priority = indicator.source_priority
    code = indicator.indicator_code
    source_id = _require_str(raw, "source_id", ctx)
    ctx = f"{ctx}[{code}->{source_id}]"

    source_frequency = Frequency.parse(_require_str(raw, "source_frequency", ctx))
    basis = CalendarBasis.parse(_require_str(raw, "calendar_basis", ctx))
    if not is_valid_frequency_basis(source_frequency, basis):
        allowed = ", ".join(sorted(b.value for b in allowed_bases(source_frequency)))
        raise CatalogError(
            f"{ctx}: calendar_basis {basis.value} is not valid for source_frequency "
            f"{source_frequency.value}; allowed: {allowed}"
        )

    forecast_policy = ForecastPolicy.parse(raw.get("forecast_policy", "none"))
    annual_convention = AnnualConvention.parse(raw.get("annual_convention", "source_defined"))
    year_label = YearLabel.parse(raw.get("year_label", "end_year"))
    if year_label is YearLabel.START_YEAR and not basis.is_fiscal:
        raise CatalogError(f"{ctx}: year_label start_year is only valid for fiscal periods")
    if forecast_policy is ForecastPolicy.WEO_PROJECTION and source_id != "imf_weo":
        raise CatalogError(
            f"{ctx}: forecast_policy weo_projection is only valid for source imf_weo"
        )

    semantic = indicator.semantic_type
    if annual_convention not in _allowed_conventions_for_semantic(semantic):
        raise CatalogError(
            f"{ctx}: annual_convention {annual_convention.value} is not valid for "
            f"semantic_type {semantic.value}"
        )

    if source_frequency is not indicator.frequency:
        compatible = (
            source_frequency is Frequency.MONTHLY
            and indicator.frequency is Frequency.ANNUAL
            and indicator.monthly_to_annual() is not None
        )
        if not compatible:
            raise CatalogError(
                f"{ctx}: source_frequency {source_frequency.value} does not match indicator "
                f"frequency {indicator.frequency.value} and no monthly_to_annual aggregation "
                "rule is configured"
            )

    if source_id not in source_priority:
        # Mappings for unlisted sources are allowed but always rank last (9999).
        pass

    base_year_raw = raw.get("base_year")
    base_year: int | None = None
    if base_year_raw is not None:
        if (
            isinstance(base_year_raw, bool)
            or not isinstance(base_year_raw, int)
            or base_year_raw < 1900
            or base_year_raw > 2200
        ):
            raise CatalogError(
                f"{ctx}: 'base_year' must be a plausible four-digit year"
            )
        base_year = base_year_raw

    return SourceMapping(
        source_id=source_id,
        source_series_code=_require_str(raw, "source_series_code", ctx),
        source_unit=_require_str(raw, "source_unit", ctx),
        source_frequency=source_frequency,
        calendar_basis=basis,
        transform=parse_transform(raw.get("transform"), context=f"{ctx}.transform"),
        forecast_policy=forecast_policy,
        annual_convention=annual_convention,
        year_label=year_label,
        emit_missing=_require_bool(raw, "emit_missing", ctx, False),
        base_year=base_year,
    )


def _parse_indicator(raw: Any, source_file: str) -> IndicatorConfig:
    if not isinstance(raw, Mapping):
        raise CatalogError(f"{source_file}: indicator definition must be a mapping")
    code = _require_str(raw, "indicator_code", f"{source_file}")
    ctx = f"{source_file}[{code}]"
    if not re.fullmatch(r"[A-Z][A-Z0-9_]*", code):
        raise CatalogError(f"{ctx}: indicator_code must be UPPER_SNAKE_CASE")

    domain = _require_str(raw, "domain", ctx)
    if domain not in DOMAINS:
        raise CatalogError(
            f"{ctx}: unknown domain {domain!r}; expected one of: " + ", ".join(sorted(DOMAINS))
        )
    frequency = Frequency.parse(_require_str(raw, "frequency", ctx))
    unit = canonical_unit(_require_str(raw, "unit", ctx), context=f"{ctx}.unit")
    semantic = SemanticType.parse(_require_str(raw, "semantic_type", ctx))

    priority_raw = raw.get("source_priority", [])
    if not isinstance(priority_raw, list) or not all(
        isinstance(item, str) and item.strip() for item in priority_raw
    ):
        raise CatalogError(f"{ctx}: 'source_priority' must be a list of source ids")
    source_priority = tuple(item.strip() for item in priority_raw)
    if len(set(source_priority)) != len(source_priority):
        raise CatalogError(f"{ctx}: duplicate entries in source_priority")
    if not source_priority and semantic is not SemanticType.DERIVED:
        raise CatalogError(f"{ctx}: source_priority must not be empty for non-derived indicators")

    aggregation = _optional_mapping(raw, "aggregation", ctx)
    for key in aggregation:
        if key != "monthly_to_annual":
            raise CatalogError(f"{ctx}: unsupported aggregation rule {key!r}")
    if "monthly_to_annual" in aggregation:
        rule = AnnualConvention.parse(aggregation["monthly_to_annual"])
        if rule not in _allowed_conventions_for_semantic(semantic):
            raise CatalogError(
                f"{ctx}: aggregation.monthly_to_annual={rule.value} is not valid for "
                f"semantic_type {semantic.value}"
            )
        if frequency is not Frequency.ANNUAL:
            raise CatalogError(f"{ctx}: monthly_to_annual is only valid for annual indicators")

    validation = dict(_optional_mapping(raw, "validation", ctx))
    min_value = _require_number(validation, "min_value", f"{ctx}.validation", required=False)
    max_value = _require_number(validation, "max_value", f"{ctx}.validation", required=False)
    if min_value is not None and max_value is not None and min_value > max_value:
        raise CatalogError(f"{ctx}.validation: min_value must be <= max_value")
    if "max_abs_yoy_jump" in validation:
        _require_number(
            validation, "max_abs_yoy_jump", f"{ctx}.validation", minimum=0
        )

    presentation = dict(_optional_mapping(raw, "presentation", ctx))
    if "decimals" in presentation:
        decimals = presentation["decimals"]
        if isinstance(decimals, bool) or not isinstance(decimals, int) or decimals < 0:
            raise CatalogError(f"{ctx}.presentation: 'decimals' must be a non-negative integer")
    if (
        "higher_is_worse" in presentation
        and presentation["higher_is_worse"] is not None
        and not isinstance(presentation["higher_is_worse"], bool)
    ):
        raise CatalogError(f"{ctx}.presentation: 'higher_is_worse' must be true, false or null")

    formula_raw = raw.get("formula")
    formula = parse_formula(formula_raw, context=f"{ctx}.formula") if formula_raw is not None else None
    if semantic is SemanticType.DERIVED and formula is None:
        raise CatalogError(f"{ctx}: derived indicators require a 'formula'")
    if semantic is not SemanticType.DERIVED and formula is not None:
        raise CatalogError(f"{ctx}: only derived indicators may define a 'formula'")

    indicator = IndicatorConfig(
        indicator_code=code,
        label=_require_str(raw, "label", ctx),
        domain=domain,
        frequency=frequency,
        unit=unit,
        semantic_type=semantic,
        source_priority=source_priority,
        description=_optional_str(raw, "description", ctx),
        aggregation=dict(aggregation),
        validation=validation,
        presentation=presentation,
        role_for_real_rate=_require_bool(raw, "role_for_real_rate", ctx, False),
        formula=formula,
        mappings=(),
        source_file=source_file,
    )

    mappings_raw = _optional_list(raw, "mappings", ctx)
    if semantic is SemanticType.DERIVED and mappings_raw:
        raise CatalogError(f"{ctx}: derived indicators must not define source mappings")
    mappings = tuple(_parse_mapping(item, indicator, f"{ctx}.mappings") for item in mappings_raw)
    source_ids = [mapping.source_id for mapping in mappings]
    if len(source_ids) != len(set(source_ids)):
        raise CatalogError(f"{ctx}: duplicate source mappings: {source_ids}")

    return IndicatorConfig(**{**indicator.__dict__, "mappings": mappings})


@dataclass(frozen=True)
class IndicatorCatalog:
    indicators: Mapping[str, IndicatorConfig]
    files: Mapping[str, str] = field(default_factory=dict)  # indicator_code -> file name

    @classmethod
    def load(cls, directory: str | Path | None = None) -> IndicatorCatalog:
        """Load every ``config/indicators/*.yaml`` file and validate structure."""
        folder = Path(directory) if directory is not None else get_paths().indicators_config
        if not folder.is_dir():
            raise CatalogError(f"Indicators directory not found: {folder}")
        files = sorted(
            path for path in folder.iterdir() if path.suffix.lower() in {".yaml", ".yml"}
        )
        if not files:
            raise CatalogError(f"No indicator YAML files found in {folder}")

        indicators: dict[str, IndicatorConfig] = {}
        sources: dict[str, str] = {}
        for path in files:
            raw = load_yaml(path)
            if not isinstance(raw, Mapping):
                raise CatalogError(f"{path.name}: root must be a mapping")
            if "indicators" in raw and "indicator_code" in raw:
                raise CatalogError(
                    f"{path.name}: use either a single indicator root or an 'indicators' list"
                )
            if "indicator_code" in raw:
                entries = [raw]
            elif "indicators" in raw:
                entries = raw["indicators"]
                if not isinstance(entries, list) or not entries:
                    raise CatalogError(f"{path.name}: 'indicators' must be a non-empty list")
            else:
                raise CatalogError(
                    f"{path.name}: expected 'indicator_code' or an 'indicators' list"
                )

            for entry in entries:
                indicator = _parse_indicator(entry, path.name)
                code = indicator.indicator_code
                if code in indicators:
                    raise CatalogError(
                        f"Duplicate indicator_code {code!r} in {sources[code]} and {path.name}"
                    )
                indicators[code] = indicator
                sources[code] = path.name

        return cls(indicators=indicators, files=sources)

    def get(self, indicator_code: str) -> IndicatorConfig:
        try:
            return self.indicators[indicator_code]
        except KeyError as exc:
            raise CatalogError(f"Unknown indicator_code: {indicator_code!r}") from exc

    def codes(self) -> list[str]:
        return sorted(self.indicators)

    def by_domain(self, domain: str) -> list[IndicatorConfig]:
        return [ind for ind in self.indicators.values() if ind.domain == domain]

    def precedence_rows(self) -> list[dict[str, Any]]:
        """Rows for ``silver.source_precedence`` (1 = most preferred)."""
        rows: list[dict[str, Any]] = []
        for indicator in self.indicators.values():
            for priority, source_id in enumerate(indicator.source_priority, start=1):
                rows.append(
                    {
                        "indicator_code": indicator.indicator_code,
                        "source_id": source_id,
                        "priority": priority,
                    }
                )
        return rows

    def active_mappings(
        self, sources: SourceCatalog
    ) -> list[tuple[IndicatorConfig, SourceMapping]]:
        """All mappings that can actually be ingested under ``sources``.

        Includes API mappings whose source is enabled and enabled file-drop specs.
        """
        result: list[tuple[IndicatorConfig, SourceMapping]] = []
        for indicator in self.indicators.values():
            for mapping in indicator.mappings:
                source = sources.sources.get(mapping.source_id)
                if source is not None and source.enabled:
                    result.append((indicator, mapping))
        for source in sources.enabled_sources():
            for spec in source.files:
                if spec.enabled:
                    result.append((self.get(spec.indicator_code), spec.to_mapping()))
        return result

    def active_mappings_for_source(
        self, sources: SourceCatalog, source_id: str
    ) -> list[tuple[IndicatorConfig, SourceMapping]]:
        return [
            (indicator, mapping)
            for indicator, mapping in self.active_mappings(sources)
            if mapping.source_id == source_id
        ]

    def validate(self, sources: SourceCatalog, app: AppConfig) -> list[str]:
        """Cross-file validation.  Raises :class:`CatalogError`; returns warnings."""
        warnings: list[str] = []

        # --- source references in precedence lists -------------------------
        for indicator in self.indicators.values():
            code = indicator.indicator_code
            for source_id in indicator.source_priority:
                if source_id not in sources.sources:
                    raise CatalogError(
                        f"{code}: source_priority references unknown source {source_id!r}"
                    )
                source = sources.get(source_id)
                if not source.enabled:
                    warnings.append(f"{code}: preferred source {source_id} is disabled")
            for mapping in indicator.mappings:
                if mapping.source_id not in sources.sources:
                    raise CatalogError(
                        f"{code}: mapping references unknown source {mapping.source_id!r}"
                    )
                source = sources.get(mapping.source_id)
                if source.adapter != "file_drop" and not source.enabled:
                    warnings.append(f"{code}: mapping targets disabled source {mapping.source_id}")
                if mapping.forecast_policy is ForecastPolicy.WEO_PROJECTION and not (
                    source.dataset == "WEO" and source.adapter == "imf"
                ):
                    raise CatalogError(
                        f"{code}: forecast_policy weo_projection requires an imf WEO source"
                    )
                if mapping.source_id not in indicator.source_priority:
                    warnings.append(
                        f"{code}: mapping source {mapping.source_id} is not in source_priority "
                        "and will rank last"
                    )

        # --- formulas, dependencies, cycles --------------------------------
        dependency_graph: dict[str, set[str]] = {}
        for indicator in self.indicators.values():
            deps = set(indicator.dependencies())
            for dep in deps:
                if dep not in self.indicators:
                    raise CatalogError(
                        f"{indicator.indicator_code}: formula references unknown indicator {dep!r}"
                    )
                if dep == indicator.indicator_code:
                    raise CatalogError(f"{indicator.indicator_code}: formula references itself")
            dependency_graph[indicator.indicator_code] = deps
            if indicator.formula is not None:
                left = self.indicators[indicator.formula.left]
                right = self.indicators[indicator.formula.right]
                if left.frequency is not indicator.frequency or right.frequency is not indicator.frequency:
                    raise CatalogError(
                        f"{indicator.indicator_code}: formula operands must share the indicator "
                        "frequency"
                    )
        self._check_cycles(dependency_graph)

        # --- derived indicator unit sanity ---------------------------------
        self._check_formula_units()

        # --- file specs ----------------------------------------------------
        for source in sources.sources.values():
            for spec in source.files:
                self._validate_file_spec(spec, source, sources)

        # --- real interest rate wiring ------------------------------------
        real_rate = app.derived.real_interest_rate
        for role, code in (
            ("nominal_indicator", real_rate.nominal_indicator),
            ("inflation_indicator", real_rate.inflation_indicator),
        ):
            if code not in self.indicators:
                raise CatalogError(
                    f"app.yaml derived.real_interest_rate.{role} references unknown indicator "
                    f"{code!r}"
                )
            if not self.indicators[code].role_for_real_rate:
                raise CatalogError(
                    f"{code}: must set role_for_real_rate: true to be used as "
                    f"derived.real_interest_rate.{role}"
                )
        derived_code = "REAL_INTEREST_RATE"
        if derived_code in self.indicators and self.indicators[derived_code].formula is not None:
            formula = self.indicators[derived_code].formula
            assert formula is not None
            if formula.operation != "subtract":
                raise CatalogError(
                    f"{derived_code}: formula {formula.raw!r} must subtract inflation from "
                    "the nominal interest rate"
                )
            if (
                formula.left != real_rate.nominal_indicator
                or formula.right != real_rate.inflation_indicator
            ):
                raise CatalogError(
                    f"{derived_code}: formula {formula.raw!r} does not match app.yaml "
                    f"real-rate wiring (nominal={real_rate.nominal_indicator}, "
                    f"inflation={real_rate.inflation_indicator})"
                )

        # --- coverage warnings ---------------------------------------------
        active = self.active_mappings(sources)
        active_pairs = {(ind.indicator_code, mapping.source_id) for ind, mapping in active}
        active_codes = {ind_code for ind_code, _ in active_pairs}
        for indicator in self.indicators.values():
            code = indicator.indicator_code
            if indicator.semantic_type is SemanticType.DERIVED:
                continue
            for source_id in indicator.source_priority:
                if (code, source_id) not in active_pairs:
                    warnings.append(
                        f"{code}: no active mapping for preferred source {source_id}"
                    )
            if code not in active_codes:
                warnings.append(f"{code}: no active source mapping; coverage will be GRAY")
        return warnings

    # -- validation helpers -------------------------------------------------

    def _validate_file_spec(
        self, spec: FileSpec, source: SourceConfig, sources: SourceCatalog
    ) -> None:
        ctx = f"source[{source.source_id}].files[{spec.name}]"
        if spec.indicator_code not in self.indicators:
            raise CatalogError(f"{ctx}: unknown indicator_code {spec.indicator_code!r}")
        indicator = self.indicators[spec.indicator_code]
        if spec.unit != indicator.unit:
            raise CatalogError(
                f"{ctx}: unit {spec.unit!r} does not match indicator canonical unit "
                f"{indicator.unit!r}"
            )
        if spec.frequency is not indicator.frequency:
            compatible = (
                spec.frequency is Frequency.MONTHLY
                and indicator.frequency is Frequency.ANNUAL
                and indicator.monthly_to_annual() is not None
            )
            if not compatible:
                raise CatalogError(
                    f"{ctx}: file frequency {spec.frequency.value} does not match indicator "
                    f"frequency {indicator.frequency.value}"
                )
        if spec.year_label is YearLabel.START_YEAR and not spec.calendar_basis.is_fiscal:
            raise CatalogError(f"{ctx}: year_label start_year is only valid for fiscal periods")
        if spec.annual_convention not in _allowed_conventions_for_semantic(indicator.semantic_type):
            raise CatalogError(
                f"{ctx}: annual_convention {spec.annual_convention.value} is not valid for "
                f"semantic_type {indicator.semantic_type.value}"
            )
        _ = sources

    def _check_cycles(self, graph: Mapping[str, set[str]]) -> None:
        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
        stack: list[str] = []

        def visit(node: str) -> None:
            state[node] = 1
            stack.append(node)
            for dep in sorted(graph.get(node, set())):
                if state.get(dep, 0) == 1:
                    cycle_start = stack.index(dep)
                    cycle = " -> ".join([*stack[cycle_start:], dep])
                    raise CatalogError(f"Circular indicator dependency: {cycle}")
                if state.get(dep, 0) == 0:
                    visit(dep)
            stack.pop()
            state[node] = 2

        for node in sorted(graph):
            if state.get(node, 0) == 0:
                visit(node)

    def _check_formula_units(self) -> dict[str, Any]:
        """Check that derived formulas combine compatible canonical units."""
        results: dict[str, Any] = {}
        for indicator in self.indicators.values():
            formula = indicator.formula
            if formula is None:
                continue
            left = self.indicators[formula.left]
            right = self.indicators[formula.right]
            if formula.operation == "divide":
                if indicator.unit == "USD_per_person":
                    if left.unit != "USD" or right.unit != "persons":
                        raise CatalogError(
                            f"{indicator.indicator_code}: division producing USD_per_person "
                            "requires USD / persons"
                        )
                elif indicator.unit == "ratio" and left.unit != right.unit:
                    raise CatalogError(
                        f"{indicator.indicator_code}: ratio derivation requires matching units"
                    )
            elif formula.operation == "subtract":
                if left.unit != right.unit:
                    raise CatalogError(
                        f"{indicator.indicator_code}: subtraction requires matching units "
                        f"(got {left.unit} and {right.unit})"
                    )
                if indicator.unit == "percent" and left.unit != "percent":
                    raise CatalogError(
                        f"{indicator.indicator_code}: percent difference requires percent operands"
                    )
            results[indicator.indicator_code] = indicator.unit
        return results
