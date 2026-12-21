"""Adapter contract, immutable snapshot store, and normalization primitives.

Implements the adapter contract of spec §2.7 together with the missingness
taxonomy (spec §1.4) and the snapshot identity rules (spec §1.11, §3.1):

* ``SourceAdapter`` subclasses discover resources, fetch raw payloads, persist
  immutable content-addressed Bronze snapshots, parse source-shaped rows and
  normalize them into canonical observation candidates;
* adapters never write Silver or Gold directly;
* a snapshot is content-addressed by ``sha256``; identical bytes always map to
  the same snapshot path and are never rewritten.  A metadata sidecar lives
  under ``metadata/source_registry/snapshots/<source_id>/<sha256>.json``;
* numeric coercion is explicit about Arabic-Indic/Persian digits, thousands
  and decimal separators, accounting negatives, and missing tokens.  Missing
  values are never converted to zero.
"""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar

from egypt_macro.catalog import (
    FileSpec,
    ForecastPolicy,
    IndicatorConfig,
    SourceConfig,
    SourceMapping,
)
from egypt_macro.config import Paths, get_paths, load_app_config
from egypt_macro.hashing import observation_id, sha256_bytes, snapshot_id
from egypt_macro.http import HttpClient
from egypt_macro.io import atomic_write_bytes, atomic_write_json, read_json, utc_now
from egypt_macro.log import get_logger
from egypt_macro.periods import (
    CalendarBasis,
    Frequency,
    Period,
    PeriodError,
    parse_period,
    period_containing,
)

__all__ = [
    "MISSING_TOKENS",
    "AdapterError",
    "IngestContext",
    "Missingness",
    "NormalizedObservation",
    "ObservationFactory",
    "RawSnapshot",
    "Resource",
    "SnapshotError",
    "SnapshotStore",
    "SourceAdapter",
    "SourceParseError",
    "coerce_value",
    "emit_observation",
    "normalize_digits",
    "normalize_standard_rows",
    "parse_numeric",
    "parse_source_period",
]


# ---------------------------------------------------------------------------
# Errors and missingness
# ---------------------------------------------------------------------------


class AdapterError(RuntimeError):
    """Base error for adapter failures."""


class SnapshotError(AdapterError):
    """Raised when snapshot persistence or immutability checks fail."""


class SourceParseError(AdapterError):
    """Raised when a source payload cannot be interpreted at all."""


class Missingness(str, Enum):
    """Missingness categories (spec §1.4).  Never converted to zero."""

    OBSERVED = "OBSERVED"
    MISSING_SOURCE = "MISSING_SOURCE"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    NOT_PUBLISHED = "NOT_PUBLISHED"
    SUPPRESSED = "SUPPRESSED"
    INVALID_SOURCE_VALUE = "INVALID_SOURCE_VALUE"
    PARSE_ERROR = "PARSE_ERROR"
    FORECAST_NOT_AVAILABLE = "FORECAST_NOT_AVAILABLE"
    AGGREGATION_NOT_DEFINED = "AGGREGATION_NOT_DEFINED"

    def __str__(self) -> str:
        return str(self.value)

    @classmethod
    def parse(cls, value: Any) -> Missingness:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise AdapterError(
                f"Missingness must be a string, got {type(value).__name__}"
            )
        key = value.strip().upper().replace("-", "_").replace(" ", "_")
        try:
            return cls(key)
        except ValueError as exc:
            allowed = ", ".join(member.value for member in cls)
            raise AdapterError(
                f"Unknown missingness code {value!r}; expected one of: {allowed}"
            ) from exc


# ---------------------------------------------------------------------------
# Numeric coercion
# ---------------------------------------------------------------------------


MISSING_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "na",
        "n/a",
        "nan",
        "null",
        "none",
        "-",
        "--",
        ".",
        "..",
        "...",
        "…",
    }
)

_ARABIC_TRANSLATION = str.maketrans(
    {
        **{chr(0x0660 + digit): str(digit) for digit in range(10)},  # Arabic-Indic
        **{chr(0x06F0 + digit): str(digit) for digit in range(10)},  # Extended/Persian
        "\u066b": ".",  # Arabic decimal separator
        "\u066c": ",",  # Arabic thousands separator
    }
)

_SPACE_CHARS = ("\u00a0", "\u202f", " ", "\t", "\u200f", "\u200e", "\ufeff")

# Strict ASCII numeric grammar: Python's float() would otherwise accept
# Arabic-Indic digits even when arabic_digits normalization is disabled.
_ASCII_NUMBER_RE = re.compile(
    r"^[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$"
)


def normalize_digits(text: str, *, arabic_digits: bool = True) -> str:
    """Translate Arabic-Indic/Persian digits (and separators) to ASCII."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    if not arabic_digits:
        return text
    return text.translate(_ARABIC_TRANSLATION)


def parse_numeric(
    raw: Any,
    *,
    decimal_separator: str = ".",
    thousands_separator: str = ",",
    strip_chars: Sequence[str] = (),
    arabic_digits: bool = True,
) -> tuple[float | None, Missingness]:
    """Parse a raw cell into ``(value, missingness)``.

    ``value`` is always ``None`` unless ``missingness`` is ``OBSERVED``.
    """
    if raw is None:
        return None, Missingness.MISSING_SOURCE
    if isinstance(raw, bool):
        return None, Missingness.INVALID_SOURCE_VALUE
    if isinstance(raw, (int, float)):
        number = float(raw)
        if math.isnan(number):
            return None, Missingness.MISSING_SOURCE
        if not math.isfinite(number):
            return None, Missingness.INVALID_SOURCE_VALUE
        return number, Missingness.OBSERVED

    text = str(raw)
    if arabic_digits:
        text = normalize_digits(text, arabic_digits=True)
    for char in strip_chars:
        if char:
            text = text.replace(char, "")
    text = text.strip()
    if text.lower() in MISSING_TOKENS:
        return None, Missingness.MISSING_SOURCE

    negative = False
    if text.startswith("(") and text.endswith(")"):
        negative = True
        text = text[1:-1].strip()

    if thousands_separator and thousands_separator != decimal_separator:
        text = text.replace(thousands_separator, "")
    elif thousands_separator:
        # Misconfigured duplicate separator; treat as plain removal.
        text = text.replace(thousands_separator, "")
    for space in _SPACE_CHARS:
        text = text.replace(space, "")

    if decimal_separator == ",":
        text = text.replace(".", "")  # stray dot is a thousands separator here
        text = text.replace(",", ".")
    else:
        text = text.replace(",", "")

    if text in ("", "+", "-", ".", "+.", "-."):
        return None, Missingness.INVALID_SOURCE_VALUE
    if text.count(".") > 1:
        return None, Missingness.INVALID_SOURCE_VALUE
    if not _ASCII_NUMBER_RE.fullmatch(text):
        return None, Missingness.INVALID_SOURCE_VALUE
    try:
        number = float(text)
    except ValueError:
        return None, Missingness.INVALID_SOURCE_VALUE
    if math.isnan(number):
        return None, Missingness.MISSING_SOURCE
    if not math.isfinite(number):
        return None, Missingness.INVALID_SOURCE_VALUE
    return (-number if negative else number), Missingness.OBSERVED


def coerce_value(
    raw: Any,
    *,
    decimal_separator: str = ".",
    thousands_separator: str = ",",
    strip_chars: Sequence[str] = (),
    arabic_digits: bool = True,
) -> float | None:
    """Return the parsed number or ``None`` (missing/invalid)."""
    value, _ = parse_numeric(
        raw,
        decimal_separator=decimal_separator,
        thousands_separator=thousands_separator,
        strip_chars=strip_chars,
        arabic_digits=arabic_digits,
    )
    return value


# ---------------------------------------------------------------------------
# Period parsing helper
# ---------------------------------------------------------------------------


def parse_source_period(label: Any, mapping: SourceMapping) -> Period:
    """Parse a source period label under a mapping's freq/basis/year_label.

    Bare four-digit years are mapped through ``mapping.year_label`` (so a
    fiscal ``start_year`` label is shifted correctly); richer labels go through
    :func:`egypt_macro.periods.parse_period` with explicit freq and basis.
    """
    freq = mapping.source_frequency
    basis = mapping.calendar_basis
    if isinstance(label, datetime):
        return period_containing(label.date(), freq, basis)
    if isinstance(label, date):
        return period_containing(label, freq, basis)
    if isinstance(label, bool):
        raise PeriodError(f"Invalid period label: {label!r}")
    if isinstance(label, int):
        return _year_label_to_period(label, mapping)
    if isinstance(label, float):
        if label.is_integer():
            return _year_label_to_period(int(label), mapping)
        raise PeriodError(f"Invalid period label: {label!r}")
    if label is None:
        raise PeriodError("Period label is missing")
    text = str(label).strip()
    if len(text) == 4 and text.isascii() and text.isdigit():
        return _year_label_to_period(int(text), mapping)
    return parse_period(text, freq, basis)


def _year_label_to_period(year: int, mapping: SourceMapping) -> Period:
    from egypt_macro.align import year_to_period

    return year_to_period(year, mapping.source_frequency, mapping.calendar_basis, mapping.year_label)


# ---------------------------------------------------------------------------
# Resources, snapshots, context
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Resource:
    """One unit of work returned by ``SourceAdapter.discover``."""

    source_id: str
    resource_id: str
    indicator_code: str | None = None
    mapping: SourceMapping | None = None
    url: str | None = None
    params: Mapping[str, Any] = field(default_factory=dict)
    path: Path | None = None
    file_spec: FileSpec | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IngestContext:
    """Run-level metadata shared by every resource in one ingestion run."""

    ingestion_run_id: str
    vintage_date: date
    start_year: int = 2000
    end_year: int = field(default_factory=lambda: utc_now().year + 5)

    def __post_init__(self) -> None:
        if not self.ingestion_run_id or not self.ingestion_run_id.strip():
            raise AdapterError("ingestion_run_id must be a non-empty string")
        if isinstance(self.vintage_date, datetime):
            object.__setattr__(self, "vintage_date", self.vintage_date.date())
        if not isinstance(self.vintage_date, date):
            raise AdapterError(
                f"vintage_date must be a date, got {type(self.vintage_date).__name__}"
            )
        if self.start_year > self.end_year:
            raise AdapterError(
                f"start_year {self.start_year} is after end_year {self.end_year}"
            )


@dataclass(frozen=True)
class RawSnapshot:
    """Immutable, content-addressed Bronze snapshot plus provenance."""

    snapshot_id: str
    source_id: str
    sha256: str
    path: Path
    size_bytes: int
    retrieved_at: datetime
    vintage_date: date
    ingestion_run_id: str
    resource_id: str | None = None
    indicator_code: str | None = None
    series_code: str | None = None
    source_url: str | None = None
    source_file: str | None = None
    content_type: str | None = None
    license_url: str | None = None
    file_spec: FileSpec | None = None

    def read_bytes(self) -> bytes:
        return self.path.read_bytes()

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "source_id": self.source_id,
            "sha256": self.sha256,
            "path": str(self.path),
            "size_bytes": self.size_bytes,
            "retrieved_at": self.retrieved_at.isoformat(),
            "vintage_date": self.vintage_date.isoformat(),
            "ingestion_run_id": self.ingestion_run_id,
            "resource_id": self.resource_id,
            "indicator_code": self.indicator_code,
            "series_code": self.series_code,
            "source_url": self.source_url,
            "source_file": self.source_file,
            "content_type": self.content_type,
            "license_url": self.license_url,
            "file_spec": self.file_spec.name if self.file_spec is not None else None,
        }


class SnapshotStore:
    """Content-addressed immutable snapshot store (Bronze).

    Layout::

        <bronze/snapshots>/<source_id>/<sha256><ext>
        <metadata/source_registry>/snapshots/<source_id>/<sha256>.json
    """

    def __init__(
        self,
        snapshots_dir: str | Path | None = None,
        metadata_dir: str | Path | None = None,
    ) -> None:
        paths = get_paths()
        self.snapshots_dir = (
            Path(snapshots_dir) if snapshots_dir is not None else paths.bronze_snapshots
        )
        self.metadata_dir = (
            Path(metadata_dir) if metadata_dir is not None else paths.metadata_source_registry
        )

    def snapshot_path(self, source_id: str, digest: str, extension: str = ".json") -> Path:
        ext = extension.lower()
        if not ext.startswith("."):
            ext = f".{ext}"
        return self.snapshots_dir / source_id / f"{digest}{ext}"

    def metadata_path(self, source_id: str, digest: str) -> Path:
        return self.metadata_dir / "snapshots" / source_id / f"{digest}.json"

    def exists(self, source_id: str, digest: str, extension: str = ".json") -> bool:
        return self.snapshot_path(source_id, digest, extension).is_file()

    def read_metadata(self, source_id: str, digest: str) -> dict[str, Any] | None:
        path = self.metadata_path(source_id, digest)
        if not path.is_file():
            return None
        data = read_json(path)
        if not isinstance(data, dict):
            raise SnapshotError(f"Snapshot metadata is not a JSON object: {path}")
        return data

    def persist(
        self,
        *,
        source_id: str,
        content: bytes,
        extension: str = ".json",
        retrieved_at: datetime,
        vintage_date: date,
        ingestion_run_id: str,
        resource_id: str | None = None,
        indicator_code: str | None = None,
        series_code: str | None = None,
        source_url: str | None = None,
        source_file: str | None = None,
        content_type: str | None = None,
        license_url: str | None = None,
        file_spec: FileSpec | None = None,
    ) -> RawSnapshot:
        if not isinstance(content, (bytes, bytearray, memoryview)):
            raise SnapshotError(
                f"Snapshot content must be bytes, got {type(content).__name__}"
            )
        payload = bytes(content)
        digest = sha256_bytes(payload)
        sid = snapshot_id(source_id, digest)
        target = self.snapshot_path(source_id, digest, extension)

        if target.exists():
            # Immutability: an existing snapshot must never be rewritten.
            existing_digest = sha256_bytes(target.read_bytes())
            if existing_digest != digest:
                raise SnapshotError(
                    f"Snapshot {sid} at {target} is corrupted: content hash {existing_digest} "
                    f"does not match filename hash {digest}"
                )
        else:
            atomic_write_bytes(target, payload)

        if retrieved_at.tzinfo is None:
            retrieved_at = retrieved_at.replace(tzinfo=timezone.utc)
        if isinstance(vintage_date, datetime):
            vintage_date = vintage_date.date()

        snapshot = RawSnapshot(
            snapshot_id=sid,
            source_id=source_id,
            sha256=digest,
            path=target,
            size_bytes=len(payload),
            retrieved_at=retrieved_at,
            vintage_date=vintage_date,
            ingestion_run_id=ingestion_run_id,
            resource_id=resource_id,
            indicator_code=indicator_code,
            series_code=series_code,
            source_url=source_url,
            source_file=source_file,
            content_type=content_type,
            license_url=license_url,
            file_spec=file_spec,
        )

        meta_path = self.metadata_path(source_id, digest)
        if not meta_path.is_file():
            atomic_write_json(meta_path, snapshot.metadata_dict())
        return snapshot


# ---------------------------------------------------------------------------
# Normalized observations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NormalizedObservation:
    """Canonical observation candidate shaped for ``silver.indicator_observations``."""

    observation_id: str
    indicator_code: str
    period: Period
    source_id: str
    source_series_code: str
    source_unit: str
    value: float | None
    unit: str
    is_forecast: bool
    vintage_date: date
    snapshot_hash: str
    ingestion_run_id: str
    missingness_code: str = Missingness.OBSERVED.value
    source_quality: str | None = None
    is_current: bool = False
    source_column_name: str | None = None
    base_year: int | None = None

    @property
    def freq(self) -> Frequency:
        return self.period.freq

    @property
    def calendar_basis(self) -> CalendarBasis:
        return self.period.calendar_basis

    def as_row(self) -> dict[str, Any]:
        """Row shaped for the Silver observation table (spec §3.2).

        ``is_current`` is left ``False`` here: source-local current resolution
        is computed across vintages after all rows are loaded (spec §3.4).
        """
        return {
            "observation_id": self.observation_id,
            "indicator_code": self.indicator_code,
            "freq": self.period.freq.value,
            "period_start": self.period.period_start,
            "period_end": self.period.period_end,
            "calendar_basis": self.period.calendar_basis.value,
            "fiscal_year": self.period.fiscal_year,
            "source_id": self.source_id,
            "source_series_code": self.source_series_code,
            "source_unit": self.source_unit,
            "value": self.value,
            "unit": self.unit,
            "is_forecast": self.is_forecast,
            "vintage_date": self.vintage_date,
            "snapshot_hash": self.snapshot_hash,
            "ingestion_run_id": self.ingestion_run_id,
            "is_current": self.is_current,
            "missingness_code": self.missingness_code,
            "source_quality": self.source_quality,
            "source_column_name": self.source_column_name,
            "base_year": self.base_year,
        }


@dataclass(frozen=True)
class ObservationFactory:
    """Builds canonical observations for one (indicator, mapping, snapshot)."""

    indicator: IndicatorConfig
    mapping: SourceMapping
    snapshot_hash: str
    vintage_date: date
    ingestion_run_id: str

    @classmethod
    def from_snapshot(
        cls,
        indicator: IndicatorConfig,
        mapping: SourceMapping,
        snapshot: RawSnapshot,
    ) -> ObservationFactory:
        return cls(
            indicator=indicator,
            mapping=mapping,
            snapshot_hash=snapshot.sha256,
            vintage_date=snapshot.vintage_date,
            ingestion_run_id=snapshot.ingestion_run_id,
        )

    def is_forecast_for(self, period: Period) -> bool:
        policy = self.mapping.forecast_policy
        if policy is ForecastPolicy.NONE:
            return False
        if policy is ForecastPolicy.WEO_PROJECTION:
            return period.period_end > self.vintage_date
        raise AdapterError(f"Unsupported forecast policy: {policy!r}")

    def create(
        self,
        period: Period,
        value: Any,
        *,
        missingness: Missingness | str = Missingness.OBSERVED,
        source_quality: str | None = None,
        is_forecast: bool | None = None,
        source_column_name: str | None = None,
        base_year: int | None = None,
    ) -> NormalizedObservation:
        code = Missingness.parse(missingness)
        numeric: float | None
        if code is Missingness.OBSERVED:
            if value is None:
                code = Missingness.MISSING_SOURCE
                numeric = None
            elif isinstance(value, bool) or not isinstance(value, (int, float)):
                raise AdapterError(
                    f"ObservationFactory.create expects a numeric value, got {type(value).__name__}"
                )
            else:
                candidate = float(value)
                if math.isnan(candidate):
                    code = Missingness.MISSING_SOURCE
                    numeric = None
                elif not math.isfinite(candidate):
                    code = Missingness.INVALID_SOURCE_VALUE
                    numeric = None
                else:
                    numeric = self.mapping.transform.apply(candidate)
        else:
            numeric = None

        forecast = (
            self.is_forecast_for(period) if is_forecast is None else bool(is_forecast)
        )
        obs_id = observation_id(
            indicator_code=self.indicator.indicator_code,
            period=period,
            source_id=self.mapping.source_id,
            is_forecast=forecast,
            vintage_date=self.vintage_date,
            snapshot_hash=self.snapshot_hash,
            source_series_code=self.mapping.source_series_code,
        )
        return NormalizedObservation(
            observation_id=obs_id,
            indicator_code=self.indicator.indicator_code,
            period=period,
            source_id=self.mapping.source_id,
            source_series_code=self.mapping.source_series_code,
            source_unit=self.mapping.source_unit,
            value=numeric,
            unit=self.indicator.unit,
            is_forecast=forecast,
            vintage_date=self.vintage_date,
            snapshot_hash=self.snapshot_hash,
            ingestion_run_id=self.ingestion_run_id,
            missingness_code=code.value,
            source_quality=source_quality,
            source_column_name=source_column_name,
            base_year=base_year if base_year is not None else self.mapping.base_year,
        )


def emit_observation(
    observations: list[NormalizedObservation],
    observation: NormalizedObservation,
    *,
    emit_missing: bool,
) -> None:
    """Append an observation unless it is missing and ``emit_missing`` is false."""
    if observation.value is not None or emit_missing:
        observations.append(observation)


def normalize_standard_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    indicator: IndicatorConfig,
    mapping: SourceMapping,
    snapshot: RawSnapshot,
    numeric_kwargs: Mapping[str, Any] | None = None,
    emit_missing: bool | None = None,
    logger: Any | None = None,
) -> list[NormalizedObservation]:
    """Shared normalization for ``{series_code, period_label, raw_value}`` rows.

    Rows whose period cannot be parsed are skipped with a warning: an
    observation cannot exist without an explicit canonical period identity.
    Rows with unparseable values are still emitted as ``INVALID_SOURCE_VALUE``
    when the mapping requests missing-row emission.
    """
    factory = ObservationFactory.from_snapshot(indicator, mapping, snapshot)
    emit = mapping.emit_missing if emit_missing is None else emit_missing
    options = dict(numeric_kwargs or {})
    observations: list[NormalizedObservation] = []
    for row in rows:
        series = row.get("series_code")
        if series is not None and str(series).strip() != mapping.source_series_code:
            continue
        label = row.get("period_label")
        try:
            period = parse_source_period(label, mapping)
        except PeriodError as exc:
            if logger is not None:
                logger.warning(
                    "skip row with unparseable period source=%s indicator=%s series=%s "
                    "label=%r error=%s",
                    mapping.source_id,
                    indicator.indicator_code,
                    mapping.source_series_code,
                    label,
                    exc,
                )
            continue
        value, missingness = parse_numeric(row.get("raw_value"), **options)
        status = row.get("obs_status")
        source_quality = str(status).strip() if status not in (None, "") else None
        raw_column = row.get("source_column_name")
        source_column_name = (
            str(raw_column).strip()
            if raw_column is not None and str(raw_column).strip()
            else None
        )
        row_base_year = row.get("base_year")
        observation = factory.create(
            period,
            value,
            missingness=missingness,
            source_quality=source_quality or None,
            source_column_name=source_column_name,
            base_year=row_base_year if isinstance(row_base_year, int) else None,
        )
        emit_observation(observations, observation, emit_missing=emit)
    return observations


# ---------------------------------------------------------------------------
# Adapter base class
# ---------------------------------------------------------------------------


class SourceAdapter(ABC):
    """Abstract adapter contract (spec §2.7).

    Subclasses implement ``discover``, ``fetch``, ``parse`` and ``normalize``.
    ``snapshot`` is provided here so every source writes Bronze snapshots the
    same immutable, content-addressed way.
    """

    adapter_name: ClassVar[str] = "base"

    def __init__(
        self,
        source: SourceConfig,
        *,
        http: HttpClient | None = None,
        paths: Paths | None = None,
        snapshot_store: SnapshotStore | None = None,
        logger: Any | None = None,
    ) -> None:
        if not source.source_id:
            raise AdapterError("SourceConfig.source_id is required to build an adapter")
        self.source = source
        self.source_id = source.source_id
        self._paths = paths or get_paths()
        self._logger = logger or get_logger(f"adapters.{self.source_id}")
        self._owns_http = False
        if http is None and source.adapter != "file_drop":
            app_http = load_app_config().http
            settings = replace(
                app_http,
                rate_limit_per_second=(
                    source.rate_limit_per_second
                    if source.rate_limit_per_second is not None
                    else app_http.rate_limit_per_second
                ),
                max_retries=max(1, source.retry_attempts),
                backoff_seconds=source.retry_backoff_seconds,
            )
            http = HttpClient(settings)
            self._owns_http = True
        self._http = http
        self._store = snapshot_store or SnapshotStore(
            snapshots_dir=self._paths.bronze_snapshots,
            metadata_dir=self._paths.metadata_source_registry,
        )
        self._fetch_meta: dict[str, dict[str, Any]] = {}

    # -- lifecycle --------------------------------------------------------

    def close(self) -> None:
        if self._http is not None and self._owns_http:
            self._http.close()
            self._owns_http = False

    def __enter__(self) -> SourceAdapter:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # -- contract ---------------------------------------------------------

    @abstractmethod
    def discover(
        self,
        mappings: Sequence[tuple[IndicatorConfig, SourceMapping]],
        context: IngestContext,
    ) -> list[Resource]:
        """Return the resources to ingest for this run."""

    @abstractmethod
    def fetch(self, resource: Resource) -> bytes:
        """Fetch the raw payload bytes for ``resource``."""

    def snapshot_extension(self, resource: Resource) -> str:
        """File extension used for the snapshot artifact (default ``.json``)."""
        return ".json"

    def _record_fetch(
        self,
        resource: Resource,
        *,
        content_type: str | None = None,
        source_url: str | None = None,
        source_file: str | None = None,
        retrieved_at: datetime | None = None,
    ) -> None:
        self._fetch_meta[resource.resource_id] = {
            "content_type": content_type,
            "source_url": source_url,
            "source_file": source_file,
            "retrieved_at": retrieved_at,
        }

    def snapshot(
        self,
        resource: Resource,
        payload: bytes,
        context: IngestContext,
        *,
        content_type: str | None = None,
        source_url: str | None = None,
        source_file: str | None = None,
        retrieved_at: datetime | None = None,
    ) -> RawSnapshot:
        """Persist ``payload`` as an immutable snapshot and return its metadata."""
        meta = self._fetch_meta.get(resource.resource_id, {})
        resolved_url = source_url or meta.get("source_url") or resource.url
        resolved_file = source_file or meta.get("source_file")
        resolved_type = content_type or meta.get("content_type")
        resolved_retrieved = retrieved_at or meta.get("retrieved_at") or utc_now()
        series_code = resource.mapping.source_series_code if resource.mapping else None
        return self._store.persist(
            source_id=self.source_id,
            content=payload,
            extension=self.snapshot_extension(resource),
            retrieved_at=resolved_retrieved,
            vintage_date=context.vintage_date,
            ingestion_run_id=context.ingestion_run_id,
            resource_id=resource.resource_id,
            indicator_code=resource.indicator_code,
            series_code=series_code,
            source_url=resolved_url,
            source_file=resolved_file,
            content_type=resolved_type,
            license_url=self.source.license_url,
            file_spec=resource.file_spec,
        )

    @abstractmethod
    def parse(self, snapshot: RawSnapshot) -> list[Mapping[str, Any]]:
        """Parse a snapshot into source-shaped rows."""

    @abstractmethod
    def normalize(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        indicator: IndicatorConfig,
        mapping: SourceMapping,
        snapshot: RawSnapshot,
    ) -> list[NormalizedObservation]:
        """Normalize parsed rows into canonical observation candidates."""
