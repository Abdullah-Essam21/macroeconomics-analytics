"""Project paths, environment loading, and typed application configuration.

Path discovery walks upward from this module looking for ``pyproject.toml`` so
the package works from any current working directory (CLI, tests, Streamlit).
``EGYPT_MACRO_ROOT`` overrides detection when needed.

Secrets are read from the environment (optionally seeded from a local ``.env``
that is never committed).  Nothing in this module writes secrets or logs them.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from egypt_macro.periods import FISCAL_YEAR_START_MONTH

__all__ = [
    "AppConfig",
    "ConfigError",
    "DerivedSettings",
    "HttpSettings",
    "Paths",
    "PlatformSettings",
    "PublishingSettings",
    "RealInterestRateSettings",
    "get_env",
    "get_paths",
    "load_app_config",
    "load_env_file",
    "load_yaml",
    "redact_secret",
]


class ConfigError(RuntimeError):
    """Raised when configuration is missing, malformed, or inconsistent."""


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


def find_project_root(start: str | Path | None = None) -> Path:
    """Locate the repository root (the directory containing ``pyproject.toml``)."""
    override = os.environ.get("EGYPT_MACRO_ROOT")
    if override:
        candidate = Path(override).expanduser().resolve()
        if not (candidate / "pyproject.toml").is_file():
            raise ConfigError(
                f"EGYPT_MACRO_ROOT={override!r} does not contain pyproject.toml"
            )
        return candidate

    if start is not None:
        anchors = [Path(start).expanduser().resolve()]
    else:
        anchors = [Path(__file__).resolve().parent, Path.cwd().resolve()]

    for anchor in anchors:
        for candidate in (anchor, *anchor.parents):
            if (candidate / "pyproject.toml").is_file():
                return candidate
    raise ConfigError(
        "Could not locate pyproject.toml; set EGYPT_MACRO_ROOT or run from inside the repository"
    )


@dataclass(frozen=True)
class Paths:
    """Every well-known platform directory, derived from a single root."""

    root: Path

    @property
    def config(self) -> Path:
        return self.root / "config"

    @property
    def app_config(self) -> Path:
        return self.config / "app.yaml"

    @property
    def sources_config(self) -> Path:
        return self.config / "sources.yaml"

    @property
    def indicators_config(self) -> Path:
        return self.config / "indicators"

    @property
    def sql(self) -> Path:
        return self.root / "sql"

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def incoming(self) -> Path:
        return self.data / "incoming"

    @property
    def bronze(self) -> Path:
        return self.data / "bronze"

    @property
    def bronze_snapshots(self) -> Path:
        return self.bronze / "snapshots"

    @property
    def bronze_observations_raw(self) -> Path:
        return self.bronze / "observations_raw"

    @property
    def bronze_snapshot_registry(self) -> Path:
        return self.bronze / "snapshot_registry"

    @property
    def silver(self) -> Path:
        return self.data / "silver"

    @property
    def silver_observations(self) -> Path:
        return self.silver / "indicator_observations"

    @property
    def gold(self) -> Path:
        return self.data / "gold"

    @property
    def gold_macro_series(self) -> Path:
        return self.gold / "macro_series"

    @property
    def gold_kpi_macro(self) -> Path:
        return self.gold / "kpi_macro"

    @property
    def gold_coverage(self) -> Path:
        return self.gold / "coverage"

    @property
    def gold_revisions(self) -> Path:
        return self.gold / "revisions"

    @property
    def gold_relationship_correlations(self) -> Path:
        return self.gold / "relationships" / "correlations"

    @property
    def gold_relationship_rolling(self) -> Path:
        return self.gold / "relationships" / "rolling"

    @property
    def warehouse(self) -> Path:
        return self.root / "warehouse"

    @property
    def warehouse_staging(self) -> Path:
        return self.warehouse / "staging"

    @property
    def warehouse_published(self) -> Path:
        return self.warehouse / "published"

    @property
    def manifest(self) -> Path:
        return self.warehouse / "current.json"

    @property
    def metadata(self) -> Path:
        return self.root / "metadata"

    @property
    def metadata_ingestion_runs(self) -> Path:
        return self.metadata / "ingestion_runs"

    @property
    def metadata_source_registry(self) -> Path:
        return self.metadata / "source_registry"

    @property
    def metadata_dq_results(self) -> Path:
        return self.metadata / "dq_results"

    @property
    def dashboard(self) -> Path:
        return self.root / "dashboard"

    @property
    def tests(self) -> Path:
        return self.root / "tests"

    @property
    def dotenv(self) -> Path:
        return self.root / ".env"


@lru_cache(maxsize=1)
def get_paths() -> Paths:
    """Return cached paths rooted at the detected project root."""
    return Paths(root=find_project_root())


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------


def load_env_file(path: str | Path | None = None, *, override: bool = False) -> dict[str, str]:
    """Load ``KEY=VALUE`` pairs from a ``.env`` file into ``os.environ``.

    Minimal, dependency-free parser: blank lines and ``#`` comments are
    ignored, optional ``export `` prefixes and matching single/double quotes are
    stripped, and existing environment variables win unless ``override`` is set.
    Missing files are not an error (the file is optional).
    """
    env_path = Path(path) if path is not None else get_paths().dotenv
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded

    for line_number, raw_line in enumerate(
        env_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        if "=" not in line:
            raise ConfigError(f"{env_path}:{line_number}: expected KEY=VALUE")
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            raise ConfigError(f"{env_path}:{line_number}: empty variable name")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        loaded[key] = value
        if override or key not in os.environ:
            os.environ[key] = value
    return loaded


def get_env(name: str, default: str | None = None, *, required: bool = False) -> str | None:
    """Read an environment variable, optionally requiring it to be non-empty."""
    value = os.environ.get(name)
    if value is None or value.strip() == "":
        if required:
            raise ConfigError(f"Required environment variable {name!r} is not set")
        return default
    return value


def redact_secret(value: str | None, *, placeholder: str = "***") -> str:
    """Render a secret for logs: ``""`` when unset, otherwise the placeholder."""
    if value is None or value == "":
        return ""
    return placeholder


# ---------------------------------------------------------------------------
# YAML
# ---------------------------------------------------------------------------


def load_yaml(path: str | Path) -> Any:
    """Load a YAML file safely, wrapping parse errors with the file path."""
    source = Path(path)
    if not source.is_file():
        raise ConfigError(f"Configuration file not found: {source}")
    try:
        data = yaml.safe_load(source.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in {source}: {exc}") from exc
    return {} if data is None else data


# ---------------------------------------------------------------------------
# Typed application configuration
# ---------------------------------------------------------------------------


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{name} must be a mapping")
    return value


def _get_number(
    mapping: Mapping[str, Any],
    key: str,
    *,
    kind: type[int] | type[float],
    default: Any = None,
    minimum: float | None = None,
    exclusive_minimum: bool = False,
    section: str,
) -> Any:
    if key not in mapping:
        if default is None:
            raise ConfigError(f"{section}.{key} is required")
        value = default
    else:
        value = mapping[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"{section}.{key} must be a number, got {value!r}")
    if kind is int and not float(value).is_integer():
        raise ConfigError(f"{section}.{key} must be an integer, got {value!r}")
    number: int | float = int(value) if kind is int else float(value)
    if minimum is not None:
        if exclusive_minimum and not number > minimum:
            raise ConfigError(f"{section}.{key} must be > {minimum}, got {number!r}")
        if not exclusive_minimum and not number >= minimum:
            raise ConfigError(f"{section}.{key} must be >= {minimum}, got {number!r}")
    return number


def _get_str(mapping: Mapping[str, Any], key: str, *, default: str | None, section: str) -> str:
    value = mapping.get(key, default)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{section}.{key} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class PlatformSettings:
    name: str
    country_code: str
    currency: str
    default_start_year: int
    archival_start_year: int
    fiscal_year_start_month: int
    timezone: str


@dataclass(frozen=True)
class HttpSettings:
    user_agent: str
    timeout_seconds: float = 30.0
    max_retries: int = 5
    backoff_seconds: float = 1.0
    backoff_max_seconds: float = 30.0
    rate_limit_per_second: float = 1.0


@dataclass(frozen=True)
class PublishingSettings:
    schema_version: int = 1
    keep_published_versions: int = 5


@dataclass(frozen=True)
class RealInterestRateSettings:
    """Explicit wiring for the primary real-rate derivation (spec §3.12)."""

    nominal_indicator: str = "NOMINAL_INTEREST_RATE"
    inflation_indicator: str = "CPI_INFLATION"


@dataclass(frozen=True)
class DerivedSettings:
    real_interest_rate: RealInterestRateSettings = RealInterestRateSettings()


@dataclass(frozen=True)
class AppConfig:
    platform: PlatformSettings
    http: HttpSettings
    publishing: PublishingSettings
    derived: DerivedSettings = DerivedSettings()


def load_app_config(path: str | Path | None = None) -> AppConfig:
    """Load and validate ``config/app.yaml`` into typed settings."""
    source = Path(path) if path is not None else get_paths().app_config
    raw = _require_mapping(load_yaml(source), str(source))

    platform_raw = _require_mapping(raw.get("platform", {}), "platform")
    platform = PlatformSettings(
        name=_get_str(platform_raw, "name", default="Egypt Macroeconomics Data Platform", section="platform"),
        country_code=_get_str(platform_raw, "country_code", default="EGY", section="platform"),
        currency=_get_str(platform_raw, "currency", default="EGP", section="platform"),
        default_start_year=_get_number(
            platform_raw, "default_start_year", kind=int, default=2000, minimum=1900, section="platform"
        ),
        archival_start_year=_get_number(
            platform_raw, "archival_start_year", kind=int, default=1960, minimum=1900, section="platform"
        ),
        fiscal_year_start_month=_get_number(
            platform_raw,
            "fiscal_year_start_month",
            kind=int,
            default=FISCAL_YEAR_START_MONTH,
            minimum=1,
            section="platform",
        ),
        timezone=_get_str(platform_raw, "timezone", default="UTC", section="platform"),
    )
    if platform.fiscal_year_start_month != FISCAL_YEAR_START_MONTH:
        raise ConfigError(
            "platform.fiscal_year_start_month must be "
            f"{FISCAL_YEAR_START_MONTH} (Egypt FY runs 1 July - 30 June; period math is fixed to it)"
        )
    if platform.archival_start_year >= platform.default_start_year:
        raise ConfigError("platform.archival_start_year must be earlier than default_start_year")
    if platform.timezone != "UTC":
        raise ConfigError("platform.timezone must be UTC (all timestamps are stored in UTC)")

    http_raw = _require_mapping(raw.get("http", {}), "http")
    http = HttpSettings(
        user_agent=_get_str(
            http_raw, "user_agent", default="egypt-macro-platform/0.1", section="http"
        ),
        timeout_seconds=_get_number(
            http_raw,
            "timeout_seconds",
            kind=float,
            default=30.0,
            minimum=0.0,
            exclusive_minimum=True,
            section="http",
        ),
        max_retries=_get_number(
            http_raw, "max_retries", kind=int, default=5, minimum=1, section="http"
        ),
        backoff_seconds=_get_number(
            http_raw, "backoff_seconds", kind=float, default=1.0, minimum=0.0, section="http"
        ),
        backoff_max_seconds=_get_number(
            http_raw, "backoff_max_seconds", kind=float, default=30.0, minimum=0.0, section="http"
        ),
        rate_limit_per_second=_get_number(
            http_raw,
            "rate_limit_per_second",
            kind=float,
            default=1.0,
            minimum=0.0,
            exclusive_minimum=True,
            section="http",
        ),
    )
    if http.backoff_max_seconds < http.backoff_seconds:
        raise ConfigError("http.backoff_max_seconds must be >= http.backoff_seconds")

    publishing_raw = _require_mapping(raw.get("publishing", {}), "publishing")
    publishing = PublishingSettings(
        schema_version=_get_number(
            publishing_raw, "schema_version", kind=int, default=1, minimum=1, section="publishing"
        ),
        keep_published_versions=_get_number(
            publishing_raw,
            "keep_published_versions",
            kind=int,
            default=5,
            minimum=1,
            section="publishing",
        ),
    )

    derived_raw = _require_mapping(raw.get("derived", {}), "derived")
    real_rate_raw = _require_mapping(
        derived_raw.get("real_interest_rate", {}), "derived.real_interest_rate"
    )
    real_rate = RealInterestRateSettings(
        nominal_indicator=_get_str(
            real_rate_raw,
            "nominal_indicator",
            default="NOMINAL_INTEREST_RATE",
            section="derived.real_interest_rate",
        ),
        inflation_indicator=_get_str(
            real_rate_raw,
            "inflation_indicator",
            default="CPI_INFLATION",
            section="derived.real_interest_rate",
        ),
    )
    if real_rate.nominal_indicator == real_rate.inflation_indicator:
        raise ConfigError(
            "derived.real_interest_rate nominal and inflation indicators must differ"
        )
    formula = real_rate_raw.get("formula", "nominal_minus_inflation")
    if formula != "nominal_minus_inflation":
        raise ConfigError(
            "derived.real_interest_rate.formula must be 'nominal_minus_inflation' "
            "(primary definition: nominal interest rate - inflation)"
        )

    return AppConfig(
        platform=platform,
        http=http,
        publishing=publishing,
        derived=DerivedSettings(real_interest_rate=real_rate),
    )
