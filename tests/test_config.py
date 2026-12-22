"""Tests for configuration, paths, and environment handling."""

from __future__ import annotations

import os
from datetime import date
from itertools import pairwise

import pytest

from egypt_macro.config import (
    FX_REGIME_LABELS,
    ConfigError,
    FreshnessBand,
    FreshnessSettings,
    FxRegime,
    RevisionThresholds,
    find_project_root,
    get_env,
    get_paths,
    load_app_config,
    load_env_file,
    load_yaml,
    redact_secret,
)
from egypt_macro.periods import Frequency


def test_project_root_and_paths_exist() -> None:
    root = find_project_root()
    assert (root / "pyproject.toml").is_file()
    assert (root / "src" / "egypt_macro").is_dir()

    paths = get_paths()
    assert paths.root == root
    for directory in (
        paths.config,
        paths.sql,
        paths.incoming,
        paths.bronze_snapshots,
        paths.bronze_observations_raw,
        paths.silver_observations,
        paths.gold_macro_series,
        paths.gold_kpi_macro,
        paths.gold_coverage,
        paths.gold_revisions,
        paths.gold_rebase_events,
        paths.gold_source_conflicts,
        paths.gold_fx_regimes,
        paths.gold_mped_series,
        paths.warehouse_staging,
        paths.warehouse_published,
        paths.metadata_ingestion_runs,
        paths.metadata_source_registry,
        paths.metadata_dq_results,
        paths.dashboard,
        paths.tests,
    ):
        assert directory.is_dir(), f"expected directory to exist: {directory}"
    assert paths.manifest == root / "warehouse" / "current.json"


def test_find_project_root_respects_env_override(tmp_path, monkeypatch) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    monkeypatch.setenv("EGYPT_MACRO_ROOT", str(tmp_path))
    assert find_project_root() == tmp_path.resolve()

    monkeypatch.setenv("EGYPT_MACRO_ROOT", str(tmp_path / "missing"))
    with pytest.raises(ConfigError):
        find_project_root()


def test_load_app_config_defaults() -> None:
    config = load_app_config()
    assert config.platform.country_code == "EGY"
    assert config.platform.default_start_year == 2000
    assert config.platform.archival_start_year == 1960
    assert config.platform.fiscal_year_start_month == 7
    assert config.platform.timezone == "UTC"
    assert "egypt-macro-platform" in config.http.user_agent
    assert config.http.timeout_seconds > 0
    assert config.http.max_retries >= 1
    assert config.http.rate_limit_per_second > 0
    assert config.publishing.schema_version == 1
    assert config.publishing.keep_published_versions >= 1


def test_load_app_config_rejects_inconsistent_values(tmp_path) -> None:
    bad_fy = tmp_path / "bad_fy.yaml"
    bad_fy.write_text("platform:\n  fiscal_year_start_month: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="fiscal_year_start_month"):
        load_app_config(bad_fy)

    bad_years = tmp_path / "bad_years.yaml"
    bad_years.write_text(
        "platform:\n  default_start_year: 1960\n  archival_start_year: 1960\n", encoding="utf-8"
    )
    with pytest.raises(ConfigError):
        load_app_config(bad_years)

    bad_http = tmp_path / "bad_http.yaml"
    bad_http.write_text(
        "http:\n  user_agent: x\n  backoff_seconds: 10\n  backoff_max_seconds: 5\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_app_config(bad_http)

    with pytest.raises(ConfigError):
        load_app_config(tmp_path / "missing.yaml")


def test_load_yaml_errors(tmp_path) -> None:
    with pytest.raises(ConfigError):
        load_yaml(tmp_path / "nope.yaml")

    broken = tmp_path / "broken.yaml"
    broken.write_text("a: [1, 2\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_yaml(broken)

    empty = tmp_path / "empty.yaml"
    empty.write_text("", encoding="utf-8")
    assert load_yaml(empty) == {}


def test_load_env_file_parses_without_overriding(tmp_path, monkeypatch) -> None:
    fresh_environ = {"ALREADY_SET": "original"}
    monkeypatch.setattr(os, "environ", fresh_environ)
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# comment",
                "FRED_API_KEY=abc123",
                "export QUOTED='hello world'",
                'DOUBLE="quoted value"',
                "ALREADY_SET=should_not_win",
                "WITH_COMMENT=value # trailing comment",
                "",
            ]
        ),
        encoding="utf-8",
    )

    loaded = load_env_file(env_file)
    assert loaded["FRED_API_KEY"] == "abc123"
    assert loaded["QUOTED"] == "hello world"
    assert loaded["DOUBLE"] == "quoted value"
    assert loaded["WITH_COMMENT"] == "value"
    assert os.environ["ALREADY_SET"] == "original"

    override_loaded = load_env_file(env_file, override=True)
    assert override_loaded["ALREADY_SET"] == "should_not_win"
    assert os.environ["ALREADY_SET"] == "should_not_win"


def test_load_env_file_missing_is_empty_and_malformed_raises(tmp_path) -> None:
    assert load_env_file(tmp_path / "missing.env") == {}

    malformed = tmp_path / "bad.env"
    malformed.write_text("NOT_A_PAIR\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_env_file(malformed)


def test_get_env_and_redact_secret(monkeypatch) -> None:
    monkeypatch.setenv("EGYPT_MACRO_TEST_VAR", "value")
    assert get_env("EGYPT_MACRO_TEST_VAR") == "value"
    assert get_env("EGYPT_MACRO_MISSING_VAR", "fallback") == "fallback"
    with pytest.raises(ConfigError):
        get_env("EGYPT_MACRO_MISSING_VAR", required=True)

    assert redact_secret(None) == ""
    assert redact_secret("") == ""
    assert redact_secret("super-secret") == "***"
    assert "super-secret" not in redact_secret("super-secret")


# ---------------------------------------------------------------------------
# Phase 4 configuration: freshness, revision thresholds, FX regimes
# ---------------------------------------------------------------------------


def test_load_app_config_phase4_defaults() -> None:
    config = load_app_config()

    assert config.freshness.monthly == FreshnessBand(45, 90)
    assert config.freshness.quarterly == FreshnessBand(120, 210)
    assert config.freshness.annual == FreshnessBand(450, 700)
    assert config.revision_thresholds == RevisionThresholds(0.01, 0.05, 0.10)

    regimes = config.fx_regimes
    assert len(regimes) == 15
    assert all(regime.label in FX_REGIME_LABELS for regime in regimes)
    assert regimes == tuple(sorted(regimes, key=lambda r: (r.start_date, r.regime_id)))
    assert regimes[0].regime_id == "EG_FX_1960_1971"
    assert regimes[0].start_date == date(1960, 1, 1)
    assert regimes[0].label == "FIXED_OR_PEGGED"
    assert regimes[-1].regime_id == "EG_FX_2024_PRESENT"
    assert regimes[-1].start_date == date(2024, 3, 7)
    assert regimes[-1].end_date is None
    assert regimes[-1].label == "FLOAT"
    for previous, current in pairwise(regimes):
        assert previous.end_date is not None
        assert current.start_date > previous.end_date, (
            f"{previous.regime_id} overlaps {current.regime_id}"
        )
    assert all(regime.description for regime in regimes)


def test_freshness_settings_and_band_validation() -> None:
    settings = FreshnessSettings()
    assert settings.for_frequency(Frequency.MONTHLY) == FreshnessBand(45, 90)
    assert settings.for_frequency("quarterly") == FreshnessBand(120, 210)
    assert settings.for_frequency(Frequency.ANNUAL.value) == FreshnessBand(450, 700)
    assert settings.for_frequency("WEEKLY") is None
    assert settings.for_frequency(None) is None

    # Boundary equality is allowed; negative days and inverted bands are not.
    assert FreshnessBand(0, 0) == FreshnessBand(0, 0)
    assert FreshnessBand(45, 45).green_max_days == 45
    with pytest.raises(ConfigError, match=">= 0"):
        FreshnessBand(-1, 10)
    with pytest.raises(ConfigError, match=">= 0"):
        FreshnessBand(10, -1)
    with pytest.raises(ConfigError, match="green_max_days must be <= yellow_max_days"):
        FreshnessBand(91, 90)


def test_revision_thresholds_validation() -> None:
    thresholds = RevisionThresholds()
    assert (thresholds.minor_relative, thresholds.material_relative, thresholds.major_relative) == (
        0.01,
        0.05,
        0.10,
    )
    assert RevisionThresholds(0.0, 0.0, 0.0).major_relative == 0.0
    assert RevisionThresholds(0.02, 0.02, 0.02).material_relative == 0.02

    with pytest.raises(ConfigError, match=">= 0"):
        RevisionThresholds(-0.01, 0.05, 0.10)
    with pytest.raises(ConfigError, match="ordered"):
        RevisionThresholds(0.10, 0.05, 0.20)
    with pytest.raises(ConfigError, match="ordered"):
        RevisionThresholds(0.01, 0.20, 0.10)
    with pytest.raises(ConfigError, match="must be numbers"):
        RevisionThresholds(True, 0.05, 0.10)  # type: ignore[arg-type]
    with pytest.raises(ConfigError, match="must be numbers"):
        RevisionThresholds("0.01", 0.05, 0.10)  # type: ignore[arg-type]


def test_fx_regime_value_object_validation() -> None:
    regime = FxRegime(
        regime_id="R1",
        start_date=date(2024, 1, 1),
        end_date=None,
        label="FLOAT",
        description="Open-ended float",
    )
    assert regime.end_date is None
    assert regime.label in FX_REGIME_LABELS
    single_day = FxRegime("R2", date(2024, 1, 1), date(2024, 1, 1), "UNKNOWN")
    assert single_day.end_date == single_day.start_date

    with pytest.raises(ConfigError, match="invalid label"):
        FxRegime("R3", date(2024, 1, 1), None, "BOGUS")
    with pytest.raises(ConfigError, match="precedes"):
        FxRegime("R4", date(2024, 2, 1), date(2024, 1, 31), "FLOAT")


def test_load_app_config_parses_partial_phase4_yaml(tmp_path) -> None:
    partial = tmp_path / "partial.yaml"
    partial.write_text(
        "\n".join(
            [
                "freshness:",
                "  monthly:",
                "    green_max_days: 10",
                "    yellow_max_days: 20",
                "revision_thresholds:",
                "  minor_relative: 0.005",
                "  material_relative: 0.02",
                "  major_relative: 0.2",
                "fx_regimes:",
                "  - regime_id: B",
                "    start_date: 2001-01-01",
                "    end_date: null",
                "    label: MANAGED_FLOAT",
                "  - regime_id: A",
                "    start_date: 2000-01-01",
                "    end_date: 2000-12-31",
                "    label: FIXED_OR_PEGGED",
                "    description: test",
                "",
            ]
        ),
        encoding="utf-8",
    )
    config = load_app_config(partial)
    # Unspecified frequencies keep their defaults.
    assert config.freshness.monthly == FreshnessBand(10, 20)
    assert config.freshness.quarterly == FreshnessBand(120, 210)
    assert config.freshness.annual == FreshnessBand(450, 700)
    assert config.revision_thresholds == RevisionThresholds(0.005, 0.02, 0.2)
    # Regimes are sorted by start date regardless of YAML order.
    assert [regime.regime_id for regime in config.fx_regimes] == ["A", "B"]
    assert config.fx_regimes[0].end_date == date(2000, 12, 31)
    assert config.fx_regimes[1].end_date is None
    assert config.fx_regimes[1].description is None


def test_load_app_config_rejects_invalid_freshness_and_revision_yaml(tmp_path) -> None:
    inverted_freshness = tmp_path / "bad_freshness.yaml"
    inverted_freshness.write_text(
        "freshness:\n  monthly:\n    green_max_days: 100\n    yellow_max_days: 50\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="green_max_days must be <= yellow_max_days"):
        load_app_config(inverted_freshness)

    negative_freshness = tmp_path / "negative_freshness.yaml"
    negative_freshness.write_text(
        "freshness:\n  quarterly:\n    green_max_days: -1\n", encoding="utf-8"
    )
    with pytest.raises(ConfigError, match=">= 0"):
        load_app_config(negative_freshness)

    bad_freshness_type = tmp_path / "bad_freshness_type.yaml"
    bad_freshness_type.write_text("freshness: []\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="freshness must be a mapping"):
        load_app_config(bad_freshness_type)

    unordered_revisions = tmp_path / "bad_revisions.yaml"
    unordered_revisions.write_text(
        "revision_thresholds:\n  minor_relative: 0.10\n  material_relative: 0.05\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="ordered"):
        load_app_config(unordered_revisions)

    negative_revisions = tmp_path / "negative_revisions.yaml"
    negative_revisions.write_text(
        "revision_thresholds:\n  major_relative: -0.1\n", encoding="utf-8"
    )
    with pytest.raises(ConfigError, match=">= 0"):
        load_app_config(negative_revisions)


def test_load_app_config_rejects_invalid_fx_regimes(tmp_path) -> None:
    def load(body: str):
        path = tmp_path / "fx.yaml"
        path.write_text(body, encoding="utf-8")
        return load_app_config(path)

    with pytest.raises(ConfigError, match="must be a list"):
        load("fx_regimes: not-a-list\n")
    with pytest.raises(ConfigError, match="must be a mapping"):
        load("fx_regimes:\n  - just-a-string\n")
    with pytest.raises(ConfigError, match="invalid label"):
        load(
            "fx_regimes:\n"
            "  - regime_id: A\n"
            "    start_date: 2000-01-01\n"
            "    label: BOGUS\n"
        )
    with pytest.raises(ConfigError, match="must be a non-empty string"):
        load(
            "fx_regimes:\n"
            "  - regime_id: A\n"
            "    start_date: 2000-01-01\n"
        )
    with pytest.raises(ConfigError, match="ISO date"):
        load(
            "fx_regimes:\n"
            "  - regime_id: A\n"
            "    start_date: 01/01/2000\n"
            "    label: FLOAT\n"
        )
    with pytest.raises(ConfigError, match="precedes"):
        load(
            "fx_regimes:\n"
            "  - regime_id: A\n"
            "    start_date: 2000-02-01\n"
            "    end_date: 2000-01-01\n"
            "    label: FLOAT\n"
        )
    with pytest.raises(ConfigError, match="duplicate regime_id"):
        load(
            "fx_regimes:\n"
            "  - regime_id: A\n"
            "    start_date: 2000-01-01\n"
            "    end_date: 2000-12-31\n"
            "    label: FLOAT\n"
            "  - regime_id: A\n"
            "    start_date: 2001-01-01\n"
            "    label: FLOAT\n"
        )
    with pytest.raises(ConfigError, match="overlap"):
        load(
            "fx_regimes:\n"
            "  - regime_id: A\n"
            "    start_date: 2000-01-01\n"
            "    end_date: 2000-12-31\n"
            "    label: FLOAT\n"
            "  - regime_id: B\n"
            "    start_date: 2000-12-31\n"
            "    label: FLOAT\n"
        )
    with pytest.raises(ConfigError, match="has no end_date but is followed"):
        load(
            "fx_regimes:\n"
            "  - regime_id: A\n"
            "    start_date: 2000-01-01\n"
            "    label: FLOAT\n"
            "  - regime_id: B\n"
            "    start_date: 2001-01-01\n"
            "    label: FLOAT\n"
        )
    # A blank end_date string is treated as open-ended.
    parsed = load(
        "fx_regimes:\n"
        "  - regime_id: A\n"
        "    start_date: 2000-01-01\n"
        "    end_date: ''\n"
        "    label: FLOAT\n"
    )
    assert parsed.fx_regimes[0].end_date is None
