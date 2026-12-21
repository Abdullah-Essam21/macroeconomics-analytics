"""Tests for configuration, paths, and environment handling."""

from __future__ import annotations

import os

import pytest

from egypt_macro.config import (
    ConfigError,
    find_project_root,
    get_env,
    get_paths,
    load_app_config,
    load_env_file,
    load_yaml,
    redact_secret,
)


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
