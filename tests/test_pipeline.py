"""End-to-end tests for ingest / transform / validate / publish (Phase 3)."""

from __future__ import annotations

import shutil
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest
import yaml

from egypt_macro.catalog import IndicatorCatalog, SourceCatalog
from egypt_macro.config import AppConfig, Paths, load_app_config
from egypt_macro.io import (
    dataset_files,
    read_json,
    read_parquet_dataset,
    write_parquet_dataset,
)
from egypt_macro.pipeline import (
    PublishError,
    ingest,
    publish,
    read_manifest,
    transform,
    validate,
)
from egypt_macro.pipeline.transform import GOLD_KPI_COLUMNS

REPO_ROOT = Path(__file__).resolve().parents[1]

VINTAGE_1 = date(2026, 6, 1)
VINTAGE_2 = date(2026, 7, 1)


# ---------------------------------------------------------------------------
# Fixture helpers
# ---------------------------------------------------------------------------


def _make_env(
    tmp_path: Path,
    *,
    enable_files: bool = True,
    enable_fred: bool = False,
    app_overrides: dict[str, Any] | None = None,
) -> tuple[Paths, SourceCatalog, IndicatorCatalog, AppConfig]:
    shutil.copytree(REPO_ROOT / "config", tmp_path / "config")
    shutil.copytree(REPO_ROOT / "sql", tmp_path / "sql")

    sources_path = tmp_path / "config" / "sources.yaml"
    data = yaml.safe_load(sources_path.read_text(encoding="utf-8"))
    for source_id in ("world_bank_wdi", "imf_weo", "imf_ifs", "mped"):
        data["sources"][source_id]["enabled"] = False
    data["sources"]["fred"]["enabled"] = enable_fred

    if enable_files:
        wanted = {
            "cbe": "cbe_nominal_interest_rate",
            "capmas": "capmas_cpi_monthly",
            "ministry_finance": "mof_fiscal_balance",
        }
        for source_id, spec_name in wanted.items():
            for spec in data["sources"][source_id]["files"]:
                if spec["name"] == spec_name:
                    spec["enabled"] = True
    sources_path.write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    if app_overrides:
        app_path = tmp_path / "config" / "app.yaml"
        app_data = yaml.safe_load(app_path.read_text(encoding="utf-8"))
        app_data["publishing"].update(app_overrides)
        app_path.write_text(
            yaml.safe_dump(app_data, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )

    paths = Paths(root=tmp_path)
    return (
        paths,
        SourceCatalog.load(paths.sources_config),
        IndicatorCatalog.load(paths.indicators_config),
        load_app_config(paths.app_config),
    )


def _write_csv(path: Path, rows: list[tuple[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["period,value", *(f"{period},{value}" for period, value in rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_standard_incoming(paths: Paths) -> None:
    incoming = paths.incoming
    cpi_rows: list[tuple[str, str]] = []
    for year, value in ((2020, "10.0"), (2021, "20.0"), (2022, "30.0")):
        for month in range(1, 13):
            cpi_rows.append((f"{year}-{month:02d}", value))
    _write_csv(incoming / "capmas" / "cpi.csv", cpi_rows)
    _write_csv(
        incoming / "cbe" / "interest_rate.csv",
        [("2020", "15"), ("2021", "18"), ("2022", "25")],
    )
    _write_csv(
        incoming / "ministry_finance" / "fiscal_balance.csv",
        [("2021", "-8.5"), ("2022", "-6.5")],
    )


def _prepare(
    tmp_path: Path,
    *,
    standard_data: bool = True,
    **env_kwargs: Any,
) -> tuple[Paths, SourceCatalog, IndicatorCatalog, AppConfig]:
    paths, sources, indicators, app = _make_env(tmp_path, **env_kwargs)
    if standard_data:
        _write_standard_incoming(paths)
    return paths, sources, indicators, app


def _ingest(
    paths: Paths,
    sources: SourceCatalog,
    indicators: IndicatorCatalog,
    app: AppConfig,
    *,
    run_id: str,
    vintage: date = VINTAGE_1,
    **kwargs: Any,
) -> Any:
    return ingest(
        paths,
        sources=sources,
        indicators=indicators,
        app=app,
        vintage_date=vintage,
        run_id=run_id,
        **kwargs,
    )


def _transform(
    paths: Paths,
    sources: SourceCatalog,
    indicators: IndicatorCatalog,
    app: AppConfig,
    *,
    run_id: str,
    as_of_date: date | None = None,
) -> Any:
    return transform(
        paths,
        sources=sources,
        indicators=indicators,
        app=app,
        run_id=run_id,
        as_of_date=as_of_date,
    )


def _validate(
    paths: Paths,
    sources: SourceCatalog,
    indicators: IndicatorCatalog,
    *,
    run_id: str,
    app: AppConfig | None = None,
    as_of_date: date | None = None,
) -> Any:
    return validate(
        paths,
        sources=sources,
        indicators=indicators,
        app=app,
        run_id=run_id,
        as_of_date=as_of_date,
    )


def _publish(
    paths: Paths,
    sources: SourceCatalog,
    indicators: IndicatorCatalog,
    app: AppConfig,
    *,
    run_id: str,
) -> Any:
    return publish(
        paths,
        sources=sources,
        indicators=indicators,
        app=app,
        run_id=run_id,
    )


# ---------------------------------------------------------------------------
# Ingest
# ---------------------------------------------------------------------------


def test_ingest_writes_immutable_bronze_and_is_idempotent(tmp_path: Path) -> None:
    paths, sources, indicators, app = _prepare(tmp_path)

    first = _ingest(
        paths,
        sources,
        indicators,
        app,
        run_id="ingest-1",
        vintage=VINTAGE_1,
    )
    assert first.errors == []
    assert first.observation_rows_written == 41  # 36 monthly CPI + 3 rates + 2 fiscal
    assert len(first.snapshots) == 3
    assert {item["status"] for item in first.snapshots} == {"INGESTED"}
    assert sum(item["row_count"] for item in first.snapshots) == 41
    assert first.metadata_path is not None and first.metadata_path.is_file()
    run_meta = read_json(first.metadata_path)
    assert run_meta["run_id"] == "ingest-1"
    assert run_meta["vintage_date"] == VINTAGE_1.isoformat()
    assert run_meta["observation_rows_written"] == 41
    assert run_meta["errors"] == []

    # Directory-based Bronze datasets with part files, never single .parquet files.
    for directory in (paths.bronze_observations_raw, paths.bronze_snapshot_registry):
        assert directory.is_dir()
        assert dataset_files(directory)
    raw = read_parquet_dataset(paths.bronze_observations_raw)
    registry = read_parquet_dataset(paths.bronze_snapshot_registry)
    assert raw.height == 41
    assert registry.height == 3
    assert set(registry["source_id"].to_list()) == {"cbe", "capmas", "ministry_finance"}

    # Content-addressed immutable snapshots + metadata sidecars exist.
    for item in first.snapshots:
        source_id = item["source_id"]
        digest = item["sha256"]
        sidecar = (
            paths.metadata_source_registry
            / "snapshots"
            / source_id
            / f"{digest}.json"
        )
        assert sidecar.is_file()
        snapshot_files = list((paths.bronze_snapshots / source_id).glob(f"{digest}.*"))
        assert len(snapshot_files) == 1

    # Re-ingesting identical bytes is idempotent.
    second = _ingest(
        paths,
        sources,
        indicators,
        app,
        run_id="ingest-2",
        vintage=VINTAGE_1,
    )
    assert second.errors == []
    assert second.observation_rows_written == 0
    assert len(second.snapshots) == 3
    assert {item["status"] for item in second.snapshots} == {"ALREADY_PRESENT"}
    assert read_parquet_dataset(paths.bronze_observations_raw).height == 41
    assert read_parquet_dataset(paths.bronze_snapshot_registry).height == 3
    assert second.metadata_path is not None and second.metadata_path.is_file()
    assert (paths.metadata_ingestion_runs / "ingest-1.json").is_file()


def test_ingest_skips_fred_when_api_key_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    paths, sources, indicators, app = _prepare(
        tmp_path, standard_data=False, enable_files=False, enable_fred=True
    )

    result = _ingest(
        paths,
        sources,
        indicators,
        app,
        run_id="ingest-fred",
        source_ids=["fred"],
    )
    assert result.snapshots == []
    assert result.observation_rows_written == 0
    assert len(result.errors) == 1
    assert "FRED_API_KEY" in result.errors[0]
    assert result.metadata_path is not None and result.metadata_path.is_file()
    assert not paths.bronze_observations_raw.exists()


# ---------------------------------------------------------------------------
# Transform
# ---------------------------------------------------------------------------


def test_transform_writes_directory_parquet_partitions_and_kpi(tmp_path: Path) -> None:
    paths, sources, indicators, app = _prepare(tmp_path)
    _ingest(paths, sources, indicators, app, run_id="ingest-1")

    result = _transform(paths, sources, indicators, app, run_id="transform-1")
    assert result.finished_at >= result.started_at
    assert result.observations == 8
    assert result.macro_series == 8
    assert result.kpi_macro == 5
    assert result.coverage == 3
    assert result.relationship_correlations == 1
    assert result.relationship_rolling == 1
    assert result.revisions == 0
    assert result.rebase_events == 0
    assert result.source_conflicts == 0
    assert result.fx_regimes == 15
    assert {
        "gold_revisions",
        "gold_rebase_events",
        "gold_source_conflicts",
        "gold_fx_regimes",
    } <= set(result.outputs)

    for output in result.outputs.values():
        assert output.is_dir()
        assert output.suffix != ".parquet"
        assert dataset_files(output)

    assert read_parquet_dataset(paths.gold_fx_regimes).height == 15
    coverage = read_parquet_dataset(paths.gold_coverage)
    expected_by_indicator = dict(
        zip(
            coverage["indicator_code"].to_list(),
            coverage["expected_periods"].to_list(),
            strict=True,
        )
    )
    assert expected_by_indicator == {
        "CPI_INFLATION": 3,
        "NOMINAL_INTEREST_RATE": 3,
        "GOV_BALANCE_GDP": 2,
    }

    # Hive-style partitions per spec §5.6.
    assert (
        paths.silver_observations / "source_id=capmas" / "freq=ANNUAL" / "year=2020"
    ).is_dir()
    assert (
        paths.gold_macro_series / "freq=ANNUAL" / "calendar_basis=CALENDAR_YEAR" / "year=2020"
    ).is_dir()
    assert (
        paths.gold_kpi_macro / "freq=ANNUAL" / "calendar_basis=CALENDAR_YEAR" / "year=2022"
    ).is_dir()
    assert (
        paths.gold_kpi_macro / "freq=ANNUAL" / "calendar_basis=FISCAL_YEAR" / "year=2021"
    ).is_dir()

    silver = read_parquet_dataset(paths.silver_observations)
    assert silver.height == 8
    assert "year" in silver.columns
    cpi_silver = silver.filter(pl.col("indicator_code") == "CPI_INFLATION").sort(
        "period_start"
    )
    assert cpi_silver["value"].to_list() == [10.0, 20.0, 30.0]
    assert cpi_silver["freq"].unique().to_list() == ["ANNUAL"]
    assert cpi_silver["calendar_basis"].unique().to_list() == ["CALENDAR_YEAR"]
    assert cpi_silver["is_current"].to_list() == [True, True, True]
    assert cpi_silver["is_forecast"].to_list() == [False, False, False]
    assert cpi_silver["period_start"].to_list() == [
        date(2020, 1, 1),
        date(2021, 1, 1),
        date(2022, 1, 1),
    ]
    assert cpi_silver["period_end"].to_list() == [
        date(2020, 12, 31),
        date(2021, 12, 31),
        date(2022, 12, 31),
    ]

    macro = read_parquet_dataset(paths.gold_macro_series)
    assert macro.height == 8
    fiscal = macro.filter(pl.col("indicator_code") == "GOV_BALANCE_GDP").sort("period_start")
    assert fiscal["calendar_basis"].unique().to_list() == ["FISCAL_YEAR"]
    assert fiscal["fiscal_year"].to_list() == [2021, 2022]
    assert fiscal["period_start"].to_list() == [date(2020, 7, 1), date(2021, 7, 1)]
    assert fiscal["period_end"].to_list() == [date(2021, 6, 30), date(2022, 6, 30)]
    assert fiscal["value"].to_list() == [-8.5, -6.5]

    kpi = read_parquet_dataset(paths.gold_kpi_macro)
    assert kpi.height == 5
    assert kpi.columns[: len(GOLD_KPI_COLUMNS)] == GOLD_KPI_COLUMNS
    cy_2022 = kpi.filter(
        (pl.col("calendar_basis") == "CALENDAR_YEAR")
        & (pl.col("period_end") == date(2022, 12, 31))
    )
    assert cy_2022.height == 1
    row = cy_2022.row(0, named=True)
    assert row["inflation"] == pytest.approx(30.0)
    assert row["nominal_interest_rate"] == pytest.approx(25.0)
    assert row["real_interest_rate"] == pytest.approx(-5.0)
    assert row["exact_ex_post_real_rate"] == pytest.approx((1.25 / 1.30 - 1.0) * 100.0)
    assert row["fiscal_balance_gdp"] is None
    assert row["period_start"] == date(2022, 1, 1)
    assert row["period_end"] == date(2022, 12, 31)
    assert row["fiscal_year"] is None
    assert row["is_forecast"] is False

    fy_2022 = kpi.filter(
        (pl.col("calendar_basis") == "FISCAL_YEAR") & (pl.col("fiscal_year") == 2022)
    )
    assert fy_2022.height == 1
    fy_row = fy_2022.row(0, named=True)
    assert fy_row["fiscal_balance_gdp"] == pytest.approx(-6.5)
    assert fy_row["inflation"] is None
    assert fy_row["real_interest_rate"] is None
    assert fy_row["period_start"] == date(2021, 7, 1)
    assert fy_row["period_end"] == date(2022, 6, 30)

    # Transform is deterministic: same inputs produce identical Gold frames.
    result_again = _transform(paths, sources, indicators, app, run_id="transform-2")
    assert result_again.kpi_macro == 5
    kpi_again = read_parquet_dataset(paths.gold_kpi_macro).select(GOLD_KPI_COLUMNS)
    assert kpi_again.sort(
        ["freq", "calendar_basis", "period_start", "is_forecast"]
    ).equals(kpi.select(GOLD_KPI_COLUMNS).sort(
        ["freq", "calendar_basis", "period_start", "is_forecast"]
    ))


def test_transform_does_not_average_incomplete_monthly_year(tmp_path: Path) -> None:
    paths, sources, indicators, app = _prepare(tmp_path, standard_data=False)
    rows: list[tuple[str, str]] = []
    for month in range(1, 13):
        rows.append((f"2020-{month:02d}", "10.0"))
    for month in range(1, 12):  # 2021 has only 11 months: incomplete, no partial average
        rows.append((f"2021-{month:02d}", "20.0"))
    _write_csv(paths.incoming / "capmas" / "cpi.csv", rows)

    ingest_result = _ingest(paths, sources, indicators, app, run_id="ingest-partial")
    assert ingest_result.errors == []
    assert ingest_result.observation_rows_written == 23
    result = _transform(paths, sources, indicators, app, run_id="transform-partial")
    assert result.observations == 1
    assert result.macro_series == 1

    macro = read_parquet_dataset(paths.gold_macro_series)
    assert macro.height == 1
    row = macro.row(0, named=True)
    assert row["indicator_code"] == "CPI_INFLATION"
    assert row["period_start"] == date(2020, 1, 1)
    assert row["value"] == pytest.approx(10.0)


def test_transform_resolves_revisions_without_overwriting_old_vintage(
    tmp_path: Path,
) -> None:
    paths, sources, indicators, app = _prepare(tmp_path)
    _ingest(paths, sources, indicators, app, run_id="ingest-old", vintage=VINTAGE_1)
    _transform(paths, sources, indicators, app, run_id="transform-old")

    # Revised CPI file: only 2020 with average 12.0, captured in a newer vintage.
    revised_rows = [(f"2020-{month:02d}", "12.0") for month in range(1, 13)]
    _write_csv(paths.incoming / "capmas" / "cpi.csv", revised_rows)
    revision = _ingest(
        paths, sources, indicators, app, run_id="ingest-new", vintage=VINTAGE_2
    )
    assert revision.errors == []
    assert revision.observation_rows_written == 12
    new_snapshot = next(item for item in revision.snapshots if item["source_id"] == "capmas")
    assert new_snapshot["status"] == "INGESTED"
    assert new_snapshot["row_count"] == 12
    assert read_parquet_dataset(paths.bronze_snapshot_registry).height == 4

    _transform(paths, sources, indicators, app, run_id="transform-new")

    silver = read_parquet_dataset(paths.silver_observations)
    cpi_2020 = silver.filter(
        (pl.col("indicator_code") == "CPI_INFLATION")
        & (pl.col("period_end") == date(2020, 12, 31))
    ).sort("vintage_date")
    assert cpi_2020.height == 2
    assert cpi_2020["value"].to_list() == [10.0, 12.0]
    assert cpi_2020["is_current"].to_list() == [False, True]
    assert cpi_2020["vintage_date"].to_list() == [VINTAGE_1, VINTAGE_2]
    assert cpi_2020["snapshot_hash"].n_unique() == 2

    # Newer periods from the old vintage remain current and are not deleted.
    cpi_2021 = silver.filter(
        (pl.col("indicator_code") == "CPI_INFLATION")
        & (pl.col("period_end") == date(2021, 12, 31))
    )
    assert cpi_2021.height == 1
    assert cpi_2021["value"].to_list() == [20.0]
    assert cpi_2021["is_current"].to_list() == [True]

    # Gold exposes only the latest source-local current value.
    macro = read_parquet_dataset(paths.gold_macro_series)
    gold_cpi = macro.filter(pl.col("indicator_code") == "CPI_INFLATION").sort(
        "period_start"
    )
    assert gold_cpi["value"].to_list() == [12.0, 20.0, 30.0]
    assert gold_cpi["vintage_date"].to_list() == [VINTAGE_2, VINTAGE_1, VINTAGE_1]

    validation = _validate(paths, sources, indicators, run_id="validate-revision")
    assert validation.passed, validation.failures


# ---------------------------------------------------------------------------
# Validate
# ---------------------------------------------------------------------------


def test_validate_artifacts_and_missing_dataset_failure(tmp_path: Path) -> None:
    paths, sources, indicators, app = _prepare(tmp_path)

    missing = _validate(paths, sources, indicators, run_id="val-missing")
    assert missing.status == "FAILED"
    assert not missing.passed
    failed_names = {check.check_name for check in missing.failures}
    assert failed_names == {
        "dataset_present_silver_observations",
        "dataset_present_gold_macro_series",
        "dataset_present_gold_kpi_macro",
    }
    assert missing.results_path == paths.metadata_dq_results / "val-missing.json"
    assert missing.results_path.is_file()
    latest = read_json(paths.metadata_dq_results / "latest.json")
    assert latest["run_id"] == "val-missing"
    assert latest["status"] == "FAILED"

    _ingest(paths, sources, indicators, app, run_id="ingest-1")
    _transform(paths, sources, indicators, app, run_id="transform-1")
    passed = _validate(paths, sources, indicators, run_id="val-ok")
    assert passed.status == "PASSED"
    assert passed.passed
    assert passed.failures == []
    assert passed.results_path == paths.metadata_dq_results / "val-ok.json"
    assert passed.results_path.is_file()
    payload = read_json(passed.results_path)
    assert payload["run_id"] == "val-ok"
    assert payload["status"] == "PASSED"
    check_names = {check["check_name"] for check in payload["checks"]}
    assert {
        "silver_duplicate_observation_id",
        "silver_invalid_period_bounds",
        "silver_missing_calendar_basis",
        "silver_invalid_frequency_basis",
        "silver_source_local_current_resolution",
        "silver_global_current_duplicates",
        "gold_macro_series_duplicate_pk",
        "gold_kpi_macro_duplicate_pk",
        "gold_fiscal_calendar_separation",
        "gold_real_interest_rate_formula",
        "gold_macro_base_year_preserved",
        "gold_revision_diff_consistency",
        "gold_revision_classification",
        "gold_rebase_event_validity",
        "gold_rebase_event_coverage",
        "gold_source_conflict_validity",
        "gold_source_conflict_coverage",
        "fx_regime_valid_label",
        "gold_fx_regimes_match_silver",
        "gold_coverage_expected_periods",
        "gold_coverage_max_gap",
        "gold_coverage_actual_forecast",
        "gold_coverage_coverage_badge",
        "gold_coverage_provenance",
        "gold_coverage_reporting_lag",
        "gold_coverage_freshness_badge",
        "gold_coverage_freshness_thresholds",
    } <= check_names
    assert all(check["passed"] for check in payload["checks"])
    assert all(check["violations"] == 0 for check in payload["checks"])
    latest_ok = read_json(paths.metadata_dq_results / "latest.json")
    assert latest_ok["run_id"] == "val-ok"
    assert latest_ok["status"] == "PASSED"


# ---------------------------------------------------------------------------
# Publish
# ---------------------------------------------------------------------------


def test_publish_creates_versioned_db_and_atomic_manifest(tmp_path: Path) -> None:
    paths, sources, indicators, app = _prepare(tmp_path)
    _ingest(paths, sources, indicators, app, run_id="ingest-1")
    _transform(paths, sources, indicators, app, run_id="transform-1")

    result = _publish(paths, sources, indicators, app, run_id="pub-1")
    assert result.status == "published"
    assert result.run_id == "pub-1"
    assert result.validation.passed
    assert result.database_path == paths.warehouse_published / "macro_pub-1.duckdb"
    assert result.database_path.is_file()
    assert result.staging_database == paths.warehouse_staging / "build_pub-1.duckdb"
    assert result.staging_database.is_file()
    assert result.table_row_counts == {
        "gold.macro_series": 8,
        "gold.kpi_macro": 5,
        "gold.coverage": 3,
        "gold.relationship_correlations": 1,
        "gold.relationship_rolling_correlations": 1,
        "gold.revisions": 0,
        "gold.rebase_events": 0,
        "gold.source_conflicts": 0,
        "gold.fx_regimes": 15,
        "gold.mped_series": 0,
    }
    assert result.git_commit == "unknown"  # temp root is not a git repository

    assert paths.manifest.is_file()
    manifest = read_json(paths.manifest)
    assert set(manifest) == {
        "schema_version",
        "run_id",
        "database",
        "published_at",
        "git_commit",
        "status",
    }
    assert manifest["schema_version"] == 1
    assert manifest["run_id"] == "pub-1"
    assert manifest["database"] == "macro_pub-1.duckdb"
    assert manifest["status"] == "published"
    assert manifest["published_at"] == result.published_at.strftime("%Y-%m-%dT%H:%M:%SZ")
    assert manifest["git_commit"] == result.git_commit
    assert read_manifest(paths) == manifest
    # No temp manifest files left behind by the atomic swap.
    assert not [p for p in paths.warehouse.iterdir() if p.name.startswith(".current.json")]
    assert (paths.metadata_dq_results / "pub-1.json").is_file()
    assert read_json(paths.metadata_dq_results / "latest.json")["run_id"] == "pub-1"

    # Published DB opens read-only and serves Gold tables.
    con = duckdb.connect(str(result.database_path), read_only=True)
    try:
        tables = {
            row[0]
            for row in con.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'gold'"
            ).fetchall()
        }
        assert tables == {
            "macro_series",
            "kpi_macro",
            "coverage",
            "relationship_correlations",
            "relationship_rolling_correlations",
            "revisions",
            "rebase_events",
            "source_conflicts",
            "fx_regimes",
            "mped_series",
        }
        assert con.execute("SELECT COUNT(*) FROM gold.macro_series").fetchone()[0] == 8
        assert con.execute("SELECT COUNT(*) FROM gold.kpi_macro").fetchone()[0] == 5
        macro_row = con.execute(
            "SELECT value FROM gold.macro_series "
            "WHERE indicator_code = 'CPI_INFLATION' "
            "AND calendar_basis = 'CALENDAR_YEAR' "
            "AND period_end = DATE '2022-12-31'"
        ).fetchone()
        assert macro_row == (30.0,)
        kpi_row = con.execute(
            "SELECT real_interest_rate, exact_ex_post_real_rate FROM gold.kpi_macro "
            "WHERE calendar_basis = 'CALENDAR_YEAR' "
            "AND period_end = DATE '2022-12-31'"
        ).fetchone()
        assert kpi_row is not None
        assert kpi_row[0] == pytest.approx(-5.0)
        assert kpi_row[1] == pytest.approx((1.25 / 1.30 - 1.0) * 100.0)
    finally:
        con.close()

    # Published versions are immutable: reusing a run_id is refused.
    manifest_before = paths.manifest.read_bytes()
    with pytest.raises(PublishError, match="already exists"):
        _publish(paths, sources, indicators, app, run_id="pub-1")
    assert paths.manifest.read_bytes() == manifest_before


def test_publish_versioning_keeps_open_old_db_and_applies_retention(
    tmp_path: Path,
) -> None:
    paths, sources, indicators, app = _prepare(
        tmp_path, app_overrides={"keep_published_versions": 2}
    )
    _ingest(paths, sources, indicators, app, run_id="ingest-1")
    _transform(paths, sources, indicators, app, run_id="transform-1")

    first = _publish(paths, sources, indicators, app, run_id="pub-a")
    manifest_a = paths.manifest.read_bytes()
    db_a = first.database_path

    # Hold the old published DB open read-only (as Streamlit would) while
    # publishing a new version: new file is created, only the manifest swaps.
    open_reader = duckdb.connect(str(db_a), read_only=True)
    try:
        second = _publish(paths, sources, indicators, app, run_id="pub-b")
        assert second.database_path == paths.warehouse_published / "macro_pub-b.duckdb"
        assert read_json(paths.manifest)["database"] == "macro_pub-b.duckdb"
        assert paths.manifest.read_bytes() != manifest_a
        # Old version remains usable and unmodified.
        assert db_a.is_file()
        assert open_reader.execute("SELECT COUNT(*) FROM gold.kpi_macro").fetchone()[0] == 5
    finally:
        open_reader.close()

    third = _publish(paths, sources, indicators, app, run_id="pub-c")
    assert third.database_path.name == "macro_pub-c.duckdb"
    remaining = sorted(
        path.name for path in paths.warehouse_published.glob("macro_*.duckdb")
    )
    assert remaining == ["macro_pub-b.duckdb", "macro_pub-c.duckdb"]
    assert not db_a.exists()
    assert read_json(paths.manifest)["database"] == "macro_pub-c.duckdb"

    con = duckdb.connect(str(paths.warehouse_published / "macro_pub-b.duckdb"), read_only=True)
    try:
        assert con.execute("SELECT COUNT(*) FROM gold.macro_series").fetchone()[0] == 8
    finally:
        con.close()


def test_publish_blocks_on_validation_failure_and_leaves_manifest_untouched(
    tmp_path: Path,
) -> None:
    paths, sources, indicators, app = _prepare(tmp_path)
    _ingest(paths, sources, indicators, app, run_id="ingest-1")
    _transform(paths, sources, indicators, app, run_id="transform-1")

    good = _publish(paths, sources, indicators, app, run_id="pub-good")
    manifest_before = paths.manifest.read_bytes()

    # Tamper with the Gold Parquet so real_interest_rate violates the formula.
    kpi = read_parquet_dataset(paths.gold_kpi_macro)
    tampered = kpi.with_columns(
        (pl.col("real_interest_rate") + 10.0).alias("real_interest_rate")
    )
    write_parquet_dataset(
        tampered,
        paths.gold_kpi_macro,
        partition_by=["freq", "calendar_basis", "year"],
    )

    with pytest.raises(PublishError, match="Publish blocked: validation failed"):
        _publish(paths, sources, indicators, app, run_id="pub-bad")

    assert paths.manifest.read_bytes() == manifest_before
    assert not (paths.warehouse_published / "macro_pub-bad.duckdb").exists()
    assert good.database_path.is_file()
    bad_result_path = paths.metadata_dq_results / "pub-bad.json"
    assert bad_result_path.is_file()
    bad_payload = read_json(bad_result_path)
    assert bad_payload["status"] == "FAILED"
    failing = {
        check["check_name"]: check
        for check in bad_payload["checks"]
        if not check["passed"]
    }
    assert "gold_real_interest_rate_formula" in failing
    assert failing["gold_real_interest_rate_formula"]["violations"] >= 1
    assert read_json(paths.metadata_dq_results / "latest.json")["status"] == "FAILED"

    # The previously published version is still served by the manifest.
    manifest = read_json(paths.manifest)
    con = duckdb.connect(
        str(paths.warehouse_published / manifest["database"]), read_only=True
    )
    try:
        assert con.execute("SELECT COUNT(*) FROM gold.kpi_macro").fetchone()[0] == 5
    finally:
        con.close()


def test_publish_requires_gold_datasets(tmp_path: Path) -> None:
    paths, sources, indicators, app = _prepare(tmp_path)
    with pytest.raises(PublishError, match="required Gold Parquet dataset"):
        _publish(paths, sources, indicators, app, run_id="pub-empty")
    assert not paths.manifest.exists()
    assert not paths.warehouse_published.exists()


# ---------------------------------------------------------------------------
# Phase 4 end-to-end: base_year, revisions, validation and publish
# ---------------------------------------------------------------------------


def test_phase4_revision_base_year_validation_and_publish(tmp_path: Path) -> None:
    paths, sources, indicators, app = _prepare(tmp_path)

    # Mark the CBE nominal-interest-rate file with base_year=2015.
    sources_path = paths.sources_config
    raw_sources = yaml.safe_load(sources_path.read_text(encoding="utf-8"))
    cbe_specs = [
        spec
        for spec in raw_sources["sources"]["cbe"]["files"]
        if spec["name"] == "cbe_nominal_interest_rate"
    ]
    assert len(cbe_specs) == 1
    cbe_specs[0]["base_year"] = 2015
    sources_path.write_text(
        yaml.safe_dump(raw_sources, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    sources = SourceCatalog.load(sources_path)

    first_ingest = _ingest(
        paths, sources, indicators, app, run_id="ingest-v1", vintage=VINTAGE_1
    )
    assert first_ingest.errors == []
    assert first_ingest.observation_rows_written == 41

    as_of = date(2026, 12, 21)
    first_transform = _transform(
        paths, sources, indicators, app, run_id="transform-v1", as_of_date=as_of
    )
    assert first_transform.observations == 8
    assert first_transform.macro_series == 8
    assert first_transform.kpi_macro == 5
    assert first_transform.revisions == 0
    assert first_transform.rebase_events == 0
    assert first_transform.source_conflicts == 0
    assert first_transform.fx_regimes == 15

    silver_v1 = read_parquet_dataset(paths.silver_observations)
    cbe_silver_v1 = silver_v1.filter(
        (pl.col("indicator_code") == "NOMINAL_INTEREST_RATE")
        & (pl.col("source_id") == "cbe")
    )
    assert cbe_silver_v1.height == 3
    assert cbe_silver_v1["base_year"].to_list() == [2015, 2015, 2015]
    cpi_silver_v1 = silver_v1.filter(pl.col("indicator_code") == "CPI_INFLATION")
    assert set(cpi_silver_v1["base_year"].to_list()) == {None}
    macro_v1 = read_parquet_dataset(paths.gold_macro_series)
    cbe_macro_v1 = macro_v1.filter(
        pl.col("indicator_code") == "NOMINAL_INTEREST_RATE"
    )
    assert cbe_macro_v1["base_year"].to_list() == [2015, 2015, 2015]
    assert read_parquet_dataset(paths.gold_revisions).height == 0

    # Revise CBE 2020 from 15.0 to 15.75 (+5% => MATERIAL revision).
    _write_csv(
        paths.incoming / "cbe" / "interest_rate.csv",
        [("2020", "15.75"), ("2021", "18"), ("2022", "25")],
    )
    second_ingest = _ingest(
        paths, sources, indicators, app, run_id="ingest-v2", vintage=VINTAGE_2
    )
    assert second_ingest.errors == []
    assert second_ingest.observation_rows_written == 3

    second_transform = _transform(
        paths, sources, indicators, app, run_id="transform-v2", as_of_date=as_of
    )
    assert second_transform.observations == 11  # 8 + 3 revised CBE vintages
    assert second_transform.macro_series == 8
    assert second_transform.kpi_macro == 5
    assert second_transform.coverage == 3
    assert second_transform.revisions == 1
    assert second_transform.rebase_events == 0
    assert second_transform.source_conflicts == 0
    assert second_transform.fx_regimes == 15
    assert second_transform.relationship_correlations == 1
    assert second_transform.relationship_rolling == 1

    revisions = read_parquet_dataset(paths.gold_revisions)
    assert revisions.height == 1
    revision = revisions.row(0, named=True)
    assert revision["indicator_code"] == "NOMINAL_INTEREST_RATE"
    assert revision["source_id"] == "cbe"
    assert revision["freq"] == "ANNUAL"
    assert revision["calendar_basis"] == "CALENDAR_YEAR"
    assert revision["period_start"] == date(2020, 1, 1)
    assert revision["period_end"] == date(2020, 12, 31)
    assert revision["is_forecast"] is False
    assert revision["vintage_date"] == VINTAGE_2
    assert revision["value"] == pytest.approx(15.75)
    assert revision["previous_vintage"] == VINTAGE_1
    assert revision["previous_value"] == pytest.approx(15.0)
    assert revision["absolute_change"] == pytest.approx(0.75)
    assert revision["relative_change"] == pytest.approx(0.05)
    assert revision["revision_class"] == "MATERIAL"

    silver_v2 = read_parquet_dataset(paths.silver_observations)
    cbe_silver_v2 = silver_v2.filter(
        (pl.col("indicator_code") == "NOMINAL_INTEREST_RATE")
        & (pl.col("period_start") == date(2020, 1, 1))
    ).sort("vintage_date")
    assert cbe_silver_v2.height == 2
    assert cbe_silver_v2["value"].to_list() == [15.0, 15.75]
    assert cbe_silver_v2["is_current"].to_list() == [False, True]
    assert set(cbe_silver_v2["base_year"].to_list()) == {2015}

    macro_v2 = read_parquet_dataset(paths.gold_macro_series)
    cbe_macro_v2 = macro_v2.filter(
        pl.col("indicator_code") == "NOMINAL_INTEREST_RATE"
    ).sort("period_start")
    assert cbe_macro_v2["value"].to_list() == [15.75, 18.0, 25.0]
    assert cbe_macro_v2["vintage_date"].to_list() == [VINTAGE_2] * 3
    assert cbe_macro_v2["base_year"].to_list() == [2015, 2015, 2015]
    assert read_parquet_dataset(paths.gold_rebase_events).height == 0
    assert read_parquet_dataset(paths.gold_source_conflicts).height == 0
    assert read_parquet_dataset(paths.gold_fx_regimes).height == 15

    validation = _validate(
        paths,
        sources,
        indicators,
        run_id="validate-phase4",
        app=app,
        as_of_date=as_of,
    )
    assert validation.status == "PASSED"
    assert validation.passed
    assert validation.failures == []
    payload = read_json(validation.results_path)
    assert payload["status"] == "PASSED"
    all_checks = payload["checks"]
    assert all_checks
    assert all(check["passed"] for check in all_checks)
    assert all(check["violations"] == 0 for check in all_checks)
    check_names = {check["check_name"] for check in all_checks}
    assert {
        "gold_macro_base_year_preserved",
        "gold_revision_diff_consistency",
        "gold_revision_classification",
        "gold_revisions_duplicate_pk",
        "gold_rebase_event_validity",
        "gold_rebase_event_coverage",
        "gold_source_conflict_validity",
        "gold_source_conflict_coverage",
        "fx_regime_valid_label",
        "fx_regime_valid_dates",
        "fx_regime_non_overlapping",
        "gold_fx_regimes_match_silver",
        "gold_coverage_duplicate_pk",
        "gold_coverage_row_coverage",
        "gold_coverage_expected_periods",
        "gold_coverage_max_gap",
        "gold_coverage_actual_forecast",
        "gold_coverage_coverage_badge",
        "gold_coverage_provenance",
        "gold_coverage_reporting_lag",
        "gold_coverage_freshness_badge",
        "gold_coverage_freshness_thresholds",
    } <= check_names

    published = _publish(
        paths, sources, indicators, app, run_id="pub-phase4"
    )
    assert published.status == "published"
    assert published.validation.passed
    assert published.table_row_counts == {
        "gold.macro_series": 8,
        "gold.kpi_macro": 5,
        "gold.coverage": 3,
        "gold.relationship_correlations": 1,
        "gold.relationship_rolling_correlations": 1,
        "gold.revisions": 1,
        "gold.rebase_events": 0,
        "gold.source_conflicts": 0,
        "gold.fx_regimes": 15,
        "gold.mped_series": 0,
    }

    con = duckdb.connect(str(published.database_path), read_only=True)
    try:
        assert con.execute(
            "SELECT indicator_code, source_id, value, previous_value, "
            "absolute_change, relative_change, revision_class "
            "FROM gold.revisions"
        ).fetchone() == (
            "NOMINAL_INTEREST_RATE",
            "cbe",
            pytest.approx(15.75),
            pytest.approx(15.0),
            pytest.approx(0.75),
            pytest.approx(0.05),
            "MATERIAL",
        )
        assert con.execute("SELECT COUNT(*) FROM gold.fx_regimes").fetchone()[0] == 15
        assert con.execute(
            "SELECT DISTINCT base_year FROM gold.macro_series "
            "WHERE indicator_code = 'NOMINAL_INTEREST_RATE'"
        ).fetchall() == [(2015,)]
    finally:
        con.close()
