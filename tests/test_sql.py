"""Tests for the pure-SQL DAG runner and the Medallion SQL scripts (Phase 3)."""

from __future__ import annotations

import hashlib
import statistics
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest

from egypt_macro.config import load_app_config
from egypt_macro.pipeline.common import ensure_ops_runtime, load_fx_regimes
from egypt_macro.pipeline.transform import (
    OBSERVATION_COLUMNS,
    OBSERVATION_SCHEMA,
    PRECEDENCE_SCHEMA,
)
from egypt_macro.sql_runner import (
    STAGE_ORDER,
    SqlRunner,
    SqlRunnerError,
    discover_sql_scripts,
    normalized_path,
    run_sql_dag,
    script_key,
    sql_checksum,
    validate_duplicate_prefixes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = REPO_ROOT / "sql"

DEFAULT_VINTAGE = date(2025, 6, 1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_sql(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _obs(
    indicator_code: str,
    source_id: str,
    *,
    year: int | None = None,
    basis: str = "CALENDAR_YEAR",
    value: float | None = 1.0,
    observation_id: str | None = None,
    vintage_date: date = DEFAULT_VINTAGE,
    snapshot_hash: str = "hash-a",
    is_forecast: bool = False,
    is_current: bool = False,
    ingestion_run_id: str = "run-1",
    period_start: date | None = None,
    period_end: date | None = None,
    fiscal_year: int | None = None,
    freq: str = "ANNUAL",
    unit: str = "percent",
    source_series_code: str | None = None,
    missingness_code: str = "OBSERVED",
    base_year: int | None = None,
    source_column_name: str | None = None,
) -> dict[str, Any]:
    if period_start is None or period_end is None:
        assert year is not None
        if basis == "FISCAL_YEAR":
            period_start = date(year - 1, 7, 1)
            period_end = date(year, 6, 30)
            if fiscal_year is None:
                fiscal_year = year
        elif basis == "CALENDAR_MONTH":
            period_start = date(year, 12, 1)
            period_end = date(year, 12, 31)
        else:
            period_start = date(year, 1, 1)
            period_end = date(year, 12, 31)
    if observation_id is None:
        observation_id = "|".join(
            [
                indicator_code,
                source_id,
                freq,
                basis,
                period_start.isoformat(),
                period_end.isoformat(),
                str(is_forecast),
                vintage_date.isoformat(),
                snapshot_hash,
            ]
        )
    return {
        "observation_id": observation_id,
        "indicator_code": indicator_code,
        "freq": freq,
        "period_start": period_start,
        "period_end": period_end,
        "calendar_basis": basis,
        "fiscal_year": fiscal_year,
        "source_id": source_id,
        "source_series_code": source_series_code or indicator_code,
        "source_unit": unit,
        "value": value,
        "unit": unit,
        "is_forecast": is_forecast,
        "vintage_date": vintage_date,
        "snapshot_hash": snapshot_hash,
        "ingestion_run_id": ingestion_run_id,
        "is_current": is_current,
        "missingness_code": missingness_code,
        "source_quality": None,
        "source_column_name": source_column_name,
        "base_year": base_year,
    }


def _dag(
    observations: list[dict[str, Any]],
    precedence: list[dict[str, Any]] | None = None,
    *,
    as_of_date: date | None = None,
    fx_regimes: Any = None,
) -> duckdb.DuckDBPyConnection:
    """Build Silver/Gold tables from synthetic observations using the real SQL DAG."""
    obs_frame = pl.DataFrame(
        {name: [row.get(name) for row in observations] for name in OBSERVATION_SCHEMA},
        schema=OBSERVATION_SCHEMA,
    )
    if precedence is None:
        sources_by_indicator: dict[str, set[str]] = {}
        for row in observations:
            sources_by_indicator.setdefault(
                str(row["indicator_code"]), set()
            ).add(str(row["source_id"]))
        precedence = [
            {"indicator_code": code, "source_id": source_id, "priority": priority}
            for code in sorted(sources_by_indicator)
            for priority, source_id in enumerate(
                sorted(sources_by_indicator[code]), start=1
            )
        ]
    precedence_rows = precedence
    precedence_frame = pl.DataFrame(
        {name: [row.get(name) for row in precedence_rows] for name in PRECEDENCE_SCHEMA},
        schema=PRECEDENCE_SCHEMA,
    )

    con = duckdb.connect()
    observation_columns = ", ".join(OBSERVATION_COLUMNS)

    def load_silver_inputs(connection: duckdb.DuckDBPyConnection) -> None:
        connection.register("_sql_test_observations", obs_frame)
        connection.execute(
            f"INSERT INTO silver.indicator_observations ({observation_columns}) "
            f"SELECT {observation_columns} FROM _sql_test_observations"
        )
        connection.register("_sql_test_precedence", precedence_frame)
        connection.execute(
            "INSERT INTO silver.source_precedence (indicator_code, source_id, priority) "
            "SELECT indicator_code, source_id, priority FROM _sql_test_precedence"
        )
        ensure_ops_runtime(connection, as_of_date=as_of_date)
        if fx_regimes is not None:
            load_fx_regimes(connection, fx_regimes, table="silver.fx_regimes")

    runner = SqlRunner(
        SQL_DIR,
        stages=["00_bootstrap", "10_bronze", "20_silver", "30_gold"],
    )
    runner.run(
        con,
        run_id="sql-dag-test",
        pre_hooks={"20_silver/020_current_views.sql": load_silver_inputs},
    )
    return con


def _validation_checks(con: duckdb.DuckDBPyConnection) -> dict[str, tuple[bool, int]]:
    runner = SqlRunner(SQL_DIR, stages=["90_validation"])
    runner.run(con, record=False)
    rows = con.execute(
        "SELECT check_name, passed, violations FROM ops.validation_results"
    ).fetchall()
    return {str(name): (bool(passed), int(violations)) for name, passed, violations in rows}


def _precedence(indicator_code: str, *source_ids: str) -> list[dict[str, Any]]:
    return [
        {"indicator_code": indicator_code, "source_id": source_id, "priority": index}
        for index, source_id in enumerate(source_ids)
    ]


# ---------------------------------------------------------------------------
# SQL runner
# ---------------------------------------------------------------------------


def test_sql_runner_discovers_scripts_in_deterministic_order(tmp_path: Path) -> None:
    sql_root = tmp_path / "sql"
    files = [
        "30_gold/020_b.sql",
        "30_gold/010_a.sql",
        "10_bronze/010_y.sql",
        "10_bronze/005_x.sql",
        "00_bootstrap/001_boot.sql",
        "20_silver/001_z.sql",
        "90_validation/001_check.sql",
    ]
    for relative in files:
        _write_sql(sql_root / relative, f"-- {relative}\nSELECT 1 AS n;\n")
    _write_sql(sql_root / "README.txt", "not sql")

    scripts = discover_sql_scripts(sql_root)
    assert [script.relative_path for script in scripts] == [
        "00_bootstrap/001_boot.sql",
        "10_bronze/005_x.sql",
        "10_bronze/010_y.sql",
        "20_silver/001_z.sql",
        "30_gold/010_a.sql",
        "30_gold/020_b.sql",
        "90_validation/001_check.sql",
    ]
    assert [script.stage for script in scripts] == [
        "00_bootstrap",
        "10_bronze",
        "10_bronze",
        "20_silver",
        "30_gold",
        "30_gold",
        "90_validation",
    ]
    assert [script.prefix for script in scripts] == [1, 5, 10, 1, 10, 20, 1]
    assert all("\\" not in script.relative_path for script in scripts)

    first = scripts[0]
    expected_checksum = hashlib.sha256(
        (sql_root / first.relative_path).read_bytes()
    ).hexdigest()
    assert first.checksum == expected_checksum
    assert sql_checksum(sql_root / first.relative_path) == expected_checksum

    assert normalized_path(sql_root / "10_bronze" / "005_x.sql").endswith(
        "10_bronze/005_x.sql"
    )
    assert script_key(sql_root / "10_bronze" / "005_x.sql") == (
        STAGE_ORDER["10_bronze"],
        5,
        normalized_path(sql_root / "10_bronze" / "005_x.sql"),
    )

    filtered = discover_sql_scripts(sql_root, stages=["30_gold", "10_bronze"])
    assert [script.relative_path for script in filtered] == [
        "10_bronze/005_x.sql",
        "10_bronze/010_y.sql",
        "30_gold/010_a.sql",
        "30_gold/020_b.sql",
    ]


def test_duplicate_prefixes_rejected_within_stage_but_allowed_across_stages(
    tmp_path: Path,
) -> None:
    # Same numeric prefix in different stage folders is valid (spec §5.5).
    validate_duplicate_prefixes(
        [
            Path("10_bronze/001_tables.sql"),
            Path("20_silver/001_dimensions.sql"),
            Path("30_gold/001_macro_series.sql"),
        ]
    )

    sql_root = tmp_path / "sql"
    _write_sql(sql_root / "30_gold" / "010_first.sql", "SELECT 1;")
    _write_sql(sql_root / "30_gold" / "010_second.sql", "SELECT 2;")

    with pytest.raises(ValueError, match="Duplicate SQL prefix within stage 30_gold: 010"):
        discover_sql_scripts(sql_root)


def test_script_key_and_discovery_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown SQL stage"):
        script_key(Path("99_unknown/001_x.sql"))
    with pytest.raises(ValueError, match="numeric prefix"):
        script_key(Path("10_bronze/no_prefix.sql"))
    with pytest.raises(SqlRunnerError, match="SQL directory not found"):
        discover_sql_scripts(tmp_path / "missing")
    with pytest.raises(SqlRunnerError, match="No SQL scripts found"):
        discover_sql_scripts(tmp_path)

    sql_root = tmp_path / "sql"
    _write_sql(sql_root / "10_bronze" / "001_ok.sql", "SELECT 1;")
    with pytest.raises(ValueError, match="Unknown SQL stage"):
        discover_sql_scripts(sql_root, stages=["not_a_stage"])


def test_runner_executes_in_order_records_checksums_and_fires_pre_hooks(
    tmp_path: Path,
) -> None:
    sql_root = tmp_path / "sql"
    _write_sql(
        sql_root / "00_bootstrap" / "001_boot.sql",
        "CREATE TABLE events (seq INTEGER, label VARCHAR);"
        "INSERT INTO events VALUES (1, 'boot');",
    )
    _write_sql(
        sql_root / "10_bronze" / "002_bronze.sql",
        "INSERT INTO events VALUES (2, 'bronze');",
    )
    _write_sql(
        sql_root / "20_silver" / "001_silver.sql",
        "INSERT INTO events VALUES (3, 'silver');",
    )
    _write_sql(
        sql_root / "20_silver" / "010_late.sql",
        "INSERT INTO events VALUES (4, 'late');",
    )

    con = duckdb.connect()
    con.execute("CREATE TABLE hook_log (label VARCHAR)")
    fired: list[str] = []

    def make_hook(label: str) -> Any:
        def _hook(connection: duckdb.DuckDBPyConnection) -> None:
            fired.append(label)
            connection.execute("INSERT INTO hook_log VALUES (?)", [label])

        return _hook

    pre_hooks = {
        "10_bronze": make_hook("stage:10_bronze"),
        "20_silver/010_late.sql": make_hook("file:010_late"),
        "*": make_hook("wildcard"),
    }
    runner = SqlRunner(sql_root)
    scripts = runner.run(con, run_id="run-xyz", pre_hooks=pre_hooks)

    assert [script.relative_path for script in scripts] == [
        "00_bootstrap/001_boot.sql",
        "10_bronze/002_bronze.sql",
        "20_silver/001_silver.sql",
        "20_silver/010_late.sql",
    ]
    # Hooks fire immediately before their matching script, and "*" only once.
    assert fired == ["wildcard", "stage:10_bronze", "file:010_late"]
    assert con.execute("SELECT label FROM hook_log ORDER BY rowid").fetchall() == [
        ("wildcard",),
        ("stage:10_bronze",),
        ("file:010_late",),
    ]
    assert con.execute("SELECT seq, label FROM events ORDER BY seq, label").fetchall() == [
        (1, "boot"),
        (2, "bronze"),
        (3, "silver"),
        (4, "late"),
    ]

    recorded = con.execute(
        "SELECT stage, script_path, checksum FROM ops.sql_script_runs "
        "WHERE run_id = 'run-xyz' ORDER BY script_path"
    ).fetchall()
    assert [row[1] for row in recorded] == [
        "00_bootstrap/001_boot.sql",
        "10_bronze/002_bronze.sql",
        "20_silver/001_silver.sql",
        "20_silver/010_late.sql",
    ]
    expected_checksums = {
        script.relative_path: script.checksum for script in scripts
    }
    assert {row[1]: row[2] for row in recorded} == expected_checksums
    assert {row[0] for row in recorded} >= {
        "00_bootstrap",
        "10_bronze",
        "20_silver",
    }

    # record=False leaves ops.sql_script_runs alone.
    con2 = duckdb.connect()
    run_sql_dag(con2, sql_root, run_id="no-record", record=False)
    assert (
        con2.execute(
            "SELECT COUNT(*) FROM information_schema.tables "
            "WHERE table_schema = 'ops' AND table_name = 'sql_script_runs'"
        ).fetchone()[0]
        == 0
    )


def test_runner_fails_fast_on_sql_error(tmp_path: Path) -> None:
    sql_root = tmp_path / "sql"
    _write_sql(
        sql_root / "00_bootstrap" / "001_ok.sql",
        "CREATE TABLE ran_ok (x INTEGER); INSERT INTO ran_ok VALUES (1);",
    )
    _write_sql(sql_root / "00_bootstrap" / "002_bad.sql", "SELEC not valid sql;")
    _write_sql(
        sql_root / "00_bootstrap" / "003_never.sql",
        "CREATE TABLE should_not_exist (x INTEGER);",
    )

    con = duckdb.connect()
    with pytest.raises(SqlRunnerError, match=r"002_bad\.sql"):
        SqlRunner(sql_root).run(con, run_id="fail-fast")

    assert con.execute("SELECT COUNT(*) FROM ran_ok").fetchone()[0] == 1
    assert (
        con.execute(
            "SELECT COUNT(*) FROM information_schema.tables "
            "WHERE table_name = 'should_not_exist'"
        ).fetchone()[0]
        == 0
    )
    assert con.execute("SELECT script_path FROM ops.sql_script_runs").fetchall() == [
        ("00_bootstrap/001_ok.sql",)
    ]


def test_repo_sql_dag_runs_cleanly_on_empty_database() -> None:
    con = duckdb.connect()
    scripts = run_sql_dag(con, SQL_DIR, run_id="empty-dag")
    assert [script.relative_path for script in scripts] == [
        "00_bootstrap/001_extensions.sql",
        "00_bootstrap/002_ops_runtime.sql",
        "10_bronze/001_bronze_tables.sql",
        "10_bronze/010_bronze_views.sql",
        "20_silver/001_dimensions.sql",
        "20_silver/010_observations.sql",
        "20_silver/015_fx_regimes.sql",
        "20_silver/020_current_views.sql",
        "30_gold/001_macro_series.sql",
        "30_gold/005_fx_regimes.sql",
        "30_gold/010_kpis.sql",
        "30_gold/015_revisions.sql",
        "30_gold/017_rebase_events.sql",
        "30_gold/020_relationships.sql",
        "30_gold/025_source_conflicts.sql",
        "30_gold/030_coverage.sql",
        "30_gold/035_mped_series.sql",
        "90_validation/001_assertions.sql",
    ]
    assert con.execute("SELECT COUNT(*) FROM ops.sql_script_runs").fetchone()[0] == 18
    checks = con.execute(
        "SELECT check_name, passed, violations FROM ops.validation_results"
    ).fetchall()
    assert checks
    assert all(bool(passed) and violations == 0 for _, passed, violations in checks)

    gold_tables = {
        row[0]
        for row in con.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'gold'"
        ).fetchall()
    }
    assert {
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
    } <= gold_tables
    con.close()


# ---------------------------------------------------------------------------
# Silver current resolution, precedence and forecasts
# ---------------------------------------------------------------------------


def test_source_local_is_current_and_global_precedence() -> None:
    observations = [
        # World Bank old vintage -> superseded.
        _obs(
            "GDP_REAL_GROWTH",
            "world_bank_wdi",
            year=2024,
            value=4.0,
            observation_id="wb-old",
            vintage_date=date(2025, 1, 1),
            snapshot_hash="wb-old-hash",
        ),
        # Same vintage: snapshot_hash tie-break prefers the lexicographically later hash.
        _obs(
            "GDP_REAL_GROWTH",
            "world_bank_wdi",
            year=2024,
            value=4.4,
            observation_id="wb-new-a",
            vintage_date=date(2025, 6, 1),
            snapshot_hash="wb-hash-a",
        ),
        # Same vintage and hash: observation_id tie-break prefers "wb-new-c".
        _obs(
            "GDP_REAL_GROWTH",
            "world_bank_wdi",
            year=2024,
            value=4.5,
            observation_id="wb-new-b",
            vintage_date=date(2025, 6, 1),
            snapshot_hash="wb-hash-z",
        ),
        _obs(
            "GDP_REAL_GROWTH",
            "world_bank_wdi",
            year=2024,
            value=4.6,
            observation_id="wb-new-c",
            vintage_date=date(2025, 6, 1),
            snapshot_hash="wb-hash-z",
        ),
        # IMF has the newest vintage but lower precedence than World Bank.
        _obs(
            "GDP_REAL_GROWTH",
            "imf_weo",
            year=2024,
            value=5.1,
            observation_id="imf-new",
            vintage_date=date(2025, 6, 15),
            snapshot_hash="imf-hash",
        ),
        # Unlisted source ranks last behind configured sources.
        _obs(
            "GDP_REAL_GROWTH",
            "fred",
            year=2024,
            value=9.9,
            observation_id="fred-new",
            vintage_date=date(2025, 7, 1),
            snapshot_hash="fred-hash",
        ),
    ]
    precedence = _precedence("GDP_REAL_GROWTH", "world_bank_wdi", "imf_weo")
    con = _dag(observations, precedence)

    # Every vintage from every source is preserved.
    all_rows = con.execute(
        "SELECT observation_id, value, is_current FROM silver.indicator_observations "
        "ORDER BY observation_id"
    ).fetchall()
    assert len(all_rows) == 6
    assert dict((row[0], row[2]) for row in all_rows) == {
        "wb-old": False,
        "wb-new-a": False,
        "wb-new-b": False,
        "wb-new-c": True,
        "imf-new": True,
        "fred-new": True,
    }

    # Source-local current: one row per source identity (latest vintage/hash/id).
    source_current = con.execute(
        "SELECT source_id, value FROM silver.v_source_current_observations "
        "ORDER BY source_id"
    ).fetchall()
    assert source_current == [
        ("fred", 9.9),
        ("imf_weo", 5.1),
        ("world_bank_wdi", 4.6),
    ]

    # Global current view: configured precedence beats vintage recency.
    current = con.execute(
        "SELECT source_id, value, vintage_date FROM silver.v_current_observations "
        "WHERE indicator_code = 'GDP_REAL_GROWTH'"
    ).fetchall()
    assert current == [("world_bank_wdi", 4.6, date(2025, 6, 1))]

    gold = con.execute(
        "SELECT source_id, value, is_forecast FROM gold.macro_series "
        "WHERE indicator_code = 'GDP_REAL_GROWTH'"
    ).fetchall()
    assert gold == [("world_bank_wdi", 4.6, False)]

    all_vintages = con.execute("SELECT COUNT(*) FROM silver.v_all_vintages").fetchone()[0]
    assert all_vintages == 6

    checks = _validation_checks(con)
    failing = {
        name: result for name, result in checks.items() if not result[0]
    }
    assert failing == {
        "silver_duplicate_identity": (False, 1),
        "silver_source_precedence_exists": (False, 1),
    }
    con.close()


def test_forecasts_are_explicit_and_do_not_overwrite_actuals() -> None:
    observations = [
        _obs(
            "GDP_REAL_GROWTH",
            "imf_weo",
            year=2024,
            value=4.2,
            observation_id="actual-2024",
            is_forecast=False,
            vintage_date=date(2025, 4, 1),
            snapshot_hash="weo-apr",
        ),
        _obs(
            "GDP_REAL_GROWTH",
            "imf_weo",
            year=2024,
            value=5.0,
            observation_id="forecast-old",
            is_forecast=True,
            vintage_date=date(2025, 4, 1),
            snapshot_hash="weo-apr",
        ),
        _obs(
            "GDP_REAL_GROWTH",
            "imf_weo",
            year=2024,
            value=5.4,
            observation_id="forecast-new",
            is_forecast=True,
            vintage_date=date(2025, 10, 1),
            snapshot_hash="weo-oct",
        ),
    ]
    con = _dag(observations)

    is_current = dict(
        con.execute(
            "SELECT observation_id, is_current FROM silver.indicator_observations"
        ).fetchall()
    )
    assert is_current == {
        "actual-2024": True,
        "forecast-old": False,
        "forecast-new": True,
    }
    assert con.execute("SELECT COUNT(*) FROM silver.v_current_observations").fetchone()[0] == 2

    gold_rows = con.execute(
        "SELECT value, is_forecast FROM gold.macro_series "
        "WHERE indicator_code = 'GDP_REAL_GROWTH' ORDER BY is_forecast"
    ).fetchall()
    assert gold_rows == [(4.2, False), (5.4, True)]

    kpi_rows = con.execute(
        "SELECT real_gdp_growth, is_forecast FROM gold.kpi_macro ORDER BY is_forecast"
    ).fetchall()
    assert kpi_rows == [(4.2, False), (5.4, True)]

    checks = _validation_checks(con)
    assert all(passed for passed, _ in checks.values())
    con.close()


# ---------------------------------------------------------------------------
# Full time identity: CY vs FY and frequency separation
# ---------------------------------------------------------------------------


def test_fiscal_and_calendar_identity_never_collapses() -> None:
    observations = [
        _obs(
            "GDP_CURRENT_USD",
            "world_bank_wdi",
            year=2024,
            value=400_000_000_000.0,
            unit="USD",
        ),
        _obs(
            "POPULATION",
            "world_bank_wdi",
            year=2024,
            value=100_000_000.0,
            unit="persons",
        ),
        _obs(
            "GOV_BALANCE_GDP",
            "ministry_finance",
            year=2024,
            basis="FISCAL_YEAR",
            value=-8.0,
            unit="percent_gdp",
        ),
        # Hypothetical calendar-year fiscal observation with the same year number.
        _obs(
            "GOV_BALANCE_GDP",
            "imf_weo",
            year=2024,
            basis="CALENDAR_YEAR",
            value=-5.0,
            unit="percent_gdp",
        ),
        _obs(
            "CPI_INFLATION",
            "capmas",
            year=2024,
            value=28.0,
            unit="percent",
        ),
        # Monthly December 2024 shares the 2024-12-31 period_end with CY2024.
        _obs(
            "CPI_INFLATION",
            "capmas",
            year=2024,
            basis="CALENDAR_MONTH",
            freq="MONTHLY",
            value=25.0,
            unit="percent",
        ),
    ]
    con = _dag(observations)

    macro_rows = con.execute(
        "SELECT indicator_code, calendar_basis, period_start, period_end, fiscal_year, "
        "value, source_id FROM gold.macro_series "
        "WHERE indicator_code = 'GOV_BALANCE_GDP' ORDER BY calendar_basis"
    ).fetchall()
    assert macro_rows == [
        (
            "GOV_BALANCE_GDP",
            "CALENDAR_YEAR",
            date(2024, 1, 1),
            date(2024, 12, 31),
            None,
            -5.0,
            "imf_weo",
        ),
        (
            "GOV_BALANCE_GDP",
            "FISCAL_YEAR",
            date(2023, 7, 1),
            date(2024, 6, 30),
            2024,
            -8.0,
            "ministry_finance",
        ),
    ]

    kpi_rows = con.execute(
        "SELECT freq, calendar_basis, period_start, period_end, fiscal_year, "
        "gdp_current_usd, gdp_per_capita_usd, fiscal_balance_gdp, inflation "
        "FROM gold.kpi_macro ORDER BY freq, calendar_basis"
    ).fetchall()
    by_key = {(row[0], row[1]): row for row in kpi_rows}
    assert len(kpi_rows) == 3

    annual_cy = by_key[("ANNUAL", "CALENDAR_YEAR")]
    assert annual_cy == (
        "ANNUAL",
        "CALENDAR_YEAR",
        date(2024, 1, 1),
        date(2024, 12, 31),
        None,
        400_000_000_000.0,
        4000.0,
        -5.0,
        28.0,
    )
    # FY2024 must not pick up calendar-year GDP by mere year overlap.
    fiscal_fy = by_key[("ANNUAL", "FISCAL_YEAR")]
    assert fiscal_fy == (
        "ANNUAL",
        "FISCAL_YEAR",
        date(2023, 7, 1),
        date(2024, 6, 30),
        2024,
        None,
        None,
        -8.0,
        None,
    )
    monthly = by_key[("MONTHLY", "CALENDAR_MONTH")]
    assert monthly[2:4] == (date(2024, 12, 1), date(2024, 12, 31))
    assert monthly[6] is None
    assert monthly[8] == pytest.approx(25.0)

    checks = _validation_checks(con)
    assert all(passed for passed, _ in checks.values()), checks
    con.close()


# ---------------------------------------------------------------------------
# KPI engine + relationship engine
# ---------------------------------------------------------------------------


def _five_year_universe() -> list[dict[str, Any]]:
    years = list(range(2020, 2025))
    series: dict[str, tuple[str, str, list[float | None]]] = {
        "GDP_REAL_GROWTH": ("world_bank_wdi", "percent", [3.5, 4.2, 6.6, 3.8, 2.9]),
        "CPI_INFLATION": ("capmas", "percent", [5.0, 4.5, 8.5, 25.0, 28.0]),
        "UNEMPLOYMENT_RATE": (
            "world_bank_wdi",
            "percent",
            [8.0, 7.5, 7.2, 7.0, 6.8],
        ),
        "NOMINAL_INTEREST_RATE": ("cbe", "percent", [9.25, 9.25, 11.25, 19.25, 27.25]),
        "EXCHANGE_RATE_EGP_USD": (
            "cbe",
            "EGP_per_USD",
            [15.7, 15.7, 19.2, 30.9, 48.5],
        ),
        "EXPORTS_USD": (
            "world_bank_wdi",
            "USD",
            [30e9, 35e9, 45e9, 50e9, None],
        ),
        "IMPORTS_USD": (
            "world_bank_wdi",
            "USD",
            [50e9, 55e9, 65e9, 70e9, 75e9],
        ),
        "CURRENT_ACCOUNT_GDP": (
            "imf_weo",
            "percent_gdp",
            [-3.5, -4.0, -3.7, -1.2, -0.5],
        ),
        "FDI_NET_INFLOW_USD": (
            "world_bank_wdi",
            "USD",
            [5e9, 6e9, 8e9, 10e9, 12e9],
        ),
        "REMITTANCES_USD": (
            "world_bank_wdi",
            "USD",
            [20e9, 22e9, 25e9, 28e9, 30e9],
        ),
        "GOV_BALANCE_GDP": (
            "ministry_finance",
            "percent_gdp",
            [-7.0, -6.5, -6.0, -7.5, -5.0],
        ),
        "PUBLIC_DEBT_GDP": (
            "imf_weo",
            "percent_gdp",
            [90.0, 95.0, 100.0, 110.0, 105.0],
        ),
        "GDP_CURRENT_USD": (
            "world_bank_wdi",
            "USD",
            [300e9, 330e9, 380e9, 400e9, 420e9],
        ),
        "POPULATION": (
            "world_bank_wdi",
            "persons",
            [100e6, 102e6, 104e6, 106e6, None],
        ),
    }
    observations: list[dict[str, Any]] = []
    for indicator_code, (source_id, unit, values) in series.items():
        for year, value in zip(years, values, strict=True):
            missingness = "OBSERVED" if value is not None else "MISSING_SOURCE"
            observations.append(
                _obs(
                    indicator_code,
                    source_id,
                    year=year,
                    value=value,
                    unit=unit,
                    missingness_code=missingness,
                )
            )
    return observations


def test_kpi_formulas_exact_fisher_and_relationships() -> None:
    observations = _five_year_universe()
    con = _dag(observations)

    row = con.execute(
        "SELECT real_gdp_growth, inflation, unemployment_rate, nominal_interest_rate, "
        "real_interest_rate, exchange_rate_egp_usd, exports_usd, imports_usd, "
        "current_account_gdp, fdi_usd, remittances_usd, fiscal_balance_gdp, "
        "public_debt_gdp, gdp_current_usd, population, gdp_per_capita_usd, "
        "trade_balance_usd, trade_openness_pct, fdi_gdp, remittances_gdp, "
        "exact_ex_post_real_rate "
        "FROM gold.kpi_macro WHERE calendar_basis = 'CALENDAR_YEAR' "
        "AND period_end = DATE '2023-12-31'"
    ).fetchone()
    assert row is not None
    (
        real_gdp_growth,
        inflation,
        unemployment_rate,
        nominal_interest_rate,
        real_interest_rate,
        exchange_rate_egp_usd,
        exports_usd,
        imports_usd,
        current_account_gdp,
        fdi_usd,
        remittances_usd,
        fiscal_balance_gdp,
        public_debt_gdp,
        gdp_current_usd,
        population,
        gdp_per_capita_usd,
        trade_balance_usd,
        trade_openness_pct,
        fdi_gdp,
        remittances_gdp,
        exact_ex_post_real_rate,
    ) = row
    assert real_gdp_growth == pytest.approx(3.8)
    assert inflation == pytest.approx(25.0)
    assert unemployment_rate == pytest.approx(7.0)
    assert nominal_interest_rate == pytest.approx(19.25)
    assert exchange_rate_egp_usd == pytest.approx(30.9)
    assert exports_usd == pytest.approx(50e9)
    assert imports_usd == pytest.approx(70e9)
    assert current_account_gdp == pytest.approx(-1.2)
    assert fdi_usd == pytest.approx(10e9)
    assert remittances_usd == pytest.approx(28e9)
    assert fiscal_balance_gdp == pytest.approx(-7.5)
    assert public_debt_gdp == pytest.approx(110.0)
    assert gdp_current_usd == pytest.approx(400e9)
    assert population == pytest.approx(106e6)
    # Primary real rate = nominal - inflation.
    assert real_interest_rate == pytest.approx(19.25 - 25.0)
    assert real_interest_rate == pytest.approx(-5.75)
    # Exact ex-post Fisher-style rate is computed and labelled separately.
    assert exact_ex_post_real_rate == pytest.approx((1.1925 / 1.25 - 1.0) * 100.0)
    assert exact_ex_post_real_rate == pytest.approx(-4.6)
    assert gdp_per_capita_usd == pytest.approx(400e9 / 106e6)
    assert trade_balance_usd == pytest.approx(50e9 - 70e9)
    assert trade_openness_pct == pytest.approx((50e9 + 70e9) / 400e9 * 100.0)
    assert fdi_gdp == pytest.approx(10e9 / 400e9 * 100.0)
    assert remittances_gdp == pytest.approx(28e9 / 400e9 * 100.0)

    # Missing operands yield NULL, never zero or interpolation.
    missing_row = con.execute(
        "SELECT gdp_current_usd, population, gdp_per_capita_usd, exports_usd, "
        "trade_balance_usd, trade_openness_pct, fdi_gdp, remittances_gdp, "
        "real_interest_rate, exact_ex_post_real_rate "
        "FROM gold.kpi_macro WHERE period_end = DATE '2024-12-31'"
    ).fetchone()
    assert missing_row is not None
    assert missing_row[0] == pytest.approx(420e9)
    assert missing_row[1] is None
    assert missing_row[2] is None
    assert missing_row[3] is None
    assert missing_row[4] is None
    assert missing_row[5] is None
    assert missing_row[6] == pytest.approx(12e9 / 420e9 * 100.0)
    assert missing_row[7] == pytest.approx(30e9 / 420e9 * 100.0)
    assert missing_row[8] == pytest.approx(27.25 - 28.0)
    assert missing_row[9] == pytest.approx((1.2725 / 1.28 - 1.0) * 100.0)

    # Relationships: pairwise complete observations only, no interpolation.
    relationships = {
        row[0]: row
        for row in con.execute(
            "SELECT relationship_name, indicator_x, indicator_y, freq, calendar_basis, "
            "is_forecast, date_range_start, date_range_end, paired_observation_count, "
            "correlation, missingness_treatment, source_resolution "
            "FROM gold.relationship_correlations"
        ).fetchall()
    }
    assert set(relationships) == {
        "gdp_growth_vs_inflation",
        "inflation_vs_real_interest_rate",
        "exchange_rate_change_vs_inflation",
        "fiscal_balance_vs_debt",
        "exports_vs_gdp_growth",
        "imports_vs_gdp_growth",
    }
    gdp_growth = [3.5, 4.2, 6.6, 3.8, 2.9]
    inflation = [5.0, 4.5, 8.5, 25.0, 28.0]
    nominal = [9.25, 9.25, 11.25, 19.25, 27.25]
    real_rates = [n - i for n, i in zip(nominal, inflation, strict=True)]
    exports = [30e9, 35e9, 45e9, 50e9]
    fx = [15.7, 15.7, 19.2, 30.9, 48.5]
    fx_changes = [(fx[i] / fx[i - 1] - 1.0) * 100.0 for i in range(1, 5)]

    gdp_inf = relationships["gdp_growth_vs_inflation"]
    assert gdp_inf[1:4] == ("GDP_REAL_GROWTH", "CPI_INFLATION", "ANNUAL")
    assert gdp_inf[4:10] == (
        "CALENDAR_YEAR",
        False,
        date(2020, 1, 1),
        date(2024, 12, 31),
        5,
        pytest.approx(statistics.correlation(gdp_growth, inflation)),
    )
    assert gdp_inf[10] == "PAIRWISE_COMPLETE_NO_INTERPOLATION"
    assert gdp_inf[11] == "GLOBAL_CURRENT_PRECEDENCE_WITH_DERIVED_KPIS"

    inflation_real = relationships["inflation_vs_real_interest_rate"]
    assert inflation_real[1:3] == ("CPI_INFLATION", "REAL_INTEREST_RATE")
    assert inflation_real[8] == 5
    assert inflation_real[9] == pytest.approx(statistics.correlation(inflation, real_rates))

    fx_inflation = relationships["exchange_rate_change_vs_inflation"]
    assert fx_inflation[1:3] == ("EXCHANGE_RATE_EGP_USD_CHANGE_PCT", "CPI_INFLATION")
    assert fx_inflation[6:10] == (
        date(2021, 1, 1),
        date(2024, 12, 31),
        4,
        pytest.approx(statistics.correlation(fx_changes, inflation[1:])),
    )

    exports_growth = relationships["exports_vs_gdp_growth"]
    assert exports_growth[6:10] == (
        date(2020, 1, 1),
        date(2023, 12, 31),
        4,
        pytest.approx(statistics.correlation(exports, gdp_growth[:4])),
    )

    fiscal_debt = relationships["fiscal_balance_vs_debt"]
    assert fiscal_debt[8] == 5
    assert fiscal_debt[9] == pytest.approx(
        statistics.correlation(
            [-7.0, -6.5, -6.0, -7.5, -5.0],
            [90.0, 95.0, 100.0, 110.0, 105.0],
        )
    )

    imports_growth = relationships["imports_vs_gdp_growth"]
    assert imports_growth[8] == 5
    assert imports_growth[9] == pytest.approx(
        statistics.correlation([50e9, 55e9, 65e9, 70e9, 75e9], gdp_growth)
    )

    # Rolling correlations: windows 3 and 5 over paired-complete observations.
    rolling = con.execute(
        "SELECT window_periods, window_end, date_range_start, date_range_end, "
        "paired_observation_count, rolling_correlation, missingness_treatment, "
        "source_resolution FROM gold.relationship_rolling_correlations "
        "WHERE relationship_name = 'gdp_growth_vs_inflation' "
        "ORDER BY window_periods, window_end"
    ).fetchall()
    assert len(rolling) == 4
    rolling_by_key = {(row[0], row[1]): row for row in rolling}
    assert set(rolling_by_key) == {
        (3, date(2022, 12, 31)),
        (3, date(2023, 12, 31)),
        (3, date(2024, 12, 31)),
        (5, date(2024, 12, 31)),
    }
    last_three = rolling_by_key[(3, date(2024, 12, 31))]
    assert last_three[2:6] == (
        date(2022, 1, 1),
        date(2024, 12, 31),
        3,
        pytest.approx(
            statistics.correlation(gdp_growth[-3:], inflation[-3:])
        ),
    )
    assert last_three[6] == "PAIRWISE_COMPLETE_NO_INTERPOLATION"
    assert last_three[7] == "GLOBAL_CURRENT_PRECEDENCE_WITH_DERIVED_KPIS"
    window_five = rolling_by_key[(5, date(2024, 12, 31))]
    assert window_five[4] == 5
    assert window_five[5] == pytest.approx(
        statistics.correlation(gdp_growth, inflation)
    )

    exports_rolling = con.execute(
        "SELECT window_periods, window_end, paired_observation_count "
        "FROM gold.relationship_rolling_correlations "
        "WHERE relationship_name = 'exports_vs_gdp_growth' "
        "ORDER BY window_periods, window_end"
    ).fetchall()
    assert exports_rolling == [
        (3, date(2022, 12, 31), 3),
        (3, date(2023, 12, 31), 3),
    ]

    checks = _validation_checks(con)
    assert all(passed for passed, _ in checks.values()), checks
    con.close()


def test_exact_fisher_rate_is_null_when_denominator_is_zero() -> None:
    observations = [
        _obs("NOMINAL_INTEREST_RATE", "cbe", year=2024, value=5.0),
        _obs("CPI_INFLATION", "capmas", year=2024, value=-100.0),
    ]
    con = _dag(observations)
    row = con.execute(
        "SELECT nominal_interest_rate, inflation, real_interest_rate, "
        "exact_ex_post_real_rate FROM gold.kpi_macro"
    ).fetchone()
    assert row == (5.0, -100.0, 105.0, None)
    checks = _validation_checks(con)
    assert all(passed for passed, _ in checks.values()), checks
    con.close()


# ---------------------------------------------------------------------------
# Validation assertions detect tampering
# ---------------------------------------------------------------------------


def _mini_valid_observations() -> list[dict[str, Any]]:
    return [
        _obs("NOMINAL_INTEREST_RATE", "cbe", year=2024, value=19.25),
        _obs("CPI_INFLATION", "capmas", year=2024, value=25.0),
    ]


def test_validation_detects_real_interest_rate_tampering() -> None:
    con = _dag(_mini_valid_observations())
    assert all(passed for passed, _ in _validation_checks(con).values())

    con.execute("UPDATE gold.kpi_macro SET real_interest_rate = real_interest_rate + 1.5")
    checks = _validation_checks(con)
    assert checks["gold_real_interest_rate_formula"] == (False, 1)
    assert checks["gold_kpi_macro_duplicate_pk"] == (True, 0)
    con.close()


def test_validation_detects_fiscal_calendar_tampering() -> None:
    con = _dag(_mini_valid_observations())
    con.execute("UPDATE gold.kpi_macro SET fiscal_year = 2024")
    checks = _validation_checks(con)
    assert checks["gold_fiscal_calendar_separation"] == (False, 1)
    con.close()


def test_validation_detects_invalid_periods_and_current_resolution() -> None:
    con = _dag(_mini_valid_observations())
    con.execute(
        "UPDATE silver.indicator_observations SET period_end = DATE '2019-01-01' "
        "WHERE source_id = 'capmas'"
    )
    checks = _validation_checks(con)
    assert checks["silver_invalid_period_bounds"] == (False, 1)
    con.close()

    con = _dag(_mini_valid_observations())
    con.execute("UPDATE silver.indicator_observations SET is_current = FALSE")
    checks = _validation_checks(con)
    assert checks["silver_source_local_current_resolution"] == (False, 2)
    con.close()


# ---------------------------------------------------------------------------
# Phase 4: revisions, rebasing, conflicts, FX regimes, coverage and FY edges
# ---------------------------------------------------------------------------


def _assert_valid(con: duckdb.DuckDBPyConnection) -> None:
    checks = _validation_checks(con)
    failing = {name: result for name, result in checks.items() if not result[0]}
    assert failing == {}


def _run_sql_script(con: duckdb.DuckDBPyConnection, relative_path: str) -> None:
    con.execute((SQL_DIR / relative_path).read_text(encoding="utf-8"))


def _monthly_obs(
    indicator_code: str,
    source_id: str,
    *,
    year: int,
    month: int,
    value: float | None,
    is_forecast: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    start = date(year, month, 1)
    end = (start + timedelta(days=32)).replace(day=1) - timedelta(days=1)
    return _obs(
        indicator_code,
        source_id,
        period_start=start,
        period_end=end,
        freq="MONTHLY",
        basis="CALENDAR_MONTH",
        value=value,
        is_forecast=is_forecast,
        **kwargs,
    )


def _quarterly_obs(
    indicator_code: str,
    source_id: str,
    *,
    quarter: int,
    value: float,
    year: int | None = None,
    fiscal_year: int | None = None,
    basis: str = "CALENDAR_QUARTER",
    **kwargs: Any,
) -> dict[str, Any]:
    if basis == "FISCAL_QUARTER":
        assert fiscal_year is not None
        start_year = fiscal_year if quarter >= 3 else fiscal_year - 1
        start_month = (7 + 3 * (quarter - 1) - 1) % 12 + 1
    else:
        assert year is not None
        start_year = year
        start_month = 3 * (quarter - 1) + 1
    start = date(start_year, start_month, 1)
    end = (start + timedelta(days=95)).replace(day=1) - timedelta(days=1)
    return _obs(
        indicator_code,
        source_id,
        period_start=start,
        period_end=end,
        freq="QUARTERLY",
        basis=basis,
        fiscal_year=fiscal_year,
        value=value,
        **kwargs,
    )


def test_revisions_diff_vintages_classes_and_sources() -> None:
    v1 = date(2025, 1, 1)
    v2 = date(2025, 6, 1)
    observations: list[dict[str, Any]] = []

    wb_revisions: list[tuple[int, float, float | None]] = [
        (2018, 100.0, 100.5),
        (2019, 100.0, 102.0),
        (2020, 100.0, 107.0),
        (2021, 100.0, 115.0),
        (2022, 100.0, 100.0),
        (2023, 0.0, 5.0),
        (2024, 10.0, None),
    ]
    for year, old, new in wb_revisions:
        observations.append(
            _obs(
                "MONEY_BROAD_GDP",
                "world_bank_wdi",
                year=year,
                value=old,
                unit="percent_gdp",
                vintage_date=v1,
                snapshot_hash=f"wb-v1-{year}",
            )
        )
        observations.append(
            _obs(
                "MONEY_BROAD_GDP",
                "world_bank_wdi",
                year=year,
                value=new,
                unit="percent_gdp",
                vintage_date=v2,
                snapshot_hash=f"wb-v2-{year}",
                missingness_code="OBSERVED" if new is not None else "MISSING_SOURCE",
            )
        )

    # A different source with its own vintages stays independent.
    for vintage, value in ((v1, 90.0), (v2, 91.0)):
        observations.append(
            _obs(
                "MONEY_BROAD_GDP",
                "imf_weo",
                year=2018,
                value=value,
                unit="percent_gdp",
                vintage_date=vintage,
                snapshot_hash=f"imf-{vintage.isoformat()}",
            )
        )

    # Actuals and forecasts are separate revision partitions even at the same period.
    for vintage, actual, forecast in ((v1, 4.0, 4.0), (v2, 4.1, 4.5)):
        for is_forecast, value in ((False, actual), (True, forecast)):
            observations.append(
                _obs(
                    "GDP_REAL_GROWTH",
                    "imf_weo",
                    year=2024,
                    value=value,
                    unit="percent",
                    is_forecast=is_forecast,
                    vintage_date=vintage,
                    snapshot_hash=f"gdp-{vintage.isoformat()}",
                )
            )

    con = _dag(observations)
    rows = con.execute(
        "SELECT indicator_code, source_id, is_forecast, period_start, vintage_date, "
        "value, previous_vintage, previous_value, absolute_change, relative_change, "
        "revision_class FROM gold.revisions"
    ).fetchall()
    by_key = {(row[0], row[1], row[2], row[3]): row for row in rows}

    expected: dict[tuple[str, str, bool, date], tuple[Any, ...]] = {
        ("MONEY_BROAD_GDP", "world_bank_wdi", False, date(2018, 1, 1)): (
            v2, 100.5, v1, 100.0, 0.5, 0.005, "NEGLIGIBLE",
        ),
        ("MONEY_BROAD_GDP", "world_bank_wdi", False, date(2019, 1, 1)): (
            v2, 102.0, v1, 100.0, 2.0, 0.02, "MINOR",
        ),
        ("MONEY_BROAD_GDP", "world_bank_wdi", False, date(2020, 1, 1)): (
            v2, 107.0, v1, 100.0, 7.0, 0.07, "MATERIAL",
        ),
        ("MONEY_BROAD_GDP", "world_bank_wdi", False, date(2021, 1, 1)): (
            v2, 115.0, v1, 100.0, 15.0, 0.15, "MAJOR",
        ),
        ("MONEY_BROAD_GDP", "world_bank_wdi", False, date(2023, 1, 1)): (
            v2, 5.0, v1, 0.0, 5.0, None, "UNCLASSIFIED",
        ),
        ("MONEY_BROAD_GDP", "world_bank_wdi", False, date(2024, 1, 1)): (
            v2, None, v1, 10.0, None, None, "UNCLASSIFIED",
        ),
        ("MONEY_BROAD_GDP", "imf_weo", False, date(2018, 1, 1)): (
            v2, 91.0, v1, 90.0, 1.0, 1.0 / 90.0, "MINOR",
        ),
        ("GDP_REAL_GROWTH", "imf_weo", False, date(2024, 1, 1)): (
            v2, 4.1, v1, 4.0, 0.1, 0.025, "MINOR",
        ),
        ("GDP_REAL_GROWTH", "imf_weo", True, date(2024, 1, 1)): (
            v2, 4.5, v1, 4.0, 0.5, 0.125, "MAJOR",
        ),
    }
    assert set(by_key) == set(expected)
    assert ("MONEY_BROAD_GDP", "world_bank_wdi", False, date(2022, 1, 1)) not in by_key

    for key, exp in expected.items():
        row = by_key[key]
        vintage, value, prev_vintage, prev_value, abs_change, rel_change, rev_class = exp
        assert row[4] == vintage
        assert row[5] == value
        assert row[6] == prev_vintage
        assert row[7] == prev_value
        if abs_change is None:
            assert row[8] is None
        else:
            assert row[8] == pytest.approx(abs_change)
        if rel_change is None:
            assert row[9] is None
        else:
            assert row[9] == pytest.approx(rel_change)
        assert row[10] == rev_class

    _assert_valid(con)

    con.execute(
        "UPDATE gold.revisions SET revision_class = 'MAJOR' "
        "WHERE indicator_code = 'MONEY_BROAD_GDP' AND source_id = 'world_bank_wdi' "
        "AND period_start = DATE '2018-01-01'"
    )
    con.execute(
        "UPDATE gold.revisions SET absolute_change = absolute_change + 1 "
        "WHERE indicator_code = 'MONEY_BROAD_GDP' AND source_id = 'world_bank_wdi' "
        "AND period_start = DATE '2019-01-01'"
    )
    checks = _validation_checks(con)
    assert checks["gold_revision_classification"] == (False, 1)
    assert checks["gold_revision_diff_consistency"] == (False, 1)
    con.close()


def test_revisions_pick_highest_snapshot_hash_for_same_vintage() -> None:
    v1 = date(2025, 1, 1)
    v2 = date(2025, 6, 1)
    observations = [
        _obs(
            "MONEY_BROAD_GDP",
            "world_bank_wdi",
            year=2024,
            value=100.0,
            unit="percent_gdp",
            vintage_date=v1,
            snapshot_hash="hash-a",
            observation_id="obs-a",
        ),
        _obs(
            "MONEY_BROAD_GDP",
            "world_bank_wdi",
            year=2024,
            value=105.0,
            unit="percent_gdp",
            vintage_date=v1,
            snapshot_hash="hash-b",
            observation_id="obs-b",
        ),
        _obs(
            "MONEY_BROAD_GDP",
            "world_bank_wdi",
            year=2024,
            value=110.0,
            unit="percent_gdp",
            vintage_date=v2,
            snapshot_hash="hash-c",
            observation_id="obs-c",
        ),
    ]
    con = _dag(observations)
    rows = con.execute(
        "SELECT vintage_date, previous_value, value, absolute_change "
        "FROM gold.revisions"
    ).fetchall()
    assert rows == [(v2, 105.0, 110.0, 5.0)]
    con.close()


def test_rebase_events_cover_vintage_period_boundary_and_source_splice() -> None:
    v1 = date(2025, 1, 1)
    v2 = date(2025, 6, 1)
    observations = [
        # VINTAGE_REBASE: same source period changes base year across vintages.
        _obs(
            "GDP_CURRENT_USD", "world_bank_wdi", year=2024, value=400e9, unit="USD",
            base_year=2015, vintage_date=v1, snapshot_hash="gdp-v1",
        ),
        _obs(
            "GDP_CURRENT_USD", "world_bank_wdi", year=2024, value=450e9, unit="USD",
            base_year=2021, vintage_date=v2, snapshot_hash="gdp-v2",
        ),
        # PERIOD_BOUNDARY_REBASE: adjacent periods, same source, base changes.
        _obs(
            "GDP_REAL_GROWTH", "world_bank_wdi", year=2023, value=4.0, unit="percent",
            base_year=2015, vintage_date=v1, snapshot_hash="growth-2023",
        ),
        _obs(
            "GDP_REAL_GROWTH", "world_bank_wdi", year=2024, value=5.0, unit="percent",
            base_year=2021, vintage_date=v1, snapshot_hash="growth-2024",
        ),
        # SOURCE_SPLICE_REBASE: adjacent periods from different sources, base changes.
        _obs(
            "GOV_BALANCE_GDP", "imf_weo", year=2023, value=-5.0, unit="percent_gdp",
            base_year=2015, vintage_date=v1, snapshot_hash="fiscal-2023",
        ),
        _obs(
            "GOV_BALANCE_GDP", "ministry_finance", year=2024, value=-4.0,
            unit="percent_gdp", base_year=2021, vintage_date=v1,
            snapshot_hash="fiscal-2024",
        ),
        # Source change with the same base year must NOT emit an event.
        _obs(
            "EXPORTS_USD", "world_bank_wdi", year=2023, value=30e9, unit="USD",
            base_year=2015,
        ),
        _obs(
            "EXPORTS_USD", "imf_weo", year=2024, value=40e9, unit="USD",
            base_year=2015,
        ),
    ]
    con = _dag(observations)
    rows = con.execute(
        "SELECT event_type, event_code, indicator_code, period_start, "
        "previous_base_year, new_base_year, previous_source_id, new_source_id, "
        "previous_vintage_date, new_vintage_date "
        "FROM gold.rebase_events ORDER BY event_type"
    ).fetchall()
    assert rows == [
        (
            "PERIOD_BOUNDARY_REBASE", "REBASE_EVENT", "GDP_REAL_GROWTH",
            date(2024, 1, 1), 2015, 2021, "world_bank_wdi", "world_bank_wdi", v1, v1,
        ),
        (
            "SOURCE_SPLICE_REBASE", "REBASE_EVENT", "GOV_BALANCE_GDP",
            date(2024, 1, 1), 2015, 2021, "imf_weo", "ministry_finance", v1, v1,
        ),
        (
            "VINTAGE_REBASE", "REBASE_EVENT", "GDP_CURRENT_USD",
            date(2024, 1, 1), 2015, 2021, "world_bank_wdi", "world_bank_wdi", v1, v2,
        ),
    ]
    _assert_valid(con)

    con.execute(
        "UPDATE gold.rebase_events SET event_code = 'BROKEN' "
        "WHERE event_type = 'PERIOD_BOUNDARY_REBASE'"
    )
    checks = _validation_checks(con)
    assert checks["gold_rebase_event_validity"] == (False, 1)
    con.close()


def test_source_conflicts_respect_tolerances_and_recompute_after_policy_change() -> None:
    observations = [
        # CPI 2018: beyond absolute tolerance, within relative tolerance -> no conflict.
        _obs("CPI_INFLATION", "capmas", year=2018, value=100.0, unit="percent"),
        _obs("CPI_INFLATION", "imf_weo", year=2018, value=100.4, unit="percent"),
        # CPI 2019: relative difference large, absolute difference within tolerance -> no conflict.
        _obs("CPI_INFLATION", "capmas", year=2019, value=0.0, unit="percent"),
        _obs("CPI_INFLATION", "imf_weo", year=2019, value=0.0000005, unit="percent"),
        # CPI 2020: beyond both tolerances -> conflict.
        _obs("CPI_INFLATION", "capmas", year=2020, value=10.0, unit="percent"),
        _obs("CPI_INFLATION", "imf_weo", year=2020, value=10.2, unit="percent"),
        # CPI 2021: identical values -> no conflict.
        _obs("CPI_INFLATION", "capmas", year=2021, value=10.0, unit="percent"),
        _obs("CPI_INFLATION", "imf_weo", year=2021, value=10.0, unit="percent"),
        # GDP 2024: within relative tolerance despite large absolute difference.
        _obs("GDP_CURRENT_USD", "world_bank_wdi", year=2024, value=400e9, unit="USD"),
        _obs("GDP_CURRENT_USD", "imf_weo", year=2024, value=401e9, unit="USD"),
        # Exports 2024: beyond both tolerances -> conflict.
        _obs("EXPORTS_USD", "world_bank_wdi", year=2024, value=30e9, unit="USD"),
        _obs("EXPORTS_USD", "imf_weo", year=2024, value=40e9, unit="USD"),
    ]
    precedence = (
        _precedence("CPI_INFLATION", "capmas", "imf_weo")
        + _precedence("GDP_CURRENT_USD", "world_bank_wdi", "imf_weo")
        + _precedence("EXPORTS_USD", "world_bank_wdi", "imf_weo")
    )
    con = _dag(observations, precedence)

    rows = con.execute(
        "SELECT indicator_code, period_start, preferred_source_id, preferred_value, "
        "conflicting_source_id, conflicting_value, absolute_difference, "
        "relative_difference, status, is_forecast "
        "FROM gold.source_conflicts ORDER BY indicator_code"
    ).fetchall()
    assert len(rows) == 2
    cpi = rows[0]
    assert cpi[:2] == ("CPI_INFLATION", date(2020, 1, 1))
    assert cpi[2] == "capmas"
    assert cpi[3] == pytest.approx(10.0)
    assert cpi[4] == "imf_weo"
    assert cpi[5] == pytest.approx(10.2)
    assert cpi[6] == pytest.approx(0.2)
    assert cpi[7] == pytest.approx(0.2 / 10.2)
    assert cpi[8:] == ("REVIEW", False)

    exports = rows[1]
    assert exports[:2] == ("EXPORTS_USD", date(2024, 1, 1))
    assert exports[2] == "world_bank_wdi"
    assert exports[3] == pytest.approx(30e9)
    assert exports[4] == "imf_weo"
    assert exports[5] == pytest.approx(40e9)
    assert exports[6] == pytest.approx(10e9)
    assert exports[7] == pytest.approx(0.25)
    assert exports[8:] == ("REVIEW", False)

    # Losing observations stay in Silver; Gold uses the preferred source only.
    assert con.execute(
        "SELECT COUNT(*) FROM silver.indicator_observations"
    ).fetchone()[0] == 12
    assert con.execute(
        "SELECT value FROM gold.macro_series "
        "WHERE indicator_code = 'CPI_INFLATION' AND period_end = DATE '2020-12-31'"
    ).fetchone() == (10.0,)
    _assert_valid(con)

    # Widening relative tolerance suppresses all conflicts.
    con.execute(
        "UPDATE ops.conflict_policy SET relative_tolerance = 0.5 WHERE policy_id = 1"
    )
    _run_sql_script(con, "30_gold/025_source_conflicts.sql")
    assert con.execute("SELECT COUNT(*) FROM gold.source_conflicts").fetchone()[0] == 0

    # Tightening relative tolerance surfaces the near-tolerance disagreements.
    con.execute(
        "UPDATE ops.conflict_policy SET relative_tolerance = 0.001 WHERE policy_id = 1"
    )
    _run_sql_script(con, "30_gold/025_source_conflicts.sql")
    conflict_keys = con.execute(
        "SELECT indicator_code, period_start FROM gold.source_conflicts "
        "ORDER BY indicator_code, period_start"
    ).fetchall()
    assert conflict_keys == [
        ("CPI_INFLATION", date(2018, 1, 1)),
        ("CPI_INFLATION", date(2020, 1, 1)),
        ("EXPORTS_USD", date(2024, 1, 1)),
        ("GDP_CURRENT_USD", date(2024, 1, 1)),
    ]
    _assert_valid(con)

    con.execute(
        "UPDATE gold.source_conflicts SET status = 'BROKEN' "
        "WHERE indicator_code = 'EXPORTS_USD'"
    )
    checks = _validation_checks(con)
    assert checks["gold_source_conflict_validity"] == (False, 1)
    con.close()


def test_fx_regimes_sync_and_validation_tampering() -> None:
    app = load_app_config()
    con = _dag(_mini_valid_observations(), fx_regimes=app.fx_regimes)
    rows = con.execute(
        "SELECT regime_id, start_date, end_date, label, description "
        "FROM gold.fx_regimes ORDER BY start_date"
    ).fetchall()
    assert len(rows) == 15
    assert rows[0] == (
        "EG_FX_1960_1971",
        date(1960, 1, 1),
        date(1971, 8, 31),
        "FIXED_OR_PEGGED",
        "Sterling/US dollar peg era.",
    )
    assert rows[-1] == (
        "EG_FX_2024_PRESENT",
        date(2024, 3, 7),
        None,
        "FLOAT",
        "Float after the March 2024 exchange-rate liberalization.",
    )
    assert con.execute(
        "(SELECT * FROM silver.fx_regimes EXCEPT SELECT * FROM gold.fx_regimes)"
    ).fetchall() == []
    assert con.execute(
        "(SELECT * FROM gold.fx_regimes EXCEPT SELECT * FROM silver.fx_regimes)"
    ).fetchall() == []
    _assert_valid(con)
    con.close()

    def fresh() -> duckdb.DuckDBPyConnection:
        return _dag(_mini_valid_observations(), fx_regimes=app.fx_regimes)

    con = fresh()
    con.execute(
        "UPDATE gold.fx_regimes SET label = 'BOGUS' "
        "WHERE regime_id = 'EG_FX_1960_1971'"
    )
    checks = _validation_checks(con)
    assert checks["fx_regime_valid_label"] == (False, 1)
    assert checks["gold_fx_regimes_match_silver"] == (False, 2)
    con.close()

    con = fresh()
    con.execute(
        "UPDATE gold.fx_regimes SET start_date = DATE '1971-08-31' "
        "WHERE regime_id = 'EG_FX_1971_1973'"
    )
    checks = _validation_checks(con)
    assert checks["fx_regime_non_overlapping"] == (False, 1)
    con.close()

    con = fresh()
    con.execute(
        "UPDATE gold.fx_regimes SET end_date = DATE '1959-12-31' "
        "WHERE regime_id = 'EG_FX_1960_1971'"
    )
    checks = _validation_checks(con)
    assert checks["fx_regime_valid_dates"] == (False, 1)
    con.close()

    con = fresh()
    con.execute(
        "UPDATE gold.fx_regimes SET description = 'changed' "
        "WHERE regime_id = 'EG_FX_1960_1971'"
    )
    checks = _validation_checks(con)
    assert checks["fx_regime_valid_label"] == (True, 0)
    assert checks["fx_regime_valid_dates"] == (True, 0)
    assert checks["fx_regime_non_overlapping"] == (True, 0)
    assert checks["gold_fx_regimes_match_silver"] == (False, 2)
    con.close()


def test_coverage_completeness_freshness_and_tampering() -> None:
    as_of = date(2024, 7, 16)
    observations: list[dict[str, Any]] = []

    # Full year: Jan-Jun actuals, Jul-Dec forecasts -> 100%, 6/6 actual/forecast split.
    for month in range(1, 13):
        observations.append(
            _monthly_obs(
                "MONEY_BROAD_GDP", "cbe", year=2024, month=month,
                value=float(month), unit="percent_gdp", is_forecast=month >= 7,
            )
        )
    # 4 of 5 months with a one-period gap -> YELLOW coverage, YELLOW freshness.
    for month, value in ((1, 30e9), (2, 31e9), (4, 32e9), (5, 33e9)):
        observations.append(
            _monthly_obs(
                "FOREIGN_RESERVES_USD", "cbe", year=2024, month=month,
                value=value, unit="USD",
            )
        )
    # Sparse two-source series -> RED, 4-period gap, multiple source ids.
    observations.append(
        _monthly_obs(
            "REMITTANCES_USD", "imf_weo", year=2024, month=1,
            value=20e9, unit="USD",
        )
    )
    observations.append(
        _monthly_obs(
            "REMITTANCES_USD", "world_bank_wdi", year=2024, month=6,
            value=25e9, unit="USD",
        )
    )
    # Forecast-only quarter of the year -> GREEN coverage, RED freshness.
    for month in (1, 2, 3):
        observations.append(
            _monthly_obs(
                "FDI_NET_INFLOW_USD", "world_bank_wdi", year=2024, month=month,
                value=5e9 + month, unit="USD", is_forecast=True,
            )
        )
    # Annual span of three years guards the non-monthly expected-period formula.
    for year, value in ((2021, 3.0), (2022, 4.0), (2023, 5.0)):
        observations.append(
            _obs(
                "GDP_REAL_GROWTH", "world_bank_wdi", year=year, value=value,
                unit="percent",
            )
        )

    con = _dag(observations, as_of_date=as_of)
    rows = con.execute(
        "SELECT indicator_code, freq, calendar_basis, first_period_start, "
        "last_period_end, observed_periods, expected_periods, coverage_pct, max_gap, "
        "actual_observed_periods, actual_expected_periods, actual_coverage_pct, "
        "forecast_observed_periods, forecast_expected_periods, forecast_coverage_pct, "
        "coverage_badge, source_ids, latest_observation_period_end, "
        "reporting_lag_days, freshness_badge, as_of_date, green_max_days, "
        "yellow_max_days FROM gold.coverage"
    ).fetchall()
    by_indicator = {row[0]: row for row in rows}
    assert set(by_indicator) == {
        "MONEY_BROAD_GDP",
        "FOREIGN_RESERVES_USD",
        "REMITTANCES_USD",
        "FDI_NET_INFLOW_USD",
        "GDP_REAL_GROWTH",
    }

    money = by_indicator["MONEY_BROAD_GDP"]
    assert money[:2] == ("MONEY_BROAD_GDP", "MONTHLY")
    assert money[2:6] == ("CALENDAR_MONTH", date(2024, 1, 1), date(2024, 12, 31), 12)
    assert money[6] == 12
    assert money[7] == pytest.approx(100.0)
    assert money[8] == 0
    assert money[9:15] == (6, 12, pytest.approx(50.0), 6, 12, pytest.approx(50.0))
    assert money[15] == "GREEN"
    assert money[16] == "cbe"
    assert money[17] == date(2024, 6, 30)
    assert money[18] == 16
    assert money[19] == "GREEN"
    assert money[20:] == (as_of, 45, 90)

    reserves = by_indicator["FOREIGN_RESERVES_USD"]
    assert reserves[3:9] == (
        date(2024, 1, 1), date(2024, 5, 31), 4, 5, pytest.approx(80.0), 1,
    )
    assert reserves[9:15] == (4, 5, pytest.approx(80.0), 0, 5, pytest.approx(0.0))
    assert reserves[15] == "YELLOW"
    assert reserves[16] == "cbe"
    assert reserves[17:21] == (date(2024, 5, 31), 46, "YELLOW", as_of)
    assert reserves[21:] == (45, 90)

    remittances = by_indicator["REMITTANCES_USD"]
    assert remittances[3:9] == (
        date(2024, 1, 1), date(2024, 6, 30), 2, 6,
        pytest.approx(100.0 * 2 / 6), 4,
    )
    assert remittances[9:15] == (
        2, 6, pytest.approx(100.0 * 2 / 6), 0, 6, pytest.approx(0.0),
    )
    assert remittances[15] == "RED"
    assert remittances[16] == "imf_weo,world_bank_wdi"
    assert remittances[17:21] == (date(2024, 6, 30), 16, "GREEN", as_of)

    fdi = by_indicator["FDI_NET_INFLOW_USD"]
    assert fdi[3:9] == (
        date(2024, 1, 1), date(2024, 3, 31), 3, 3, pytest.approx(100.0), 0,
    )
    assert fdi[9:15] == (0, 3, pytest.approx(0.0), 3, 3, pytest.approx(100.0))
    assert fdi[15] == "GREEN"
    assert fdi[16] == "world_bank_wdi"
    assert fdi[17] == date(2024, 3, 31)
    assert fdi[18] == 107
    assert fdi[19] == "RED"
    assert fdi[20:] == (as_of, 45, 90)

    annual = by_indicator["GDP_REAL_GROWTH"]
    assert annual[1:2] == ("ANNUAL",)
    assert annual[2] == "CALENDAR_YEAR"
    assert annual[3:9] == (
        date(2021, 1, 1), date(2023, 12, 31), 3, 3, pytest.approx(100.0), 0,
    )
    assert annual[9:15] == (3, 3, pytest.approx(100.0), 0, 3, pytest.approx(0.0))
    assert annual[15:21] == (
        "GREEN", "world_bank_wdi", date(2023, 12, 31), 198, "GREEN", as_of,
    )
    assert annual[21:] == (450, 700)
    _assert_valid(con)

    # Tamper each coverage dimension in turn, on rows not yet tampered.
    con.execute(
        "UPDATE gold.coverage SET expected_periods = expected_periods + 1 "
        "WHERE indicator_code = 'MONEY_BROAD_GDP'"
    )
    assert _validation_checks(con)["gold_coverage_expected_periods"] == (False, 1)

    con.execute(
        "UPDATE gold.coverage SET max_gap = max_gap + 1 "
        "WHERE indicator_code = 'FOREIGN_RESERVES_USD'"
    )
    assert _validation_checks(con)["gold_coverage_max_gap"] == (False, 1)

    con.execute(
        "UPDATE gold.coverage SET actual_observed_periods = actual_observed_periods + 1 "
        "WHERE indicator_code = 'FDI_NET_INFLOW_USD'"
    )
    assert _validation_checks(con)["gold_coverage_actual_forecast"] == (False, 1)

    con.execute(
        "UPDATE gold.coverage SET coverage_badge = 'RED' "
        "WHERE indicator_code = 'GDP_REAL_GROWTH'"
    )
    assert _validation_checks(con)["gold_coverage_coverage_badge"] == (False, 1)

    con.execute(
        "UPDATE gold.coverage SET source_ids = 'bogus' "
        "WHERE indicator_code = 'REMITTANCES_USD'"
    )
    assert _validation_checks(con)["gold_coverage_provenance"] == (False, 1)

    con.execute(
        "UPDATE gold.coverage SET reporting_lag_days = reporting_lag_days + 1 "
        "WHERE indicator_code = 'FOREIGN_RESERVES_USD'"
    )
    assert _validation_checks(con)["gold_coverage_reporting_lag"] == (False, 1)

    con.execute(
        "UPDATE gold.coverage SET freshness_badge = 'RED' "
        "WHERE indicator_code = 'MONEY_BROAD_GDP'"
    )
    assert _validation_checks(con)["gold_coverage_freshness_badge"] == (False, 1)

    con.execute(
        "UPDATE gold.coverage SET green_max_days = green_max_days + 1 "
        "WHERE indicator_code = 'GDP_REAL_GROWTH'"
    )
    assert _validation_checks(con)["gold_coverage_freshness_thresholds"] == (False, 1)
    con.close()


def test_fiscal_quarter_and_calendar_quarter_coverage_and_identity() -> None:
    observations: list[dict[str, Any]] = []
    for quarter, value in ((1, -10.0), (2, -9.0), (3, -8.0), (4, -7.0)):
        observations.append(
            _quarterly_obs(
                "GOV_BALANCE_GDP", "ministry_finance", fiscal_year=2024,
                quarter=quarter, value=value, basis="FISCAL_QUARTER",
                unit="percent_gdp",
            )
        )
        observations.append(
            _quarterly_obs(
                "GOV_BALANCE_GDP", "imf_weo", year=2024, quarter=quarter,
                value=value - 0.5, basis="CALENDAR_QUARTER", unit="percent_gdp",
            )
        )
    observations.append(
        _obs(
            "GOV_BALANCE_GDP", "ministry_finance", year=2024, basis="FISCAL_YEAR",
            freq="ANNUAL", value=-8.5, unit="percent_gdp",
        )
    )
    con = _dag(observations, as_of_date=date(2024, 8, 1))

    assert con.execute("SELECT COUNT(*) FROM gold.macro_series").fetchone()[0] == 9
    fq_rows = con.execute(
        "SELECT period_start, period_end, fiscal_year, value "
        "FROM gold.macro_series WHERE freq = 'QUARTERLY' "
        "AND calendar_basis = 'FISCAL_QUARTER' ORDER BY period_start"
    ).fetchall()
    assert fq_rows == [
        (date(2023, 7, 1), date(2023, 9, 30), 2024, -10.0),
        (date(2023, 10, 1), date(2023, 12, 31), 2024, -9.0),
        (date(2024, 1, 1), date(2024, 3, 31), 2024, -8.0),
        (date(2024, 4, 1), date(2024, 6, 30), 2024, -7.0),
    ]
    cq_rows = con.execute(
        "SELECT period_start, period_end, fiscal_year, value "
        "FROM gold.macro_series WHERE freq = 'QUARTERLY' "
        "AND calendar_basis = 'CALENDAR_QUARTER' ORDER BY period_start"
    ).fetchall()
    assert cq_rows == [
        (date(2024, 1, 1), date(2024, 3, 31), None, -10.5),
        (date(2024, 4, 1), date(2024, 6, 30), None, -9.5),
        (date(2024, 7, 1), date(2024, 9, 30), None, -8.5),
        (date(2024, 10, 1), date(2024, 12, 31), None, -7.5),
    ]
    annual_fy = con.execute(
        "SELECT period_start, period_end, fiscal_year, value "
        "FROM gold.macro_series WHERE freq = 'ANNUAL' "
        "AND calendar_basis = 'FISCAL_YEAR'"
    ).fetchall()
    assert annual_fy == [(date(2023, 7, 1), date(2024, 6, 30), 2024, -8.5)]

    kpi_groups = con.execute(
        "SELECT freq, calendar_basis, fiscal_year, COUNT(*) "
        "FROM gold.kpi_macro GROUP BY 1, 2, 3 ORDER BY 1, 2, 3"
    ).fetchall()
    assert kpi_groups == [
        ("ANNUAL", "FISCAL_YEAR", 2024, 1),
        ("QUARTERLY", "CALENDAR_QUARTER", None, 4),
        ("QUARTERLY", "FISCAL_QUARTER", 2024, 4),
    ]

    coverage = con.execute(
        "SELECT freq, calendar_basis, observed_periods, expected_periods, "
        "coverage_pct, max_gap, coverage_badge, freshness_badge, reporting_lag_days "
        "FROM gold.coverage ORDER BY freq, calendar_basis"
    ).fetchall()
    assert coverage == [
        ("ANNUAL", "FISCAL_YEAR", 1, 1, 100.0, 0, "GREEN", "GREEN", 32),
        ("QUARTERLY", "CALENDAR_QUARTER", 4, 4, 100.0, 0, "GREEN", "GREEN", -152),
        ("QUARTERLY", "FISCAL_QUARTER", 4, 4, 100.0, 0, "GREEN", "GREEN", 32),
    ]
    _assert_valid(con)
    con.close()


def test_validation_detects_phase4_invariants_tampering() -> None:
    # Duplicate source/vintage identity.
    con = _dag(_mini_valid_observations())
    con.execute(
        "INSERT INTO silver.indicator_observations "
        "SELECT * REPLACE ('dup-id' AS observation_id, 'duphash' AS snapshot_hash, "
        "FALSE AS is_current) FROM silver.indicator_observations LIMIT 1"
    )
    checks = _validation_checks(con)
    assert checks["silver_duplicate_identity"] == (False, 1)
    con.close()

    # Missing source precedence.
    con = _dag(_mini_valid_observations())
    con.execute(
        "DELETE FROM silver.source_precedence "
        "WHERE indicator_code = 'CPI_INFLATION' AND source_id = 'capmas'"
    )
    checks = _validation_checks(con)
    assert checks["silver_source_precedence_exists"] == (False, 1)
    con.close()

    # Invalid canonical unit and frequency.
    con = _dag(_mini_valid_observations())
    con.execute(
        "UPDATE silver.indicator_observations SET unit = 'bogus' "
        "WHERE indicator_code = 'CPI_INFLATION'"
    )
    assert _validation_checks(con)["silver_invalid_unit"] == (False, 1)
    con.close()

    con = _dag(_mini_valid_observations())
    con.execute(
        "UPDATE silver.indicator_observations SET freq = 'DAILY' "
        "WHERE indicator_code = 'CPI_INFLATION'"
    )
    assert _validation_checks(con)["silver_invalid_frequency"] == (False, 1)
    con.close()

    # Raw Bronze row with no registered snapshot hash.
    con = _dag(_mini_valid_observations())
    con.execute(
        "INSERT INTO bronze.observations_raw "
        "(snapshot_id, source_id, raw_row_hash, loaded_at) "
        "VALUES ('missing', 'cbe', 'rh', CURRENT_TIMESTAMP)"
    )
    assert _validation_checks(con)["bronze_missing_snapshot_hash"] == (False, 1)
    con.close()

    # Gold must preserve Silver base_year metadata.
    con = _dag(
        [
            _obs(
                "GDP_REAL_GROWTH", "world_bank_wdi", year=2024, value=4.0,
                base_year=2015,
            )
        ]
    )
    _assert_valid(con)
    con.execute(
        "UPDATE gold.macro_series SET base_year = 2021 "
        "WHERE indicator_code = 'GDP_REAL_GROWTH'"
    )
    assert _validation_checks(con)["gold_macro_base_year_preserved"] == (False, 1)
    con.close()

    # Fiscal-quarter July-June boundaries in Silver and Gold.
    fq_obs = [
        _quarterly_obs(
            "GOV_BALANCE_GDP", "ministry_finance", fiscal_year=2024, quarter=1,
            value=-8.0, basis="FISCAL_QUARTER", unit="percent_gdp",
        )
    ]
    con = _dag(fq_obs)
    _assert_valid(con)
    con.execute("UPDATE silver.indicator_observations SET period_start = DATE '2023-07-02'")
    assert _validation_checks(con)["silver_fiscal_calendar_boundaries"] == (False, 1)
    con.close()

    con = _dag(fq_obs)
    con.execute("UPDATE gold.macro_series SET period_start = DATE '2023-07-02'")
    assert _validation_checks(con)["gold_fiscal_calendar_boundaries"] == (False, 1)
    con.close()

    # KPI required input mismatch against Gold macro series.
    con = _dag([_obs("GDP_REAL_GROWTH", "world_bank_wdi", year=2024, value=4.0)])
    _assert_valid(con)
    con.execute("UPDATE gold.kpi_macro SET real_gdp_growth = real_gdp_growth + 1")
    assert _validation_checks(con)["gold_kpi_required_inputs"] == (False, 1)
    con.close()

    # Derived KPI formula mismatch.
    con = _dag(
        [
            _obs("GDP_CURRENT_USD", "world_bank_wdi", year=2024, value=400e9, unit="USD"),
            _obs("POPULATION", "world_bank_wdi", year=2024, value=100e6, unit="persons"),
        ]
    )
    _assert_valid(con)
    con.execute("UPDATE gold.kpi_macro SET gdp_per_capita_usd = gdp_per_capita_usd + 1")
    assert _validation_checks(con)["gold_kpi_derived_formulas"] == (False, 1)
    con.close()
