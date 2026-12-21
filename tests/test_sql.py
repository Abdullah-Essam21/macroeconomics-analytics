"""Tests for the pure-SQL DAG runner and the Medallion SQL scripts (Phase 3)."""

from __future__ import annotations

import hashlib
import statistics
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import pytest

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
    }


def _dag(
    observations: list[dict[str, Any]],
    precedence: list[dict[str, Any]] | None = None,
) -> duckdb.DuckDBPyConnection:
    """Build Silver/Gold tables from synthetic observations using the real SQL DAG."""
    obs_frame = pl.DataFrame(
        {name: [row.get(name) for row in observations] for name in OBSERVATION_SCHEMA},
        schema=OBSERVATION_SCHEMA,
    )
    precedence_rows = precedence or []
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
        "10_bronze/001_bronze_tables.sql",
        "10_bronze/010_bronze_views.sql",
        "20_silver/001_dimensions.sql",
        "20_silver/010_observations.sql",
        "20_silver/020_current_views.sql",
        "30_gold/001_macro_series.sql",
        "30_gold/010_kpis.sql",
        "30_gold/020_relationships.sql",
        "30_gold/030_coverage.sql",
        "90_validation/001_assertions.sql",
    ]
    assert con.execute("SELECT COUNT(*) FROM ops.sql_script_runs").fetchone()[0] == 11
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
    assert all(passed for passed, _ in checks.values())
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
