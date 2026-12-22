"""Phase 5 CLI tests for the pure-DuckDB pipeline runner."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from egypt_macro import cli
from egypt_macro.io import read_json, read_parquet_dataset, write_parquet_dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_KEYS = {
    "schema_version",
    "run_id",
    "database",
    "published_at",
    "git_commit",
    "status",
}
STAGE_KEYS = {"status", "started_at", "finished_at", "duration_ms", "summary"}
RECORD_KEYS = {
    "run_id",
    "command",
    "status",
    "config_version",
    "git_commit",
    "started_at",
    "finished_at",
    "options",
    "stages",
    "error",
    "metadata_path",
}


def test_build_parser_accepts_options_before_and_after_subcommand() -> None:
    parser = cli.build_parser()

    ingest = parser.parse_args(
        [
            "ingest",
            "--root",
            ".",
            "--run-id",
            "run-1",
            "--vintage-date",
            "2026-06-01",
            "--start-year",
            "2000",
            "--end-year",
            "2024",
            "--source",
            "cbe",
            "--source",
            "capmas",
            "--log-level",
            "DEBUG",
            "--json",
        ]
    )
    assert ingest.command == "ingest"
    assert ingest.root == "."
    assert ingest.run_id == "run-1"
    assert ingest.vintage_date.isoformat() == "2026-06-01"
    assert ingest.start_year == 2000
    assert ingest.end_year == 2024
    assert ingest.sources == ["cbe", "capmas"]
    assert ingest.log_level == "DEBUG"
    assert ingest.json_output is True

    before = parser.parse_args(
        ["--run-id", "run-2", "--root", ".", "--json", "validate", "--as-of-date", "2026-12-21"]
    )
    assert before.command == "validate"
    assert before.run_id == "run-2"
    assert before.root == "."
    assert before.json_output is True
    assert before.as_of_date.isoformat() == "2026-12-21"

    after = parser.parse_args(
        ["transform", "--as-of-date", "2026-12-21", "--run-id", "run-3"]
    )
    assert after.command == "transform"
    assert after.run_id == "run-3"
    assert after.as_of_date.isoformat() == "2026-12-21"

    run = parser.parse_args(
        [
            "run",
            "--root",
            ".",
            "--run-id",
            "run-4",
            "--vintage-date",
            "2026-06-01",
            "--as-of-date",
            "2026-12-21",
            "--source",
            "cbe",
        ]
    )
    assert run.command == "run"
    assert run.run_id == "run-4"
    assert run.sources == ["cbe"]

    publish = parser.parse_args(["publish"])
    assert publish.command == "publish"
    assert not hasattr(publish, "as_of_date")
    assert not hasattr(publish, "run_id")

    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["ingest", "--vintage-date", "2026-13-40"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        parser.parse_args(["unknown-command"])
    assert exc.value.code == 2


def test_config_version_is_deterministic_and_tracks_config_changes(
    project_factory: Any,
) -> None:
    paths = project_factory(name="config-version", standard_data=False)
    first = cli.config_version(paths)
    second = cli.config_version(paths)
    assert first == second
    assert len(first) == 64
    assert int(first, 16) >= 0

    app_path = paths.app_config
    app_path.write_text(
        app_path.read_text(encoding="utf-8") + "\n# config change\n",
        encoding="utf-8",
    )
    after_app = cli.config_version(paths)
    assert after_app != first

    indicator_file = next(iter(sorted(paths.indicators_config.glob("*.yaml"))))
    indicator_file.write_text(
        indicator_file.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )
    after_indicator = cli.config_version(paths)
    assert after_indicator != after_app

    extra = paths.config / "notes.txt"
    extra.write_text("new file\n", encoding="utf-8")
    after_new_file = cli.config_version(paths)
    assert after_new_file != after_indicator


def test_git_commit_returns_repo_hash_or_unknown(tmp_path: Path) -> None:
    expected = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    assert cli.git_commit(REPO_ROOT) == expected

    non_git = tmp_path / "not-a-repo"
    non_git.mkdir()
    assert cli.git_commit(non_git) == "unknown"


def test_individual_commands_share_run_id_and_emit_human_output(
    capsys: pytest.CaptureFixture[str],
    project_factory: Any,
) -> None:
    paths = project_factory(name="cli-steps")
    run_id = "cli-steps-1"
    record_path = paths.metadata_pipeline_runs / f"{run_id}.json"

    # ingest: root/run-id after subcommand, vintage date as an explicit option.
    code = cli.main(
        [
            "ingest",
            "--root",
            str(paths.root),
            "--run-id",
            run_id,
            "--vintage-date",
            "2026-06-01",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "[PASSED] ingest" in out
    record = read_json(record_path)
    assert set(record) == RECORD_KEYS
    assert record["run_id"] == run_id
    assert record["command"] == "ingest"
    assert record["status"] == "PASSED"
    assert record["config_version"] == cli.config_version(paths)
    assert record["git_commit"] == "unknown"
    assert record["error"] is None
    assert record["options"] == {"vintage_date": "2026-06-01"}
    assert list(record["stages"]) == ["ingest"]
    ingest_stage = record["stages"]["ingest"]
    assert set(ingest_stage) == STAGE_KEYS
    assert ingest_stage["status"] == "PASSED"
    assert ingest_stage["duration_ms"] >= 0
    assert ingest_stage["summary"]["snapshots"] == 3
    assert ingest_stage["summary"]["observation_rows_written"] == 41
    assert ingest_stage["summary"]["errors"] == []
    assert ingest_stage["summary"]["metadata_path"] == str(
        paths.metadata_ingestion_runs / f"{run_id}.json"
    )
    assert read_json(paths.metadata_ingestion_runs / f"{run_id}.json")["run_id"] == run_id

    # transform: root/run-id before subcommand, merging into the same run record.
    code = cli.main(
        [
            "--root",
            str(paths.root),
            "--run-id",
            run_id,
            "transform",
            "--as-of-date",
            "2026-12-21",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "[PASSED] transform" in out
    record = read_json(record_path)
    assert record["command"] == "transform"
    assert record["status"] == "PASSED"
    assert list(record["stages"]) == ["ingest", "transform"]
    transform_summary = record["stages"]["transform"]["summary"]
    assert transform_summary["observations"] == 8
    assert transform_summary["macro_series"] == 8
    assert transform_summary["kpi_macro"] == 5
    assert transform_summary["coverage"] == 3
    assert transform_summary["relationship_correlations"] == 1
    assert transform_summary["fx_regimes"] == 15
    assert record["options"] == {
        "vintage_date": "2026-06-01",
        "as_of_date": "2026-12-21",
    }

    # validate: writes DQ results under the shared run id.
    code = cli.main(
        [
            "validate",
            "--root",
            str(paths.root),
            "--run-id",
            run_id,
            "--as-of-date",
            "2026-12-21",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "[PASSED] validate status=PASSED" in out
    record = read_json(record_path)
    assert list(record["stages"]) == ["ingest", "transform", "validate"]
    assert record["stages"]["validate"]["status"] == "PASSED"
    assert record["stages"]["validate"]["summary"]["checks_failed"] == 0
    assert record["stages"]["validate"]["summary"]["checks_passed"] > 0
    dq_result = read_json(paths.metadata_dq_results / f"{run_id}.json")
    assert dq_result["status"] == "PASSED"
    assert read_json(paths.metadata_dq_results / "latest.json")["run_id"] == run_id

    # publish: builds the versioned DuckDB and swaps the manifest atomically.
    code = cli.main(["--root", str(paths.root), "--run-id", run_id, "publish"])
    assert code == 0
    out = capsys.readouterr().out
    assert "[PASSED] publish" in out
    record = read_json(record_path)
    assert list(record["stages"]) == ["ingest", "transform", "validate", "publish"]
    assert record["status"] == "PASSED"
    assert record["error"] is None
    publish_stage = record["stages"]["publish"]
    assert set(publish_stage) == STAGE_KEYS
    assert publish_stage["status"] == "PASSED"
    manifest = read_json(paths.manifest)
    assert set(manifest) == MANIFEST_KEYS
    assert manifest["run_id"] == run_id
    assert manifest["database"] == f"macro_{run_id}.duckdb"
    assert publish_stage["summary"]["manifest"] == manifest
    assert publish_stage["summary"]["database_path"] == str(
        paths.warehouse_published / f"macro_{run_id}.duckdb"
    )
    assert (paths.warehouse_published / f"macro_{run_id}.duckdb").is_file()
    assert publish_stage["summary"]["table_row_counts"] == {
        "gold.macro_series": 8,
        "gold.kpi_macro": 5,
        "gold.coverage": 3,
        "gold.fx_regimes": 15,
        "gold.revisions": 0,
        "gold.rebase_events": 0,
        "gold.source_conflicts": 0,
        "gold.relationship_correlations": 1,
        "gold.relationship_rolling_correlations": 1,
        "gold.mped_series": 0,
    }


def test_run_command_end_to_end_with_json_output(
    capsys: pytest.CaptureFixture[str],
    project_factory: Any,
) -> None:
    paths = project_factory(name="cli-e2e")
    run_id = "cli-e2e-1"
    code = cli.main(
        [
            "--root",
            str(paths.root),
            "--json",
            "run",
            "--run-id",
            run_id,
            "--vintage-date",
            "2026-06-01",
            "--as-of-date",
            "2026-12-21",
        ]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "[PASSED]" not in captured.out
    payload = json.loads(captured.out)
    assert set(payload) == RECORD_KEYS
    assert payload["run_id"] == run_id
    assert payload["command"] == "run"
    assert payload["status"] == "PASSED"
    assert payload["error"] is None
    assert payload["git_commit"] == "unknown"
    assert payload["config_version"] == cli.config_version(paths)
    assert payload["options"] == {
        "vintage_date": "2026-06-01",
        "as_of_date": "2026-12-21",
    }
    assert payload["metadata_path"] == str(
        paths.metadata_pipeline_runs / f"{run_id}.json"
    )
    assert read_json(paths.metadata_pipeline_runs / f"{run_id}.json") == payload
    assert list(payload["stages"]) == ["ingest", "transform", "validate", "publish"]
    for name, stage in payload["stages"].items():
        assert set(stage) == STAGE_KEYS, name
        assert stage["status"] == "PASSED", name
        assert isinstance(stage["duration_ms"], int) and stage["duration_ms"] >= 0

    ingest_summary = payload["stages"]["ingest"]["summary"]
    assert ingest_summary["snapshots"] == 3
    assert ingest_summary["observation_rows_written"] == 41
    assert ingest_summary["vintage_date"] == "2026-06-01"
    ingest_meta = read_json(paths.metadata_ingestion_runs / f"{run_id}.json")
    assert ingest_meta["run_id"] == run_id
    assert ingest_meta["vintage_date"] == "2026-06-01"
    assert len(ingest_meta["snapshots"]) == 3

    transform_summary = payload["stages"]["transform"]["summary"]
    assert transform_summary["observations"] == 8
    assert transform_summary["macro_series"] == 8
    assert transform_summary["kpi_macro"] == 5
    assert transform_summary["coverage"] == 3
    assert transform_summary["fx_regimes"] == 15
    for dataset_path in transform_summary["datasets"].values():
        assert Path(dataset_path).is_dir()

    validate_summary = payload["stages"]["validate"]["summary"]
    assert validate_summary["status"] == "PASSED"
    assert validate_summary["checks_failed"] == 0
    assert validate_summary["checks_passed"] == validate_summary["checks"]
    assert validate_summary["results_path"] == str(
        paths.metadata_dq_results / f"{run_id}.json"
    )
    validate_meta = read_json(paths.metadata_dq_results / f"{run_id}.json")
    assert validate_meta["run_id"] == run_id
    assert validate_meta["status"] == "PASSED"
    assert read_json(paths.metadata_dq_results / "latest.json")["run_id"] == run_id

    publish_summary = payload["stages"]["publish"]["summary"]
    assert publish_summary["status"] == "published"
    assert publish_summary["validation_status"] == "PASSED"
    assert publish_summary["database_path"] == str(
        paths.warehouse_published / f"macro_{run_id}.duckdb"
    )
    assert publish_summary["manifest_path"] == str(paths.manifest)
    assert publish_summary["published_at"]
    assert publish_summary["git_commit"] == "unknown"
    manifest = read_json(paths.manifest)
    assert manifest == publish_summary["manifest"]
    assert set(manifest) == MANIFEST_KEYS
    assert manifest["run_id"] == run_id
    assert manifest["database"] == f"macro_{run_id}.duckdb"
    assert manifest["status"] == "published"
    assert manifest["schema_version"] == 1
    assert (paths.warehouse_published / f"macro_{run_id}.duckdb").is_file()
    assert publish_summary["retained_databases"] == [f"macro_{run_id}.duckdb"]
    assert publish_summary["table_row_counts"]["gold.macro_series"] == 8
    assert publish_summary["table_row_counts"]["gold.kpi_macro"] == 5


def test_ingest_source_filter_restricts_sources(
    capsys: pytest.CaptureFixture[str],
    project_factory: Any,
) -> None:
    paths = project_factory(name="cli-source")
    run_id = "cli-src-1"
    code = cli.main(
        [
            "--root",
            str(paths.root),
            "--run-id",
            run_id,
            "ingest",
            "--source",
            "capmas",
        ]
    )
    assert code == 0
    assert "[PASSED] ingest" in capsys.readouterr().out
    record = read_json(paths.metadata_pipeline_runs / f"{run_id}.json")
    assert record["options"] == {"sources": ["capmas"]}
    summary = record["stages"]["ingest"]["summary"]
    assert summary["snapshots"] == 1
    assert summary["observation_rows_written"] == 36
    assert summary["errors"] == []
    meta = read_json(paths.metadata_ingestion_runs / f"{run_id}.json")
    assert [item["source_id"] for item in meta["snapshots"]] == ["capmas"]
    assert read_parquet_dataset(paths.bronze_snapshot_registry).height == 1


def test_ingest_fred_missing_key_is_nonfatal_warning(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    project_factory: Any,
) -> None:
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    paths = project_factory(
        name="cli-warning",
        standard_data=False,
        enable_files=False,
        enable_fred=True,
    )
    run_id = "cli-warn-1"
    code = cli.main(
        [
            "--root",
            str(paths.root),
            "--run-id",
            run_id,
            "ingest",
            "--source",
            "fred",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "[PASSED_WITH_WARNINGS] ingest" in out
    record = read_json(paths.metadata_pipeline_runs / f"{run_id}.json")
    assert record["status"] == "PASSED"
    assert record["error"] is None
    stage = record["stages"]["ingest"]
    assert stage["status"] == "PASSED_WITH_WARNINGS"
    assert stage["summary"]["snapshots"] == 0
    assert stage["summary"]["observation_rows_written"] == 0
    assert len(stage["summary"]["errors"]) == 1
    assert "FRED_API_KEY" in stage["summary"]["errors"][0]


def test_run_id_validation_and_root_or_argument_errors_return_usage_code(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    project_factory: Any,
) -> None:
    paths = project_factory(name="cli-usage", standard_data=False)

    code = cli.main(["--root", str(paths.root), "--run-id", "../bad", "ingest"])
    assert code == 2
    captured = capsys.readouterr()
    assert "run id must start with an alphanumeric character" in captured.err
    assert not paths.metadata_pipeline_runs.exists()

    empty_root = tmp_path / "missing-pyproject"
    empty_root.mkdir()
    code = cli.main(["--root", str(empty_root), "validate"])
    assert code == 2
    assert "pyproject.toml" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2

    with pytest.raises(SystemExit) as exc:
        cli.main(["--root", str(paths.root), "ingest", "--vintage-date", "not-a-date"])
    assert exc.value.code == 2


def test_failed_validation_blocks_publish_and_preserves_manifest(
    capsys: pytest.CaptureFixture[str],
    project_factory: Any,
) -> None:
    paths = project_factory(name="cli-failure")
    base_run_id = "cli-fail-1"
    code = cli.main(["--root", str(paths.root), "--run-id", base_run_id, "run"])
    assert code == 0
    capsys.readouterr()
    manifest_before = paths.manifest.read_bytes()
    good_record = read_json(paths.metadata_pipeline_runs / f"{base_run_id}.json")
    assert good_record["status"] == "PASSED"
    assert all(stage["status"] == "PASSED" for stage in good_record["stages"].values())

    # Published versions are immutable: republishing the same run id fails.
    code = cli.main(["--root", str(paths.root), "--run-id", base_run_id, "publish"])
    assert code == 1
    out = capsys.readouterr().out
    assert "[FAILED] publish" in out
    assert "already exists" in out
    assert paths.manifest.read_bytes() == manifest_before
    duplicate_record = read_json(paths.metadata_pipeline_runs / f"{base_run_id}.json")
    assert duplicate_record["status"] == "FAILED"
    assert duplicate_record["error"] is not None
    assert "already exists" in duplicate_record["error"]
    assert duplicate_record["stages"]["publish"]["status"] == "FAILED"
    assert "already exists" in duplicate_record["stages"]["publish"]["error"]
    assert list(duplicate_record["stages"]) == [
        "ingest",
        "transform",
        "validate",
        "publish",
    ]

    # Tamper with a Gold KPI without changing its schema so validation fails.
    kpi = read_parquet_dataset(paths.gold_kpi_macro)
    tampered = kpi.with_columns(
        (pl.col("real_interest_rate") + 10.0).alias("real_interest_rate")
    )
    write_parquet_dataset(
        tampered,
        paths.gold_kpi_macro,
        partition_by=["freq", "calendar_basis", "year"],
    )

    validate_run_id = "cli-val-bad"
    code = cli.main(
        ["--root", str(paths.root), "--run-id", validate_run_id, "validate"]
    )
    assert code == 1
    out = capsys.readouterr().out
    assert "[FAILED] validate" in out
    validate_record = read_json(
        paths.metadata_pipeline_runs / f"{validate_run_id}.json"
    )
    assert validate_record["status"] == "FAILED"
    assert validate_record["error"] == "validation status FAILED"
    validate_stage = validate_record["stages"]["validate"]
    assert validate_stage["status"] == "FAILED"
    assert validate_stage["summary"]["status"] == "FAILED"
    assert validate_stage["summary"]["checks_failed"] > 0
    assert validate_stage["summary"]["failed_checks"]
    dq_failed = read_json(paths.metadata_dq_results / f"{validate_run_id}.json")
    assert dq_failed["run_id"] == validate_run_id
    assert dq_failed["status"] == "FAILED"
    assert read_json(paths.metadata_dq_results / "latest.json")["run_id"] == validate_run_id

    publish_run_id = "cli-pub-bad"
    code = cli.main(["--root", str(paths.root), "--run-id", publish_run_id, "publish"])
    assert code == 1
    out = capsys.readouterr().out
    assert "[FAILED] publish" in out
    assert "Publish blocked: validation failed" in out
    publish_record = read_json(
        paths.metadata_pipeline_runs / f"{publish_run_id}.json"
    )
    assert publish_record["status"] == "FAILED"
    assert "Publish blocked: validation failed" in publish_record["error"]
    publish_stage = publish_record["stages"]["publish"]
    assert publish_stage["status"] == "FAILED"
    assert "Publish blocked: validation failed" in publish_stage["error"]
    assert paths.manifest.read_bytes() == manifest_before
    assert not (paths.warehouse_published / f"macro_{publish_run_id}.duckdb").exists()
    assert (paths.warehouse_published / f"macro_{base_run_id}.duckdb").is_file()
    publish_dq = read_json(paths.metadata_dq_results / f"{publish_run_id}.json")
    assert publish_dq["run_id"] == publish_run_id
    assert publish_dq["status"] == "FAILED"
