"""Command-line interface for the pure-SQL pipeline (spec 5.4).

Commands::

    python -m egypt_macro.cli ingest
    python -m egypt_macro.cli transform
    python -m egypt_macro.cli validate
    python -m egypt_macro.cli publish
    python -m egypt_macro.cli run

Every invocation propagates a single ``run_id`` through every stage it runs.
The CLI writes a pipeline run record (``metadata/pipeline_runs/<run_id>.json``)
with the command, run id, config version, git commit, options and per-stage
summaries.  Validation or publish failures exit non-zero and never publish.
Ingest includes the MPED official accounts Tier 1 source; transform
materializes ``gold.mped_series`` from retained MPED snapshots and reports
``mped_series`` in its summary.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any

from egypt_macro.config import (
    ConfigError,
    Paths,
    get_paths,
    load_env_file,
)
from egypt_macro.hashing import new_run_id
from egypt_macro.io import atomic_write_json, ensure_dir, read_json, utc_now_iso
from egypt_macro.log import configure_logging
from egypt_macro.pipeline import PublishError, ingest, publish, transform, validate

__all__ = ["build_parser", "config_version", "git_commit", "main"]

_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_COMMANDS: tuple[str, ...] = ("ingest", "transform", "validate", "publish", "run")
_PASSING_STAGE_STATUSES = ("PASSED", "PASSED_WITH_WARNINGS")


def _iso_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"expected ISO date YYYY-MM-DD, got {value!r}"
        ) from exc


def _common_options() -> argparse.ArgumentParser:
    """Options accepted both before and after the sub-command."""
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument(
        "--root",
        default=argparse.SUPPRESS,
        metavar="PATH",
        help="Project root containing config/ and sql/ (defaults to repository root).",
    )
    parent.add_argument(
        "--run-id",
        dest="run_id",
        default=argparse.SUPPRESS,
        metavar="ID",
        help="Explicit run id propagated to every stage (defaults to a timestamped id).",
    )
    parent.add_argument(
        "--log-level",
        dest="log_level",
        default=argparse.SUPPRESS,
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        help="Logger level for the pipeline (defaults to EGYPT_MACRO_LOG_LEVEL or INFO).",
    )
    parent.add_argument(
        "--json",
        dest="json_output",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Print the pipeline run record as JSON instead of human-readable lines.",
    )
    return parent


def _add_ingest_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--vintage-date",
        dest="vintage_date",
        type=_iso_date,
        default=None,
        metavar="YYYY-MM-DD",
        help="Vintage date recorded for newly ingested snapshots (defaults to today, UTC).",
    )
    parser.add_argument(
        "--start-year",
        dest="start_year",
        type=int,
        default=None,
        help="Only request resources starting at or after this year.",
    )
    parser.add_argument(
        "--end-year",
        dest="end_year",
        type=int,
        default=None,
        help="Only request resources ending at or before this year.",
    )
    parser.add_argument(
        "--source",
        dest="sources",
        action="append",
        metavar="SOURCE_ID",
        help="Restrict ingestion to this source id (repeatable).",
    )


def _add_as_of_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--as-of-date",
        dest="as_of_date",
        type=_iso_date,
        default=None,
        metavar="YYYY-MM-DD",
        help="As-of date used for coverage freshness calculations (defaults to today).",
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for ``python -m egypt_macro.cli``."""
    common = _common_options()
    parser = argparse.ArgumentParser(
        prog="python -m egypt_macro.cli",
        description=(
            "Pure-DuckDB pipeline runner: ingest -> transform (Silver/Gold Parquet) "
            "-> validate -> publish (versioned DuckDB + atomic manifest)."
        ),
        parents=[common],
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser(
        "ingest",
        parents=[common],
        help="Fetch Tier 1 sources (including MPED) and register manual files as immutable Bronze snapshots.",
        description=(
            "Fetch Tier 1 sources (including the MPED official accounts source), "
            "register manual incoming files, checksum payloads and create immutable "
            "Bronze snapshots."
        ),
    )
    _add_ingest_options(ingest_parser)

    transform_parser = subparsers.add_parser(
        "transform",
        parents=[common],
        help="Execute the SQL DAG and materialize Silver/Gold Parquet datasets (including gold.mped_series).",
        description=(
            "Execute the deterministic SQL DAG, materialize gold.mped_series from MPED "
            "snapshots, and write Silver and Gold directory-based Parquet datasets."
        ),
    )
    _add_as_of_option(transform_parser)

    validate_parser = subparsers.add_parser(
        "validate",
        parents=[common],
        help="Run DQ, coverage, precedence and KPI-dependency validation.",
        description=(
            "Execute DQ checks, validate coverage, source precedence and KPI dependencies, "
            "and write DQ results."
        ),
    )
    _add_as_of_option(validate_parser)

    subparsers.add_parser(
        "publish",
        parents=[common],
        help="Revalidate, build a versioned DuckDB, verify read-only open and swap the manifest.",
        description=(
            "Require successful validation, build a versioned DuckDB, verify read-only "
            "opening and atomically update warehouse/current.json."
        ),
    )

    run_parser = subparsers.add_parser(
        "run",
        parents=[common],
        help="Run ingest -> transform -> validate -> publish with a single run id.",
        description=(
            "Run the full pipeline end-to-end (ingest -> transform -> validate -> publish) "
            "sharing one run id."
        ),
    )
    _add_ingest_options(run_parser)
    _add_as_of_option(run_parser)

    return parser


def config_version(paths: Paths) -> str:
    """Deterministic SHA-256 over all files under ``config/``.

    Relative paths are normalized to POSIX and files are sorted by that path,
    so the digest is reproducible across platforms and working directories.
    """
    config_dir = paths.config
    if not config_dir.is_dir():
        raise ConfigError(f"Config directory not found: {config_dir}")
    entries: list[tuple[str, Path]] = []
    for path in config_dir.rglob("*"):
        if path.is_file():
            entries.append((path.relative_to(config_dir).as_posix(), path))
    entries.sort(key=lambda item: item[0])
    digest = hashlib.sha256()
    for relative_path, path in entries:
        payload = path.read_bytes()
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(str(len(payload)).encode("ascii"))
        digest.update(b"\x00")
        digest.update(payload)
        digest.update(b"\x00")
    return digest.hexdigest()


def git_commit(root: Path) -> str:
    """Return the short git commit for ``root``, or ``"unknown"`` outside git."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    if completed.returncode != 0:
        return "unknown"
    return completed.stdout.strip() or "unknown"


def _resolve_paths(args: argparse.Namespace) -> Paths:
    root = getattr(args, "root", None)
    if root:
        root_path = Path(root).expanduser().resolve()
        # Adapters fall back to ``get_paths()`` for auxiliary config; keep the
        # process-wide root consistent with the explicit CLI root.
        os.environ["EGYPT_MACRO_ROOT"] = str(root_path)
        get_paths.cache_clear()
        return get_paths()
    return get_paths()


def _options_snapshot(args: argparse.Namespace) -> dict[str, Any]:
    options: dict[str, Any] = {}
    for key in ("vintage_date", "start_year", "end_year", "as_of_date", "sources"):
        if not hasattr(args, key):
            continue
        value = getattr(args, key)
        if value is None:
            continue
        if isinstance(value, date):
            options[key] = value.isoformat()
        elif isinstance(value, list):
            options[key] = [str(item) for item in value]
        else:
            options[key] = value
    return options


def _execute_stage(
    name: str,
    func: Callable[[], tuple[str, dict[str, Any]]],
) -> tuple[dict[str, Any], str | None]:
    started_at = utc_now_iso()
    started = time.perf_counter()
    error: str | None = None
    summary: dict[str, Any] = {}
    try:
        status, summary = func()
    except PublishError as exc:
        status = "FAILED"
        error = str(exc)
    except Exception as exc:  # CLI converts stage failures into exit codes
        status = "ERROR"
        error = f"{type(exc).__name__}: {exc}"
    entry: dict[str, Any] = {
        "status": status,
        "started_at": started_at,
        "finished_at": utc_now_iso(),
        "duration_ms": round((time.perf_counter() - started) * 1000),
        "summary": summary,
    }
    if error is not None:
        entry["error"] = error
    return entry, error


def _stage_ingest(
    paths: Paths,
    args: argparse.Namespace,
    run_id: str,
    logger: Any,
) -> tuple[str, dict[str, Any]]:
    result = ingest(
        paths,
        run_id=run_id,
        vintage_date=getattr(args, "vintage_date", None),
        start_year=getattr(args, "start_year", None),
        end_year=getattr(args, "end_year", None),
        source_ids=getattr(args, "sources", None),
        logger=logger,
    )
    errors = list(result.errors)
    status = "PASSED" if not errors else "PASSED_WITH_WARNINGS"
    snapshot_ids = [
        str(item.get("snapshot_id"))
        for item in result.snapshots
        if isinstance(item, dict) and item.get("snapshot_id") is not None
    ]
    summary: dict[str, Any] = {
        "vintage_date": result.vintage_date.isoformat(),
        "snapshots": len(result.snapshots),
        "snapshot_ids": snapshot_ids,
        "observation_rows_written": result.observation_rows_written,
        "errors": errors,
        "metadata_path": str(result.metadata_path) if result.metadata_path else None,
    }
    return status, summary


def _stage_transform(
    paths: Paths,
    args: argparse.Namespace,
    run_id: str,
    logger: Any,
) -> tuple[str, dict[str, Any]]:
    result = transform(
        paths,
        run_id=run_id,
        as_of_date=getattr(args, "as_of_date", None),
        logger=logger,
    )
    summary: dict[str, Any] = {
        "observations": result.observations,
        "macro_series": result.macro_series,
        "kpi_macro": result.kpi_macro,
        "coverage": result.coverage,
        "mped_series": result.mped_series,
        "revisions": result.revisions,
        "rebase_events": result.rebase_events,
        "source_conflicts": result.source_conflicts,
        "fx_regimes": result.fx_regimes,
        "relationship_correlations": result.relationship_correlations,
        "relationship_rolling": result.relationship_rolling,
        "datasets": {str(key): str(value) for key, value in result.outputs.items()},
    }
    return "PASSED", summary


def _stage_validate(
    paths: Paths,
    args: argparse.Namespace,
    run_id: str,
    logger: Any,
) -> tuple[str, dict[str, Any]]:
    result = validate(
        paths,
        run_id=run_id,
        as_of_date=getattr(args, "as_of_date", None),
        logger=logger,
    )
    summary: dict[str, Any] = {
        "status": result.status,
        "validated_at": result.validated_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checks": len(result.checks),
        "checks_passed": sum(1 for check in result.checks if check.passed),
        "checks_failed": len(result.failures),
        "failed_checks": [check.check_name for check in result.failures],
        "results_path": str(result.results_path) if result.results_path else None,
    }
    return result.status, summary


def _stage_publish(
    paths: Paths,
    args: argparse.Namespace,
    run_id: str,
    logger: Any,
) -> tuple[str, dict[str, Any]]:
    result = publish(
        paths,
        run_id=run_id,
        logger=logger,
    )
    summary: dict[str, Any] = {
        "status": result.status,
        "database_path": str(result.database_path),
        "manifest_path": str(result.manifest_path),
        "staging_database": str(result.staging_database),
        "published_at": result.published_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": result.git_commit,
        "table_row_counts": dict(result.table_row_counts),
        "retained_databases": list(result.retained_databases),
        "manifest": dict(result.manifest),
        "validation_status": result.validation.status,
    }
    return "PASSED", summary


def _stage_line(name: str, entry: dict[str, Any]) -> str:
    summary = entry.get("summary", {}) if isinstance(entry.get("summary"), dict) else {}
    detail = ""
    if name == "ingest":
        errors = summary.get("errors") or []
        detail = (
            f"snapshots={summary.get('snapshots', 0)} "
            f"rows_written={summary.get('observation_rows_written', 0)} "
            f"errors={len(errors)}"
        )
    elif name == "transform":
        detail = (
            f"observations={summary.get('observations', 0)} "
            f"macro_series={summary.get('macro_series', 0)} "
            f"kpi_macro={summary.get('kpi_macro', 0)} "
            f"coverage={summary.get('coverage', 0)} "
            f"mped_series={summary.get('mped_series', 0)}"
        )
    elif name == "validate":
        detail = (
            f"status={summary.get('status', entry.get('status'))} "
            f"checks={summary.get('checks', 0)} "
            f"failed={summary.get('checks_failed', 0)}"
        )
    elif name == "publish":
        detail = (
            f"database={summary.get('database_path', '-')} "
            f"manifest={summary.get('manifest_path', '-')}"
        )
    line = f"[{entry.get('status')}] {name}"
    if detail:
        line += f" {detail}"
    if entry.get("error"):
        line += f" :: {entry['error']}"
    return line


def _load_existing_run(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = read_json(path)
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _write_run_record(
    paths: Paths,
    *,
    command: str,
    run_id: str,
    config_hash: str,
    commit: str,
    options: dict[str, Any],
    stages: dict[str, dict[str, Any]],
    started_at: str,
    error: str | None,
) -> tuple[Path, dict[str, Any]]:
    directory = ensure_dir(paths.metadata_pipeline_runs)
    path = directory / f"{run_id}.json"
    existing = _load_existing_run(path) or {}
    existing_stages = existing.get("stages") if isinstance(existing.get("stages"), dict) else {}
    merged_stages: dict[str, Any] = {
        str(key): value for key, value in existing_stages.items()
    }
    merged_stages.update(stages)
    existing_options = existing.get("options") if isinstance(existing.get("options"), dict) else {}
    merged_options: dict[str, Any] = {**existing_options, **options}

    all_passed = bool(merged_stages) and all(
        isinstance(entry, dict) and entry.get("status") in _PASSING_STAGE_STATUSES
        for entry in merged_stages.values()
    )
    status = "PASSED" if all_passed and error is None else "FAILED"
    payload: dict[str, Any] = {
        "run_id": run_id,
        "command": command,
        "status": status,
        "config_version": config_hash,
        "git_commit": commit,
        "started_at": existing.get("started_at") if isinstance(existing.get("started_at"), str) else started_at,
        "finished_at": utc_now_iso(),
        "options": merged_options,
        "stages": merged_stages,
        "error": error,
        "metadata_path": str(path),
    }
    atomic_write_json(path, payload)
    return path, payload


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point for ``python -m egypt_macro.cli``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    command = str(args.command)
    json_output = bool(getattr(args, "json_output", False))

    try:
        paths = _resolve_paths(args)
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    run_id = getattr(args, "run_id", None) or new_run_id()
    if not isinstance(run_id, str) or not _RUN_ID_RE.match(run_id):
        print(
            "error: run id must start with an alphanumeric character and contain only "
            f"letters, digits, '.', '_' or '-': {run_id!r}",
            file=sys.stderr,
        )
        return 2

    try:
        load_env_file(paths.dotenv)
        logger = configure_logging(getattr(args, "log_level", None))
        config_hash = config_version(paths)
    except (ConfigError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    commit = git_commit(paths.root)
    started_at = utc_now_iso()
    options = _options_snapshot(args)

    stages: dict[str, dict[str, Any]] = {}
    failure_error: str | None = None

    def run_stage(name: str, func: Callable[[], tuple[str, dict[str, Any]]]) -> tuple[str, str | None]:
        entry, stage_error = _execute_stage(name, func)
        stages[name] = entry
        if not json_output:
            print(_stage_line(name, entry), flush=True)
        return str(entry["status"]), stage_error

    try:
        if command in ("ingest", "run"):
            status, stage_error = run_stage(
                "ingest",
                lambda: _stage_ingest(paths, args, run_id, logger),
            )
            if stage_error is not None or status not in _PASSING_STAGE_STATUSES:
                failure_error = stage_error or f"ingest stage status {status}"

        if command in ("transform", "run") and failure_error is None:
            status, stage_error = run_stage(
                "transform",
                lambda: _stage_transform(paths, args, run_id, logger),
            )
            if stage_error is not None or status not in _PASSING_STAGE_STATUSES:
                failure_error = stage_error or f"transform stage status {status}"

        if command in ("validate", "run") and failure_error is None:
            status, stage_error = run_stage(
                "validate",
                lambda: _stage_validate(paths, args, run_id, logger),
            )
            if stage_error is not None or status != "PASSED":
                failure_error = stage_error or f"validation status {status}"

        if command in ("publish", "run") and failure_error is None:
            status, stage_error = run_stage(
                "publish",
                lambda: _stage_publish(paths, args, run_id, logger),
            )
            if stage_error is not None or status not in _PASSING_STAGE_STATUSES:
                failure_error = stage_error or f"publish stage status {status}"
    except Exception as exc:
        failure_error = f"{type(exc).__name__}: {exc}"
        logger.error("unexpected pipeline failure: %s", failure_error)

    try:
        record_path, payload = _write_run_record(
            paths,
            command=command,
            run_id=run_id,
            config_hash=config_hash,
            commit=commit,
            options=options,
            stages=stages,
            started_at=started_at,
            error=failure_error,
        )
    except Exception as exc:
        print(f"error: could not write pipeline run record: {exc}", file=sys.stderr)
        return 1

    exit_code = 0 if payload.get("status") == "PASSED" else 1
    if json_output:
        import json

        print(json.dumps(payload, indent=2, default=str))
    else:
        if exit_code == 0:
            print(
                f"Run {run_id} complete: {payload['status']} "
                f"(command={command}, config={config_hash[:12]}, git={commit}) | "
                f"metadata={record_path}",
                flush=True,
            )
        else:
            detail = failure_error or payload.get("error") or "pipeline failed"
            print(
                f"Run {run_id} failed: {detail} | metadata={record_path}",
                file=sys.stderr,
                flush=True,
            )
    return exit_code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
