"""Deterministic pure-DuckDB SQL DAG runner (spec §1.10, §5.5).

The platform deliberately avoids dbt.  SQL lives in numbered stage folders::

    00_bootstrap
    10_bronze
    20_silver
    30_gold
    90_validation

Scripts are ordered deterministically by ``(stage_order, numeric_prefix,
posix_path)`` and duplicate numeric prefixes are rejected *within a stage*
(the same prefix in different stages is valid).  Each script is hashed with
SHA-256 and its execution is recorded in ``ops.sql_script_runs``.  Execution
fails fast on the first SQL error.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from egypt_macro.hashing import new_run_id

__all__ = [
    "STAGE_ORDER",
    "SqlRunner",
    "SqlRunnerError",
    "SqlScript",
    "discover_sql_scripts",
    "normalized_path",
    "run_sql_dag",
    "script_key",
    "sql_checksum",
    "validate_duplicate_prefixes",
]

STAGE_ORDER: dict[str, int] = {
    "00_bootstrap": 0,
    "10_bronze": 1,
    "20_silver": 2,
    "30_gold": 3,
    "90_validation": 4,
}

Hook = Callable[[Any], None]


class SqlRunnerError(RuntimeError):
    """Raised when SQL discovery or execution fails."""


@dataclass(frozen=True)
class SqlScript:
    """One discovered SQL script with deterministic ordering metadata."""

    path: Path
    relative_path: str
    stage: str
    prefix: int
    checksum: str

    def read_text(self) -> str:
        return self.path.read_text(encoding="utf-8")


def normalized_path(path: str | Path) -> str:
    """Normalize a path to POSIX form for deterministic ordering and lineage."""
    return Path(path).as_posix()


def script_key(path: str | Path) -> tuple[int, int, str]:
    """Return the deterministic sort key for a SQL script path."""
    candidate = Path(path)
    stage = candidate.parent.name
    if stage not in STAGE_ORDER:
        raise ValueError(f"Unknown SQL stage: {stage}")

    prefix = candidate.name.split("_", 1)[0]
    if not prefix.isdigit():
        raise ValueError(f"SQL script lacks numeric prefix: {candidate}")

    return (
        STAGE_ORDER[stage],
        int(prefix),
        normalized_path(candidate),
    )


def validate_duplicate_prefixes(scripts: Collection[str | Path]) -> None:
    """Reject duplicate numeric prefixes within the same stage folder."""
    seen: set[tuple[str, str]] = set()
    for script in scripts:
        candidate = Path(script)
        stage = candidate.parent.name
        prefix = candidate.name.split("_", 1)[0]
        key = (stage, prefix)
        if key in seen:
            raise ValueError(f"Duplicate SQL prefix within stage {stage}: {prefix}")
        seen.add(key)


def sql_checksum(path: str | Path) -> str:
    """Return the SHA-256 checksum of a SQL script's raw bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def discover_sql_scripts(
    sql_dir: str | Path,
    *,
    stages: Collection[str] | None = None,
) -> list[SqlScript]:
    """Discover, validate and deterministically order ``*.sql`` scripts."""
    root = Path(sql_dir)
    if not root.is_dir():
        raise SqlRunnerError(f"SQL directory not found: {root}")

    if stages is not None:
        unknown = [stage for stage in stages if stage not in STAGE_ORDER]
        if unknown:
            raise ValueError(f"Unknown SQL stage(s): {', '.join(sorted(unknown))}")

    paths = sorted(root.rglob("*.sql"), key=script_key)
    if not paths:
        raise SqlRunnerError(f"No SQL scripts found under {root}")
    validate_duplicate_prefixes(paths)

    scripts: list[SqlScript] = []
    for path in paths:
        stage = path.parent.name
        if stages is not None and stage not in stages:
            continue
        prefix = int(path.name.split("_", 1)[0])
        scripts.append(
            SqlScript(
                path=path,
                relative_path=path.relative_to(root).as_posix(),
                stage=stage,
                prefix=prefix,
                checksum=sql_checksum(path),
            )
        )
    return scripts


_SCRIPT_RUNS_DDL = """
CREATE SCHEMA IF NOT EXISTS ops;
CREATE TABLE IF NOT EXISTS ops.sql_script_runs (
    run_id VARCHAR NOT NULL,
    stage VARCHAR NOT NULL,
    script_path VARCHAR NOT NULL,
    checksum VARCHAR NOT NULL,
    executed_at TIMESTAMP NOT NULL,
    PRIMARY KEY (run_id, script_path, checksum)
);
"""


class SqlRunner:
    """Executes the numbered SQL stages against a DuckDB connection."""

    def __init__(
        self,
        sql_dir: str | Path,
        *,
        stages: Collection[str] | None = None,
    ) -> None:
        self.sql_dir = Path(sql_dir)
        self.scripts = discover_sql_scripts(self.sql_dir, stages=stages)

    def run(
        self,
        con: Any,
        *,
        run_id: str | None = None,
        pre_hooks: Mapping[str, Hook] | None = None,
        record: bool = True,
    ) -> list[SqlScript]:
        """Execute scripts in order, failing fast on the first SQL error.

        ``pre_hooks`` maps either a script's POSIX relative path (for example
        ``"20_silver/020_current_views.sql"``), a stage name, or ``"*"`` to a
        callable receiving the DuckDB connection.  Each hook fires once,
        immediately before the matching script/stage runs.
        """
        resolved_run_id = run_id or new_run_id()
        hooks = dict(pre_hooks or {})
        fired: set[str] = set()
        if record:
            con.execute(_SCRIPT_RUNS_DDL)

        executed: list[SqlScript] = []
        for script in self.scripts:
            for hook_key in (script.relative_path, script.stage, "*"):
                hook = hooks.get(hook_key)
                if hook is not None and hook_key not in fired:
                    fired.add(hook_key)
                    hook(con)

            sql = script.read_text()
            try:
                con.execute(sql)
            except Exception as exc:  # DuckDB raises several exception types
                raise SqlRunnerError(
                    f"SQL script failed [{script.relative_path}]: {exc}"
                ) from exc

            if record:
                con.execute(
                    "INSERT INTO ops.sql_script_runs "
                    "(run_id, stage, script_path, checksum, executed_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    [
                        resolved_run_id,
                        script.stage,
                        script.relative_path,
                        script.checksum,
                        datetime.now(timezone.utc).replace(tzinfo=None),
                    ],
                )
            executed.append(script)
        return executed


def run_sql_dag(
    con: Any,
    sql_dir: str | Path,
    *,
    run_id: str | None = None,
    stages: Collection[str] | None = None,
    pre_hooks: Mapping[str, Hook] | None = None,
    record: bool = True,
) -> list[SqlScript]:
    """Convenience function: build a :class:`SqlRunner` and execute it."""
    runner = SqlRunner(sql_dir, stages=stages)
    return runner.run(con, run_id=run_id, pre_hooks=pre_hooks, record=record)
