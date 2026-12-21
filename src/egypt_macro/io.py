"""Filesystem and Parquet I/O helpers.

Two guarantees matter for this platform:

1. **Atomic writes for small control files.**  The publish manifest
   (``warehouse/current.json``) is swapped with ``os.replace`` on the same
   volume, so readers never observe a half-written manifest.
2. **Directory-based Parquet datasets only.**  The spec explicitly forbids
   mixing ``data/gold/macro_series.parquet`` with
   ``data/gold/macro_series/*.parquet``; every dataset here is a directory of
   Parquet part files, optionally Hive-partitioned.

Dataset writers build into a temporary sibling directory and swap it into place
so a failed write never leaves a half-populated dataset behind.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

__all__ = [
    "atomic_replace",
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_text",
    "dataset_files",
    "ensure_dir",
    "is_dataset_directory",
    "read_json",
    "read_parquet_dataset",
    "require_dataset_directory",
    "utc_now",
    "utc_now_iso",
    "write_parquet_dataset",
]

_PARQUET_SUFFIX = ".parquet"


# ---------------------------------------------------------------------------
# Time
# ---------------------------------------------------------------------------


def utc_now() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


def utc_now_iso() -> str:
    """Return the current UTC timestamp as ISO-8601 with a ``Z`` suffix."""
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Atomic file writes
# ---------------------------------------------------------------------------


def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and parents) if needed and return it as a ``Path``."""
    resolved = Path(path)
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _replace_with_retry(source: Path, target: Path, attempts: int = 8, delay: float = 0.05) -> None:
    """``os.replace`` with a short retry for transient Windows lock errors."""
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay * (attempt + 1))


def atomic_replace(source: str | Path, target: str | Path) -> None:
    """Atomically move/replace ``target`` with ``source`` (same volume required)."""
    _replace_with_retry(Path(source), Path(target))


def atomic_write_bytes(path: str | Path, data: bytes, *, fsync: bool = True) -> Path:
    """Write ``data`` to ``path`` atomically via a temp file + ``os.replace``."""
    target = Path(path)
    ensure_dir(target.parent)
    temp = target.with_name(f".{target.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("wb") as handle:
            handle.write(data)
            handle.flush()
            if fsync:
                os.fsync(handle.fileno())
        _replace_with_retry(temp, target)
    except BaseException:
        temp.unlink(missing_ok=True)
        raise
    return target


def atomic_write_text(path: str | Path, text: str, encoding: str = "utf-8") -> Path:
    """Atomically write text (UTF-8 by default, newlines preserved)."""
    return atomic_write_bytes(path, text.encode(encoding))


def atomic_write_json(path: str | Path, payload: Any, *, indent: int = 2) -> Path:
    """Atomically write JSON.  Used for manifests and run metadata."""
    serialized = json.dumps(payload, indent=indent, ensure_ascii=False, sort_keys=False) + "\n"
    return atomic_write_text(path, serialized)


def read_json(path: str | Path) -> Any:
    """Read and parse a JSON file (UTF-8)."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


# ---------------------------------------------------------------------------
# Parquet datasets (directory layout only)
# ---------------------------------------------------------------------------


def is_dataset_directory(path: str | Path) -> bool:
    """Return ``True`` if ``path`` is a directory (or a dir-style path)."""
    return Path(path).suffix.lower() != _PARQUET_SUFFIX


def require_dataset_directory(path: str | Path) -> Path:
    """Validate that ``path`` denotes a dataset directory, not a Parquet file.

    Raises ``ValueError`` for paths ending in ``.parquet`` because the platform
    uses directory-based dataset layouts exclusively (spec §5.6).
    """
    candidate = Path(path)
    if candidate.suffix.lower() == _PARQUET_SUFFIX:
        raise ValueError(
            f"Parquet datasets must be directories, not files: {candidate}. "
            "Use e.g. data/gold/macro_series/ instead of data/gold/macro_series.parquet"
        )
    if candidate.exists() and not candidate.is_dir():
        raise ValueError(f"Dataset path exists and is not a directory: {candidate}")
    return candidate


def dataset_files(path: str | Path) -> list[Path]:
    """List the Parquet part files of an existing dataset directory, sorted."""
    directory = Path(path)
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.rglob(f"*{_PARQUET_SUFFIX}") if p.is_file())


def write_parquet_dataset(
    frame: pl.DataFrame,
    directory: str | Path,
    *,
    partition_by: Sequence[str] | None = None,
    overwrite: bool = True,
    compression: str = "zstd",
    row_group_size: int | None = None,
) -> list[Path]:
    """Write ``frame`` as a directory-based Parquet dataset.

    Parameters
    ----------
    frame:
        Data to write.  Must be a Polars DataFrame; other libraries are rejected
        so the writer behaviour stays deterministic.
    directory:
        Dataset directory (never a ``.parquet`` file path).  When
        ``partition_by`` is given, Polars writes Hive-style
        ``column=value/`` subdirectories.
    overwrite:
        When ``True`` (default) the new dataset replaces the existing directory
        atomically by swapping a fully-written temporary sibling into place.
        When ``False`` the frame is written into the existing directory.
    """
    if not isinstance(frame, pl.DataFrame):
        raise TypeError(f"frame must be a polars.DataFrame, got {type(frame).__name__}")
    target = require_dataset_directory(directory)

    if partition_by:
        missing = [column for column in partition_by if column not in frame.columns]
        if missing:
            raise ValueError(f"partition_by columns not present in frame: {missing}")

    if row_group_size is not None and row_group_size <= 0:
        raise ValueError("row_group_size must be positive")

    if target.exists() and not target.is_dir():
        raise ValueError(f"Dataset path exists and is not a directory: {target}")

    ensure_dir(target.parent)

    def _write_into(destination: Path, filename: str) -> None:
        options: dict[str, Any] = {"compression": compression}
        if row_group_size is not None:
            options["row_group_size"] = row_group_size
        if partition_by:
            frame.write_parquet(
                destination, partition_by=list(partition_by), mkdir=True, **options
            )
        else:
            # Polars treats a bare path as a *file*; always write a part file
            # inside the dataset directory so the dataset stays directory-based.
            frame.write_parquet(destination / filename, **options)

    if not overwrite:
        ensure_dir(target)
        _write_into(target, f"part-{uuid.uuid4().hex[:8]}.parquet")
        return dataset_files(target)

    temp = target.with_name(f".{target.name}.tmp-{uuid.uuid4().hex}")
    backup: Path | None = None
    try:
        temp.mkdir(parents=True)
        _write_into(temp, "part-00000.parquet")
        if target.exists():
            backup = target.with_name(f".{target.name}.old-{uuid.uuid4().hex}")
            _replace_with_retry(target, backup)
        _replace_with_retry(temp, target)
    except BaseException:
        if not target.exists() and backup is not None and backup.exists():
            _replace_with_retry(backup, target)
            backup = None
        shutil.rmtree(temp, ignore_errors=True)
        raise
    finally:
        if backup is not None:
            shutil.rmtree(backup, ignore_errors=True)

    return dataset_files(target)


def read_parquet_dataset(
    directory: str | Path,
    *,
    columns: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Read a directory-based Parquet dataset (Hive partitions included)."""
    target = require_dataset_directory(directory)
    files = dataset_files(target)
    if not files:
        raise FileNotFoundError(f"No Parquet files found in dataset directory: {target}")
    scan = pl.scan_parquet(
        str(target / "**" / f"*{_PARQUET_SUFFIX}"),
        hive_partitioning=True,
    )
    if columns:
        scan = scan.select(list(columns))
    return scan.collect()
