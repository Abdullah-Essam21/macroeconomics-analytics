"""Tests for atomic writes and directory-based Parquet datasets (spec §5.6)."""

from __future__ import annotations

import json

import polars as pl
import pytest

from egypt_macro.io import (
    atomic_replace,
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    dataset_files,
    ensure_dir,
    is_dataset_directory,
    read_json,
    read_parquet_dataset,
    require_dataset_directory,
    write_parquet_dataset,
)

# ---------------------------------------------------------------------------
# Atomic file writes
# ---------------------------------------------------------------------------


def test_atomic_write_bytes_and_overwrite(tmp_path) -> None:
    target = tmp_path / "nested" / "payload.bin"
    returned = atomic_write_bytes(target, b"first")
    assert returned == target
    assert target.read_bytes() == b"first"

    atomic_write_bytes(target, b"second")
    assert target.read_bytes() == b"second"

    leftovers = [p.name for p in target.parent.iterdir() if p.name != target.name]
    assert leftovers == []


def test_atomic_write_text_utf8_and_json(tmp_path) -> None:
    text_path = tmp_path / "note.txt"
    atomic_write_text(text_path, "التضخم 12.5%\n")
    assert text_path.read_text(encoding="utf-8") == "التضخم 12.5%\n"

    json_path = tmp_path / "current.json"
    payload = {"schema_version": 1, "run_id": "2026-12-21T101500Z_7a91", "status": "published"}
    atomic_write_json(json_path, payload)
    assert read_json(json_path) == payload
    assert json.loads(json_path.read_text(encoding="utf-8")) == payload
    assert json_path.read_text(encoding="utf-8").endswith("\n")


def test_atomic_replace_moves_file(tmp_path) -> None:
    source = tmp_path / "source.json"
    target = tmp_path / "target.json"
    source.write_text('{"new": true}', encoding="utf-8")
    target.write_text('{"old": true}', encoding="utf-8")
    atomic_replace(source, target)
    assert read_json(target) == {"new": True}
    assert not source.exists()


def test_ensure_dir_is_idempotent(tmp_path) -> None:
    target = tmp_path / "a" / "b"
    assert ensure_dir(target) == target
    assert ensure_dir(target).is_dir()


# ---------------------------------------------------------------------------
# Dataset path validation
# ---------------------------------------------------------------------------


def test_dataset_must_be_a_directory_not_a_parquet_file(tmp_path) -> None:
    assert is_dataset_directory(tmp_path / "macro_series")
    assert not is_dataset_directory(tmp_path / "macro_series.parquet")
    with pytest.raises(ValueError):
        require_dataset_directory(tmp_path / "macro_series.parquet")
    with pytest.raises(ValueError):
        write_parquet_dataset(pl.DataFrame({"a": [1]}), tmp_path / "macro_series.parquet")

    file_path = tmp_path / "existing"
    file_path.write_text("not a dir", encoding="utf-8")
    with pytest.raises(ValueError):
        require_dataset_directory(file_path)


# ---------------------------------------------------------------------------
# Parquet datasets
# ---------------------------------------------------------------------------


def test_write_and_read_simple_dataset(tmp_path) -> None:
    frame = pl.DataFrame(
        {
            "indicator_code": ["GDP_REAL_GROWTH", "CPI_INFLATION"],
            "value": [4.2, 28.3],
        }
    )
    directory = tmp_path / "gold" / "sample"
    written = write_parquet_dataset(frame, directory)

    assert directory.is_dir()
    assert written
    assert all(p.suffix == ".parquet" for p in written)
    assert all(directory in p.parents for p in written)
    # No sibling "<name>.parquet" file is ever created.
    assert not (tmp_path / "gold" / "sample.parquet").exists()

    restored = read_parquet_dataset(directory)
    assert restored.sort("indicator_code").equals(frame.sort("indicator_code"))


def test_partitioned_dataset_uses_hive_layout_and_roundtrips(tmp_path) -> None:
    frame = pl.DataFrame(
        {
            "indicator_code": ["GDP", "GDP", "CPI"],
            "freq": ["ANNUAL", "ANNUAL", "MONTHLY"],
            "calendar_basis": ["CALENDAR_YEAR", "CALENDAR_YEAR", "CALENDAR_MONTH"],
            "period_end": ["2023-12-31", "2024-12-31", "2024-12-31"],
            "value": [1.0, 2.0, 3.0],
        }
    )
    directory = tmp_path / "gold" / "macro_series"
    write_parquet_dataset(
        frame, directory, partition_by=["freq", "calendar_basis"]
    )

    hive_dirs = {
        p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_dir()
    }
    assert "freq=ANNUAL/calendar_basis=CALENDAR_YEAR" in hive_dirs
    assert "freq=MONTHLY/calendar_basis=CALENDAR_MONTH" in hive_dirs

    restored = read_parquet_dataset(directory)
    assert set(frame.columns) <= set(restored.columns)
    assert restored.select(frame.columns).sort("indicator_code", "period_end").equals(
        frame.sort("indicator_code", "period_end")
    )


def test_overwrite_replaces_stale_partitions(tmp_path) -> None:
    directory = tmp_path / "gold" / "kpi_macro"
    first = pl.DataFrame({"freq": ["ANNUAL", "MONTHLY"], "value": [1.0, 2.0]})
    write_parquet_dataset(first, directory, partition_by=["freq"])
    assert len(dataset_files(directory)) == 2

    second = pl.DataFrame({"freq": ["ANNUAL"], "value": [9.0]})
    write_parquet_dataset(second, directory, partition_by=["freq"])

    files = dataset_files(directory)
    assert len(files) == 1
    assert not (directory / "freq=MONTHLY").exists()
    restored = read_parquet_dataset(directory)
    assert restored["value"].to_list() == [9.0]

    # Temporary/backup directories are cleaned up.
    siblings = {p.name for p in directory.parent.iterdir()}
    assert siblings == {"kpi_macro"}


def test_failed_partition_column_does_not_clobber_existing_dataset(tmp_path) -> None:
    directory = tmp_path / "gold" / "keep"
    original = pl.DataFrame({"freq": ["ANNUAL"], "value": [1.0]})
    write_parquet_dataset(original, directory, partition_by=["freq"])

    with pytest.raises(ValueError):
        write_parquet_dataset(
            pl.DataFrame({"freq": ["ANNUAL"]}), directory, partition_by=["missing"]
        )
    assert read_parquet_dataset(directory)["value"].to_list() == [1.0]


def test_write_parquet_dataset_validates_arguments(tmp_path) -> None:
    with pytest.raises(TypeError):
        write_parquet_dataset({"a": [1]}, tmp_path / "x")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        write_parquet_dataset(pl.DataFrame({"a": [1]}), tmp_path / "x", row_group_size=0)


def test_empty_dataframe_roundtrips(tmp_path) -> None:
    frame = pl.DataFrame({"indicator_code": [], "value": []}, schema={"indicator_code": pl.String, "value": pl.Float64})
    directory = tmp_path / "gold" / "empty"
    write_parquet_dataset(frame, directory)
    restored = read_parquet_dataset(directory)
    assert restored.height == 0
    assert restored.columns == ["indicator_code", "value"]


def test_read_missing_or_empty_dataset_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        read_parquet_dataset(tmp_path / "does_not_exist")

    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        read_parquet_dataset(empty_dir)
    assert dataset_files(empty_dir) == []
