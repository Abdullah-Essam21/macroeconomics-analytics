"""Deterministic hashing and identity primitives.

Reproducibility depends on every identifier being a pure function of its inputs.
This module provides:

* content hashing for immutable Bronze snapshots (spec §1.11);
* canonical JSON hashing so logically identical payloads hash identically
  regardless of key order or numeric representation;
* ``snapshot_id`` (``source_id`` + content SHA-256);
* ``observation_id`` for Silver rows, which includes the vintage so revised
  observations never collide with the values they replace;
* ``new_run_id`` for ingestion/publish runs.

Nothing here reads or writes the filesystem except :func:`sha256_file`, which
streams bytes and therefore handles multi-hundred-megabyte workbooks safely.
"""

from __future__ import annotations

import hashlib
import json
import math
import secrets
from collections.abc import Mapping
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any

from egypt_macro.periods import Period

__all__ = [
    "canonical_json",
    "hash_payload",
    "new_run_id",
    "normalize_value",
    "observation_id",
    "row_hash",
    "sha256_bytes",
    "sha256_file",
    "sha256_text",
    "snapshot_id",
]

DEFAULT_CHUNK_SIZE = 1024 * 1024  # 1 MiB


def sha256_bytes(payload: bytes) -> str:
    """Return the lowercase hex SHA-256 of ``payload``."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError(f"payload must be bytes, got {type(payload).__name__}")
    return hashlib.sha256(bytes(payload)).hexdigest()


def sha256_text(text: str, encoding: str = "utf-8") -> str:
    """Return the SHA-256 of ``text`` encoded with ``encoding``."""
    if not isinstance(text, str):
        raise TypeError(f"text must be str, got {type(text).__name__}")
    return sha256_bytes(text.encode(encoding))


def sha256_file(path: str | Path, chunk_size: int = DEFAULT_CHUNK_SIZE) -> str:
    """Return the SHA-256 of a file without loading it fully into memory."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_value(value: Any) -> Any:
    """Normalize a scalar to a stable, JSON-compatible representation.

    The goal is *determinism*, not fidelity: the same logical value must hash the
    same way whether it arrived from DuckDB, Polars, pandas, or a CSV parser.
    In particular integral floats collapse to integers (``1.0`` == ``1``) and
    non-finite floats become stable strings instead of ``NaN``.
    """
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        if value.is_integer():
            return int(value)
        return value
    if isinstance(value, Decimal):
        return normalize_value(float(value))
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, (bytes, bytearray, memoryview)):
        return sha256_bytes(bytes(value))
    raise TypeError(f"Value of type {type(value).__name__} is not canonically hashable")


def canonical_json(value: Any) -> str:
    """Serialize ``value`` to canonical JSON (sorted keys, no whitespace).

    ``allow_nan=False`` guarantees that the same logical payload can never
    produce two different hashes because of floating-point formatting quirks.
    """
    normalized = _normalize_structure(value)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _normalize_structure(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _normalize_structure(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_structure(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_normalize_structure(item) for item in value)
    return normalize_value(value)


def hash_payload(value: Any) -> str:
    """Hash a structured payload through its canonical JSON form."""
    return sha256_text(canonical_json(value))


def row_hash(row: Mapping[str, Any]) -> str:
    """Hash one source-shaped row (used for ``bronze.observations_raw.raw_row_hash``)."""
    if not isinstance(row, Mapping):
        raise TypeError(f"row must be a mapping, got {type(row).__name__}")
    return hash_payload(dict(row))


def snapshot_id(source_id: str, content_sha256: str) -> str:
    """Snapshot identity: ``source_id`` + content SHA-256 (spec §1.11).

    Retrieval metadata (URL, timestamp) is deliberately excluded: re-downloading
    identical bytes must resolve to the same snapshot, while a changed payload
    always produces a new snapshot.
    """
    if not source_id or not str(source_id).strip():
        raise ValueError("source_id must be a non-empty string")
    digest = str(content_sha256).strip().lower()
    if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
        raise ValueError(f"content_sha256 must be 64 hex characters, got {content_sha256!r}")
    return f"{source_id}::{digest}"


def observation_id(
    *,
    indicator_code: str,
    period: Period,
    source_id: str,
    is_forecast: bool,
    vintage_date: date | datetime | str,
    snapshot_hash: str,
    source_series_code: str | None = None,
) -> str:
    """Deterministic primary key for a Silver observation.

    The natural observation identity is
    ``(indicator_code, freq, period_start, period_end, calendar_basis, source_id,
    is_forecast)`` (spec §1.3).  Because revisions are retained as separate
    vintages, the *row* identity additionally includes ``vintage_date`` and
    ``snapshot_hash``.  Re-ingesting the same snapshot therefore produces the
    same IDs (idempotency), while a revised value produces a new row.
    """
    if not indicator_code:
        raise ValueError("indicator_code must be a non-empty string")
    if not source_id:
        raise ValueError("source_id must be a non-empty string")
    if isinstance(vintage_date, datetime):
        vintage_iso = vintage_date.date().isoformat()
    elif isinstance(vintage_date, date):
        vintage_iso = vintage_date.isoformat()
    else:
        vintage_iso = str(vintage_date).strip()

    payload = {
        "indicator_code": indicator_code,
        "freq": period.freq.value,
        "period_start": period.period_start.isoformat(),
        "period_end": period.period_end.isoformat(),
        "calendar_basis": period.calendar_basis.value,
        "source_id": source_id,
        "source_series_code": source_series_code,
        "is_forecast": bool(is_forecast),
        "vintage_date": vintage_iso,
        "snapshot_hash": snapshot_hash,
    }
    return hash_payload(payload)


def new_run_id(now: datetime | None = None, *, suffix_bytes: int = 2) -> str:
    """Generate a sortable run identifier, e.g. ``2026-12-21T101500Z_7a91``.

    Matches the manifest example in spec §3.14.  ``now`` is injectable for tests.
    """
    moment = now or datetime.now(timezone.utc)
    if moment.tzinfo is not None:
        moment = moment.astimezone(timezone.utc)
    suffix = secrets.token_hex(suffix_bytes)
    return f"{moment.strftime('%Y-%m-%dT%H%M%SZ')}_{suffix}"
