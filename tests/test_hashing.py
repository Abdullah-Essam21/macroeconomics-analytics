"""Tests for deterministic hashing and identity primitives (spec §1.3, §1.11)."""

from __future__ import annotations

import re
from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from egypt_macro.hashing import (
    canonical_json,
    hash_payload,
    new_run_id,
    normalize_value,
    observation_id,
    row_hash,
    sha256_bytes,
    sha256_file,
    sha256_text,
    snapshot_id,
)
from egypt_macro.periods import CalendarBasis, annual, month


def test_sha256_known_vectors() -> None:
    assert sha256_bytes(b"abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert sha256_bytes(b"") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    assert sha256_text("abc") == sha256_bytes(b"abc")
    assert sha256_text("مصر") == sha256_bytes("مصر".encode())


def test_sha256_file_streams_same_digest(tmp_path) -> None:
    path = tmp_path / "payload.bin"
    payload = b"x" * (3 * 1024 * 1024 + 7)
    path.write_bytes(payload)
    assert sha256_file(path) == sha256_bytes(payload)
    assert sha256_file(path, chunk_size=1024) == sha256_bytes(payload)


def test_sha256_bytes_rejects_non_bytes() -> None:
    with pytest.raises(TypeError):
        sha256_bytes("abc")  # type: ignore[arg-type]


def test_canonical_json_is_key_order_independent() -> None:
    first = {"b": 2, "a": {"y": 1, "x": 2}}
    second = {"a": {"x": 2, "y": 1}, "b": 2}
    assert canonical_json(first) == canonical_json(second)
    assert hash_payload(first) == hash_payload(second)


def test_canonical_json_normalizes_types() -> None:
    assert canonical_json({"d": date(2024, 6, 30)}) == '{"d":"2024-06-30"}'
    assert canonical_json({"dt": datetime(2024, 6, 30, 12, 0)}) == '{"dt":"2024-06-30T12:00:00"}'
    assert canonical_json({"n": Decimal("1.5")}) == '{"n":1.5}'
    assert canonical_json({"n": 1.0}) == '{"n":1}'
    assert canonical_json({"n": float("nan")}) == '{"n":"NaN"}'
    assert canonical_json({"n": float("-inf")}) == '{"n":"-Infinity"}'
    assert canonical_json({"basis": CalendarBasis.FISCAL_YEAR}) == '{"basis":"FISCAL_YEAR"}'
    assert canonical_json({"t": (1, 2)}) == '{"t":[1,2]}'
    assert canonical_json({"s": {3, 1, 2}}) == '{"s":[1,2,3]}'


def test_row_hash_changes_with_any_value() -> None:
    base = {"indicator": "GDP", "value": "100", "source": "wdi"}
    assert row_hash(base) == row_hash(dict(reversed(list(base.items()))))
    assert row_hash(base) != row_hash({**base, "value": "101"})
    assert row_hash({"value": None}) != row_hash({"value": 0})
    assert row_hash({"value": 1}) == row_hash({"value": 1.0})


def test_hash_payload_is_64_hex() -> None:
    digest = hash_payload({"a": 1})
    assert re.fullmatch(r"[0-9a-f]{64}", digest)


def test_unsupported_hash_value_raises() -> None:
    with pytest.raises(TypeError):
        normalize_value(object())


def test_snapshot_id_identity_rules() -> None:
    digest = sha256_bytes(b"payload")
    sid = snapshot_id("world_bank_wdi", digest)
    assert sid == f"world_bank_wdi::{digest}"
    assert sid == snapshot_id("world_bank_wdi", digest.upper())
    assert sid != snapshot_id("imf_weo", digest)
    assert sid != snapshot_id("world_bank_wdi", sha256_bytes(b"payload2"))


@pytest.mark.parametrize(
    ("source_id", "digest"),
    [
        ("", "0" * 64),
        ("wdi", "not-a-hash"),
        ("wdi", "0" * 63),
        ("wdi", "g" * 64),
    ],
)
def test_snapshot_id_rejects_invalid_inputs(source_id: str, digest: str) -> None:
    with pytest.raises(ValueError):
        snapshot_id(source_id, digest)


def _oid(**overrides):
    params = {
        "indicator_code": "GDP_CURRENT_USD",
        "period": annual(2024),
        "source_id": "world_bank_wdi",
        "is_forecast": False,
        "vintage_date": date(2025, 1, 15),
        "snapshot_hash": "a" * 64,
        "source_series_code": "NY.GDP.MKTP.CD",
    }
    params.update(overrides)
    return observation_id(**params)


def test_observation_id_is_deterministic_and_sensitive() -> None:
    base = _oid()
    assert base == _oid()
    assert re.fullmatch(r"[0-9a-f]{64}", base)

    # A new vintage of the same observation is a distinct row.
    assert base != _oid(vintage_date=date(2025, 7, 1))
    assert base != _oid(snapshot_hash="b" * 64)
    # Forecast vs actual are distinct identities.
    assert base != _oid(is_forecast=True)
    # Calendar vs fiscal year with the same year number are distinct.
    assert base != _oid(period=annual(2024, CalendarBasis.FISCAL_YEAR))
    # Different frequency/period, indicator, source, or series code differ.
    assert base != _oid(period=month(2024, 1))
    assert base != _oid(indicator_code="GDP_PER_CAPITA_USD")
    assert base != _oid(source_id="imf_weo")
    assert base != _oid(source_series_code="NY.GDP.MKTP.KD.ZG")
    assert base != _oid(source_series_code=None)


def test_observation_id_requires_core_fields() -> None:
    with pytest.raises(ValueError):
        _oid(indicator_code="")
    with pytest.raises(ValueError):
        _oid(source_id="")


def test_observation_id_accepts_datetime_and_string_vintage() -> None:
    as_date = _oid(vintage_date=date(2025, 1, 15))
    assert _oid(vintage_date=datetime(2025, 1, 15, 9, 30)) == as_date
    assert _oid(vintage_date="2025-01-15") == as_date


def test_new_run_id_format_and_uniqueness() -> None:
    moment = datetime(2026, 12, 21, 10, 15, 0, tzinfo=timezone.utc)
    run_id = new_run_id(moment)
    assert re.fullmatch(r"2026-12-21T101500Z_[0-9a-f]{4}", run_id)
    assert new_run_id(moment) != run_id
    assert new_run_id() != new_run_id()
