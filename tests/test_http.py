"""Tests for the polite HTTP client (spec §1.9) using in-memory transports."""

from __future__ import annotations

import logging

import httpx
import pytest

from egypt_macro.config import HttpSettings
from egypt_macro.hashing import sha256_bytes
from egypt_macro.http import (
    HttpClient,
    HttpStatusError,
    RateLimiter,
    redact_headers,
    redact_url,
)


def _settings(**overrides) -> HttpSettings:
    values = dict(
        user_agent="egypt-macro-platform-test/1.0",
        timeout_seconds=5.0,
        max_retries=3,
        backoff_seconds=0.0,
        backoff_max_seconds=0.0,
        rate_limit_per_second=1000.0,
    )
    values.update(overrides)
    return HttpSettings(**values)


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def _capturing_logger() -> tuple[logging.Logger, _ListHandler]:
    logger = logging.getLogger("egypt_macro.test_http")
    logger.handlers.clear()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    handler = _ListHandler()
    logger.addHandler(handler)
    return logger, handler


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------


def test_redact_url_masks_secret_query_parameters() -> None:
    url = (
        "https://api.stlouisfed.org/fred/series/observations"
        "?series_id=GDP&api_key=supersecret&file_type=json"
    )
    redacted = redact_url(url)
    assert "supersecret" not in redacted
    assert "api_key=***" in redacted
    assert "series_id=GDP" in redacted
    assert "file_type=json" in redacted


def test_redact_url_without_query_is_unchanged() -> None:
    url = "https://api.worldbank.org/v2/country/EGY/indicator/NY.GDP.MKTP.CD"
    assert redact_url(url) == url


def test_redact_headers_masks_credentials() -> None:
    headers = {"Authorization": "Bearer abc", "X-API-Key": "k", "Accept": "application/json"}
    redacted = redact_headers(headers)
    assert redacted == {"Authorization": "***", "X-API-Key": "***", "Accept": "application/json"}
    assert headers["Authorization"] == "Bearer abc"  # input not mutated


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------


def test_rate_limiter_enforces_minimum_interval() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    limiter = RateLimiter(2.0, clock=lambda: now[0], sleep=fake_sleep)
    assert limiter.interval_seconds == 0.5

    limiter.wait()  # t=0, next allowed at 0.5
    limiter.wait()  # sleeps 0.5 -> t=0.5, next 1.0
    limiter.wait()  # sleeps 0.5 -> t=1.0, next 1.5
    assert sleeps == [0.5, 0.5]


def test_rate_limiter_rejects_non_positive_rate() -> None:
    with pytest.raises(ValueError):
        RateLimiter(0)


# ---------------------------------------------------------------------------
# Client behaviour
# ---------------------------------------------------------------------------


def test_get_returns_bytes_checksum_and_metadata() -> None:
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return httpx.Response(
            200,
            content=b'{"ok": true}',
            headers={"content-type": "application/json"},
        )

    client = HttpClient(
        _settings(),
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    with client:
        response = client.get(
            "https://example.test/api",
            params={"series": "GDP", "api_key": "topsecret"},
            headers={"X-Custom": "1"},
            source_id="example",
        )

    assert response.status_code == 200
    assert response.content == b'{"ok": true}'
    assert response.json() == {"ok": True}
    assert response.sha256 == sha256_bytes(b'{"ok": true}')
    assert response.content_type == "application/json"
    assert response.size_bytes == len(b'{"ok": true}')
    assert response.retrieved_at.tzinfo is not None
    assert "topsecret" not in response.url
    assert "api_key=***" in response.url

    request = seen_requests[0]
    assert request.headers["user-agent"] == "egypt-macro-platform-test/1.0"
    assert request.headers["x-custom"] == "1"
    assert request.url.params["series"] == "GDP"


def test_retries_on_retryable_status_then_succeeds() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(503, text="busy")
        if len(attempts) == 2:
            return httpx.Response(429, text="slow down", headers={"retry-after": "1"})
        return httpx.Response(200, content=b"done")

    client = HttpClient(
        _settings(max_retries=3),
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    with client:
        response = client.get("https://example.test/data")

    assert response.content == b"done"
    assert len(attempts) == 3


def test_retries_on_transport_error_then_succeeds() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) < 3:
            raise httpx.ConnectError("boom", request=request)
        return httpx.Response(200, content=b"ok")

    client = HttpClient(
        _settings(max_retries=3),
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    with client:
        response = client.get("https://example.test/data")

    assert response.content == b"ok"
    assert len(attempts) == 3


def test_non_retryable_status_is_not_retried() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        return httpx.Response(404, text="missing")

    client = HttpClient(
        _settings(max_retries=3),
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    with client, pytest.raises(HttpStatusError) as excinfo:
        client.get("https://example.test/missing")

    assert len(attempts) == 1
    assert excinfo.value.status_code == 404
    assert excinfo.value.retryable is False


def test_retry_exhaustion_raises_last_error() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        return httpx.Response(500, text="server error")

    client = HttpClient(
        _settings(max_retries=2),
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    with client, pytest.raises(HttpStatusError) as excinfo:
        client.get("https://example.test/fail")

    assert len(attempts) == 2
    assert excinfo.value.status_code == 500
    assert excinfo.value.retryable is True
    assert excinfo.value.body_preview == "server error"


def test_post_sends_form_data_with_repeated_keys() -> None:
    seen_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_requests.append(request)
        return httpx.Response(200, content=b'{"ok": true}')

    client = HttpClient(
        _settings(),
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    with client:
        response = client.post(
            "https://example.test/report",
            data={"years[]": ["49", "48"], "sectors[]": ["33"]},
            headers={"X-Requested-With": "XMLHttpRequest"},
            source_id="mped",
        )

    assert response.status_code == 200
    assert response.json() == {"ok": True}
    request = seen_requests[0]
    assert request.method == "POST"
    assert request.headers["x-requested-with"] == "XMLHttpRequest"
    assert request.headers["user-agent"] == "egypt-macro-platform-test/1.0"
    body = request.content.decode()
    assert "years%5B%5D=49" in body
    assert "years%5B%5D=48" in body
    assert "sectors%5B%5D=33" in body


def test_post_sends_json_body_and_retries() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(503, text="busy")
        assert request.headers["content-type"].startswith("application/json")
        return httpx.Response(200, content=b"[]")

    client = HttpClient(
        _settings(max_retries=3),
        transport=httpx.MockTransport(handler),
        sleep=lambda _: None,
    )
    with client:
        response = client.post("https://example.test/report", json={"a": 1})

    assert response.content == b"[]"
    assert len(attempts) == 2


def test_post_rejects_data_and_json_together() -> None:
    client = HttpClient(
        _settings(),
        transport=httpx.MockTransport(lambda request: httpx.Response(200, content=b"[]")),
        sleep=lambda _: None,
    )
    with client, pytest.raises(ValueError):
        client.post("https://example.test/report", data={"a": "1"}, json={"a": 1})


def test_request_logging_never_leaks_secrets() -> None:
    logger, handler = _capturing_logger()

    def ok(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"[]")

    def failing(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="busy")

    with HttpClient(
        _settings(),
        transport=httpx.MockTransport(ok),
        logger=logger,
        sleep=lambda _: None,
    ) as client:
        client.get("https://example.test/data?api_key=leak-me", source_id="demo")

    with HttpClient(
        _settings(max_retries=1),
        transport=httpx.MockTransport(failing),
        logger=logger,
        sleep=lambda _: None,
    ) as client, pytest.raises(HttpStatusError):
        client.get("https://example.test/data?token=also-leak", source_id="demo")

    joined = "\n".join(handler.messages)
    assert "leak-me" not in joined
    assert "also-leak" not in joined
    assert "api_key=***" in joined
    assert "status=200" in joined
    assert "status=503" in joined
    assert "source_id=demo" in joined
