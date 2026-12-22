"""Polite, observable HTTP client shared by all source adapters.

Implements the operational requirements of spec §1.9:

* explicit ``User-Agent`` on every request;
* configurable client-side rate limit;
* timeout;
* exponential backoff with retry on transport errors, ``429`` and ``5xx``;
* response checksum (SHA-256 of the raw bytes);
* request logging that never exposes secrets in URLs or headers.

The client is deliberately thin: it returns raw bytes plus retrieval metadata.
Snapshotting, parsing and normalization belong to the adapters.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from tenacity import Retrying, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from egypt_macro.config import HttpSettings, load_app_config
from egypt_macro.hashing import sha256_bytes
from egypt_macro.io import utc_now
from egypt_macro.log import get_logger

__all__ = [
    "HttpClient",
    "HttpError",
    "HttpResponse",
    "HttpStatusError",
    "RateLimiter",
    "redact_headers",
    "redact_url",
]

RETRYABLE_STATUS_CODES = frozenset({408, 425, 429, 500, 502, 503, 504})
SECRET_QUERY_KEYS = frozenset(
    {"api_key", "apikey", "key", "token", "access_token", "secret", "password", "auth", "auth_token"}
)
SECRET_HEADERS = frozenset({"authorization", "proxy-authorization", "cookie", "x-api-key", "api-key"})

DEFAULT_ACCEPT = "application/json, application/xml, text/csv, text/plain;q=0.9, */*;q=0.5"


class HttpError(RuntimeError):
    """Base error for failed HTTP retrievals."""


class HttpStatusError(HttpError):
    """Raised when the server responds with an HTTP error status."""

    def __init__(
        self,
        *,
        url: str,
        status_code: int,
        retry_after: float | None = None,
        body_preview: str = "",
    ) -> None:
        self.url = url
        self.status_code = status_code
        self.retry_after = retry_after
        self.body_preview = body_preview
        super().__init__(f"HTTP {status_code} for {url}")

    @property
    def retryable(self) -> bool:
        return self.status_code in RETRYABLE_STATUS_CODES


@dataclass(frozen=True)
class HttpResponse:
    """Raw response bytes plus provenance metadata."""

    url: str
    status_code: int
    content: bytes
    content_type: str | None
    retrieved_at: datetime
    elapsed_seconds: float

    @property
    def size_bytes(self) -> int:
        return len(self.content)

    @property
    def sha256(self) -> str:
        """SHA-256 of the raw response body (the snapshot content hash)."""
        return sha256_bytes(self.content)

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.content)


# ---------------------------------------------------------------------------
# Secret redaction
# ---------------------------------------------------------------------------


def redact_url(url: str) -> str:
    """Mask secret-looking query parameter values (e.g. ``api_key=...``)."""
    try:
        parts = urlsplit(str(url))
    except ValueError:
        return "<unparseable-url>"
    if not parts.query:
        return str(url)
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    redacted = [
        (name, "***" if name.lower() in SECRET_QUERY_KEYS else value) for name, value in pairs
    ]
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(redacted, safe="*"), parts.fragment)
    )


def redact_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Return a copy of ``headers`` with credential-bearing values masked."""
    return {
        str(name): ("***" if str(name).lower() in SECRET_HEADERS else str(value))
        for name, value in headers.items()
    }


def _parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        seconds = float(value.strip())
    except ValueError:
        return None
    return seconds if seconds >= 0 else None


# ---------------------------------------------------------------------------
# Rate limiting
# ---------------------------------------------------------------------------


class RateLimiter:
    """Thread-safe minimum-interval limiter (requests per second)."""

    def __init__(
        self,
        rate_per_second: float,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate_per_second <= 0:
            raise ValueError("rate_per_second must be > 0")
        self._interval = 1.0 / float(rate_per_second)
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_allowed: float | None = None

    @property
    def interval_seconds(self) -> float:
        return self._interval

    def wait(self) -> None:
        """Block until the next request is allowed by the configured rate."""
        with self._lock:
            now = self._clock()
            if self._next_allowed is not None and now < self._next_allowed:
                delay = self._next_allowed - now
                self._sleep(delay)
                now = self._next_allowed
            self._next_allowed = now + self._interval


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class HttpClient:
    """Synchronous GET/POST client with retry, rate limiting, and redacted logging.

    Parameters ``clock``, ``sleep``, ``transport`` and ``logger`` exist for
    deterministic tests: production callers rely on the defaults.
    """

    def __init__(
        self,
        settings: HttpSettings | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
        logger: Any | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        rate_limit_per_second: float | None = None,
    ) -> None:
        resolved = settings or load_app_config().http
        self._settings = resolved
        self._rate = float(
            rate_limit_per_second
            if rate_limit_per_second is not None
            else resolved.rate_limit_per_second
        )
        if self._rate <= 0:
            raise ValueError("rate_limit_per_second must be > 0")
        self._clock = clock
        self._logger = logger or get_logger("http")
        self._limiter = RateLimiter(self._rate, clock=clock, sleep=sleep)
        self._client = httpx.Client(
            timeout=httpx.Timeout(resolved.timeout_seconds),
            transport=transport,
            follow_redirects=True,
        )
        backoff = resolved.backoff_seconds
        self._retrying = Retrying(
            reraise=True,
            stop=stop_after_attempt(max(1, resolved.max_retries)),
            wait=wait_exponential_jitter(
                multiplier=backoff,
                max=resolved.backoff_max_seconds,
                jitter=backoff,
            ),
            retry=retry_if_exception(self._is_retryable),
            sleep=sleep,
        )

    # -- lifecycle --------------------------------------------------------

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> HttpClient:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    # -- public API -------------------------------------------------------

    def get(
        self,
        url: str,
        *,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        source_id: str | None = None,
    ) -> HttpResponse:
        """GET ``url`` with retry and rate limiting; return raw bytes + metadata."""
        return self._retrying(self._request_once, "GET", url, params, None, None, headers, source_id)

    def post(
        self,
        url: str,
        *,
        data: Mapping[str, Any] | None = None,
        json: Any | None = None,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
        source_id: str | None = None,
    ) -> HttpResponse:
        """POST ``url`` with retry and rate limiting; return raw bytes + metadata.

        ``data`` is form-encoded (repeated keys for list values are preserved,
        e.g. ``years[]=49&years[]=48``), while ``json`` sends a JSON body.  Only
        one of the two should be supplied.
        """
        if data is not None and json is not None:
            raise ValueError("post() accepts either data or json, not both")
        return self._retrying(self._request_once, "POST", url, params, data, json, headers, source_id)

    # -- internals --------------------------------------------------------

    @staticmethod
    def _is_retryable(exc: BaseException) -> bool:
        if isinstance(exc, HttpStatusError):
            return exc.retryable
        return isinstance(exc, httpx.TransportError)

    def _request_once(
        self,
        method: str,
        url: str,
        params: Mapping[str, Any] | None,
        data: Mapping[str, Any] | None,
        json_body: Any | None,
        headers: Mapping[str, str] | None,
        source_id: str | None,
    ) -> HttpResponse:
        self._limiter.wait()
        request_headers = {
            "User-Agent": self._settings.user_agent,
            "Accept": DEFAULT_ACCEPT,
        }
        if headers:
            request_headers.update({str(k): str(v) for k, v in headers.items()})

        request_kwargs: dict[str, Any] = {"params": params, "headers": request_headers}
        if method == "POST":
            if json_body is not None:
                request_kwargs["json"] = json_body
            elif data is not None:
                request_kwargs["data"] = data

        started = self._clock()
        try:
            response = self._client.request(method, url, **request_kwargs)
        except httpx.HTTPError as exc:
            elapsed = self._clock() - started
            self._logger.warning(
                "http_error method=%s url=%s source_id=%s elapsed=%.3fs error=%s",
                method,
                redact_url(str(exc.request.url) if exc.request is not None else url),
                source_id or "-",
                elapsed,
                type(exc).__name__,
            )
            raise

        elapsed = self._clock() - started
        safe_url = redact_url(str(response.request.url))
        content_type = response.headers.get("content-type")
        size = len(response.content)

        if response.status_code >= 400:
            self._logger.warning(
                "http_response method=%s url=%s status=%d bytes=%d elapsed=%.3fs source_id=%s",
                method,
                safe_url,
                response.status_code,
                size,
                elapsed,
                source_id or "-",
            )
            raise HttpStatusError(
                url=safe_url,
                status_code=response.status_code,
                retry_after=_parse_retry_after(response.headers.get("retry-after")),
                body_preview=response.text[:200] if size else "",
            )

        self._logger.info(
            "http_response method=%s url=%s status=%d bytes=%d elapsed=%.3fs source_id=%s sha256=%s",
            method,
            safe_url,
            response.status_code,
            size,
            elapsed,
            source_id or "-",
            sha256_bytes(response.content),
        )
        return HttpResponse(
            url=safe_url,
            status_code=response.status_code,
            content=response.content,
            content_type=content_type,
            retrieved_at=utc_now(),
            elapsed_seconds=elapsed,
        )
