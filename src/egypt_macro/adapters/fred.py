"""FRED (Federal Reserve Economic Data) adapter (spec §2.1).

Uses ``GET {base_url}/series/observations`` with ``series_id``,
``file_type=json`` and an ``api_key`` read from the environment
(``source.api_key_env``, default ``FRED_API_KEY``).  The key is never stored
in the config, logged, or persisted into snapshot metadata: the HTTP client
records a redacted URL and the resource parameters omit the key entirely.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from egypt_macro.adapters.base import (
    IngestContext,
    NormalizedObservation,
    RawSnapshot,
    Resource,
    SourceAdapter,
    SourceParseError,
    normalize_standard_rows,
)
from egypt_macro.catalog import IndicatorConfig, SourceMapping
from egypt_macro.config import get_env

__all__ = ["FredAdapter"]


class FredAdapter(SourceAdapter):
    adapter_name = "fred"

    def _base_url(self) -> str:
        if not self.source.base_url:
            raise SourceParseError(
                f"source[{self.source_id}] requires base_url for the FRED adapter"
            )
        return self.source.base_url.rstrip("/")

    def _api_key(self) -> str:
        env_name = self.source.api_key_env or "FRED_API_KEY"
        key = get_env(env_name, required=True)
        assert key is not None
        return key

    def discover(
        self,
        mappings: Sequence[tuple[IndicatorConfig, SourceMapping]],
        context: IngestContext,
    ) -> list[Resource]:
        base = self._base_url()
        # Fail fast at discovery time when the credential is absent.
        self._api_key()
        resources: list[Resource] = []
        for indicator, mapping in mappings:
            if mapping.source_id != self.source_id:
                continue
            code = mapping.source_series_code
            resources.append(
                Resource(
                    source_id=self.source_id,
                    resource_id=f"fred:{code}",
                    indicator_code=indicator.indicator_code,
                    mapping=mapping,
                    url=f"{base}/series/observations",
                    params={
                        "series_id": code,
                        "file_type": "json",
                        "observation_start": f"{context.start_year}-01-01",
                        "observation_end": f"{context.end_year}-12-31",
                    },
                    metadata={"series_code": code},
                )
            )
        return resources

    def fetch(self, resource: Resource) -> bytes:
        if self._http is None:
            raise SourceParseError("FredAdapter requires an HTTP client")
        if not resource.url:
            raise SourceParseError(f"resource {resource.resource_id} has no URL")
        params = {**resource.params, "api_key": self._api_key()}
        response = self._http.get(resource.url, params=params, source_id=self.source_id)
        self._record_fetch(
            resource,
            content_type=response.content_type,
            source_url=response.url,  # already redacted by HttpClient
            retrieved_at=response.retrieved_at,
        )
        return response.content

    def parse(self, snapshot: RawSnapshot) -> list[Mapping[str, Any]]:
        try:
            payload = json.loads(snapshot.read_bytes())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SourceParseError(
                f"FRED snapshot {snapshot.snapshot_id} is not valid JSON: {exc}"
            ) from exc
        if not isinstance(payload, Mapping):
            raise SourceParseError(f"Unexpected FRED payload root in {snapshot.snapshot_id}")
        if "error_message" in payload:
            raise SourceParseError(
                f"FRED API error for {snapshot.snapshot_id}: {payload.get('error_message')}"
            )
        observations = payload.get("observations")
        if not isinstance(observations, list):
            raise SourceParseError(
                f"FRED payload has no observations list in {snapshot.snapshot_id}"
            )
        rows: list[Mapping[str, Any]] = []
        for entry in observations:
            if not isinstance(entry, Mapping):
                raise SourceParseError(
                    f"FRED observation is not an object in {snapshot.snapshot_id}"
                )
            raw_value = entry.get("value")
            # FRED encodes missing values as "."; keep the token so the
            # numeric parser maps it to MISSING_SOURCE explicitly.
            rows.append(
                {
                    "series_code": snapshot.series_code,
                    "period_label": entry.get("date"),
                    "raw_value": raw_value,
                    "obs_status": None,
                }
            )
        return rows

    def normalize(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        indicator: IndicatorConfig,
        mapping: SourceMapping,
        snapshot: RawSnapshot,
    ) -> list[NormalizedObservation]:
        return normalize_standard_rows(
            rows,
            indicator=indicator,
            mapping=mapping,
            snapshot=snapshot,
            logger=self._logger,
        )
