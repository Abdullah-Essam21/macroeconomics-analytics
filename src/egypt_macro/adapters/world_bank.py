"""World Bank World Development Indicators adapter (spec §2.1).

Uses the public v2 JSON API::

    GET {base_url}country/{country}/indicator/{series_code}
        ?format=json&per_page=20000&date={start_year}:{end_year}

The response is ``[metadata, rows]`` where each row has ``indicator``,
``country``, ``date`` (a year label) and ``value``.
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

__all__ = ["WorldBankAdapter"]


class WorldBankAdapter(SourceAdapter):
    adapter_name = "world_bank"

    def _base_url(self) -> str:
        if not self.source.base_url:
            raise SourceParseError(
                f"source[{self.source_id}] requires base_url for the World Bank adapter"
            )
        return self.source.base_url.rstrip("/") + "/"

    def discover(
        self,
        mappings: Sequence[tuple[IndicatorConfig, SourceMapping]],
        context: IngestContext,
    ) -> list[Resource]:
        base = self._base_url()
        country = self.source.country_code or "EGY"
        resources: list[Resource] = []
        for indicator, mapping in mappings:
            if mapping.source_id != self.source_id:
                continue
            code = mapping.source_series_code
            url = f"{base}country/{country}/indicator/{code}"
            resources.append(
                Resource(
                    source_id=self.source_id,
                    resource_id=f"wdi:{code}",
                    indicator_code=indicator.indicator_code,
                    mapping=mapping,
                    url=url,
                    params={
                        "format": self.source.format or "json",
                        "per_page": 20000,
                        "date": f"{context.start_year}:{context.end_year}",
                    },
                    metadata={"series_code": code, "country": country},
                )
            )
        return resources

    def fetch(self, resource: Resource) -> bytes:
        if self._http is None:
            raise SourceParseError("WorldBankAdapter requires an HTTP client")
        if not resource.url:
            raise SourceParseError(f"resource {resource.resource_id} has no URL")
        response = self._http.get(
            resource.url, params=resource.params, source_id=self.source_id
        )
        self._record_fetch(
            resource,
            content_type=response.content_type,
            source_url=response.url,
            retrieved_at=response.retrieved_at,
        )
        return response.content

    def parse(self, snapshot: RawSnapshot) -> list[Mapping[str, Any]]:
        try:
            payload = json.loads(snapshot.read_bytes())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SourceParseError(
                f"World Bank snapshot {snapshot.snapshot_id} is not valid JSON: {exc}"
            ) from exc
        if not isinstance(payload, list) or not payload:
            raise SourceParseError(
                f"Unexpected World Bank payload shape in {snapshot.snapshot_id}"
            )
        if len(payload) == 1:
            # Error responses look like [{"message": [...]}].
            raise SourceParseError(
                f"World Bank API returned an error for {snapshot.snapshot_id}: {payload[0]!r}"
            )
        if len(payload) < 2 or not isinstance(payload[0], Mapping):
            raise SourceParseError(
                f"Unexpected World Bank payload structure in {snapshot.snapshot_id}"
            )
        data = payload[1]
        if data is None:
            raise SourceParseError(
                f"World Bank payload has no data array for {snapshot.snapshot_id}"
            )
        if not isinstance(data, list):
            raise SourceParseError(
                f"World Bank data member is not a list in {snapshot.snapshot_id}"
            )
        rows: list[Mapping[str, Any]] = []
        for entry in data:
            if not isinstance(entry, Mapping):
                raise SourceParseError(
                    f"World Bank row is not an object in {snapshot.snapshot_id}"
                )
            indicator_info = entry.get("indicator") or {}
            series_code = (
                indicator_info.get("id") if isinstance(indicator_info, Mapping) else None
            )
            rows.append(
                {
                    "series_code": series_code,
                    "period_label": entry.get("date"),
                    "raw_value": entry.get("value"),
                    "obs_status": entry.get("obs_status"),
                    "source_series_name": entry.get("indicator", {}).get("value")
                    if isinstance(entry.get("indicator"), Mapping)
                    else None,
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
