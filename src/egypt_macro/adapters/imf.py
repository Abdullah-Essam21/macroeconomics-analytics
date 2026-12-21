"""IMF adapter covering the WEO DataMapper and IFS SDMX JSON APIs.

* ``dataset: WEO`` uses ``{base_url}/{series_code}/{country}`` and parses
  ``values[series][country][year] = value``.  Projection years are flagged as
  forecasts through the mapping's ``forecast_policy: weo_projection`` (the
  observation is a forecast when its period end is after the vintage date).
* ``dataset: IFS`` uses ``{base_url}/CompactData/IFS/{series_key}`` and parses
  SDMX ``CompactData.DataSet.Series.Obs`` (dict or list).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from egypt_macro.adapters.base import (
    AdapterError,
    IngestContext,
    NormalizedObservation,
    RawSnapshot,
    Resource,
    SourceAdapter,
    SourceParseError,
    normalize_standard_rows,
)
from egypt_macro.catalog import IndicatorConfig, SourceMapping

__all__ = ["ImfAdapter"]


class ImfAdapter(SourceAdapter):
    adapter_name = "imf"

    @property
    def dataset(self) -> str:
        dataset = (self.source.dataset or "").strip().upper()
        if dataset not in {"WEO", "IFS"}:
            raise AdapterError(
                f"source[{self.source_id}] has unsupported IMF dataset {self.source.dataset!r}; "
                "expected 'WEO' or 'IFS'"
            )
        return dataset

    def _base_url(self) -> str:
        if not self.source.base_url:
            default = (
                "https://www.imf.org/external/datamapper/api/v1"
                if self.dataset == "WEO"
                else "https://dataservices.imf.org/REST/SDMX_JSON.svc"
            )
            return default
        return self.source.base_url.rstrip("/")

    def discover(
        self,
        mappings: Sequence[tuple[IndicatorConfig, SourceMapping]],
        context: IngestContext,
    ) -> list[Resource]:
        dataset = self.dataset
        base = self._base_url()
        country = self.source.country_code or "EGY"
        resources: list[Resource] = []
        for indicator, mapping in mappings:
            if mapping.source_id != self.source_id:
                continue
            code = mapping.source_series_code
            if dataset == "WEO":
                url = f"{base}/{code}/{country}"
                resources.append(
                    Resource(
                        source_id=self.source_id,
                        resource_id=f"weo:{code}",
                        indicator_code=indicator.indicator_code,
                        mapping=mapping,
                        url=url,
                        params={},
                        metadata={"dataset": "WEO", "series_code": code, "country": country},
                    )
                )
            else:
                url = f"{base}/CompactData/IFS/{code}"
                resources.append(
                    Resource(
                        source_id=self.source_id,
                        resource_id=f"ifs:{code}",
                        indicator_code=indicator.indicator_code,
                        mapping=mapping,
                        url=url,
                        params={
                            "startPeriod": str(context.start_year),
                            "endPeriod": str(context.end_year),
                        },
                        metadata={"dataset": "IFS", "series_code": code},
                    )
                )
        return resources

    def fetch(self, resource: Resource) -> bytes:
        if self._http is None:
            raise SourceParseError("ImfAdapter requires an HTTP client")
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

    def _snapshot_dataset(self, snapshot: RawSnapshot) -> str:
        dataset = (self.source.dataset or "").strip().upper()
        if dataset in {"WEO", "IFS"}:
            return dataset
        raise SourceParseError(
            f"Cannot parse snapshot {snapshot.snapshot_id}: source[{self.source_id}] "
            "has no WEO/IFS dataset configured"
        )

    def parse(self, snapshot: RawSnapshot) -> list[Mapping[str, Any]]:
        try:
            payload = json.loads(snapshot.read_bytes())
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SourceParseError(
                f"IMF snapshot {snapshot.snapshot_id} is not valid JSON: {exc}"
            ) from exc
        if not isinstance(payload, Mapping):
            raise SourceParseError(
                f"Unexpected IMF payload root in {snapshot.snapshot_id}"
            )
        dataset = self._snapshot_dataset(snapshot)
        if dataset == "WEO":
            return self._parse_weo(payload, snapshot)
        return self._parse_ifs(payload, snapshot)

    def _parse_weo(
        self, payload: Mapping[str, Any], snapshot: RawSnapshot
    ) -> list[Mapping[str, Any]]:
        values = payload.get("values")
        if values is None:
            # DataMapper returns the indicator metadata (countries/groups/
            # regions/api) without a ``values`` key when a series has no data.
            if "countries" in payload or "groups" in payload or "regions" in payload:
                return []
            message = payload.get("error") or payload.get("message") or "missing 'values'"
            raise SourceParseError(
                f"Unexpected IMF WEO payload in {snapshot.snapshot_id}: {message}"
            )
        if not isinstance(values, Mapping):
            raise SourceParseError(
                f"Unexpected IMF WEO payload in {snapshot.snapshot_id}: 'values' is not an object"
            )
        # DataMapper returns every country for a ``/series/EGY`` request.  Keep
        # only the configured country and (when known from the snapshot) the
        # requested series so Bronze/Silver are not flooded with other countries.
        country = (self.source.country_code or "EGY").strip()
        expected_series = snapshot.series_code
        rows: list[Mapping[str, Any]] = []
        for series_code, by_country in values.items():
            if not isinstance(series_code, str) or not series_code.strip():
                continue
            if expected_series and series_code != expected_series:
                continue
            if not isinstance(by_country, Mapping):
                continue
            by_year = by_country.get(country)
            if not isinstance(by_year, Mapping):
                continue
            for year_label, value in by_year.items():
                if not str(year_label).strip() or value is None:
                    continue
                rows.append(
                    {
                        "series_code": series_code,
                        "period_label": str(year_label),
                        "raw_value": value,
                        "obs_status": None,
                    }
                )
        return rows

    @staticmethod
    def _as_list(value: Any) -> list[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        return [value]

    def _parse_ifs(
        self, payload: Mapping[str, Any], snapshot: RawSnapshot
    ) -> list[Mapping[str, Any]]:
        compact = payload.get("CompactData")
        if not isinstance(compact, Mapping):
            raise SourceParseError(
                f"Unexpected IMF IFS payload in {snapshot.snapshot_id}: missing 'CompactData'"
            )
        data_set = compact.get("DataSet")
        if data_set is None:
            # Empty SDMX responses sometimes omit DataSet altogether.
            return []
        if not isinstance(data_set, Mapping):
            raise SourceParseError(
                f"IMF IFS 'DataSet' is not an object in {snapshot.snapshot_id}"
            )
        rows: list[Mapping[str, Any]] = []
        for series in self._as_list(data_set.get("Series")):
            if not isinstance(series, Mapping):
                continue
            freq = series.get("@FREQ")
            ref_area = series.get("@REF_AREA")
            indicator = series.get("@INDICATOR")
            if freq and ref_area and indicator:
                series_code = f"{freq}.{ref_area}.{indicator}"
            else:
                series_code = None
            for obs in self._as_list(series.get("Obs")):
                if not isinstance(obs, Mapping):
                    continue
                rows.append(
                    {
                        "series_code": series_code,
                        "period_label": obs.get("@TIME_PERIOD"),
                        "raw_value": obs.get("@OBS_VALUE"),
                        "obs_status": obs.get("@OBS_STATUS"),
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
