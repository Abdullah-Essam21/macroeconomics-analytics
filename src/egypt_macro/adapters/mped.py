"""Egypt Ministry of Planning and Economic Development (MPED) adapter.

MPED publishes its national-accounts, public-investment and governorate
accounts through internal JSON endpoints backing three public analytics pages.
The pages embed filter option trees in JavaScript; the adapter expands every
dropdown to explicit IDs (never sending the ``-1`` "Select all" sentinel),
posts the same report forms as the browser, and parses the returned tables into
long, provenance-rich rows for the dedicated ``gold.mped_series`` mart.

Each parsed row carries both Bronze-shaped fields (``series_code``,
``raw_value``, ``period_label`` ...) and the complete Gold MPED row so the
transform stage can build the dimensional mart directly from immutable Bronze
snapshots without touching ``silver`` or the catalog indicators.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from egypt_macro.adapters.base import (
    IngestContext,
    Missingness,
    NormalizedObservation,
    RawSnapshot,
    Resource,
    SourceAdapter,
    SourceParseError,
    parse_numeric,
)
from egypt_macro.catalog import (
    ForecastPolicy,
    IndicatorConfig,
    SourceMapping,
    Transform,
)
from egypt_macro.periods import CalendarBasis, Frequency, annual, quarter

__all__ = ["MpedAdapter", "parse_dropdowns"]

BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)
PAGE_ACCEPT = "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8"
JSON_ACCEPT = "application/json, text/javascript, */*; q=0.01"

_DROPDOWN_RE = re.compile(
    r"var\s+(dropdown\w+)\s*=\s*JSON\.parse\('(.*?)'\);",
    re.S,
)
_YEAR_RE = re.compile(r"^(\d{4})\s*/\s*(\d{4})$")
_QUARTER_RE = re.compile(r"^Q\s*([1-4])$", re.IGNORECASE)
_BASE_YEAR_RE = re.compile(r"for\s+(\d{4})\s*/\s*(\d{4})")
_SLUG_RE = re.compile(r"[^a-z0-9]+")

_META_COLUMNS: frozenset[str] = frozenset(
    {
        "Indicator",
        "Source",
        "Unit",
        "Quarter",
        "Year",
        "Fiscal Year",
        "Sector",
        "Governorate",
        "Region",
    }
)

_UNIT_MAP: dict[str, tuple[str, float]] = {
    "Billion EGP": ("EGP", 1_000_000_000.0),
    "Million EGP": ("EGP", 1_000_000.0),
    "One thousand EGP": ("EGP", 1_000.0),
    "%": ("percent", 1.0),
}

_QUARTER_VALUES: tuple[str, ...] = ("1", "2", "3", "4")
_GROSS_SECTOR_ID = "33"


@dataclass(frozen=True)
class _MpedSpec:
    resource_id: str
    kind: str  # gross | investment | governorate
    dataset: str
    metric: str
    price_basis: str
    freq: Frequency
    page: str
    year_column: str
    sheet_num: int | None = None
    prices: int | None = None
    header_dropdown: str | None = None


_RESOURCE_SPECS: tuple[_MpedSpec, ...] = (
    _MpedSpec(
        "mped:gross_domestic:expenditure:annual:current",
        "gross",
        "gross_domestic_expenditure",
        "gdp_expenditure",
        "current",
        Frequency.ANNUAL,
        "/GrossDomestic",
        "Fiscal Year",
        sheet_num=1,
        prices=2,
        header_dropdown="dropdownComponent",
    ),
    _MpedSpec(
        "mped:gross_domestic:expenditure:quarterly:current",
        "gross",
        "gross_domestic_expenditure",
        "gdp_expenditure",
        "current",
        Frequency.QUARTERLY,
        "/GrossDomestic",
        "Fiscal Year",
        sheet_num=1,
        prices=2,
        header_dropdown="dropdownComponent",
    ),
    _MpedSpec(
        "mped:gross_domestic:expenditure:annual:constant",
        "gross",
        "gross_domestic_expenditure",
        "gdp_expenditure",
        "constant",
        Frequency.ANNUAL,
        "/GrossDomestic",
        "Fiscal Year",
        sheet_num=1,
        prices=1,
        header_dropdown="dropdownComponent",
    ),
    _MpedSpec(
        "mped:gross_domestic:expenditure:quarterly:constant",
        "gross",
        "gross_domestic_expenditure",
        "gdp_expenditure",
        "constant",
        Frequency.QUARTERLY,
        "/GrossDomestic",
        "Fiscal Year",
        sheet_num=1,
        prices=1,
        header_dropdown="dropdownComponent",
    ),
    _MpedSpec(
        "mped:gross_domestic:activity:annual",
        "gross",
        "gross_domestic_activity",
        "gva_at_factor_cost",
        "current",
        Frequency.ANNUAL,
        "/GrossDomestic",
        "Year",
        sheet_num=2,
        prices=2,
        header_dropdown="dropdownActivity",
    ),
    _MpedSpec(
        "mped:gross_domestic:activity:quarterly",
        "gross",
        "gross_domestic_activity",
        "gva_at_factor_cost",
        "current",
        Frequency.QUARTERLY,
        "/GrossDomestic",
        "Year",
        sheet_num=2,
        prices=2,
        header_dropdown="dropdownActivity",
    ),
    _MpedSpec(
        "mped:gross_domestic:growth:annual",
        "gross",
        "gross_domestic_growth",
        "real_gdp_growth",
        "constant",
        Frequency.ANNUAL,
        "/GrossDomestic",
        "Fiscal Year",
        sheet_num=3,
        prices=1,
    ),
    _MpedSpec(
        "mped:gross_domestic:growth:quarterly",
        "gross",
        "gross_domestic_growth",
        "real_gdp_growth",
        "constant",
        Frequency.QUARTERLY,
        "/GrossDomestic",
        "Fiscal Year",
        sheet_num=3,
        prices=1,
    ),
    _MpedSpec(
        "mped:gross_domestic:sector_growth:annual",
        "gross",
        "gross_domestic_sector_growth",
        "real_gva_growth",
        "constant",
        Frequency.ANNUAL,
        "/GrossDomestic",
        "Year",
        sheet_num=4,
        prices=1,
        header_dropdown="dropdownActivity",
    ),
    _MpedSpec(
        "mped:gross_domestic:sector_growth:quarterly",
        "gross",
        "gross_domestic_sector_growth",
        "real_gva_growth",
        "constant",
        Frequency.QUARTERLY,
        "/GrossDomestic",
        "Year",
        sheet_num=4,
        prices=1,
        header_dropdown="dropdownActivity",
    ),
    _MpedSpec(
        "mped:investment:annual",
        "investment",
        "investment",
        "public_investment",
        "current",
        Frequency.ANNUAL,
        "/Investment",
        "Year",
        header_dropdown="dropdownInvestment",
    ),
    _MpedSpec(
        "mped:investment:quarterly",
        "investment",
        "investment",
        "public_investment",
        "current",
        Frequency.QUARTERLY,
        "/Investment",
        "Year",
        header_dropdown="dropdownInvestment",
    ),
    _MpedSpec(
        "mped:governorate:annual",
        "governorate",
        "governorate",
        "governorate_gdp",
        "current",
        Frequency.ANNUAL,
        "/Governorate",
        "Year",
    ),
)

_RESOURCE_BY_ID: dict[str, _MpedSpec] = {
    spec.resource_id: spec for spec in _RESOURCE_SPECS
}

_ENDPOINTS: dict[str, str] = {
    "gross": "/GrossDomestic/GetReport",
    "investment": "/Investment/GetReport",
    "governorate": "/Governorate/GetFilterdGovernoratesForGrid",
}


def parse_dropdowns(html: str) -> dict[str, list[dict[str, Any]]]:
    """Extract the JavaScript ``dropdown*`` JSON option trees from an MPED page."""
    dropdowns: dict[str, list[dict[str, Any]]] = {}
    for match in _DROPDOWN_RE.finditer(html):
        name = match.group(1)
        try:
            parsed = json.loads(match.group(2))
        except json.JSONDecodeError as exc:
            raise SourceParseError(
                f"MPED dropdown {name} is not valid JSON: {exc}"
            ) from exc
        if not isinstance(parsed, list):
            raise SourceParseError(f"MPED dropdown {name} is not a list")
        dropdowns[name] = parsed
    if not dropdowns:
        raise SourceParseError("No MPED dropdown definitions were found in the page HTML")
    return dropdowns


def _flatten_dropdown(
    entries: Any,
    *,
    dropdown_name: str,
) -> list[dict[str, Any]]:
    if not isinstance(entries, list):
        raise SourceParseError(f"MPED dropdown {dropdown_name} is not a list")
    flattened: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise SourceParseError(
                f"MPED dropdown {dropdown_name} contains a non-object entry"
            )
        identifier = entry.get("id")
        if identifier != -1:
            if identifier is None or isinstance(identifier, bool):
                raise SourceParseError(
                    f"MPED dropdown {dropdown_name} entry has an invalid id: {identifier!r}"
                )
            title = entry.get("title")
            flattened.append(
                {
                    "id": identifier,
                    "title": title if isinstance(title, str) else str(title),
                }
            )
        subs = entry.get("subs")
        if subs:
            flattened.extend(
                _flatten_dropdown(subs, dropdown_name=dropdown_name)
            )
    return flattened


def _dropdown_entries(
    dropdowns: Mapping[str, list[dict[str, Any]]],
    name: str,
    *,
    page: str,
) -> list[dict[str, Any]]:
    if name not in dropdowns:
        raise SourceParseError(
            f"MPED page {page} is missing dropdown definition {name}"
        )
    return _flatten_dropdown(dropdowns[name], dropdown_name=name)


def _dropdown_ids(
    dropdowns: Mapping[str, list[dict[str, Any]]],
    name: str,
    *,
    page: str,
) -> list[str]:
    return [
        str(entry["id"])
        for entry in _dropdown_entries(dropdowns, name, page=page)
        if str(entry["id"]) != "-1"
    ]


def _dropdown_titles(
    dropdowns: Mapping[str, list[dict[str, Any]]],
    name: str,
    *,
    page: str,
) -> list[str]:
    return [
        str(entry["title"])
        for entry in _dropdown_entries(dropdowns, name, page=page)
    ]


def _slug_component(value: Any) -> str:
    if value is None:
        return ""
    return _SLUG_RE.sub("_", str(value).lower()).strip("_")


def _series_code(
    *,
    dataset: str,
    freq: str,
    price_basis: str,
    metric: str,
    sector: str,
    governorate: str | None,
    region: str | None,
    base_year: int | None,
) -> str:
    parts = [
        dataset,
        freq,
        price_basis,
        metric,
        sector,
        governorate,
        region,
        f"{base_year}" if base_year is not None else None,
    ]
    slugs = [_slug_component(part) for part in parts]
    return "__".join(slug for slug in slugs if slug)


def _unit_for(raw_unit: Any, *, context: str) -> tuple[str, float]:
    if not isinstance(raw_unit, str):
        raise SourceParseError(f"{context}: MPED unit must be a string, got {raw_unit!r}")
    cleaned = raw_unit.replace("\r", "").replace("\n", "").strip()
    try:
        return _UNIT_MAP[cleaned]
    except KeyError as exc:
        raise SourceParseError(f"{context}: unknown MPED unit {raw_unit!r}") from exc


class MpedAdapter(SourceAdapter):
    adapter_name = "mped"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._dropdown_cache: dict[str, dict[str, list[dict[str, Any]]]] = {}

    def _base_url(self) -> str:
        if not self.source.base_url:
            raise SourceParseError(
                f"source[{self.source_id}] requires base_url for the MPED adapter"
            )
        return self.source.base_url.rstrip("/")

    # -- discovery --------------------------------------------------------

    def _load_dropdowns(self, page: str) -> dict[str, list[dict[str, Any]]]:
        cached = self._dropdown_cache.get(page)
        if cached is not None:
            return cached
        if self._http is None:
            raise SourceParseError("MpedAdapter requires an HTTP client")
        url = f"{self._base_url()}{page}?lang=en"
        response = self._http.get(
            url,
            headers={"User-Agent": BROWSER_UA, "Accept": PAGE_ACCEPT},
            source_id=self.source_id,
        )
        html = response.content.decode("utf-8", errors="replace")
        dropdowns = parse_dropdowns(html)
        self._dropdown_cache[page] = dropdowns
        return dropdowns

    def _resource_form(
        self,
        spec: _MpedSpec,
        dropdowns: Mapping[str, list[dict[str, Any]]],
    ) -> dict[str, Any]:
        page = spec.page.strip("/")
        if spec.kind == "gross":
            form: dict[str, Any] = {
                "sheetNum": str(spec.sheet_num),
                "lang": "en",
                "years[]": _dropdown_ids(dropdowns, "dropdownyear", page=page),
                "prices": str(spec.prices),
                "sectors[]": [_GROSS_SECTOR_ID],
            }
            if spec.freq is Frequency.QUARTERLY:
                form["quarters[]"] = list(_QUARTER_VALUES)
            if spec.header_dropdown is not None:
                form["headers[]"] = _dropdown_titles(
                    dropdowns, spec.header_dropdown, page=page
                )
            return form
        if spec.kind == "investment":
            form = {
                "lang": "en",
                "years[]": _dropdown_ids(dropdowns, "dropdownyear", page=page),
            }
            if spec.freq is Frequency.QUARTERLY:
                form["quarters[]"] = list(_QUARTER_VALUES)
            form["headers[]"] = _dropdown_titles(
                dropdowns, "dropdownInvestment", page=page
            )
            return form
        if spec.kind == "governorate":
            return {
                "regionsandgov[]": _dropdown_ids(
                    dropdowns, "dropdowngovernate", page=page
                ),
                "years[]": _dropdown_ids(dropdowns, "dropdownyear", page=page),
                "activities[]": _dropdown_ids(
                    dropdowns, "dropdownsectors", page=page
                ),
                "lang": "en",
            }
        raise SourceParseError(f"Unsupported MPED resource kind: {spec.kind!r}")

    def discover(
        self,
        mappings: Sequence[tuple[IndicatorConfig, SourceMapping]],
        context: IngestContext,
    ) -> list[Resource]:
        del mappings, context  # MPED reports are discovered from the page forms
        base = self._base_url()
        resources: list[Resource] = []
        for spec in _RESOURCE_SPECS:
            dropdowns = self._load_dropdowns(spec.page)
            form = self._resource_form(spec, dropdowns)
            mapping = SourceMapping(
                source_id=self.source_id,
                source_series_code=spec.resource_id,
                source_unit="source",
                source_frequency=spec.freq,
                calendar_basis=(
                    CalendarBasis.FISCAL_YEAR
                    if spec.freq is Frequency.ANNUAL
                    else CalendarBasis.FISCAL_QUARTER
                ),
                transform=Transform(),
                forecast_policy=ForecastPolicy.NONE,
                emit_missing=True,
            )
            resources.append(
                Resource(
                    source_id=self.source_id,
                    resource_id=spec.resource_id,
                    mapping=mapping,
                    url=f"{base}{_ENDPOINTS[spec.kind]}",
                    params=form,
                    metadata={
                        "page": spec.page,
                        "kind": spec.kind,
                        "year_column": spec.year_column,
                    },
                )
            )
        return resources

    # -- fetch ------------------------------------------------------------

    def fetch(self, resource: Resource) -> bytes:
        if self._http is None:
            raise SourceParseError("MpedAdapter requires an HTTP client")
        if not resource.url:
            raise SourceParseError(f"resource {resource.resource_id} has no URL")
        base = self._base_url()
        page = str(resource.metadata.get("page") or "")
        headers = {
            "User-Agent": BROWSER_UA,
            "X-Requested-With": "XMLHttpRequest",
            "Origin": base,
            "Referer": f"{base}{page}",
            "Accept": JSON_ACCEPT,
        }
        response = self._http.post(
            resource.url,
            data=dict(resource.params),
            headers=headers,
            source_id=self.source_id,
        )
        self._record_fetch(
            resource,
            content_type=response.content_type,
            source_url=response.url,
            retrieved_at=response.retrieved_at,
        )
        return response.content

    # -- parsing ----------------------------------------------------------

    def _resolve_spec(self, snapshot: RawSnapshot) -> _MpedSpec:
        identifier = snapshot.resource_id or snapshot.series_code
        if not identifier or identifier not in _RESOURCE_BY_ID:
            raise SourceParseError(
                f"Unknown MPED resource {identifier!r} for snapshot {snapshot.snapshot_id}"
            )
        return _RESOURCE_BY_ID[identifier]

    @staticmethod
    def _required_columns(spec: _MpedSpec) -> set[str]:
        if spec.kind == "governorate":
            return {"Indicator", "Unit", "Governorate", "Region", "Year"}
        if spec.kind == "investment":
            return {"Indicator", "Source", "Unit", "Quarter", "Year"}
        required = {"Indicator", "Source", "Unit", spec.year_column}
        if spec.sheet_num in (2, 4):
            required.add("Sector")
        if spec.freq is Frequency.QUARTERLY:
            required.add("Quarter")
        return required

    def _parse_period(
        self,
        spec: _MpedSpec,
        row: Sequence[Any],
        column_index: Mapping[str, int],
        *,
        context: str,
    ) -> tuple[Any, str, int | None]:
        raw_year = row[column_index[spec.year_column]]
        if not isinstance(raw_year, str):
            raise SourceParseError(
                f"{context}: MPED year label must be a string, got {raw_year!r}"
            )
        year_label = raw_year.strip()
        match = _YEAR_RE.fullmatch(year_label)
        if match is None:
            raise SourceParseError(
                f"{context}: malformed MPED fiscal year label {raw_year!r}"
            )
        fiscal_year = int(match.group(1))
        if spec.freq is Frequency.ANNUAL:
            return annual(fiscal_year, CalendarBasis.FISCAL_YEAR), year_label, None
        raw_quarter = row[column_index["Quarter"]]
        if not isinstance(raw_quarter, str):
            raise SourceParseError(
                f"{context}: MPED quarter label must be a string, got {raw_quarter!r}"
            )
        quarter_match = _QUARTER_RE.fullmatch(raw_quarter.strip())
        if quarter_match is None:
            raise SourceParseError(
                f"{context}: malformed MPED quarter label {raw_quarter!r}"
            )
        quarter_number = int(quarter_match.group(1))
        return (
            quarter(fiscal_year, quarter_number, CalendarBasis.FISCAL_QUARTER),
            f"{year_label} Q{quarter_number}",
            quarter_number,
        )

    def _parse_row(
        self,
        spec: _MpedSpec,
        row: Sequence[Any],
        *,
        row_number: int,
        column_index: Mapping[str, int],
        value_columns: Sequence[tuple[int, str]],
        snapshot: RawSnapshot,
    ) -> list[dict[str, Any]]:
        context = (
            f"MPED snapshot {snapshot.snapshot_id} row {row_number} "
            f"({spec.resource_id})"
        )
        indicator_raw = row[column_index["Indicator"]]
        if not isinstance(indicator_raw, str) or not indicator_raw.strip():
            raise SourceParseError(f"{context}: missing or invalid Indicator cell")
        indicator_label = indicator_raw

        raw_unit = row[column_index["Unit"]]
        canonical_unit, scale_factor = _unit_for(raw_unit, context=context)
        source_unit = raw_unit

        period, source_period, quarter_value = self._parse_period(
            spec, row, column_index, context=context
        )

        if spec.kind == "governorate":
            raw_governorate = row[column_index["Governorate"]]
            raw_region = row[column_index["Region"]]
            if not isinstance(raw_governorate, str) or not raw_governorate.strip():
                raise SourceParseError(
                    f"{context}: missing or invalid Governorate cell"
                )
            if not isinstance(raw_region, str) or not raw_region.strip():
                raise SourceParseError(f"{context}: missing or invalid Region cell")
            governorate: str | None = raw_governorate.strip()
            region: str | None = raw_region.strip()
        else:
            governorate = None
            region = None

        base_match = _BASE_YEAR_RE.search(indicator_label)
        base_year = int(base_match.group(2)) if base_match is not None else None
        is_forecast = period.period_end > snapshot.vintage_date

        rows: list[dict[str, Any]] = []
        for column_position, column_label in value_columns:
            raw_value = row[column_position]
            numeric, missingness = parse_numeric(raw_value)
            value: float | None
            if missingness is Missingness.OBSERVED:
                value = None if numeric is None else numeric * scale_factor
            else:
                value = None
            missingness_code = (
                missingness.value
                if isinstance(missingness, Missingness)
                else str(missingness)
            )
            series_code = _series_code(
                dataset=spec.dataset,
                freq=spec.freq.value,
                price_basis=spec.price_basis,
                metric=spec.metric,
                sector=column_label,
                governorate=governorate,
                region=region,
                base_year=base_year,
            )
            rows.append(
                {
                    # Complete Gold row (gold.mped_series column order)
                    "series_code": series_code,
                    "dataset": spec.dataset,
                    "freq": spec.freq.value,
                    "calendar_basis": period.calendar_basis.value,
                    "period_start": period.period_start,
                    "period_end": period.period_end,
                    "fiscal_year": period.fiscal_year,
                    "quarter": quarter_value,
                    "price_basis": spec.price_basis,
                    "metric": spec.metric,
                    "sector": column_label,
                    "governorate": governorate,
                    "region": region,
                    "unit": canonical_unit,
                    "source_unit": source_unit,
                    "scale_factor": scale_factor,
                    "value": value,
                    "is_forecast": bool(is_forecast),
                    "base_year": base_year,
                    "vintage_date": snapshot.vintage_date,
                    "snapshot_hash": snapshot.sha256,
                    "source_id": self.source_id,
                    "indicator_label": indicator_label,
                    "source_column_name": column_label,
                    "missingness_code": missingness_code,
                    "source_period": source_period,
                    # Bronze-shaped fields consumed by ingest._raw_row_frame
                    "raw_value": raw_value,
                    "period_label": source_period,
                    "source_series_name": indicator_label,
                    "source_frequency": spec.freq.value,
                }
            )
        return rows

    def parse(self, snapshot: RawSnapshot) -> list[Mapping[str, Any]]:
        spec = self._resolve_spec(snapshot)
        try:
            content = snapshot.read_bytes()
        except OSError as exc:
            raise SourceParseError(
                f"Cannot read MPED snapshot {snapshot.snapshot_id}: {exc}"
            ) from exc
        try:
            payload = json.loads(content)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SourceParseError(
                f"MPED snapshot {snapshot.snapshot_id} is not valid JSON: {exc}"
            ) from exc
        if not isinstance(payload, Mapping):
            raise SourceParseError(
                f"MPED snapshot {snapshot.snapshot_id} payload must be a JSON object"
            )
        headers = payload.get("headerColumns")
        result = payload.get("result")
        if not isinstance(headers, list) or not headers:
            raise SourceParseError(
                f"MPED snapshot {snapshot.snapshot_id} has invalid headerColumns"
            )
        if not all(isinstance(header, str) and header.strip() for header in headers):
            raise SourceParseError(
                f"MPED snapshot {snapshot.snapshot_id} has invalid header names"
            )
        if len(set(headers)) != len(headers):
            raise SourceParseError(
                f"MPED snapshot {snapshot.snapshot_id} has duplicate header columns"
            )
        if not isinstance(result, list):
            raise SourceParseError(
                f"MPED snapshot {snapshot.snapshot_id} result must be a list"
            )
        required = self._required_columns(spec)
        missing = sorted(required - set(headers))
        if missing:
            raise SourceParseError(
                f"MPED snapshot {snapshot.snapshot_id} missing required column(s): "
                + ", ".join(missing)
            )
        column_index = {header: index for index, header in enumerate(headers)}
        value_columns = [
            (index, header)
            for index, header in enumerate(headers)
            if header not in _META_COLUMNS
        ]
        if not value_columns:
            raise SourceParseError(
                f"MPED snapshot {snapshot.snapshot_id} has no value columns"
            )

        parsed_rows: list[dict[str, Any]] = []
        for row_number, row in enumerate(result, start=1):
            if not isinstance(row, (list, tuple)):
                raise SourceParseError(
                    f"MPED snapshot {snapshot.snapshot_id} row {row_number} is not a list"
                )
            if len(row) != len(headers):
                raise SourceParseError(
                    f"MPED snapshot {snapshot.snapshot_id} row {row_number} has "
                    f"{len(row)} cells but the header has {len(headers)} columns"
                )
            parsed_rows.extend(
                self._parse_row(
                    spec,
                    row,
                    row_number=row_number,
                    column_index=column_index,
                    value_columns=value_columns,
                    snapshot=snapshot,
                )
            )
        return parsed_rows

    def normalize(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        indicator: IndicatorConfig,
        mapping: SourceMapping,
        snapshot: RawSnapshot,
    ) -> list[NormalizedObservation]:
        del rows, indicator, mapping, snapshot
        return []
