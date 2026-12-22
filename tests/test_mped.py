"""Tests for the MPED official-accounts adapter, mart and dashboard."""

from __future__ import annotations

import gc
import json
import shutil
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import duckdb
import httpx
import polars as pl
import pytest
from streamlit.testing.v1 import AppTest

from egypt_macro.adapters import MpedAdapter
from egypt_macro.adapters.base import (
    IngestContext,
    RawSnapshot,
    SnapshotStore,
    SourceParseError,
)
from egypt_macro.adapters.mped import (
    BROWSER_UA,
    JSON_ACCEPT,
    PAGE_ACCEPT,
    _flatten_dropdown,
    parse_dropdowns,
)
from egypt_macro.catalog import (
    ForecastPolicy,
    IndicatorCatalog,
    SourceCatalog,
    SourceMapping,
    Transform,
)
from egypt_macro.config import HttpSettings, Paths, get_paths
from egypt_macro.dashboard import mped as mped_helpers
from egypt_macro.dashboard.formatting import MISSING_DISPLAY, format_value
from egypt_macro.http import HttpClient
from egypt_macro.io import read_json
from egypt_macro.periods import CalendarBasis, Frequency
from egypt_macro.pipeline import ingest, publish, transform, validate
from egypt_macro.pipeline.transform import GOLD_MPED_COLUMNS, GOLD_MPED_SCHEMA

REPO_ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = REPO_ROOT / "dashboard"

RESOURCE_IDS: tuple[str, ...] = (
    "mped:gross_domestic:expenditure:annual:current",
    "mped:gross_domestic:expenditure:quarterly:current",
    "mped:gross_domestic:expenditure:annual:constant",
    "mped:gross_domestic:expenditure:quarterly:constant",
    "mped:gross_domestic:activity:annual",
    "mped:gross_domestic:activity:quarterly",
    "mped:gross_domestic:growth:annual",
    "mped:gross_domestic:growth:quarterly",
    "mped:gross_domestic:sector_growth:annual",
    "mped:gross_domestic:sector_growth:quarterly",
    "mped:investment:annual",
    "mped:investment:quarterly",
    "mped:governorate:annual",
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _http(handler: Any) -> HttpClient:
    settings = HttpSettings(
        user_agent="egypt-macro-test/1.0",
        timeout_seconds=5.0,
        max_retries=1,
        backoff_seconds=0.0,
        backoff_max_seconds=0.0,
        rate_limit_per_second=1000.0,
    )
    return HttpClient(
        settings,
        transport=httpx.MockTransport(handler),
        sleep=lambda _seconds: None,
    )


def _mped_source() -> Any:
    return SourceCatalog.load().get("mped")


def _snapshot(
    tmp_path: Path,
    payload: Any,
    *,
    resource_id: str = RESOURCE_IDS[0],
    vintage: date = date(2026, 12, 1),
    sha: str = "b" * 64,
    name: str | None = None,
) -> RawSnapshot:
    path = tmp_path / (name or f"{sha[:8]}.json")
    if isinstance(payload, (bytes, bytearray)):
        path.write_bytes(bytes(payload))
    elif isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload), encoding="utf-8")
    return RawSnapshot(
        snapshot_id=f"mped::{sha}",
        source_id="mped",
        sha256=sha,
        path=path,
        size_bytes=path.stat().st_size,
        retrieved_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        vintage_date=vintage,
        ingestion_run_id="mped-test",
        resource_id=resource_id,
        content_type="application/json",
    )


def _adapter(tmp_path: Path, http: Any | None = None) -> MpedAdapter:
    adapter = MpedAdapter(
        _mped_source(),
        http=http or object(),
        paths=Paths(tmp_path),
    )
    assert isinstance(adapter, MpedAdapter)
    return adapter


def _html_dropdowns(dropdowns: dict[str, list[dict[str, Any]]]) -> str:
    lines = [
        f"var {name} = JSON.parse('{json.dumps(value)}');"
        for name, value in dropdowns.items()
    ]
    return "\n".join(lines)


def _gross_dropdowns() -> dict[str, list[dict[str, Any]]]:
    return {
        "dropdownyear": [
            {"id": -1, "title": "Select all"},
            *[{"id": index, "title": f"{1979 + index}/{1978 + index}"} for index in range(1, 46)],
        ],
        "dropdownquarter": [
            {"id": 1, "title": "Q1"},
            {"id": 2, "title": "Q2"},
            {"id": 3, "title": "Q3"},
            {"id": 4, "title": "Q4"},
        ],
        "dropdownComponent": [
            {"id": -1, "title": "Select all"},
            {"id": 1, "title": "Private consumption"},
            {
                "id": 3,
                "title": "Gross capital formation",
                "subs": [
                    {"id": 89, "title": "Change in Inventory"},
                    {"id": -1, "title": "Nested all"},
                ],
            },
            {"id": 6, "title": "Gross Domestic Product at market prices"},
        ],
        "dropdownActivity": [
            {"id": 24, "title": "Total activities"},
            {
                "id": 25,
                "title": "Agriculture Forestry Fishing",
                "subs": [{"id": 26, "title": "Mining Quarrying"}],
            },
            {"id": -1, "title": "Select all"},
        ],
    }


def _investment_dropdowns() -> dict[str, list[dict[str, Any]]]:
    return {
        "dropdownyear": [
            {"id": -1, "title": "Select all"},
            *[{"id": index, "title": f"{1979 + index}/{1978 + index}"} for index in range(1, 45)],
        ],
        "dropdownInvestment": [
            {"id": -1, "title": "Select all"},
            {"id": 62, "title": "Agriculture"},
            {"id": 81, "title": "Total Public Investments"},
        ],
    }


def _governorate_dropdowns() -> dict[str, list[dict[str, Any]]]:
    return {
        "dropdownyear": [
            {"id": -1, "title": "Select all"},
            *[{"id": index, "title": f"{2000 + index}/{1999 + index}"} for index in range(1, 10)],
        ],
        "dropdowngovernate": [
            {"id": -1, "title": "Select all"},
            *[{"id": index, "title": f"Governorate {index}"} for index in range(1, 36)],
        ],
        "dropdownsectors": [
            {"id": -1, "title": "Select all"},
            *[{"id": index, "title": f"Activity {index}"} for index in range(1, 29)],
        ],
    }


def _sheet1_annual_payload(
    *,
    indicator: str = "GDP by expenditure at market prices, current prices",
    year: str = "2026/2025",
    unit: str = "Billion EGP",
    values: list[Any] | None = None,
) -> dict[str, Any]:
    return {
        "headerColumns": [
            "Indicator",
            "Source",
            "Fiscal Year",
            "Unit",
            "Private consumption",
            "Government consumption",
            "Gross capital formation",
            "Change in Inventory",
            "Exports of goods and services",
            "Imports of goods and services",
            "Public Investment",
            "Gross Domestic Product at market prices",
        ],
        "result": [
            [
                indicator,
                "Ministry of Planning and Economic Development",
                year,
                unit,
                *(values
                  if values is not None
                  else [100.5, 20, 30, 5, 40, "N/A", "bad-value", 195.5]),
            ]
        ],
    }


def _payload_for_resource(resource_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Minimal valid payload plus expected parsed fields for each resource spec."""
    if resource_id.startswith("mped:gross_domestic:expenditure"):
        quarterly = ":quarterly:" in resource_id
        constant = resource_id.endswith(":constant")
        indicator = (
            "GDP by expenditure components at market prices, constant prices for 2021/2022"
            if constant
            else "GDP by expenditure at market prices, current prices"
        )
        if quarterly:
            headers = ["Indicator", "Source", "Fiscal Year", "Quarter", "Unit", "Private consumption"]
            row = [
                indicator,
                "Ministry of Planning and Economic Development",
                "2026/2025",
                "Q3",
                "Billion EGP",
                10.0,
            ]
        else:
            headers = ["Indicator", "Source", "Fiscal Year", "Unit", "Private consumption"]
            row = [
                indicator,
                "Ministry of Planning and Economic Development",
                "2026/2025",
                "Billion EGP",
                10.0,
            ]
        expected = {
            "dataset": "gross_domestic_expenditure",
            "metric": "gdp_expenditure",
            "price_basis": "constant" if constant else "current",
            "freq": "QUARTERLY" if quarterly else "ANNUAL",
            "calendar_basis": "FISCAL_QUARTER" if quarterly else "FISCAL_YEAR",
            "period_start": date(2026, 1, 1) if quarterly else date(2025, 7, 1),
            "period_end": date(2026, 3, 31) if quarterly else date(2026, 6, 30),
            "fiscal_year": 2026,
            "quarter": 3 if quarterly else None,
            "sector": "Private consumption",
            "unit": "EGP",
            "scale_factor": 1_000_000_000.0,
            "base_year": 2022 if constant else None,
            "source_period": "2026/2025 Q3" if quarterly else "2026/2025",
            "governorate": None,
            "region": None,
        }
        return {"headerColumns": headers, "result": [row]}, expected

    if resource_id.startswith("mped:gross_domestic:activity"):
        quarterly = ":quarterly" in resource_id
        if quarterly:
            headers = [
                "Indicator",
                "Source",
                "Year",
                "Quarter",
                "Sector",
                "Unit",
                "Agriculture Forestry Fishing",
            ]
            row = [
                "Gross Value Added at factor cost, current prices",
                "Ministry of Planning and Economic Development",
                "2026/2025",
                "Q3",
                "Total",
                "Million EGP",
                3628404.2,
            ]
        else:
            headers = [
                "Indicator",
                "Source",
                "Year",
                "Sector",
                "Unit",
                "Agriculture Forestry Fishing",
            ]
            row = [
                "Gross Value Added at factor cost, current prices",
                "Ministry of Planning and Economic Development",
                "2026/2025",
                "Total",
                "Million EGP",
                3628404.2,
            ]
        expected = {
            "dataset": "gross_domestic_activity",
            "metric": "gva_at_factor_cost",
            "price_basis": "current",
            "freq": "QUARTERLY" if quarterly else "ANNUAL",
            "calendar_basis": "FISCAL_QUARTER" if quarterly else "FISCAL_YEAR",
            "period_start": date(2026, 1, 1) if quarterly else date(2025, 7, 1),
            "period_end": date(2026, 3, 31) if quarterly else date(2026, 6, 30),
            "fiscal_year": 2026,
            "quarter": 3 if quarterly else None,
            "sector": "Agriculture Forestry Fishing",
            "unit": "EGP",
            "scale_factor": 1_000_000.0,
            "base_year": None,
            "source_period": "2026/2025 Q3" if quarterly else "2026/2025",
            "governorate": None,
            "region": None,
        }
        return {"headerColumns": headers, "result": [row]}, expected

    if resource_id.startswith("mped:gross_domestic:growth"):
        quarterly = ":quarterly" in resource_id
        if quarterly:
            headers = [
                "Indicator",
                "Source",
                "Unit",
                "Fiscal Year",
                "Quarter",
                "Real Growth Rate",
            ]
            row = [
                "Real GDP at market prices, annual % growth",
                "Ministry of Planning and Economic Development",
                "%",
                "2026/2025",
                "Q3",
                5.09,
            ]
        else:
            headers = [
                "Indicator",
                "Source",
                "Unit",
                "Fiscal Year",
                "Real Growth Rate",
            ]
            row = [
                "Real GDP at market prices, annual % growth",
                "Ministry of Planning and Economic Development",
                "%",
                "2026/2025",
                5.09,
            ]
        expected = {
            "dataset": "gross_domestic_growth",
            "metric": "real_gdp_growth",
            "price_basis": "constant",
            "freq": "QUARTERLY" if quarterly else "ANNUAL",
            "calendar_basis": "FISCAL_QUARTER" if quarterly else "FISCAL_YEAR",
            "period_start": date(2026, 1, 1) if quarterly else date(2025, 7, 1),
            "period_end": date(2026, 3, 31) if quarterly else date(2026, 6, 30),
            "fiscal_year": 2026,
            "quarter": 3 if quarterly else None,
            "sector": "Real Growth Rate",
            "unit": "percent",
            "scale_factor": 1.0,
            "base_year": None,
            "source_period": "2026/2025 Q3" if quarterly else "2026/2025",
            "governorate": None,
            "region": None,
        }
        return {"headerColumns": headers, "result": [row]}, expected

    if resource_id.startswith("mped:gross_domestic:sector_growth"):
        quarterly = ":quarterly" in resource_id
        if quarterly:
            headers = [
                "Indicator",
                "Source",
                "Year",
                "Quarter",
                "Sector",
                "Unit",
                "Agriculture Forestry Fishing",
            ]
            row = [
                "Gross Value Added at factor cost, real prices, annual % growth",
                "Ministry of Planning and Economic Development",
                "2026/2025",
                "Q3",
                "Total",
                "%\r\n",
                2.28,
            ]
        else:
            headers = [
                "Indicator",
                "Source",
                "Year",
                "Sector",
                "Unit",
                "Agriculture Forestry Fishing",
            ]
            row = [
                "Gross Value Added at factor cost, real prices, annual % growth",
                "Ministry of Planning and Economic Development",
                "2026/2025",
                "Total",
                "%\r\n",
                2.28,
            ]
        expected = {
            "dataset": "gross_domestic_sector_growth",
            "metric": "real_gva_growth",
            "price_basis": "constant",
            "freq": "QUARTERLY" if quarterly else "ANNUAL",
            "calendar_basis": "FISCAL_QUARTER" if quarterly else "FISCAL_YEAR",
            "period_start": date(2026, 1, 1) if quarterly else date(2025, 7, 1),
            "period_end": date(2026, 3, 31) if quarterly else date(2026, 6, 30),
            "fiscal_year": 2026,
            "quarter": 3 if quarterly else None,
            "sector": "Agriculture Forestry Fishing",
            "unit": "percent",
            "scale_factor": 1.0,
            "base_year": None,
            "source_period": "2026/2025 Q3" if quarterly else "2026/2025",
            "governorate": None,
            "region": None,
        }
        return {"headerColumns": headers, "result": [row]}, expected

    if resource_id.startswith("mped:investment:"):
        quarterly = resource_id.endswith(":quarterly")
        headers = ["Indicator", "Source", "Unit", "Quarter", "Year"]
        row = [
            "Public investments at current prices",
            "Ministry of Planning and Economic Development",
            "Million EGP",
            "Q2" if quarterly else "Total",
            "2026/2025",
        ]
        headers += ["Total Public Investments"]
        row += [1234.5]
        expected = {
            "dataset": "investment",
            "metric": "public_investment",
            "price_basis": "current",
            "freq": "QUARTERLY" if quarterly else "ANNUAL",
            "calendar_basis": "FISCAL_QUARTER" if quarterly else "FISCAL_YEAR",
            "period_start": date(2025, 10, 1) if quarterly else date(2025, 7, 1),
            "period_end": date(2025, 12, 31) if quarterly else date(2026, 6, 30),
            "fiscal_year": 2026,
            "quarter": 2 if quarterly else None,
            "sector": "Total Public Investments",
            "unit": "EGP",
            "scale_factor": 1_000_000.0,
            "base_year": None,
            "source_period": "2026/2025 Q2" if quarterly else "2026/2025",
            "governorate": None,
            "region": None,
        }
        return {"headerColumns": headers, "result": [row]}, expected

    headers = ["Indicator", "Unit", "Governorate", "Region", "Year", "Total GDP Egypt With CustomFees"]
    row = [
        "Regional accounts , GDP by governorate",
        "One thousand EGP",
        "Cairo",
        "Greater Cairo",
        "2021/2020",
        16623227.7,
    ]
    expected = {
        "dataset": "governorate",
        "metric": "governorate_gdp",
        "price_basis": "current",
        "freq": "ANNUAL",
        "calendar_basis": "FISCAL_YEAR",
        "period_start": date(2020, 7, 1),
        "period_end": date(2021, 6, 30),
        "fiscal_year": 2021,
        "quarter": None,
        "sector": "Total GDP Egypt With CustomFees",
        "unit": "EGP",
        "scale_factor": 1_000.0,
        "base_year": None,
        "source_period": "2021/2020",
        "governorate": "Cairo",
        "region": "Greater Cairo",
    }
    return {"headerColumns": headers, "result": [row]}, expected


# ---------------------------------------------------------------------------
# Discovery, dropdown parsing and browser-equivalent POST forms
# ---------------------------------------------------------------------------


def test_mped_dropdowns_discovery_and_post_forms(tmp_path: Path) -> None:
    pages = {
        "/GrossDomestic": _html_dropdowns(_gross_dropdowns()),
        "/Investment": _html_dropdowns(_investment_dropdowns()),
        "/Governorate": _html_dropdowns(_governorate_dropdowns()),
    }
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.method == "GET":
            html = pages[request.url.path]
            return httpx.Response(200, text=html, headers={"content-type": "text/html"})
        return httpx.Response(
            200,
            content=json.dumps({"headerColumns": ["x"], "result": []}).encode("utf-8"),
            headers={"content-type": "application/json"},
        )

    adapter = _adapter(tmp_path, http=_http(handler))
    context = IngestContext(ingestion_run_id="mped-discovery", vintage_date=date(2026, 12, 1))
    resources = adapter.discover([], context)

    assert [resource.resource_id for resource in resources] == list(RESOURCE_IDS)
    assert len(resources) == 13
    get_requests = [request for request in requests if request.method == "GET"]
    assert [request.url.path for request in get_requests] == [
        "/GrossDomestic",
        "/Investment",
        "/Governorate",
    ]
    assert [str(request.url) for request in get_requests] == [
        "https://mped.gov.eg/GrossDomestic?lang=en",
        "https://mped.gov.eg/Investment?lang=en",
        "https://mped.gov.eg/Governorate?lang=en",
    ]
    for request in get_requests:
        assert request.headers["user-agent"] == BROWSER_UA
        assert request.headers["accept"] == PAGE_ACCEPT

    for resource in resources:
        assert resource.source_id == "mped"
        assert resource.mapping is not None
        assert resource.mapping.source_series_code == resource.resource_id
        assert resource.mapping.source_unit == "source"
        assert resource.mapping.forecast_policy == ForecastPolicy.NONE
        assert resource.mapping.emit_missing is True
        assert resource.mapping.source_frequency.value in {"ANNUAL", "QUARTERLY"}
        assert resource.mapping.calendar_basis.value in {
            "FISCAL_YEAR",
            "FISCAL_QUARTER",
        }
        for key, value in resource.params.items():
            if isinstance(value, list):
                assert "-1" not in value, (resource.resource_id, key)
                assert all(str(item) != "-1" for item in value), (
                    resource.resource_id,
                    key,
                )

    by_id = {resource.resource_id: resource for resource in resources}
    gross_annual = by_id["mped:gross_domestic:expenditure:annual:current"]
    assert gross_annual.url == "https://mped.gov.eg/GrossDomestic/GetReport"
    assert gross_annual.params == {
        "sheetNum": "1",
        "lang": "en",
        "years[]": [str(index) for index in range(1, 46)],
        "prices": "2",
        "sectors[]": ["33"],
        "headers[]": [
            "Private consumption",
            "Gross capital formation",
            "Change in Inventory",
            "Gross Domestic Product at market prices",
        ],
    }
    assert gross_annual.metadata["page"] == "/GrossDomestic"
    assert gross_annual.metadata["year_column"] == "Fiscal Year"

    gross_quarterly = by_id["mped:gross_domestic:expenditure:quarterly:current"]
    assert gross_quarterly.params["quarters[]"] == ["1", "2", "3", "4"]
    assert gross_quarterly.params["prices"] == "2"
    assert gross_quarterly.mapping is not None
    assert gross_quarterly.mapping.calendar_basis.value == "FISCAL_QUARTER"

    gross_constant = by_id["mped:gross_domestic:expenditure:annual:constant"]
    assert gross_constant.params["prices"] == "1"
    assert "quarters[]" not in gross_constant.params

    activity_annual = by_id["mped:gross_domestic:activity:annual"]
    assert activity_annual.params["sheetNum"] == "2"
    assert activity_annual.params["prices"] == "2"
    assert activity_annual.params["headers[]"] == [
        "Total activities",
        "Agriculture Forestry Fishing",
        "Mining Quarrying",
    ]
    assert activity_annual.metadata["year_column"] == "Year"

    activity_quarterly = by_id["mped:gross_domestic:activity:quarterly"]
    assert activity_quarterly.params["quarters[]"] == ["1", "2", "3", "4"]

    growth_annual = by_id["mped:gross_domestic:growth:annual"]
    assert growth_annual.params == {
        "sheetNum": "3",
        "lang": "en",
        "years[]": [str(index) for index in range(1, 46)],
        "prices": "1",
        "sectors[]": ["33"],
    }
    assert growth_annual.metadata["year_column"] == "Fiscal Year"

    growth_quarterly = by_id["mped:gross_domestic:growth:quarterly"]
    assert growth_quarterly.params["quarters[]"] == ["1", "2", "3", "4"]
    assert growth_quarterly.params["prices"] == "1"

    sector_growth_annual = by_id["mped:gross_domestic:sector_growth:annual"]
    assert sector_growth_annual.params["sheetNum"] == "4"
    assert sector_growth_annual.params["prices"] == "1"
    assert sector_growth_annual.params["headers[]"] == [
        "Total activities",
        "Agriculture Forestry Fishing",
        "Mining Quarrying",
    ]
    assert "quarters[]" not in sector_growth_annual.params

    investment_annual = by_id["mped:investment:annual"]
    assert investment_annual.url == "https://mped.gov.eg/Investment/GetReport"
    assert investment_annual.params == {
        "lang": "en",
        "years[]": [str(index) for index in range(1, 45)],
        "headers[]": ["Agriculture", "Total Public Investments"],
    }
    assert investment_annual.metadata["page"] == "/Investment"

    investment_quarterly = by_id["mped:investment:quarterly"]
    assert investment_quarterly.params["quarters[]"] == ["1", "2", "3", "4"]
    assert investment_quarterly.params["headers[]"] == [
        "Agriculture",
        "Total Public Investments",
    ]

    governorate = by_id["mped:governorate:annual"]
    assert (
        governorate.url
        == "https://mped.gov.eg/Governorate/GetFilterdGovernoratesForGrid"
    )
    assert governorate.params == {
        "regionsandgov[]": [str(index) for index in range(1, 36)],
        "years[]": [str(index) for index in range(1, 10)],
        "activities[]": [str(index) for index in range(1, 29)],
        "lang": "en",
    }

    # Fetching uses browser-like AJAX POSTs and preserves repeated form keys.
    assert adapter.fetch(gross_annual) == b'{"headerColumns": ["x"], "result": []}'
    adapter.fetch(gross_quarterly)
    adapter.fetch(investment_annual)
    adapter.fetch(governorate)
    post_requests = [request for request in requests if request.method == "POST"]
    assert [request.url.path for request in post_requests] == [
        "/GrossDomestic/GetReport",
        "/GrossDomestic/GetReport",
        "/Investment/GetReport",
        "/Governorate/GetFilterdGovernoratesForGrid",
    ]
    expected_referers = [
        "https://mped.gov.eg/GrossDomestic",
        "https://mped.gov.eg/GrossDomestic",
        "https://mped.gov.eg/Investment",
        "https://mped.gov.eg/Governorate",
    ]
    for request, referer in zip(post_requests, expected_referers, strict=True):
        assert request.headers["user-agent"] == BROWSER_UA
        assert request.headers["x-requested-with"] == "XMLHttpRequest"
        assert request.headers["origin"] == "https://mped.gov.eg"
        assert request.headers["referer"] == referer
        assert request.headers["accept"] == JSON_ACCEPT

    gross_form = parse_qs(post_requests[0].content.decode("utf-8"))
    assert gross_form["sheetNum"] == ["1"]
    assert gross_form["lang"] == ["en"]
    assert gross_form["prices"] == ["2"]
    assert gross_form["sectors[]"] == ["33"]
    assert gross_form["years[]"] == [str(index) for index in range(1, 46)]
    assert gross_form["headers[]"] == [
        "Private consumption",
        "Gross capital formation",
        "Change in Inventory",
        "Gross Domestic Product at market prices",
    ]
    assert "quarters[]" not in gross_form

    quarterly_form = parse_qs(post_requests[1].content.decode("utf-8"))
    assert quarterly_form["quarters[]"] == ["1", "2", "3", "4"]

    investment_form = parse_qs(post_requests[2].content.decode("utf-8"))
    assert investment_form["lang"] == ["en"]
    assert investment_form["years[]"] == [str(index) for index in range(1, 45)]
    assert investment_form["headers[]"] == ["Agriculture", "Total Public Investments"]
    assert "quarters[]" not in investment_form

    governorate_form = parse_qs(post_requests[3].content.decode("utf-8"))
    assert governorate_form["regionsandgov[]"] == [
        str(index) for index in range(1, 36)
    ]
    assert governorate_form["years[]"] == [str(index) for index in range(1, 10)]
    assert governorate_form["activities[]"] == [str(index) for index in range(1, 29)]
    assert governorate_form["lang"] == ["en"]

    # Dropdown HTML is cached per page for the adapter instance.
    assert len([request for request in requests if request.method == "GET"]) == 3


def test_mped_dropdown_parser_rejects_invalid_pages() -> None:
    with pytest.raises(SourceParseError, match="No MPED dropdown"):
        parse_dropdowns("<html>no dropdowns</html>")
    with pytest.raises(SourceParseError, match="not valid JSON"):
        parse_dropdowns("var dropdownyear = JSON.parse('[{bad');")
    with pytest.raises(SourceParseError, match="not a list"):
        parse_dropdowns("var dropdownyear = JSON.parse('{}');")
    with pytest.raises(SourceParseError, match="invalid id"):
        _flatten_dropdown([{"id": None}], dropdown_name="dropdownyear")
    with pytest.raises(SourceParseError, match="non-object"):
        _flatten_dropdown(["x"], dropdown_name="dropdownyear")


# ---------------------------------------------------------------------------
# Parsing every resource layout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("resource_id", RESOURCE_IDS)
def test_mped_parse_supports_every_resource_layout(
    tmp_path: Path, resource_id: str
) -> None:
    payload, expected = _payload_for_resource(resource_id)
    snapshot = _snapshot(
        tmp_path,
        payload,
        resource_id=resource_id,
        vintage=date(2026, 12, 1),
        sha=resource_id.encode("utf-8").hex()[:64].ljust(64, "0"),
        name=f"{resource_id.replace(':', '_')}.json",
    )
    rows = _adapter(tmp_path).parse(snapshot)
    assert len(rows) == 1
    row = rows[0]
    assert set(GOLD_MPED_COLUMNS) <= set(row)
    for field in (
        "dataset",
        "metric",
        "price_basis",
        "freq",
        "calendar_basis",
        "period_start",
        "period_end",
        "fiscal_year",
        "quarter",
        "sector",
        "unit",
        "scale_factor",
        "base_year",
        "source_period",
        "governorate",
        "region",
    ):
        assert row[field] == expected[field], (resource_id, field)
    assert row["series_code"].startswith(f"{expected['dataset']}__{expected['freq'].lower()}")
    if expected["governorate"]:
        assert row["series_code"].endswith("__cairo__greater_cairo")
    if expected["base_year"] is not None:
        assert row["series_code"].endswith(f"__{expected['base_year']}")
    assert row["source_id"] == "mped"
    assert row["snapshot_hash"] == snapshot.sha256
    assert row["vintage_date"] == date(2026, 12, 1)
    assert row["is_forecast"] is False
    assert row["missingness_code"] == "OBSERVED"
    assert row["value"] is not None
    assert row["raw_value"] is not None
    assert row["period_label"] == expected["source_period"]
    assert row["source_frequency"] == expected["freq"]
    assert row["indicator_label"]
    assert row["source_column_name"] == expected["sector"]
    if "growth" in resource_id:
        assert row["unit"] == "percent"
        assert row["scale_factor"] == 1.0
    if "sector_growth" in resource_id:
        assert row["source_unit"] == "%\r\n"
    if resource_id == "mped:gross_domestic:growth:annual" or resource_id == "mped:gross_domestic:growth:quarterly":
        assert row["source_unit"] == "%"


def test_mped_parse_missing_invalid_scaling_and_forecast_flags(tmp_path: Path) -> None:
    payload = _sheet1_annual_payload()
    snapshot = _snapshot(
        tmp_path,
        payload,
        resource_id=RESOURCE_IDS[0],
        vintage=date(2026, 6, 1),
        sha="c" * 64,
        name="sheet1_forecast.json",
    )
    rows = _adapter(tmp_path).parse(snapshot)
    assert len(rows) == 8
    by_sector = {row["sector"]: row for row in rows}

    private = by_sector["Private consumption"]
    assert private["value"] == pytest.approx(100.5e9)
    assert private["raw_value"] == 100.5
    assert private["unit"] == "EGP"
    assert private["source_unit"] == "Billion EGP"
    assert private["scale_factor"] == 1e9
    assert private["dataset"] == "gross_domestic_expenditure"
    assert private["metric"] == "gdp_expenditure"
    assert private["price_basis"] == "current"
    assert private["freq"] == "ANNUAL"
    assert private["calendar_basis"] == "FISCAL_YEAR"
    assert private["fiscal_year"] == 2026
    assert private["quarter"] is None
    assert private["period_start"] == date(2025, 7, 1)
    assert private["period_end"] == date(2026, 6, 30)
    assert private["source_period"] == "2026/2025"
    assert private["period_label"] == "2026/2025"
    assert private["source_series_name"] == (
        "GDP by expenditure at market prices, current prices"
    )
    assert private["indicator_label"] == (
        "GDP by expenditure at market prices, current prices"
    )
    assert private["source_column_name"] == "Private consumption"
    assert private["governorate"] is None
    assert private["region"] is None
    assert private["base_year"] is None
    assert private["is_forecast"] is True  # 2026-06-30 > 2026-06-01
    assert private["missingness_code"] == "OBSERVED"
    assert private["series_code"] == (
        "gross_domestic_expenditure__annual__current__gdp_expenditure__"
        "private_consumption"
    )

    imports = by_sector["Imports of goods and services"]
    assert imports["value"] is None
    assert imports["missingness_code"] == "MISSING_SOURCE"
    assert imports["raw_value"] == "N/A"
    assert imports["is_forecast"] is True

    public_investment = by_sector["Public Investment"]
    assert public_investment["value"] is None
    assert public_investment["missingness_code"] == "INVALID_SOURCE_VALUE"
    assert public_investment["raw_value"] == "bad-value"

    # Same period with a later vintage is an actual, not a forecast.
    actual_snapshot = _snapshot(
        tmp_path,
        payload,
        resource_id=RESOURCE_IDS[0],
        vintage=date(2026, 12, 1),
        sha="d" * 64,
        name="sheet1_actual.json",
    )
    actual_rows = _adapter(tmp_path).parse(actual_snapshot)
    assert all(row["is_forecast"] is False for row in actual_rows)

    # Constant-price labels expose the ending year as base_year and keep the raw label.
    constant_payload = _sheet1_annual_payload(
        indicator=(
            "GDP by expenditure components at market prices, constant prices "
            "for 2021/2022"
        ),
        values=[10, 20, 30, 5, 40, "N/A", "N/A", 95],
    )
    constant_snapshot = _snapshot(
        tmp_path,
        constant_payload,
        resource_id=RESOURCE_IDS[2],
        vintage=date(2026, 12, 1),
        sha="e" * 64,
        name="sheet1_constant.json",
    )
    constant_rows = _adapter(tmp_path).parse(constant_snapshot)
    private_constant = next(
        row for row in constant_rows if row["sector"] == "Private consumption"
    )
    assert private_constant["price_basis"] == "constant"
    assert private_constant["base_year"] == 2022
    assert private_constant["value"] == pytest.approx(10e9)
    assert private_constant["series_code"].endswith("__2022")
    assert private_constant["indicator_label"] == (
        "GDP by expenditure components at market prices, constant prices "
        "for 2021/2022"
    )

    # A different scale unit on the same form scales only observed values.
    million_payload = _sheet1_annual_payload(
        year="2025/2024", unit="Million EGP", values=[1000, 20, 30, 5, 40, "N/A", "N/A", 195]
    )
    million_snapshot = _snapshot(
        tmp_path,
        million_payload,
        resource_id=RESOURCE_IDS[0],
        vintage=date(2026, 12, 1),
        sha="f" * 64,
        name="sheet1_million.json",
    )
    million_rows = _adapter(tmp_path).parse(million_snapshot)
    assert million_rows[0]["value"] == pytest.approx(1000 * 1e6)
    assert million_rows[0]["source_unit"] == "Million EGP"
    assert million_rows[0]["scale_factor"] == 1e6
    assert million_rows[0]["fiscal_year"] == 2025
    assert million_rows[0]["source_period"] == "2025/2024"
    assert million_rows[0]["period_start"] == date(2024, 7, 1)
    assert million_rows[0]["period_end"] == date(2025, 6, 30)
    missing_million = next(
        row for row in million_rows if row["sector"] == "Imports of goods and services"
    )
    assert missing_million["value"] is None
    assert missing_million["missingness_code"] == "MISSING_SOURCE"


def test_mped_parse_quarterly_percent_whitespace_and_forecasts(tmp_path: Path) -> None:
    payload = {
        "headerColumns": [
            "Indicator",
            "Source",
            "Unit",
            "Fiscal Year",
            "Quarter",
            "Real Growth Rate",
        ],
        "result": [
            [
                "Real GDP at market prices, annual % growth",
                "Ministry of Planning and Economic Development",
                "%\r\n",
                "2026/2025",
                "Q3",
                4.73,
            ],
            [
                "Real GDP at market prices, annual % growth",
                "Ministry of Planning and Economic Development",
                "%\r\n",
                "2026/2025",
                "Q4",
                4.1,
            ],
        ],
    }
    snapshot = _snapshot(
        tmp_path,
        payload,
        resource_id="mped:gross_domestic:growth:quarterly",
        vintage=date(2026, 6, 1),
        sha="1" * 64,
        name="growth_q.json",
    )
    rows = _adapter(tmp_path).parse(snapshot)
    assert len(rows) == 2
    q3, q4 = rows
    assert q3["value"] == pytest.approx(4.73)
    assert q4["value"] == pytest.approx(4.1)
    for row in rows:
        assert row["unit"] == "percent"
        assert row["source_unit"] == "%\r\n"
        assert row["scale_factor"] == 1.0
        assert row["freq"] == "QUARTERLY"
        assert row["calendar_basis"] == "FISCAL_QUARTER"
        assert row["fiscal_year"] == 2026
        assert row["dataset"] == "gross_domestic_growth"
        assert row["metric"] == "real_gdp_growth"
        assert row["price_basis"] == "constant"
        assert row["sector"] == "Real Growth Rate"
        assert row["series_code"] == (
            "gross_domestic_growth__quarterly__constant__real_gdp_growth__"
            "real_growth_rate"
        )
    assert q3["quarter"] == 3
    assert q3["period_start"] == date(2026, 1, 1)
    assert q3["period_end"] == date(2026, 3, 31)
    assert q3["source_period"] == "2026/2025 Q3"
    assert q3["is_forecast"] is False
    assert q4["quarter"] == 4
    assert q4["period_start"] == date(2026, 4, 1)
    assert q4["period_end"] == date(2026, 6, 30)
    assert q4["source_period"] == "2026/2025 Q4"
    assert q4["is_forecast"] is True  # 2026-06-30 > 2026-06-01


def test_mped_parse_rejects_malformed_payloads(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path)
    valid = _payload_for_resource(RESOURCE_IDS[0])[0]

    def rejects(
        payload: Any,
        *,
        resource_id: str = RESOURCE_IDS[0],
        match: str,
        name: str,
        missing_file: bool = False,
        vintage: date = date(2026, 12, 1),
    ) -> None:
        if missing_file:
            path = tmp_path / f"{name}.json"
            if path.exists():
                path.unlink()
            snapshot = RawSnapshot(
                snapshot_id=f"mped::{name}",
                source_id="mped",
                sha256="0" * 64,
                path=path,
                size_bytes=0,
                retrieved_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
                vintage_date=vintage,
                ingestion_run_id="mped-test",
                resource_id=resource_id,
            )
        else:
            snapshot = _snapshot(
                tmp_path,
                payload,
                resource_id=resource_id,
                vintage=vintage,
                sha="0" * 64,
                name=f"{name}.json",
            )
        with pytest.raises(SourceParseError, match=match):
            adapter.parse(snapshot)

    rejects(valid, resource_id="mped:unknown", match="Unknown MPED resource", name="unknown")
    rejects(None, match="Cannot read", name="missing", missing_file=True)
    rejects(b"{not json", match="not valid JSON", name="badjson")
    rejects([], match="must be a JSON object", name="array")
    rejects({"headerColumns": [], "result": []}, match="invalid headerColumns", name="noheaders")
    rejects({"headerColumns": ["Indicator", "Indicator"], "result": []}, match="duplicate header", name="dup")
    rejects(
        {
            "headerColumns": ["Indicator", "Fiscal Year", "Unit", "Private consumption"],
            "result": [],
        },
        match="missing required column",
        name="missingcol",
    )
    rejects(
        {
            "headerColumns": ["Indicator", "Source", "Fiscal Year", "Unit"],
            "result": [],
        },
        match="no value columns",
        name="novalues",
    )
    rejects(
        {**valid, "result": ["not-a-row"]},
        match="is not a list",
        name="rowtype",
    )
    rejects(
        {**valid, "result": [valid["result"][0][:-1]]},
        match="but the header has",
        name="rowlen",
    )
    rejects(
        {**valid, "result": [[*valid["result"][0][:2], "2026-2025", *valid["result"][0][3:]]]},
        match="malformed MPED fiscal year",
        name="badyear",
    )
    rejects(
        {**valid, "result": [["", *valid["result"][0][1:]]]},
        match="missing or invalid Indicator",
        name="badindicator",
    )
    rejects(
        {**valid, "result": [[*valid["result"][0][:3], "USD", *valid["result"][0][4:]]]},
        match="unknown MPED unit",
        name="badunit",
    )

    quarterly = _payload_for_resource("mped:gross_domestic:growth:quarterly")[0]
    rejects(
        {
            **quarterly,
            "result": [[*quarterly["result"][0][:4], "Q5", *quarterly["result"][0][5:]]],
        },
        resource_id="mped:gross_domestic:growth:quarterly",
        match="malformed MPED quarter",
        name="badquarter",
    )
    rejects(
        {
            **quarterly,
            "result": [[*quarterly["result"][0][:4], 3, *quarterly["result"][0][5:]]],
        },
        resource_id="mped:gross_domestic:growth:quarterly",
        match="quarter label must be a string",
        name="quartertype",
    )

    governorate = _payload_for_resource("mped:governorate:annual")[0]
    rejects(
        {
            **governorate,
            "result": [[*governorate["result"][0][:3], "", *governorate["result"][0][4:]]],
        },
        resource_id="mped:governorate:annual",
        match="missing or invalid Region",
        name="badregion",
    )


def test_mped_normalize_is_empty(tmp_path: Path) -> None:
    adapter = _adapter(tmp_path)
    snapshot = _snapshot(
        tmp_path,
        _payload_for_resource(RESOURCE_IDS[0])[0],
        sha="2" * 64,
        name="normalize.json",
    )
    rows = adapter.parse(snapshot)
    observations = adapter.normalize(
        rows,
        indicator=IndicatorCatalog.load().get("GDP_REAL_GROWTH"),
        mapping=SourceMapping(
            source_id="mped",
            source_series_code=RESOURCE_IDS[0],
            source_unit="source",
            source_frequency=Frequency.ANNUAL,
            calendar_basis=CalendarBasis.FISCAL_YEAR,
            transform=Transform(),
            forecast_policy=ForecastPolicy.NONE,
            emit_missing=True,
        ),
        snapshot=snapshot,
    )
    assert observations == []


# ---------------------------------------------------------------------------
# Pipeline: transform, validation and publish
# ---------------------------------------------------------------------------


def _sheet1_pipeline_payload(private: float, gdp_value: float) -> dict[str, Any]:
    return {
        "headerColumns": [
            "Indicator",
            "Source",
            "Fiscal Year",
            "Unit",
            "Private consumption",
            "Gross Domestic Product at market prices",
            "Imports of goods and services",
        ],
        "result": [
            [
                "GDP by expenditure at market prices, current prices",
                "Ministry of Planning and Economic Development",
                "2026/2025",
                "Billion EGP",
                private,
                gdp_value,
                "N/A",
            ]
        ],
    }


def _persist_mped(
    store: SnapshotStore,
    resource_id: str,
    payload: dict[str, Any],
    *,
    vintage: date,
    retrieved_at: datetime,
) -> RawSnapshot:
    return store.persist(
        source_id="mped",
        content=json.dumps(payload).encode("utf-8"),
        extension=".json",
        retrieved_at=retrieved_at,
        vintage_date=vintage,
        ingestion_run_id="ingest-mped",
        resource_id=resource_id,
        content_type="application/json",
    )


def test_mped_transform_validate_publish_and_latest_vintage(
    tmp_path: Path, project_factory: Any
) -> None:
    paths = project_factory(name="mped-pipeline")
    ingest_result = ingest(paths, run_id="ingest-mped", vintage_date=date(2026, 6, 1))
    assert ingest_result.errors == []
    store = SnapshotStore(paths.bronze_snapshots, paths.metadata_source_registry)

    old_snapshot = _persist_mped(
        store,
        RESOURCE_IDS[0],
        _sheet1_pipeline_payload(100.0, 190.0),
        vintage=date(2026, 7, 1),
        retrieved_at=datetime(2026, 7, 1, 12, tzinfo=timezone.utc),
    )
    new_snapshot = _persist_mped(
        store,
        RESOURCE_IDS[0],
        _sheet1_pipeline_payload(120.0, 215.0),
        vintage=date(2026, 8, 1),
        retrieved_at=datetime(2026, 8, 1, 12, tzinfo=timezone.utc),
    )
    _persist_mped(
        store,
        "mped:gross_domestic:growth:annual",
        {
            "headerColumns": ["Indicator", "Source", "Unit", "Fiscal Year", "Real Growth Rate"],
            "result": [
                [
                    "Real GDP at market prices, annual % growth",
                    "Ministry of Planning and Economic Development",
                    "%\r\n",
                    "2026/2025",
                    5.09,
                ],
                [
                    "Real GDP at market prices, annual % growth",
                    "Ministry of Planning and Economic Development",
                    "%\r\n",
                    "2027/2026",
                    5.5,
                ],
            ],
        },
        vintage=date(2026, 12, 1),
        retrieved_at=datetime(2026, 12, 1, 12, tzinfo=timezone.utc),
    )
    _persist_mped(
        store,
        "mped:gross_domestic:activity:annual",
        {
            "headerColumns": [
                "Indicator",
                "Source",
                "Year",
                "Sector",
                "Unit",
                "Total GDP (Total Gross Value Added)",
            ],
            "result": [
                [
                    "Gross Value Added at factor cost, current prices",
                    "Ministry of Planning and Economic Development",
                    "2026/2025",
                    "Total",
                    "Million EGP",
                    20639613.5,
                ]
            ],
        },
        vintage=date(2026, 12, 1),
        retrieved_at=datetime(2026, 12, 1, 12, tzinfo=timezone.utc),
    )
    _persist_mped(
        store,
        "mped:gross_domestic:sector_growth:annual",
        {
            "headerColumns": [
                "Indicator",
                "Source",
                "Year",
                "Sector",
                "Unit",
                "Real GDP Growth rate at factor cost",
            ],
            "result": [
                [
                    "Gross Value Added at factor cost, real prices, annual % growth",
                    "Ministry of Planning and Economic Development",
                    "2026/2025",
                    "Total",
                    "%\r\n",
                    5.09,
                ]
            ],
        },
        vintage=date(2026, 12, 1),
        retrieved_at=datetime(2026, 12, 1, 12, tzinfo=timezone.utc),
    )
    _persist_mped(
        store,
        "mped:investment:annual",
        {
            "headerColumns": [
                "Indicator",
                "Source",
                "Unit",
                "Quarter",
                "Year",
                "Agriculture",
                "Total Public Investments",
            ],
            "result": [
                [
                    "Public investments at current prices",
                    "Ministry of Planning and Economic Development",
                    "Million EGP",
                    "Total",
                    "2026/2025",
                    52565.2,
                    "N/A",
                ]
            ],
        },
        vintage=date(2026, 12, 1),
        retrieved_at=datetime(2026, 12, 1, 12, tzinfo=timezone.utc),
    )
    _persist_mped(
        store,
        "mped:governorate:annual",
        {
            "headerColumns": [
                "Indicator",
                "Unit",
                "Governorate",
                "Region",
                "Year",
                "Total GDP Egypt With CustomFees",
            ],
            "result": [
                [
                    "Regional accounts , GDP by governorate",
                    "One thousand EGP",
                    "Cairo",
                    "Greater Cairo",
                    "2021/2020",
                    16623227.7,
                ],
                [
                    "Regional accounts , GDP by governorate",
                    "One thousand EGP",
                    "Total Egypt",
                    "Total Egypt",
                    "2021/2020",
                    99999999.0,
                ],
            ],
        },
        vintage=date(2026, 12, 1),
        retrieved_at=datetime(2026, 12, 1, 12, tzinfo=timezone.utc),
    )
    _persist_mped(
        store,
        "mped:gross_domestic:expenditure:quarterly:current",
        {
            "headerColumns": [
                "Indicator",
                "Source",
                "Fiscal Year",
                "Quarter",
                "Unit",
                "Private consumption",
            ],
            "result": [
                [
                    "GDP by expenditure at market prices, current prices",
                    "Ministry of Planning and Economic Development",
                    "2026/2025",
                    "Q4",
                    "Billion EGP",
                    4594.6,
                ]
            ],
        },
        vintage=date(2026, 12, 1),
        retrieved_at=datetime(2026, 12, 1, 12, tzinfo=timezone.utc),
    )

    transformed = transform(
        paths, run_id="transform-mped", as_of_date=date(2026, 12, 22)
    )
    assert transformed.observations == 8
    assert transformed.macro_series == 8
    assert transformed.mped_series == 12
    assert "gold_mped_series" in transformed.outputs
    mped_frame = pl.read_parquet(
        sorted(transformed.outputs["gold_mped_series"].rglob("*.parquet"))
    )
    assert mped_frame.columns == GOLD_MPED_COLUMNS
    assert mped_frame.height == 12
    # Latest vintage wins within exactly one series/period identity.
    private = mped_frame.filter(
        (pl.col("dataset") == "gross_domestic_expenditure")
        & (pl.col("freq") == "ANNUAL")
        & (pl.col("sector") == "Private consumption")
    )
    assert private.height == 1
    assert private["value"].to_list() == [pytest.approx(120e9)]
    assert private["vintage_date"].to_list() == [new_snapshot.vintage_date]
    assert private["snapshot_hash"].to_list() == [new_snapshot.sha256]
    assert old_snapshot.sha256 not in mped_frame["snapshot_hash"].to_list()
    # Missing values remain explicit and never zeroed or filled.
    imports = mped_frame.filter(pl.col("sector") == "Imports of goods and services")
    assert imports.height == 1
    assert imports["value"].to_list() == [None]
    assert imports["missingness_code"].to_list() == ["MISSING_SOURCE"]
    # Forecast classification follows each vintage date.
    growth = mped_frame.filter(pl.col("dataset") == "gross_domestic_growth").sort(
        "fiscal_year"
    )
    assert growth["fiscal_year"].to_list() == [2026, 2027]
    assert growth["is_forecast"].to_list() == [False, True]
    assert growth["value"].to_list() == [pytest.approx(5.09), pytest.approx(5.5)]
    assert set(growth["unit"].to_list()) == {"percent"}
    assert set(growth["source_unit"].to_list()) == {"%\r\n"}
    # Fiscal bases are never collapsed to calendar periods.
    assert set(mped_frame.filter(pl.col("freq") == "ANNUAL")["calendar_basis"]) == {
        "FISCAL_YEAR"
    }
    quarterly = mped_frame.filter(pl.col("freq") == "QUARTERLY")
    assert quarterly.height == 1
    assert quarterly["calendar_basis"].to_list() == ["FISCAL_QUARTER"]
    assert quarterly["quarter"].to_list() == [4]
    assert quarterly["source_period"].to_list() == ["2026/2025 Q4"]
    assert quarterly["period_start"].to_list() == [date(2026, 4, 1)]
    assert quarterly["period_end"].to_list() == [date(2026, 6, 30)]

    validated = validate(
        paths, run_id="validate-mped", as_of_date=date(2026, 12, 22)
    )
    assert validated.status == "PASSED"
    assert validated.passed
    assert validated.failures == []
    checks = read_json(validated.results_path)["checks"]
    check_names = {check["check_name"] for check in checks}
    assert {
        "gold_mped_duplicate_pk",
        "gold_mped_period_validity",
        "gold_mped_forecast_flag",
        "gold_mped_missingness",
        "gold_mped_units",
        "gold_mped_provenance",
        "gold_mped_dimensions",
    } <= check_names
    assert all(check["passed"] for check in checks)

    published = publish(paths, run_id="pub-mped")
    assert published.status == "published"
    assert published.validation.passed
    assert published.table_row_counts["gold.mped_series"] == 12
    con = duckdb.connect(str(published.database_path), read_only=True)
    try:
        assert con.execute("SELECT COUNT(*) FROM gold.mped_series").fetchone()[0] == 12
        assert con.execute(
            "SELECT value, vintage_date FROM gold.mped_series "
            "WHERE sector = 'Private consumption' AND freq = 'ANNUAL'"
        ).fetchone() == (pytest.approx(120e9), new_snapshot.vintage_date)
        assert con.execute(
            "SELECT COUNT(*) FROM gold.mped_series WHERE is_forecast"
        ).fetchone()[0] == 1
    finally:
        con.close()


# ---------------------------------------------------------------------------
# Dashboard helpers and pages
# ---------------------------------------------------------------------------


INDICATOR_LABELS: dict[str, str] = {
    "gross_domestic_expenditure": "GDP by expenditure at market prices, current prices",
    "gross_domestic_activity": "Gross Value Added at factor cost, current prices",
    "gross_domestic_growth": "Real GDP at market prices, annual % growth",
    "gross_domestic_sector_growth": (
        "Gross Value Added at factor cost, real prices, annual % growth"
    ),
    "investment": "Public investments at current prices",
    "governorate": "Regional accounts , GDP by governorate",
}

METRICS: dict[str, str] = {
    "gross_domestic_expenditure": "gdp_expenditure",
    "gross_domestic_activity": "gva_at_factor_cost",
    "gross_domestic_growth": "real_gdp_growth",
    "gross_domestic_sector_growth": "real_gva_growth",
    "investment": "public_investment",
    "governorate": "governorate_gdp",
}


def _mped_row(
    *,
    dataset: str,
    sector: str,
    fiscal_year: int,
    value: float | None,
    price_basis: str | None = None,
    freq: str = "ANNUAL",
    quarter: int | None = None,
    unit: str | None = None,
    source_unit: str | None = None,
    scale_factor: float | None = None,
    governorate: str | None = None,
    region: str | None = None,
    base_year: int | None = None,
    missingness_code: str | None = None,
    is_forecast: bool = False,
) -> dict[str, Any]:
    is_governorate = dataset == "governorate"
    basis = "FISCAL_QUARTER" if freq == "QUARTERLY" else "FISCAL_YEAR"
    price = price_basis or (
        "current"
        if dataset in {"gross_domestic_expenditure", "gross_domestic_activity", "investment", "governorate"}
        else "constant"
    )
    unit_value = unit or ("percent" if metric_is_percent(dataset) else "EGP")
    source_unit_value = source_unit or (
        "%\r\n" if unit_value == "percent" else ("One thousand EGP" if is_governorate else "Billion EGP")
    )
    scale = scale_factor if scale_factor is not None else (
        1.0 if unit_value == "percent" else (1000.0 if is_governorate else 1e9)
    )
    if freq == "QUARTERLY":
        quarter_value = quarter or 1
        start_month = {1: 7, 2: 10, 3: 1, 4: 4}[quarter_value]
        start_year = fiscal_year - 1 if start_month >= 7 else fiscal_year
        end_month = {1: 9, 2: 12, 3: 3, 4: 6}[quarter_value]
        end_year = fiscal_year - 1 if end_month >= 7 else fiscal_year
        period_start = date(start_year, start_month, 1)
        period_end = date(
            end_year,
            end_month,
            30 if end_month in {6, 9} else 31,
        )
        source_period = f"{fiscal_year}/{fiscal_year - 1} Q{quarter_value}"
    else:
        quarter_value = None
        period_start = date(fiscal_year - 1, 7, 1)
        period_end = date(fiscal_year, 6, 30)
        source_period = f"{fiscal_year}/{fiscal_year - 1}"
    missing = missingness_code or ("OBSERVED" if value is not None else "MISSING_SOURCE")
    series_code = "__".join(
        part
        for part in (
            dataset.lower(),
            freq.lower(),
            price,
            METRICS[dataset],
            _slug_text(sector),
            _slug_text(governorate) if governorate else None,
            _slug_text(region) if region else None,
            str(base_year) if base_year is not None else None,
        )
        if part
    )
    return {
        "series_code": series_code,
        "dataset": dataset,
        "freq": freq,
        "calendar_basis": basis,
        "period_start": period_start,
        "period_end": period_end,
        "fiscal_year": fiscal_year,
        "quarter": quarter_value,
        "price_basis": price,
        "metric": METRICS[dataset],
        "sector": sector,
        "governorate": governorate,
        "region": region,
        "unit": unit_value,
        "source_unit": source_unit_value,
        "scale_factor": scale,
        "value": value,
        "is_forecast": is_forecast,
        "base_year": base_year,
        "vintage_date": date(2026, 12, 22),
        "snapshot_hash": "h" * 64,
        "source_id": "mped",
        "indicator_label": INDICATOR_LABELS[dataset],
        "source_column_name": sector,
        "missingness_code": missing,
        "source_period": source_period,
    }


def metric_is_percent(dataset: str) -> bool:
    return dataset in {"gross_domestic_growth", "gross_domestic_sector_growth"}


def _slug_text(value: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _synthetic_mped_frame() -> pl.DataFrame:
    rows: list[dict[str, Any]] = []

    def add(**kwargs: Any) -> None:
        rows.append(_mped_row(**kwargs))

    # Expenditure GDP, current prices: FY2024 and FY2025 complete; FY2026 has a
    # missing GCF so it must not be stacked as if complete.
    expenditure = {
        2024: (60.0, 10.0, 20.0, 15.0, 10.0, 95.0),
        2025: (70.0, 12.0, 25.0, 18.0, 12.0, 113.0),
        2026: (80.0, 14.0, None, 20.0, 14.0, 100.0),
    }
    component_sectors = [
        "Private consumption",
        "Government consumption",
        "Gross capital formation",
        "Exports of goods and services",
        "Imports of goods and services",
        "Gross Domestic Product at market prices",
    ]
    for fiscal_year, values in expenditure.items():
        for sector, value in zip(component_sectors, values, strict=True):
            # Values are kept in EGP for direct formatting/accounting assertions.
            add(
                dataset="gross_domestic_expenditure",
                sector=sector,
                fiscal_year=fiscal_year,
                value=None if value is None else value * 1e9,
                unit="EGP",
                source_unit="Billion EGP",
                scale_factor=1e9,
            )
    # Constant-price expenditure must remain separate from current prices.
    add(
        dataset="gross_domestic_expenditure",
        sector="Private consumption",
        fiscal_year=2025,
        value=50e9,
        price_basis="constant",
        base_year=2022,
    )

    # Real GDP growth: actual FY2025/FY2026 and an explicit FY2027 forecast.
    for fiscal_year, value, forecast in (
        (2025, 4.4, False),
        (2026, 5.09, False),
        (2027, 5.5, True),
    ):
        add(
            dataset="gross_domestic_growth",
            sector="Real Growth Rate",
            fiscal_year=fiscal_year,
            value=value,
            is_forecast=forecast,
        )

    # Production accounts.
    for fiscal_year, value in ((2024, 50e12), (2025, 60e12)):
        add(
            dataset="gross_domestic_activity",
            sector="Total GDP (Total Gross Value Added)",
            fiscal_year=fiscal_year,
            value=value,
        )
        add(
            dataset="gross_domestic_activity",
            sector="Agriculture Forestry Fishing",
            fiscal_year=fiscal_year,
            value=value * 0.1,
        )
    for fiscal_year, value in ((2024, 2.0), (2025, 2.5)):
        add(
            dataset="gross_domestic_sector_growth",
            sector="Real GDP Growth rate at factor cost",
            fiscal_year=fiscal_year,
            value=value,
        )

    # Public investment: the latest total is missing and must render as —.
    add(
        dataset="investment",
        sector="Total Public Investments",
        fiscal_year=2024,
        value=100e9,
    )
    add(
        dataset="investment",
        sector="Total Public Investments",
        fiscal_year=2025,
        value=None,
    )
    for fiscal_year, value in ((2024, 20e9), (2025, 22e9)):
        add(
            dataset="investment",
            sector="Agriculture",
            fiscal_year=fiscal_year,
            value=value,
        )

    # Governorate accounts with regions, totals and two fiscal years.
    for fiscal_year in (2020, 2021):
        for governorate, region, value in (
            ("Cairo", "Greater Cairo", 100e9 + fiscal_year),
            ("Giza", "Greater Cairo", 80e9 + fiscal_year),
            ("Total Egypt", "Total Egypt", 300e9 + fiscal_year),
        ):
            add(
                dataset="governorate",
                sector="Total GDP Egypt With CustomFees",
                fiscal_year=fiscal_year,
                value=value,
                governorate=governorate,
                region=region,
            )
            add(
                dataset="governorate",
                sector="Total Governorate GDP",
                fiscal_year=fiscal_year,
                value=value - 5e9,
                governorate=governorate,
                region=region,
            )
    return pl.DataFrame(rows, schema=GOLD_MPED_SCHEMA)


def test_mped_dashboard_helpers_filters_latest_and_waterfall() -> None:
    frame = _synthetic_mped_frame()
    prepared = mped_helpers.prepare_mped_frame(frame)
    assert "period_label" in prepared.columns
    assert set(
        prepared.filter(pl.col("freq") == "ANNUAL")["period_label"].to_list()
    ) == {"FY2020", "FY2021", "FY2024", "FY2025", "FY2026", "FY2027"}

    assert mped_helpers.ordered_unique(["b", "a", "b", None]) == ["b", "a"]
    assert mped_helpers.ordered_unique(["b", "a"], preferred=["a", "b"]) == ["a", "b"]
    assert mped_helpers.default_sectors(
        "gross_domestic_growth", ["Other", "Real Growth Rate"]
    ) == ["Real Growth Rate"]
    assert mped_helpers.default_sectors(
        "gross_domestic_activity", ["Total GDP (Total Gross Value Added)"]
    ) == ["Total GDP (Total Gross Value Added)"]

    actual = mped_helpers.apply_mped_filters(prepared, mode="ACTUAL")
    assert actual.filter(pl.col("is_forecast")).is_empty()
    forecast = mped_helpers.apply_mped_filters(prepared, mode="FORECAST")
    assert forecast.height == 1
    assert forecast["fiscal_year"].to_list() == [2027]
    both = mped_helpers.apply_mped_filters(prepared, mode="BOTH")
    assert both.height == prepared.height
    with pytest.raises(ValueError, match="Unknown MPED actual/forecast mode"):
        mped_helpers.apply_mped_filters(prepared, mode="SOMETIMES")

    ranged = mped_helpers.apply_mped_filters(
        prepared,
        datasets=["gross_domestic_growth"],
        frequency="ANNUAL",
        year_range=(2025, 2026),
        mode="BOTH",
    )
    assert ranged["fiscal_year"].to_list() == [2025, 2026]
    constant = mped_helpers.apply_mped_filters(prepared, price_basis="constant")
    assert set(constant["price_basis"].to_list()) == {"constant"}
    assert mped_helpers.apply_mped_filters(
        prepared, sectors=[], mode="BOTH"
    ).is_empty()
    assert mped_helpers.apply_mped_filters(
        prepared, governorate="Cairo", mode="BOTH"
    )["governorate"].unique().to_list() == ["Cairo"]

    investment = mped_helpers.apply_mped_filters(
        prepared, datasets=["investment"], sectors=["Total Public Investments"], mode="ACTUAL"
    )
    latest_investment = mped_helpers.latest_mped_row(
        investment,
        dataset="investment",
        metric="public_investment",
        sector="Total Public Investments",
    )
    assert latest_investment is not None
    assert latest_investment["fiscal_year"] == 2025
    assert latest_investment["value"] is None
    assert latest_investment["missingness_code"] == "MISSING_SOURCE"

    growth = mped_helpers.apply_mped_filters(
        prepared, datasets=["gross_domestic_growth"], mode="ACTUAL"
    )
    latest_growth = mped_helpers.latest_mped_row(
        growth,
        dataset="gross_domestic_growth",
        metric="real_gdp_growth",
        price_basis="constant",
    )
    assert latest_growth is not None
    assert latest_growth["fiscal_year"] == 2026
    assert latest_growth["value"] == pytest.approx(5.09)

    latest_rows = mped_helpers.latest_period_rows(
        mped_helpers.apply_mped_filters(
            prepared, datasets=["investment"], mode="ACTUAL"
        )
    )
    # FY2025 total is missing, so the latest period with observed values is FY2025
    # via the observed Agriculture activity; the missing total is not returned.
    assert latest_rows
    assert {row["fiscal_year"] for row in latest_rows} == {2025}
    assert all(row["value"] is not None for row in latest_rows)

    expenditure = mped_helpers.apply_mped_filters(
        prepared,
        datasets=["gross_domestic_expenditure"],
        frequency="ANNUAL",
        price_basis="current",
        sectors=list(mped_helpers.EXPENDITURE_WATERFALL_COMPONENTS),
        mode="ACTUAL",
    )
    complete = mped_helpers.latest_complete_period(
        expenditure, mped_helpers.EXPENDITURE_WATERFALL_COMPONENTS
    )
    assert complete is not None
    assert {row["fiscal_year"] for row in complete.values()} == {2025}
    steps = mped_helpers.expenditure_waterfall_steps(complete)
    assert steps is not None
    assert len(steps) == 6
    assert steps[0]["measure"] == "relative"
    assert steps[-1]["measure"] == "total"
    assert steps[4]["label"] == "Imports of goods and services (subtracted)"
    assert steps[4]["value"] == pytest.approx(-12e9)
    assert sum(step["value"] for step in steps[:-1]) == pytest.approx(113e9)
    assert steps[-1]["value"] == pytest.approx(113e9)
    incomplete_scope = mped_helpers.apply_mped_filters(
        prepared,
        datasets=["gross_domestic_expenditure"],
        frequency="ANNUAL",
        price_basis="current",
        year_range=(2026, 2026),
        mode="ACTUAL",
    )
    assert (
        mped_helpers.latest_complete_period(
            incomplete_scope, mped_helpers.EXPENDITURE_WATERFALL_COMPONENTS
        )
        is None
    )
    assert mped_helpers.expenditure_waterfall_steps(None) is None

    production_latest = mped_helpers.latest_period_rows(
        mped_helpers.apply_mped_filters(
            prepared,
            datasets=["gross_domestic_activity"],
            sectors=["Total GDP (Total Gross Value Added)", "Agriculture Forestry Fishing"],
            mode="ACTUAL",
        )
    )
    ranking = mped_helpers.ranking_frame(production_latest, label_column="sector")
    assert ranking.height == 2
    assert set(ranking["label"].to_list()) == {
        "Total GDP (Total Gross Value Added)",
        "Agriculture Forestry Fishing",
    }
    assert all(ranking["period_label"].to_list())

    governorate_latest = mped_helpers.latest_ranking_frame(
        mped_helpers.apply_mped_filters(
            prepared,
            datasets=["governorate"],
            sectors=["Total GDP Egypt With CustomFees"],
            mode="ACTUAL",
        ),
        group_column="governorate",
    )
    assert governorate_latest.height == 3
    assert set(governorate_latest["label"].to_list()) == {
        "Cairo",
        "Giza",
        "Total Egypt",
    }
    assert mped_helpers.ranking_frame([], label_column="sector").is_empty()


def test_mped_dashboard_helpers_coverage_and_display_tables() -> None:
    frame = _synthetic_mped_frame()
    coverage = mped_helpers.coverage_summary(frame)
    assert coverage.height > 0
    assert set(coverage["Dataset"].to_list()) >= {
        "gross_domestic_expenditure",
        "gross_domestic_growth",
        "investment",
        "governorate",
    }
    investment = coverage.filter(pl.col("Dataset") == "investment").row(0, named=True)
    assert investment["Observed"] == "3"
    assert investment["Missing"] == "1"
    assert investment["Latest period"] == "FY2025"
    assert "mped" in investment["Source"]
    assert coverage.filter(pl.col("Dataset") == "gross_domestic_expenditure").height >= 2

    table, total = mped_helpers.display_table(frame)
    assert total == frame.height
    assert table.height == frame.height
    assert "MISSING_SOURCE" in table["Missingness"].to_list()
    assert MISSING_DISPLAY in table["Value"].to_list()
    assert any("%" in value for value in table["Source unit"].to_list())
    joined_source_units = " ".join(table["Source unit"].to_list())
    assert "\r" not in joined_source_units
    assert "\n" not in joined_source_units
    assert "1,000,000,000" in table["Scale factor"].to_list()
    limited, limited_total = mped_helpers.display_table(frame, limit=5)
    assert limited_total == frame.height
    assert limited.height == 5

    empty = frame.head(0)
    assert mped_helpers.prepare_mped_frame(empty).is_empty()
    assert mped_helpers.unique_values(empty, "sector") == []
    assert mped_helpers.coverage_summary(empty).is_empty()
    empty_table, empty_total = mped_helpers.display_table(empty)
    assert empty_table.is_empty()
    assert empty_total == 0
    assert mped_helpers.latest_mped_row(empty) is None
    assert mped_helpers.latest_period_rows(empty) == []
    assert mped_helpers.latest_complete_period(empty, ["x"]) is None
    assert mped_helpers.latest_ranking_frame(empty).is_empty()


# ---------------------------------------------------------------------------
# Dashboard pages: empty and populated
# ---------------------------------------------------------------------------


def _app_test(script: Path) -> AppTest:
    gc.collect()
    at = AppTest.from_file(str(script), default_timeout=60)
    at.run()
    return at


def _publish_mped_project(
    tmp_path: Path, published_paths: Paths, frame: pl.DataFrame
) -> Paths:
    root = tmp_path / "published-mped"
    shutil.copytree(published_paths.root, root)
    paths = Paths(root=root)
    manifest = read_json(paths.manifest)
    database_path = paths.warehouse_published / str(manifest["database"])
    con = duckdb.connect(str(database_path))
    try:
        con.execute("DELETE FROM gold.mped_series")
        placeholders = ", ".join("?" for _ in GOLD_MPED_COLUMNS)
        con.executemany(
            f"INSERT INTO gold.mped_series ({', '.join(GOLD_MPED_COLUMNS)}) "
            f"VALUES ({placeholders})",
            [
                tuple(row[column] for column in GOLD_MPED_COLUMNS)
                for row in frame.iter_rows(named=True)
            ],
        )
    finally:
        con.close()
    return paths


def test_mped_pages_show_explicit_empty_states(
    published_app_root: Paths,
) -> None:
    page9 = _app_test(DASHBOARD / "pages" / "9_MPED_Official_Accounts.py")
    assert not page9.exception
    assert [title.value for title in page9.title] == ["MPED Official Accounts"]
    infos = [info.value for info in page9.info]
    assert (
        "No MPED official accounts are available in the published snapshot. "
        "Ingest and publish the MPED source to populate this explorer."
    ) in infos
    assert "No MPED coverage rows are available in the published snapshot." in infos
    assert len(page9.get("plotly_chart")) == 0
    del page9
    gc.collect()

    page1 = _app_test(DASHBOARD / "pages" / "1_GDP_and_National_Accounts.py")
    assert not page1.exception
    infos = [info.value for info in page1.info]
    assert (
        "No MPED official accounts are included in the published snapshot. "
        "Ingest and publish the MPED source to populate the MPED headline section."
    ) in infos
    assert len(page1.metric) == 4
    del page1
    gc.collect()


def test_mped_explorer_and_gdp_headline_render_populated_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    published_paths: Paths,
) -> None:
    frame = _synthetic_mped_frame()
    paths = _publish_mped_project(tmp_path, published_paths, frame)
    monkeypatch.setenv("EGYPT_MACRO_ROOT", str(paths.root))
    get_paths.cache_clear()

    # Page 9: populated explorer with dedicated filters and all four tabs.
    explorer = _app_test(DASHBOARD / "pages" / "9_MPED_Official_Accounts.py")
    assert not explorer.exception
    assert [title.value for title in explorer.title] == ["MPED Official Accounts"]
    assert (
        "No MPED official accounts are available in the published snapshot. "
        "Ingest and publish the MPED source to populate this explorer."
    ) not in [info.value for info in explorer.info]
    assert len(explorer.get("plotly_chart")) >= 4
    select_keys = {box.key for box in explorer.selectbox}
    assert {
        "mped_exp_frequency",
        "mped_exp_price_basis",
        "mped_exp_mode",
        "mped_exp_index_base",
        "mped_prod_dataset",
        "mped_prod_frequency",
        "mped_prod_price_basis",
        "mped_prod_mode",
        "mped_prod_index_base",
        "mped_inv_frequency",
        "mped_inv_price_basis",
        "mped_inv_mode",
        "mped_inv_index_base",
        "mped_gov_frequency",
        "mped_gov_price_basis",
        "mped_gov_governorate",
        "mped_gov_mode",
        "mped_gov_index_base",
    } <= select_keys
    assert "filter_frequency" not in select_keys
    assert "filter_mode" not in select_keys
    assert {
        "mped_exp_sector",
        "mped_prod_sector",
        "mped_inv_sector",
        "mped_gov_sector",
    } <= {box.key for box in explorer.multiselect}
    assert {
        "mped_exp_year_range",
        "mped_prod_year_range",
        "mped_inv_year_range",
        "mped_gov_year_range",
    } <= {slider.key for slider in explorer.slider}
    assert any(
        "Ministry of Planning and Economic Development" in caption.value
        for caption in explorer.caption
    )

    # Switch Production & Growth to the forecast series and mode.
    explorer.selectbox(key="mped_prod_dataset").set_value(
        "gross_domestic_growth"
    ).run()
    explorer.selectbox(key="mped_prod_mode").set_value("FORECAST").run()
    assert not explorer.exception
    # Switch expenditure to constant prices and governorate to Cairo.
    explorer.selectbox(key="mped_exp_price_basis").set_value("constant").run()
    explorer.selectbox(key="mped_gov_governorate").set_value("Cairo").run()
    assert not explorer.exception
    # Explicitly clear the production sectors; the page must stay safe.
    explorer.multiselect(key="mped_prod_sector").set_value([]).run()
    assert not explorer.exception
    del explorer
    gc.collect()

    # Page 1: compact MPED headline section honoring the global actual/forecast mode.
    # Launch through app.py and switch pages so st.page_link resolves against the
    # real multipage entrypoint (as it does in the deployed dashboard).
    gdp = AppTest.from_file(str(DASHBOARD / "app.py"), default_timeout=60)
    gdp.run()
    gdp.switch_page("pages/1_GDP_and_National_Accounts.py").run()
    assert not gdp.exception
    metrics = {metric.label: metric.value for metric in gdp.metric}
    assert metrics["MPED GDP at Market Prices (Current)"] == format_value(
        100e9, "EGP"
    )
    assert metrics["MPED Real GDP Growth"] == "5.09%"
    # Missing latest public investment is displayed as missing, never filled.
    assert metrics["MPED Public Investment (Current)"] == MISSING_DISPLAY
    captions = [caption.value for caption in gdp.caption]
    assert any(
        "FY2026 (actual)" in caption
        and "Ministry of Planning and Economic Development" in caption
        and "vintage 2026-12-22" in caption
        and "base year" in caption
        and "missingness OBSERVED" in caption
        for caption in captions
    )
    assert any(
        "FY2025 (actual)" in caption and "missingness MISSING_SOURCE" in caption
        for caption in captions
    )

    # Global sidebar mode BOTH exposes the explicit forecast in the headline.
    gdp.selectbox(key="filter_mode").set_value("BOTH").run()
    assert not gdp.exception
    metrics = {metric.label: metric.value for metric in gdp.metric}
    assert metrics["MPED Real GDP Growth"] == "5.50%"
    assert any(
        "FY2027 (forecast)" in caption.value
        for caption in gdp.caption
    )
    del gdp
    gc.collect()
