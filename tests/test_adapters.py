from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from egypt_macro.adapters import (
    FileDropAdapter,
    FredAdapter,
    ImfAdapter,
    MpedAdapter,
    WorldBankAdapter,
    get_adapter,
)
from egypt_macro.adapters.base import (
    IngestContext,
    Missingness,
    ObservationFactory,
    SnapshotError,
    SnapshotStore,
    SourceParseError,
    coerce_value,
    normalize_digits,
    parse_numeric,
)
from egypt_macro.catalog import (
    ForecastPolicy,
    IndicatorCatalog,
    IndicatorConfig,
    SemanticType,
    SourceCatalog,
    SourceMapping,
    Transform,
    TransformKind,
)
from egypt_macro.config import ConfigError, HttpSettings, Paths
from egypt_macro.http import HttpClient
from egypt_macro.periods import CalendarBasis, Frequency, annual, month

VINTAGE = date(2025, 6, 1)
RUN_ID = "2025-06-01T000000Z_test"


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


def _store(tmp_path: Path) -> SnapshotStore:
    return SnapshotStore(
        snapshots_dir=tmp_path / "data" / "bronze" / "snapshots",
        metadata_dir=tmp_path / "metadata" / "source_registry",
    )


def _context(
    *, vintage: date = VINTAGE, start_year: int = 2020, end_year: int = 2025, run_id: str = RUN_ID
) -> IngestContext:
    return IngestContext(
        ingestion_run_id=run_id,
        vintage_date=vintage,
        start_year=start_year,
        end_year=end_year,
    )


def _json_response(payload: Any) -> httpx.Response:
    return httpx.Response(
        200,
        content=json.dumps(payload).encode("utf-8"),
        headers={"content-type": "application/json"},
    )


# ---------------------------------------------------------------------------
# Snapshot store
# ---------------------------------------------------------------------------


def test_snapshot_store_content_addressed_and_immutable(tmp_path: Path) -> None:
    store = _store(tmp_path)
    content = b'{"hello": "world"}'
    retrieved = datetime(2025, 6, 1, 12, 0, tzinfo=timezone.utc)
    snapshot = store.persist(
        source_id="world_bank_wdi",
        content=content,
        extension=".json",
        retrieved_at=retrieved,
        vintage_date=VINTAGE,
        ingestion_run_id=RUN_ID,
        resource_id="wdi:NY.GDP.MKTP.CD",
        indicator_code="GDP_CURRENT_USD",
        series_code="NY.GDP.MKTP.CD",
        source_url="https://api.worldbank.org/v2/country/EGY/indicator/NY.GDP.MKTP.CD",
        content_type="application/json",
        license_url="https://example.test/license",
    )
    assert snapshot.snapshot_id == f"world_bank_wdi::{snapshot.sha256}"
    assert snapshot.snapshot_id.startswith("world_bank_wdi::")
    assert snapshot.path == (
        tmp_path / "data" / "bronze" / "snapshots" / "world_bank_wdi"
        / f"{snapshot.sha256}.json"
    )
    assert snapshot.path.read_bytes() == content
    assert snapshot.size_bytes == len(content)
    assert snapshot.vintage_date == VINTAGE
    assert snapshot.series_code == "NY.GDP.MKTP.CD"
    assert store.exists("world_bank_wdi", snapshot.sha256, ".json")

    meta_path = (
        tmp_path / "metadata" / "source_registry" / "snapshots" / "world_bank_wdi"
        / f"{snapshot.sha256}.json"
    )
    assert meta_path.is_file()
    metadata = store.read_metadata("world_bank_wdi", snapshot.sha256)
    assert metadata is not None
    assert metadata["snapshot_id"] == snapshot.snapshot_id
    assert metadata["indicator_code"] == "GDP_CURRENT_USD"
    assert metadata["retrieved_at"] == retrieved.isoformat()
    assert metadata["vintage_date"] == "2025-06-01"

    # Re-persisting identical bytes reuses the same artifact without rewriting.
    os.utime(snapshot.path, (1_000_000, 1_000_000))
    again = store.persist(
        source_id="world_bank_wdi",
        content=content,
        extension=".json",
        retrieved_at=datetime(2025, 6, 2, tzinfo=timezone.utc),
        vintage_date=date(2025, 6, 2),
        ingestion_run_id="another-run",
    )
    assert again.snapshot_id == snapshot.snapshot_id
    assert int(snapshot.path.stat().st_mtime) == 1_000_000
    # Sidecar metadata is immutable too: the original registration record stays.
    assert store.read_metadata("world_bank_wdi", snapshot.sha256) == metadata

    # A tampered snapshot artifact is detected and never overwritten.
    snapshot.path.write_bytes(b"tampered")
    with pytest.raises(SnapshotError, match="corrupted"):
        store.persist(
            source_id="world_bank_wdi",
            content=content,
            extension=".json",
            retrieved_at=retrieved,
            vintage_date=VINTAGE,
            ingestion_run_id=RUN_ID,
        )
    assert snapshot.path.read_bytes() == b"tampered"


def test_snapshot_store_rejects_bad_content_and_extension(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(SnapshotError, match="must be bytes"):
        store.persist(
            source_id="x",
            content="not-bytes",  # type: ignore[arg-type]
            retrieved_at=datetime.now(timezone.utc),
            vintage_date=VINTAGE,
            ingestion_run_id=RUN_ID,
        )
    snap = store.persist(
        source_id="x",
        content=b"abc",
        extension="csv",
        retrieved_at=datetime.now(timezone.utc),
        vintage_date=VINTAGE,
        ingestion_run_id=RUN_ID,
    )
    assert snap.path.name.endswith(".csv")


# ---------------------------------------------------------------------------
# Numeric coercion and missingness
# ---------------------------------------------------------------------------


def test_normalize_digits() -> None:
    assert normalize_digits("٢٠٢٤-٠١") == "2024-01"
    assert normalize_digits("۱۲۳٫۴۵") == "123.45"
    assert normalize_digits("١٬٢٣٤٫٥") == "1,234.5"
    assert normalize_digits("2024", arabic_digits=False) == "2024"
    assert normalize_digits("٢٠٢٤", arabic_digits=False) == "٢٠٢٤"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (123.5, 123.5),
        ("123.5", 123.5),
        ("  1,234.50  ", 1234.5),
        ("١٬٢٣٤٫٥", 1234.5),
        ("۱۲۳", 123.0),
        ("(1,234.50)", -1234.5),
        ("-42", -42.0),
        ("1\u00a0234.5", 1234.5),
    ],
)
def test_parse_numeric_successes(raw: Any, expected: float) -> None:
    value, missingness = parse_numeric(raw)
    assert missingness is Missingness.OBSERVED
    assert value == pytest.approx(expected)


def test_parse_numeric_european_and_arabic_separators() -> None:
    value, code = parse_numeric("1.234,56", decimal_separator=",", thousands_separator=".")
    assert code is Missingness.OBSERVED
    assert value == pytest.approx(1234.56)

    value, code = parse_numeric("1\u00a0234,5", decimal_separator=",", thousands_separator="\u00a0")
    assert code is Missingness.OBSERVED
    assert value == pytest.approx(1234.5)

    value, code = parse_numeric("١٬٢٣٤٫٥", arabic_digits=True)
    assert code is Missingness.OBSERVED
    assert value == pytest.approx(1234.5)

    value, code = parse_numeric("٢٠٢٤", arabic_digits=False)
    assert code is Missingness.INVALID_SOURCE_VALUE
    assert value is None


@pytest.mark.parametrize(
    "raw",
    [None, "", "  ", "NA", "n/a", "N/A", "nan", "NaN", "null", "none", "-", "--", ".", "..", "...", "…"],
)
def test_parse_numeric_missing_tokens(raw: Any) -> None:
    value, code = parse_numeric(raw)
    assert value is None
    assert code is Missingness.MISSING_SOURCE


@pytest.mark.parametrize("raw", [True, False, "abc", "1.2.3", "12abc", "+", "-."])
def test_parse_numeric_invalid_values(raw: Any) -> None:
    value, code = parse_numeric(raw)
    assert value is None
    assert code is Missingness.INVALID_SOURCE_VALUE


def test_parse_numeric_special_floats_and_strip_chars() -> None:
    assert parse_numeric(float("nan")) == (None, Missingness.MISSING_SOURCE)
    assert parse_numeric(float("inf")) == (None, Missingness.INVALID_SOURCE_VALUE)
    value, code = parse_numeric("EGP 1,000", strip_chars=("EGP",))
    assert code is Missingness.OBSERVED
    assert value == pytest.approx(1000.0)
    assert coerce_value("EGP 2.5", strip_chars=("EGP",)) == pytest.approx(2.5)
    assert coerce_value("NA") is None


# ---------------------------------------------------------------------------
# Observation factory / transforms / forecasts
# ---------------------------------------------------------------------------


def _factory(
    *,
    policy: ForecastPolicy = ForecastPolicy.WEO_PROJECTION,
    transform: Transform | None = None,
    vintage: date = date(2025, 4, 1),
    base_year: int | None = None,
) -> ObservationFactory:
    indicator = IndicatorConfig(
        indicator_code="GDP_CURRENT_USD",
        label="GDP",
        domain="growth",
        frequency=Frequency.ANNUAL,
        unit="USD",
        semantic_type=SemanticType.FLOW,
    )
    mapping = SourceMapping(
        source_id="imf_weo",
        source_series_code="NGDPD",
        source_unit="USD_bn",
        source_frequency=Frequency.ANNUAL,
        calendar_basis=CalendarBasis.CALENDAR_YEAR,
        transform=transform or Transform(TransformKind.SCALE, 1e9),
        forecast_policy=policy,
        base_year=base_year,
    )
    return ObservationFactory(
        indicator=indicator,
        mapping=mapping,
        snapshot_hash="a" * 64,
        vintage_date=vintage,
        ingestion_run_id=RUN_ID,
    )


def test_observation_factory_transform_forecast_and_identity() -> None:
    factory = _factory()
    historic = factory.create(annual(2023, CalendarBasis.CALENDAR_YEAR), 395.9)
    assert historic.value == pytest.approx(395.9e9)
    assert historic.is_forecast is False
    assert historic.missingness_code == "OBSERVED"
    assert historic.unit == "USD"
    assert historic.source_unit == "USD_bn"
    assert historic.period == annual(2023)
    assert historic.period.fiscal_year is None

    projection = factory.create(annual(2028, CalendarBasis.CALENDAR_YEAR), 500.0)
    assert projection.is_forecast is True
    assert projection.value == pytest.approx(500.0e9)

    # Realized periods are never forecasts, including the vintage-date boundary.
    realized = factory.create(annual(2024, CalendarBasis.CALENDAR_YEAR), 1.0)
    assert realized.is_forecast is False
    later_vintage = _factory(vintage=date(2025, 12, 31))
    assert later_vintage.create(annual(2025, CalendarBasis.CALENDAR_YEAR), 1.0).is_forecast is False

    # Identity is deterministic for identical inputs and includes the vintage.
    twin = _factory()
    same = twin.create(annual(2023, CalendarBasis.CALENDAR_YEAR), 395.9)
    assert same.observation_id == historic.observation_id
    revised = _factory(vintage=date(2025, 10, 1)).create(
        annual(2023, CalendarBasis.CALENDAR_YEAR), 395.9
    )
    assert revised.observation_id != historic.observation_id

    # Missing values are never coerced to zero.
    missing = factory.create(annual(2023, CalendarBasis.CALENDAR_YEAR), None)
    assert missing.value is None
    assert missing.missingness_code == "MISSING_SOURCE"
    forced_missing = factory.create(
        annual(2023, CalendarBasis.CALENDAR_YEAR),
        395.9,
        missingness=Missingness.SUPPRESSED,
    )
    assert forced_missing.value is None
    assert forced_missing.missingness_code == "SUPPRESSED"

    row = historic.as_row()
    assert row["indicator_code"] == "GDP_CURRENT_USD"
    assert row["freq"] == "ANNUAL"
    assert row["calendar_basis"] == "CALENDAR_YEAR"
    assert row["period_start"] == date(2023, 1, 1)
    assert row["period_end"] == date(2023, 12, 31)
    assert row["fiscal_year"] is None
    assert row["is_current"] is False
    assert row["missingness_code"] == "OBSERVED"
    assert row["value"] == pytest.approx(395.9e9)


def test_observation_factory_no_forecast_policy_and_fiscal_boundary() -> None:
    no_forecast = _factory(policy=ForecastPolicy.NONE)
    future = no_forecast.create(annual(2030, CalendarBasis.CALENDAR_YEAR), 1.0)
    assert future.is_forecast is False

    fy_period = annual(2024, CalendarBasis.FISCAL_YEAR)
    assert (fy_period.period_start, fy_period.period_end) == (
        date(2023, 7, 1),
        date(2024, 6, 30),
    )
    before_end = _factory(vintage=date(2024, 4, 1)).create(fy_period, 1.0)
    assert before_end.is_forecast is True
    after_end = _factory(vintage=date(2024, 10, 1)).create(fy_period, 1.0)
    assert after_end.is_forecast is False
    assert before_end.period.fiscal_year == 2024


def test_observation_factory_sign_flip() -> None:
    factory = ObservationFactory(
        indicator=IndicatorConfig(
            indicator_code="X",
            label="X",
            domain="growth",
            frequency=Frequency.ANNUAL,
            unit="USD",
            semantic_type=SemanticType.FLOW,
        ),
        mapping=SourceMapping(
            source_id="s",
            source_series_code="c",
            source_unit="USD",
            source_frequency=Frequency.ANNUAL,
            calendar_basis=CalendarBasis.CALENDAR_YEAR,
            transform=Transform(TransformKind.SIGN_FLIP),
            forecast_policy=ForecastPolicy.NONE,
        ),
        snapshot_hash="b" * 64,
        vintage_date=VINTAGE,
        ingestion_run_id=RUN_ID,
    )
    obs = factory.create(annual(2024), 5.0)
    assert obs.value == -5.0


def test_observation_factory_base_year_and_source_column_name() -> None:
    factory = _factory(base_year=2015)
    defaulted = factory.create(
        annual(2024), 395.9, source_column_name="Value"
    )
    assert defaulted.base_year == 2015
    assert defaulted.source_column_name == "Value"
    row = defaulted.as_row()
    assert row["base_year"] == 2015
    assert row["source_column_name"] == "Value"

    # An explicit row base_year overrides the mapping default.
    overridden = factory.create(annual(2024), 1.0, base_year=2021)
    assert overridden.base_year == 2021
    assert overridden.as_row()["base_year"] == 2021
    assert overridden.source_column_name is None

    # Without mapping or row metadata both fields stay null (never guessed).
    plain = _factory().create(annual(2024), 1.0)
    assert plain.base_year is None
    assert plain.source_column_name is None
    assert plain.as_row()["base_year"] is None


# ---------------------------------------------------------------------------
# World Bank WDI adapter
# ---------------------------------------------------------------------------


def test_world_bank_discover_fetch_snapshot_parse_normalize(tmp_path: Path) -> None:
    sources = SourceCatalog.load()
    indicators = IndicatorCatalog.load()
    source = sources.get("world_bank_wdi")
    indicator = indicators.get("GDP_CURRENT_USD")
    mapping = indicator.mapping_for("world_bank_wdi")
    assert mapping is not None

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert request.headers["user-agent"] == "egypt-macro-test/1.0"
        return _json_response(
            [
                {"page": 1, "pages": 1, "per_page": 20000, "total": 3},
                [
                    {
                        "indicator": {"id": "NY.GDP.MKTP.CD", "value": "GDP (current US$)"},
                        "country": {"id": "EGY", "value": "Egypt, Arab Rep."},
                        "date": "2022",
                        "value": 476747000000.0,
                        "obs_status": "",
                    },
                    {
                        "indicator": {"id": "NY.GDP.MKTP.CD", "value": "GDP (current US$)"},
                        "country": {"id": "EGY", "value": "Egypt, Arab Rep."},
                        "date": "2023",
                        "value": None,
                        "obs_status": "",
                    },
                    {
                        "indicator": {"id": "NY.GDP.MKTP.CD", "value": "GDP (current US$)"},
                        "country": {"id": "EGY", "value": "Egypt, Arab Rep."},
                        "date": "2024",
                        "value": 395000000000.0,
                        "obs_status": "E",
                    },
                ],
            ]
        )

    adapter = WorldBankAdapter(
        source,
        http=_http(handler),
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    context = _context()

    resources = adapter.discover([(indicator, mapping)], context)
    assert len(resources) == 1
    resource = resources[0]
    assert resource.resource_id == "wdi:NY.GDP.MKTP.CD"
    assert resource.url == (
        "https://api.worldbank.org/v2/country/EGY/indicator/NY.GDP.MKTP.CD"
    )
    assert resource.params["format"] == "json"
    assert resource.params["per_page"] == 20000
    assert resource.params["date"] == "2020:2025"

    payload = adapter.fetch(resource)
    request = seen[0]
    assert request.url.path.endswith("/country/EGY/indicator/NY.GDP.MKTP.CD")
    assert request.url.params["date"] == "2020:2025"

    snapshot = adapter.snapshot(resource, payload, context)
    assert snapshot.source_url is not None
    assert snapshot.source_url.startswith("https://api.worldbank.org/v2/")
    assert snapshot.path.is_file()
    assert snapshot.series_code == "NY.GDP.MKTP.CD"
    assert snapshot.license_url == source.license_url

    rows = adapter.parse(snapshot)
    assert len(rows) == 3
    observations = adapter.normalize(
        rows, indicator=indicator, mapping=mapping, snapshot=snapshot
    )
    assert len(observations) == 2  # 2023 missing is not emitted by default
    first, second = observations
    assert first.period == annual(2022)
    assert first.period.calendar_basis is CalendarBasis.CALENDAR_YEAR
    assert first.value == pytest.approx(476747000000.0)
    assert first.is_forecast is False
    assert first.indicator_code == "GDP_CURRENT_USD"
    assert first.source_id == "world_bank_wdi"
    assert first.source_unit == "USD"
    assert first.unit == "USD"
    assert second.period == annual(2024)
    assert second.value == pytest.approx(395000000000.0)
    assert second.source_quality == "E"
    assert second.as_row()["snapshot_hash"] == snapshot.sha256

    # Explicit missing-row emission preserves MISSING_SOURCE with value=None.
    emit_mapping = replace(mapping, emit_missing=True)
    with_missing = adapter.normalize(
        rows, indicator=indicator, mapping=emit_mapping, snapshot=snapshot
    )
    assert len(with_missing) == 3
    missing = with_missing[1]
    assert missing.period == annual(2023)
    assert missing.value is None
    assert missing.missingness_code == "MISSING_SOURCE"


def test_world_bank_parse_errors(tmp_path: Path) -> None:
    source = SourceCatalog.load().get("world_bank_wdi")
    adapter = WorldBankAdapter(
        source,
        http=_http(lambda request: httpx.Response(500)),
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    resource = adapter.discover(
        [], _context()
    )
    assert resource == []
    from egypt_macro.adapters.base import Resource

    res = Resource(source_id="world_bank_wdi", resource_id="wdi:X", url="https://x")
    context = _context()

    error_payload = adapter.snapshot(
        res, b'[{"message": [{"id": "120", "value": "Invalid value"}]}]', context
    )
    with pytest.raises(SourceParseError, match="returned an error"):
        adapter.parse(error_payload)

    not_json = adapter.snapshot(res, b"<html>oops</html>", context)
    with pytest.raises(SourceParseError, match="not valid JSON"):
        adapter.parse(not_json)

    unexpected = adapter.snapshot(res, b'{"foo": "bar"}', context)
    with pytest.raises(SourceParseError, match="Unexpected World Bank payload shape"):
        adapter.parse(unexpected)

    missing_data = adapter.snapshot(res, b'[{"page": 1}, null]', context)
    with pytest.raises(SourceParseError, match="no data array"):
        adapter.parse(missing_data)


# ---------------------------------------------------------------------------
# IMF WEO and IFS adapters
# ---------------------------------------------------------------------------


def test_imf_weo_scale_and_forecast_flags(tmp_path: Path) -> None:
    sources = SourceCatalog.load()
    indicators = IndicatorCatalog.load()
    source = sources.get("imf_weo")
    indicator = indicators.get("GDP_CURRENT_USD")
    mapping = indicator.mapping_for("imf_weo")
    assert mapping is not None

    payload = {
        "values": {
            "NGDPD": {
                "EGY": {
                    "2023": 395.9,
                    "2024": 380.0,
                    "2028": 500.0,
                }
            }
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/NGDPD/EGY")
        return _json_response(payload)

    adapter = ImfAdapter(
        source,
        http=_http(handler),
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    context = _context(vintage=date(2025, 4, 1))
    resources = adapter.discover([(indicator, mapping)], context)
    assert len(resources) == 1
    assert resources[0].url == "https://www.imf.org/external/datamapper/api/v1/NGDPD/EGY"
    assert resources[0].resource_id == "weo:NGDPD"

    raw = adapter.fetch(resources[0])
    snapshot = adapter.snapshot(resources[0], raw, context)
    rows = adapter.parse(snapshot)
    assert len(rows) == 3
    observations = adapter.normalize(
        rows, indicator=indicator, mapping=mapping, snapshot=snapshot
    )
    by_year = {obs.period.period_end.year: obs for obs in observations}
    assert by_year[2023].value == pytest.approx(395.9e9)
    assert by_year[2023].is_forecast is False
    assert by_year[2024].is_forecast is False
    assert by_year[2028].is_forecast is True
    assert by_year[2028].value == pytest.approx(500.0e9)


def test_imf_weo_fiscal_year_mapping_and_vintage_difference(tmp_path: Path) -> None:
    sources = SourceCatalog.load()
    indicators = IndicatorCatalog.load()
    source = sources.get("imf_weo")
    indicator = indicators.get("GOV_BALANCE_GDP")
    mapping = indicator.mapping_for("imf_weo")
    assert mapping is not None
    assert mapping.calendar_basis is CalendarBasis.FISCAL_YEAR

    payload = {"values": {"GGXCNL_NGDP": {"EGY": {"2024": -3.8, "2025": -4.0}}}}

    adapter = ImfAdapter(
        source,
        http=_http(lambda request: _json_response(payload)),
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    resource = adapter.discover(
        [(indicator, mapping)], _context(vintage=date(2024, 4, 1))
    )[0]
    raw = adapter.fetch(resource)

    april_context = _context(vintage=date(2024, 4, 1), run_id="run-april")
    april_snapshot = adapter.snapshot(resource, raw, april_context)
    april_obs = adapter.normalize(
        adapter.parse(april_snapshot),
        indicator=indicator,
        mapping=mapping,
        snapshot=april_snapshot,
    )
    assert len(april_obs) == 2
    fy2024 = april_obs[0]
    assert fy2024.period.calendar_basis is CalendarBasis.FISCAL_YEAR
    assert fy2024.period.fiscal_year == 2024
    assert (fy2024.period.period_start, fy2024.period.period_end) == (
        date(2023, 7, 1),
        date(2024, 6, 30),
    )
    assert fy2024.value == pytest.approx(-3.8)
    assert fy2024.is_forecast is True  # FY2024 still running at April 2024
    assert april_obs[1].period.fiscal_year == 2025
    assert april_obs[1].is_forecast is True

    october_context = _context(vintage=date(2024, 10, 1), run_id="run-october")
    october_snapshot = adapter.snapshot(resource, raw, october_context)
    assert october_snapshot.sha256 == april_snapshot.sha256
    october_obs = adapter.normalize(
        adapter.parse(october_snapshot),
        indicator=indicator,
        mapping=mapping,
        snapshot=october_snapshot,
    )
    assert october_obs[0].period == fy2024.period
    assert october_obs[0].is_forecast is False  # FY2024 ended, now realized
    assert october_obs[1].is_forecast is True  # FY2025 still running
    assert october_obs[0].observation_id != april_obs[0].observation_id


def test_imf_ifs_parse_sdmx_shapes(tmp_path: Path) -> None:
    sources = SourceCatalog.load()
    indicators = IndicatorCatalog.load()
    source = sources.get("imf_ifs")
    indicator = indicators.get("EXCHANGE_RATE_EGP_USD")
    mapping = indicator.mapping_for("imf_ifs")
    assert mapping is not None

    payload = {
        "CompactData": {
            "@xmlns": "http://www.SDMX.org/resources/SDMXML/schemas/v2_1/message",
            "DataSet": {
                "Series": {
                    "@FREQ": "A",
                    "@REF_AREA": "EG",
                    "@INDICATOR": "ENDA_XDC_USD_RATE",
                    "Obs": [
                        {"@TIME_PERIOD": "2023", "@OBS_VALUE": "30.95", "@OBS_STATUS": "A"},
                        {"@TIME_PERIOD": "2024", "@OBS_VALUE": "48.5", "@OBS_STATUS": "A"},
                    ],
                }
            },
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/CompactData/IFS/A.EG.ENDA_XDC_USD_RATE")
        assert request.url.params["startPeriod"] == "2015"
        assert request.url.params["endPeriod"] == "2026"
        return _json_response(payload)

    adapter = ImfAdapter(
        source,
        http=_http(handler),
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    context = _context(start_year=2015, end_year=2026)
    resources = adapter.discover([(indicator, mapping)], context)
    assert len(resources) == 1
    resource = resources[0]
    assert resource.resource_id == "ifs:A.EG.ENDA_XDC_USD_RATE"
    assert resource.url == (
        "https://dataservices.imf.org/REST/SDMX_JSON.svc/CompactData/IFS/"
        "A.EG.ENDA_XDC_USD_RATE"
    )
    raw = adapter.fetch(resource)
    snapshot = adapter.snapshot(resource, raw, context)
    rows = adapter.parse(snapshot)
    assert len(rows) == 2
    observations = adapter.normalize(
        rows, indicator=indicator, mapping=mapping, snapshot=snapshot
    )
    assert [obs.period.period_end.year for obs in observations] == [2023, 2024]
    assert observations[0].value == pytest.approx(30.95)
    assert observations[1].value == pytest.approx(48.5)
    assert observations[0].source_quality == "A"
    assert observations[0].is_forecast is False
    assert observations[0].period.calendar_basis is CalendarBasis.CALENDAR_YEAR

    # List-valued Series and dict-valued Obs are both supported.
    list_payload = {
        "CompactData": {
            "DataSet": {
                "Series": [
                    {
                        "@FREQ": "A",
                        "@REF_AREA": "EG",
                        "@INDICATOR": "ENDA_XDC_USD_RATE",
                        "Obs": {"@TIME_PERIOD": "2022", "@OBS_VALUE": "19.16"},
                    }
                ]
            }
        }
    }
    list_adapter = ImfAdapter(
        source,
        http=_http(lambda request: _json_response(list_payload)),
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    s2 = list_adapter.snapshot(resource, list_adapter.fetch(resource), context)
    obs2 = list_adapter.normalize(
        list_adapter.parse(s2), indicator=indicator, mapping=mapping, snapshot=s2
    )
    assert len(obs2) == 1
    assert obs2[0].value == pytest.approx(19.16)
    assert obs2[0].period.period_end.year == 2022

    # Empty DataSet returns no rows rather than failing.
    empty_snapshot = adapter.snapshot(resource, b'{"CompactData": {"DataSet": {}}}', context)
    assert adapter.parse(empty_snapshot) == []

    with pytest.raises(SourceParseError, match="missing 'CompactData'"):
        adapter.parse(adapter.snapshot(resource, b'{"wrong": {}}', context))


def test_imf_weo_datamapper_shape_filters_country_and_series(tmp_path: Path) -> None:
    from egypt_macro.adapters.base import Resource

    sources = SourceCatalog.load()
    indicators = IndicatorCatalog.load()
    source = sources.get("imf_weo")
    indicator = indicators.get("GDP_CURRENT_USD")
    mapping = indicator.mapping_for("imf_weo")
    assert mapping is not None

    # Live DataMapper responses return every country, a trailing empty key
    # mapped to null, and may include sibling series in the same payload.
    payload = {
        "values": {
            "NGDPD": {
                "EGY": {"2023": 395.9, "2024": None, "2028": 500.0},
                "USA": {"2023": 27000.0},
                "": None,
            },
            "": None,
            "PPPGDP": {"EGY": {"2023": 1500.0}},
        },
        "api": {"version": "1.0"},
    }
    adapter = ImfAdapter(
        source,
        http=_http(lambda request: _json_response(payload)),
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    context = _context(vintage=date(2025, 4, 1))
    resource = adapter.discover([(indicator, mapping)], context)[0]
    raw = adapter.fetch(resource)
    snapshot = adapter.snapshot(resource, raw, context)
    rows = adapter.parse(snapshot)
    assert rows == [
        {
            "series_code": "NGDPD",
            "period_label": "2023",
            "raw_value": 395.9,
            "obs_status": None,
        },
        {
            "series_code": "NGDPD",
            "period_label": "2028",
            "raw_value": 500.0,
            "obs_status": None,
        },
    ]
    observations = adapter.normalize(
        rows, indicator=indicator, mapping=mapping, snapshot=snapshot
    )
    assert [obs.value for obs in observations] == pytest.approx([395.9e9, 500.0e9])

    # An unmapped snapshot has no requested series: keep all real series but
    # still restrict to the configured country and drop empty/null entries.
    unmapped = Resource(source_id="imf_weo", resource_id="weo:multi", url="https://x")
    unmapped_snapshot = adapter.snapshot(
        unmapped, json.dumps(payload).encode("utf-8"), context
    )
    unmapped_rows = adapter.parse(unmapped_snapshot)
    assert {(row["series_code"], row["period_label"], row["raw_value"]) for row in unmapped_rows} == {
        ("NGDPD", "2023", 395.9),
        ("NGDPD", "2028", 500.0),
        ("PPPGDP", "2023", 1500.0),
    }

    # Indicator metadata payloads (no ``values``) mean the series is empty.
    metadata_only = adapter.snapshot(
        unmapped,
        b'{"countries": {"EGY": "Egypt"}, "groups": {}, "regions": {}, "api": {}}',
        context,
    )
    assert adapter.parse(metadata_only) == []

    # Malformed ``values`` still fails loudly.
    with pytest.raises(SourceParseError, match="'values' is not an object"):
        adapter.parse(adapter.snapshot(unmapped, b'{"values": []}', context))


def test_imf_weo_parse_errors(tmp_path: Path) -> None:
    source = SourceCatalog.load().get("imf_weo")
    adapter = ImfAdapter(
        source,
        http=_http(lambda request: _json_response({})),
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    from egypt_macro.adapters.base import Resource

    resource = Resource(source_id="imf_weo", resource_id="weo:X", url="https://x")
    context = _context()
    with pytest.raises(SourceParseError, match="Unexpected IMF WEO payload"):
        adapter.parse(adapter.snapshot(resource, b'{"error": "series not found"}', context))
    with pytest.raises(SourceParseError, match="not valid JSON"):
        adapter.parse(adapter.snapshot(resource, b"not-json", context))


# ---------------------------------------------------------------------------
# FRED adapter
# ---------------------------------------------------------------------------


def test_fred_requires_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sources = SourceCatalog.load()
    indicators = IndicatorCatalog.load()
    source = sources.get("fred")
    indicator = indicators.get("GDP_CURRENT_USD")
    mapping = indicator.mapping_for("fred")
    assert mapping is not None
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    adapter = FredAdapter(
        source,
        http=_http(lambda request: httpx.Response(200)),
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    with pytest.raises(ConfigError, match="FRED_API_KEY"):
        adapter.discover([(indicator, mapping)], _context())


def test_fred_fetch_redacts_key_and_parses_missing_dot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = SourceCatalog.load()
    indicators = IndicatorCatalog.load()
    source = sources.get("fred")
    indicator = indicators.get("GDP_CURRENT_USD")
    mapping = indicator.mapping_for("fred")
    assert mapping is not None
    secret = "super-secret-fred-key"
    monkeypatch.setenv("FRED_API_KEY", secret)

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["api_key"] == secret
        assert request.url.params["series_id"] == "MKTGDPEGA646NWDB"
        assert request.url.params["file_type"] == "json"
        assert request.url.params["observation_start"] == "2000-01-01"
        assert request.url.params["observation_end"] == "2025-12-31"
        return _json_response(
            {
                "observations": [
                    {"date": "2022-01-01", "value": "476747000000"},
                    {"date": "2023-01-01", "value": "."},
                    {"date": "2024-01-01", "value": "395000000000"},
                ]
            }
        )

    adapter = FredAdapter(
        source,
        http=_http(handler),
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    context = _context(start_year=2000, end_year=2025)
    resources = adapter.discover([(indicator, mapping)], context)
    assert len(resources) == 1
    resource = resources[0]
    assert "api_key" not in resource.params
    assert resource.resource_id == "fred:MKTGDPEGA646NWDB"

    raw = adapter.fetch(resource)
    snapshot = adapter.snapshot(resource, raw, context)
    assert snapshot.series_code == "MKTGDPEGA646NWDB"
    assert snapshot.source_url is not None
    assert "api_key=***" in snapshot.source_url
    assert secret not in snapshot.source_url
    meta_text = (
        tmp_path / "metadata" / "source_registry" / "snapshots" / "fred"
        / f"{snapshot.sha256}.json"
    ).read_text(encoding="utf-8")
    assert secret not in meta_text

    rows = adapter.parse(snapshot)
    assert [row["period_label"] for row in rows] == ["2022-01-01", "2023-01-01", "2024-01-01"]
    observations = adapter.normalize(
        rows, indicator=indicator, mapping=mapping, snapshot=snapshot
    )
    assert [obs.period.period_end.year for obs in observations] == [2022, 2024]
    assert observations[0].value == pytest.approx(476747000000.0)
    assert observations[0].is_forecast is False

    emit = adapter.normalize(
        rows,
        indicator=indicator,
        mapping=replace(mapping, emit_missing=True),
        snapshot=snapshot,
    )
    assert len(emit) == 3
    assert emit[1].period.period_end.year == 2023
    assert emit[1].value is None
    assert emit[1].missingness_code == "MISSING_SOURCE"

    error_snapshot = adapter.snapshot(
        resource, b'{"error_message": "Bad Request. Series does not exist."}', context
    )
    with pytest.raises(SourceParseError, match="FRED API error"):
        adapter.parse(error_snapshot)


# ---------------------------------------------------------------------------
# File-drop adapter (CSV Arabic + XLSX + fiscal year)
# ---------------------------------------------------------------------------


def _capmas_source(sources: SourceCatalog, **overrides: Any) -> Any:
    source = sources.get("capmas")
    spec = replace(source.files[0], enabled=True, **overrides)
    return replace(source, files=(spec,))


def test_file_drop_csv_with_arabic_aliases_and_digits(tmp_path: Path) -> None:
    sources = SourceCatalog.load()
    indicators = IndicatorCatalog.load()
    source = _capmas_source(sources)
    incoming = tmp_path / "data" / "incoming" / "capmas"
    incoming.mkdir(parents=True)
    (incoming / "cpi_2024.csv").write_text(
        "التاريخ,القيمة\n"
        "٢٠٢٤-٠١,١٢٣٫٤\n"
        "2024-02,NA\n"
        "2024-03,(50)\n",
        encoding="utf-8-sig",
    )

    adapter = FileDropAdapter(
        source,
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    resources = adapter.discover([], _context())
    assert len(resources) == 1
    resource = resources[0]
    assert resource.indicator_code == "CPI_INFLATION"
    assert resource.resource_id == "capmas_cpi_monthly:cpi_2024.csv"
    assert resource.file_spec is not None
    assert resource.mapping is not None
    assert resource.mapping.source_frequency is Frequency.MONTHLY
    assert resource.mapping.calendar_basis is CalendarBasis.CALENDAR_MONTH

    raw = adapter.fetch(resource)
    context = _context()
    snapshot = adapter.snapshot(resource, raw, context)
    assert snapshot.path.suffix == ".csv"
    assert snapshot.source_file == "data/incoming/capmas/cpi_2024.csv"
    assert snapshot.content_type == "text/csv"

    rows = adapter.parse(snapshot)
    assert len(rows) == 3
    assert rows[0]["period_label"] == "٢٠٢٤-٠١"
    assert rows[0]["raw_value"] == "١٢٣٫٤"

    indicator = indicators.get("CPI_INFLATION")
    observations = adapter.normalize(
        rows, indicator=indicator, mapping=resource.mapping, snapshot=snapshot
    )
    assert len(observations) == 2
    january, march = observations
    assert january.period == month(2024, 1)
    assert january.period.freq is Frequency.MONTHLY
    assert january.period.calendar_basis is CalendarBasis.CALENDAR_MONTH
    assert january.value == pytest.approx(123.4)
    assert january.unit == "percent"
    assert january.indicator_code == "CPI_INFLATION"
    assert january.is_forecast is False
    assert march.period == month(2024, 3)
    assert march.value == pytest.approx(-50.0)

    with_missing = adapter.normalize(
        rows,
        indicator=indicator,
        mapping=replace(resource.mapping, emit_missing=True),
        snapshot=snapshot,
    )
    assert len(with_missing) == 3
    assert with_missing[1].period == month(2024, 2)
    assert with_missing[1].value is None
    assert with_missing[1].missingness_code == "MISSING_SOURCE"


def test_file_drop_xlsx_and_header_row(tmp_path: Path) -> None:
    from openpyxl import Workbook

    sources = SourceCatalog.load()
    indicators = IndicatorCatalog.load()
    source = _capmas_source(sources, path_glob="**/*.xlsx", sheet="Data", header_row=1)
    incoming = tmp_path / "data" / "incoming" / "capmas"
    incoming.mkdir(parents=True)
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "Data"
    worksheet.append(["CAPMAS CPI report"])  # preamble row skipped via header_row=1
    worksheet.append(["Date", "Value"])
    worksheet.append(["2024-01", 10.5])
    worksheet.append(["2024-02", "٢٠٫٢٥"])
    workbook.save(incoming / "cpi_report.xlsx")

    adapter = FileDropAdapter(
        source,
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    resources = adapter.discover([], _context())
    assert len(resources) == 1
    raw = adapter.fetch(resources[0])
    snapshot = adapter.snapshot(resources[0], raw, _context())
    assert snapshot.path.suffix == ".xlsx"
    rows = adapter.parse(snapshot)
    assert len(rows) == 2
    observations = adapter.normalize(
        rows,
        indicator=indicators.get("CPI_INFLATION"),
        mapping=resources[0].mapping,
        snapshot=snapshot,
    )
    assert [obs.period for obs in observations] == [month(2024, 1), month(2024, 2)]
    assert observations[0].value == pytest.approx(10.5)
    assert observations[1].value == pytest.approx(20.25)


def test_file_drop_fiscal_year_csv(tmp_path: Path) -> None:
    sources = SourceCatalog.load()
    indicators = IndicatorCatalog.load()
    source = sources.get("ministry_finance")
    spec = replace(source.files[0], enabled=True)
    source = replace(source, files=(spec,))
    incoming = tmp_path / "data" / "incoming" / "ministry_finance"
    incoming.mkdir(parents=True)
    (incoming / "fiscal_balance_fy.csv").write_text(
        "period,value\n2024,-10.5\n", encoding="utf-8"
    )
    adapter = FileDropAdapter(
        source,
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    resources = adapter.discover([], _context())
    assert len(resources) == 1
    resource = resources[0]
    snapshot = adapter.snapshot(resource, adapter.fetch(resource), _context())
    rows = adapter.parse(snapshot)
    indicator = indicators.get("GOV_BALANCE_GDP")
    observations = adapter.normalize(
        rows, indicator=indicator, mapping=resource.mapping, snapshot=snapshot
    )
    assert len(observations) == 1
    obs = observations[0]
    assert obs.period.calendar_basis is CalendarBasis.FISCAL_YEAR
    assert obs.period.fiscal_year == 2024
    assert (obs.period.period_start, obs.period.period_end) == (
        date(2023, 7, 1),
        date(2024, 6, 30),
    )
    assert obs.value == pytest.approx(-10.5)
    assert obs.unit == "percent_gdp"


def test_file_drop_errors_missing_columns_and_unsupported_format(tmp_path: Path) -> None:
    sources = SourceCatalog.load()
    source = _capmas_source(sources)
    incoming = tmp_path / "data" / "incoming" / "capmas"
    incoming.mkdir(parents=True)
    (incoming / "cpi_bad.csv").write_text("foo,bar\n1,2\n", encoding="utf-8")
    adapter = FileDropAdapter(
        source,
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    resources = adapter.discover([], _context())
    assert len(resources) == 1
    snapshot = adapter.snapshot(resources[0], adapter.fetch(resources[0]), _context())
    with pytest.raises(SourceParseError, match="required columns not found"):
        adapter.parse(snapshot)

    # Unsupported extension is discovered (glob matches) but rejected at parse.
    source_pdf = _capmas_source(sources, path_glob="**/*.pdf")
    (incoming / "cpi_report.pdf").write_bytes(b"%PDF-1.4")
    adapter_pdf = FileDropAdapter(
        source_pdf,
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    versions = adapter_pdf.discover([], _context())
    assert len(versions) == 1
    pdf_snapshot = adapter_pdf.snapshot(
        versions[0], adapter_pdf.fetch(versions[0]), _context()
    )
    with pytest.raises(SourceParseError, match="Unsupported file-drop format"):
        adapter_pdf.parse(pdf_snapshot)

    # No incoming directory simply yields no resources.
    empty_source = sources.get("bis")
    empty_adapter = FileDropAdapter(
        empty_source,
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    assert empty_adapter.discover([], _context()) == []


def test_file_drop_multisheet_xlsx_skips_blank_and_keeps_header_offset(
    tmp_path: Path,
) -> None:
    from openpyxl import Workbook

    sources = SourceCatalog.load()
    indicators = IndicatorCatalog.load()
    source = _capmas_source(
        sources,
        path_glob="**/*.xlsx",
        sheets=("Data", "Blank", 2),
        header_row=1,
    )
    incoming = tmp_path / "data" / "incoming" / "capmas"
    incoming.mkdir(parents=True)
    workbook = Workbook()
    data_sheet = workbook.active
    data_sheet.title = "Data"
    data_sheet.append(["CAPMAS CPI report"])  # preamble skipped via header_row=1
    data_sheet.append(["Date", "Value"])
    data_sheet.append(["2024-01", 10.5])
    data_sheet.append(["2024-02", "٢٢٫٥"])
    workbook.create_sheet("Blank")  # selected but empty -> skipped
    extra_sheet = workbook.create_sheet("Extra")  # index 2
    extra_sheet.append(["Second report preamble"])
    extra_sheet.append(["Date", "Value"])
    extra_sheet.append(["2024-03", "٣٠"])
    workbook.save(incoming / "cpi_report.xlsx")

    adapter = FileDropAdapter(
        source,
        paths=Paths(tmp_path),
        snapshot_store=_store(tmp_path),
    )
    resources = adapter.discover([], _context())
    assert len(resources) == 1
    raw = adapter.fetch(resources[0])
    snapshot = adapter.snapshot(resources[0], raw, _context())
    rows = adapter.parse(snapshot)
    # Header-row offset is preserved: parse returns data rows directly.
    assert len(rows) == 3
    assert [row["period_label"] for row in rows] == ["2024-01", "2024-02", "2024-03"]
    assert {row["source_column_name"] for row in rows} == {"Value"}

    observations = adapter.normalize(
        rows,
        indicator=indicators.get("CPI_INFLATION"),
        mapping=resources[0].mapping,
        snapshot=snapshot,
    )
    assert [obs.period for obs in observations] == [
        month(2024, 1),
        month(2024, 2),
        month(2024, 3),
    ]
    assert [obs.value for obs in observations] == [
        pytest.approx(10.5),
        pytest.approx(22.5),
        pytest.approx(30.0),
    ]
    assert {obs.source_column_name for obs in observations} == {"Value"}
    assert {obs.unit for obs in observations} == {"percent"}


def test_file_drop_multisheet_xlsx_errors(tmp_path: Path) -> None:
    from openpyxl import Workbook

    sources = SourceCatalog.load()
    incoming = tmp_path / "data" / "incoming" / "capmas"
    incoming.mkdir(parents=True)

    def _parse_with(**spec_kwargs: Any) -> None:
        source = _capmas_source(sources, **spec_kwargs)
        adapter = FileDropAdapter(
            source, paths=Paths(tmp_path), snapshot_store=_store(tmp_path)
        )
        resources = adapter.discover([], _context())
        assert len(resources) == 1
        snapshot = adapter.snapshot(
            resources[0], adapter.fetch(resources[0]), _context()
        )
        adapter.parse(snapshot)

    # Inconsistent headers across selected sheets.
    inconsistent = Workbook()
    first = inconsistent.active
    first.title = "Data"
    first.append(["Date", "Value"])
    first.append(["2024-01", 1.0])
    second = inconsistent.create_sheet("Other")
    second.append(["Date", "Different"])
    second.append(["2024-02", 2.0])
    inconsistent.save(incoming / "inconsistent.xlsx")
    with pytest.raises(SourceParseError, match="inconsistent headers"):
        _parse_with(
            path_glob="**/*inconsistent*", sheets=("Data", "Other"), header_row=0
        )

    # All selected sheets blank.
    blank = Workbook()
    blank.active.title = "Blank"
    blank.save(incoming / "blank.xlsx")
    with pytest.raises(SourceParseError, match="selected sheets are empty"):
        _parse_with(path_glob="**/*blank.xlsx", sheets=("Blank",), header_row=0)

    # Missing sheet name and out-of-range index.
    valid = Workbook()
    ws = valid.active
    ws.title = "Data"
    ws.append(["Date", "Value"])
    ws.append(["2024-01", 1.0])
    valid.save(incoming / "valid.xlsx")
    with pytest.raises(SourceParseError, match="not found"):
        _parse_with(path_glob="**/*valid.xlsx", sheets=("Missing",), header_row=0)
    with pytest.raises(SourceParseError, match="out of range"):
        _parse_with(path_glob="**/*valid.xlsx", sheets=(7,), header_row=0)
    with pytest.raises(SourceParseError, match="outside a sheet"):
        _parse_with(path_glob="**/*valid.xlsx", sheets=("Data",), header_row=5)


def test_file_drop_retains_original_column_name_and_arabic_conventions(
    tmp_path: Path,
) -> None:
    sources = SourceCatalog.load()
    indicators = IndicatorCatalog.load()
    source = _capmas_source(sources)
    incoming = tmp_path / "data" / "incoming" / "capmas"
    incoming.mkdir(parents=True)
    (incoming / "cpi_arabic.csv").write_text(
        "التاريخ,القيمة\n٢٠٢٤-٠١,\"١٬٢٣٤٫٥\"\n", encoding="utf-8-sig"
    )
    adapter = FileDropAdapter(
        source, paths=Paths(tmp_path), snapshot_store=_store(tmp_path)
    )
    resources = adapter.discover([], _context())
    assert len(resources) == 1
    snapshot = adapter.snapshot(
        resources[0], adapter.fetch(resources[0]), _context()
    )
    rows = adapter.parse(snapshot)
    assert len(rows) == 1
    # The original source header is retained alongside alias normalization.
    assert rows[0]["source_column_name"] == "القيمة"
    assert rows[0]["period_label"] == "٢٠٢٤-٠١"
    assert rows[0]["raw_value"] == "١٬٢٣٤٫٥"

    observations = adapter.normalize(
        rows,
        indicator=indicators.get("CPI_INFLATION"),
        mapping=resources[0].mapping,
        snapshot=snapshot,
    )
    assert len(observations) == 1
    obs = observations[0]
    assert obs.period == month(2024, 1)
    assert obs.value == pytest.approx(1234.5)
    assert obs.source_column_name == "القيمة"
    assert obs.as_row()["source_column_name"] == "القيمة"
    assert obs.base_year is None


def test_file_drop_normalize_forwards_row_base_year(tmp_path: Path) -> None:
    sources = SourceCatalog.load()
    indicators = IndicatorCatalog.load()
    source = _capmas_source(sources)
    incoming = tmp_path / "data" / "incoming" / "capmas"
    incoming.mkdir(parents=True)
    (incoming / "cpi_2024.csv").write_text(
        "period,value\n2024-01,10.0\n", encoding="utf-8"
    )
    adapter = FileDropAdapter(
        source, paths=Paths(tmp_path), snapshot_store=_store(tmp_path)
    )
    resources = adapter.discover([], _context())
    snapshot = adapter.snapshot(
        resources[0], adapter.fetch(resources[0]), _context()
    )
    rows = adapter.parse(snapshot)
    rows[0]["base_year"] = 2015
    observations = adapter.normalize(
        rows,
        indicator=indicators.get("CPI_INFLATION"),
        mapping=resources[0].mapping,
        snapshot=snapshot,
    )
    assert len(observations) == 1
    assert observations[0].base_year == 2015
    assert observations[0].as_row()["base_year"] == 2015


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_adapter_registry() -> None:
    sources = SourceCatalog.load()
    assert isinstance(get_adapter(sources.get("world_bank_wdi")), WorldBankAdapter)
    assert isinstance(get_adapter(sources.get("imf_weo")), ImfAdapter)
    assert isinstance(get_adapter(sources.get("imf_ifs")), ImfAdapter)
    assert isinstance(get_adapter(sources.get("fred")), FredAdapter)
    assert isinstance(get_adapter(sources.get("capmas")), FileDropAdapter)
    assert isinstance(get_adapter(sources.get("mped")), MpedAdapter)

    bad = replace(sources.get("capmas"), adapter="unknown_adapter")
    from egypt_macro.adapters.base import AdapterError

    with pytest.raises(AdapterError, match="Unknown adapter"):
        get_adapter(bad)
