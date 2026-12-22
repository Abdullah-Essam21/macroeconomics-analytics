from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from egypt_macro.catalog import (
    AnnualConvention,
    CatalogError,
    ConflictPolicy,
    ForecastPolicy,
    IndicatorCatalog,
    SemanticType,
    SourceCatalog,
    Transform,
    TransformKind,
    canonical_unit,
    parse_formula,
    parse_transform,
)
from egypt_macro.config import (
    DerivedSettings,
    RealInterestRateSettings,
    load_app_config,
)
from egypt_macro.periods import CalendarBasis, Frequency

# ---------------------------------------------------------------------------
# Helpers for temporary config fixtures
# ---------------------------------------------------------------------------

BASE_SOURCES = """\
version: 1
sources:
  world_bank_wdi:
    name: World Bank WDI
    tier: 1
    adapter: world_bank
    enabled: true
    country_code: EGY
    base_url: https://api.worldbank.org/v2/
  imf_weo:
    name: IMF WEO
    tier: 1
    adapter: imf
    enabled: true
    dataset: WEO
    country_code: EGY
    base_url: https://www.imf.org/external/datamapper/api/v1
  capmas:
    name: CAPMAS
    tier: 2
    adapter: file_drop
    enabled: true
    files:
      - name: capmas_cpi_monthly
        indicator_code: CPI_INFLATION
        path_glob: "**/*cpi*.csv"
        period_column: period
        value_column: value
        frequency: monthly
        calendar_basis: CALENDAR_MONTH
        unit: percent
        enabled: false
"""

BASE_INDICATORS = """\
indicators:
  - indicator_code: NOMINAL_INTEREST_RATE
    label: Nominal Interest Rate
    domain: financial
    frequency: annual
    unit: percent
    semantic_type: rate
    role_for_real_rate: true
    source_priority:
      - world_bank_wdi
    mappings:
      - source_id: world_bank_wdi
        source_series_code: FR.INR.LEND
        source_unit: percent
        source_frequency: annual
        calendar_basis: CALENDAR_YEAR
        transform: identity
        forecast_policy: none
        annual_convention: average

  - indicator_code: CPI_INFLATION
    label: Consumer Price Inflation
    domain: prices
    frequency: annual
    unit: percent
    semantic_type: rate
    role_for_real_rate: true
    source_priority:
      - world_bank_wdi
    aggregation:
      monthly_to_annual: average
    mappings:
      - source_id: world_bank_wdi
        source_series_code: FP.CPI.TOTL.ZG
        source_unit: percent
        source_frequency: annual
        calendar_basis: CALENDAR_YEAR
        transform: identity
        forecast_policy: none
        annual_convention: source_defined

  - indicator_code: REAL_INTEREST_RATE
    label: Real Interest Rate
    domain: financial
    frequency: annual
    unit: percent
    semantic_type: derived
    formula: NOMINAL_INTEREST_RATE - CPI_INFLATION
    source_priority: []
"""


def _write_sources(tmp_path: Path, text: str = BASE_SOURCES) -> Path:
    path = tmp_path / "sources.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _write_indicators(tmp_path: Path, files: dict[str, str]) -> Path:
    folder = tmp_path / "indicators"
    folder.mkdir()
    for name, text in files.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder


def _single_indicator_file(extra_body: str) -> str:
    return (
        """\
indicator_code: TEST_INDICATOR
label: Test Indicator
domain: growth
frequency: annual
unit: percent
semantic_type: rate
source_priority:
  - world_bank_wdi
"""
        + extra_body
    )


# ---------------------------------------------------------------------------
# Real configuration loads and validates
# ---------------------------------------------------------------------------


def test_real_configs_load_and_validate() -> None:
    sources = SourceCatalog.load()
    indicators = IndicatorCatalog.load()
    app = load_app_config()

    assert set(sources.sources) >= {
        "world_bank_wdi",
        "imf_weo",
        "imf_ifs",
        "fred",
        "cbe",
        "capmas",
        "ministry_finance",
        "bis",
        "un_comtrade",
        "mped",
    }
    assert len(indicators.indicators) == 149
    expected_core = {
        "GDP_REAL_GROWTH",
        "GDP_CURRENT_USD",
        "GDP_PER_CAPITA_USD",
        "POPULATION",
        "CPI_INFLATION",
        "UNEMPLOYMENT_RATE",
        "NOMINAL_INTEREST_RATE",
        "REAL_INTEREST_RATE",
        "EXCHANGE_RATE_EGP_USD",
        "FOREIGN_RESERVES_USD",
        "EXPORTS_USD",
        "IMPORTS_USD",
        "CURRENT_ACCOUNT_GDP",
        "FDI_NET_INFLOW_USD",
        "REMITTANCES_USD",
        "GOV_REVENUE_GDP",
        "GOV_EXPENDITURE_GDP",
        "GOV_BALANCE_GDP",
        "PUBLIC_DEBT_GDP",
        "MONEY_BROAD_GDP",
    }
    assert expected_core <= set(indicators.indicators)
    expected_expansion = {
        # GDP and national accounts
        "GDP_CURRENT_EGP",
        "GDP_REAL_EGP",
        "GDP_REAL_USD",
        "GDP_PER_CAPITA_PPP",
        "GDP_PPP",
        "GDP_PPP_SHARE_WORLD",
        "PPP_CONVERSION_FACTOR",
        "GDP_DEFLATOR",
        "GNI_CURRENT_USD",
        "HOUSEHOLD_CONSUMPTION_GDP",
        "GOVT_CONSUMPTION_GDP",
        "GROSS_CAPITAL_FORMATION_GDP",
        "GROSS_FIXED_CAPITAL_FORMATION_GDP",
        "PRIVATE_FIXED_INVESTMENT_GDP",
        "NET_EXPORTS_GDP",
        "TRADE_GDP",
        "GROSS_SAVINGS_GDP",
        "AGRICULTURE_VA_GDP",
        "INDUSTRY_VA_GDP",
        "MANUFACTURING_VA_GDP",
        "SERVICES_VA_GDP",
        # Prices
        "CPI_INDEX",
        "CPI_END_PERIOD_INFLATION",
        # External sector
        "CURRENT_ACCOUNT_USD",
        "GOODS_EXPORTS_USD",
        "SERVICES_EXPORTS_USD",
        "EXPORTS_GDP",
        "FDI_NET_INFLOW_GDP",
        "REMITTANCES_GDP",
        "TOTAL_RESERVES_USD",
        "FOREIGN_RESERVES_MONTHS_IMPORTS",
        "RESERVES_TO_BROAD_MONEY",
        "EXTERNAL_DEBT_USD",
        # Fiscal
        "GOV_PRIMARY_BALANCE_GDP",
        "GOV_NET_DEBT_GDP",
        "GOV_CYCLICALLY_ADJUSTED_BALANCE_GDP",
        # Financial
        "LENDING_INTEREST_RATE",
        "DEPOSIT_INTEREST_RATE",
        "INTEREST_RATE_SPREAD",
        "REAL_LENDING_INTEREST_RATE",
        "BROAD_MONEY_EGP",
        "DOMESTIC_CREDIT_PRIVATE_GDP",
        "PRIVATE_DEBT_GDP",
        # Labor and society
        "LABOR_FORCE_TOTAL",
        "YOUTH_UNEMPLOYMENT_RATE",
        "FEMALE_LABOR_FORCE_PARTICIPATION",
        "POPULATION_GROWTH",
        "LIFE_EXPECTANCY",
        "FERTILITY_RATE",
        "UNDER_5_MORTALITY_RATE",
        "HEALTH_EXPENDITURE_GDP",
        "INTERNET_USERS",
        "ELECTRICITY_ACCESS",
        "RENEWABLE_ENERGY_SHARE",
    }
    assert expected_expansion <= set(indicators.indicators)

    warnings = indicators.validate(sources, app)
    assert isinstance(warnings, list)
    # FOREIGN_RESERVES_USD intentionally has no active mapping yet.
    assert any("FOREIGN_RESERVES_USD" in warning for warning in warnings)
    assert any("coverage will be GRAY" in warning for warning in warnings)

    # Precedence is indicator-specific and lives on the indicators.
    gdp = indicators.get("GDP_CURRENT_USD")
    assert gdp.source_priority == ("world_bank_wdi", "imf_weo", "fred")
    assert indicators.get("CPI_INFLATION").preferred_source == "capmas"

    rows = indicators.precedence_rows()
    gdp_rows = sorted(
        (row for row in rows if row["indicator_code"] == "GDP_CURRENT_USD"),
        key=lambda row: row["priority"],
    )
    assert [(row["source_id"], row["priority"]) for row in gdp_rows] == [
        ("world_bank_wdi", 1),
        ("imf_weo", 2),
        ("fred", 3),
    ]

    # File-drop specs carry the owning source id and are disabled templates.
    assert {spec.source_id for spec in sources.get("capmas").files} == {"capmas"}
    assert all(not spec.enabled for src in sources.sources.values() for spec in src.files)

    # Fiscal WEO mappings declare FISCAL_YEAR explicitly and never masquerade as CY.
    fiscal = indicators.get("GOV_BALANCE_GDP").mapping_for("imf_weo")
    assert fiscal is not None
    assert fiscal.calendar_basis is CalendarBasis.FISCAL_YEAR
    assert fiscal.year_label.value == "END_YEAR"
    assert indicators.get("GOV_BALANCE_GDP").mapping_for("imf_weo").forecast_policy is (
        ForecastPolicy.WEO_PROJECTION
    )

    # Conflict policy and licensing metadata are present.
    assert sources.conflict_policy.absolute_tolerance == pytest.approx(1e-6)
    assert sources.conflict_policy.relative_tolerance == pytest.approx(0.005)
    assert sources.conflict_policy.status == "REVIEW"
    assert sources.get("world_bank_wdi").attribution_required is True
    assert sources.get("fred").api_key_env == "FRED_API_KEY"


def test_real_catalog_active_mappings_and_formula_units() -> None:
    sources = SourceCatalog.load()
    indicators = IndicatorCatalog.load()
    active = indicators.active_mappings(sources)
    pairs = {(ind.indicator_code, mapping.source_id) for ind, mapping in active}

    assert ("GDP_CURRENT_USD", "world_bank_wdi") in pairs
    assert ("GDP_CURRENT_USD", "imf_weo") in pairs
    assert ("GOV_BALANCE_GDP", "imf_weo") in pairs
    assert ("CPI_INFLATION", "capmas") not in pairs  # template disabled

    gdp_per_capita = indicators.get("GDP_PER_CAPITA_USD")
    assert gdp_per_capita.formula is not None
    assert gdp_per_capita.formula.operation == "divide"
    assert gdp_per_capita.dependencies() == frozenset({"GDP_CURRENT_USD", "POPULATION"})

    real_rate = indicators.get("REAL_INTEREST_RATE")
    assert real_rate.formula is not None
    assert real_rate.formula.operation == "subtract"
    assert real_rate.dependencies() == frozenset(
        {"NOMINAL_INTEREST_RATE", "CPI_INFLATION"}
    )

    weo_gdp = indicators.get("GDP_CURRENT_USD").mapping_for("imf_weo")
    assert weo_gdp is not None
    assert weo_gdp.transform.kind is TransformKind.SCALE
    assert weo_gdp.transform.factor == 1e9
    assert weo_gdp.transform.apply(395.9) == pytest.approx(395.9e9)

    revenue = indicators.get("GOV_REVENUE_GDP").mapping_for("imf_weo")
    expenditure = indicators.get("GOV_EXPENDITURE_GDP").mapping_for("imf_weo")
    primary = indicators.get("GOV_PRIMARY_BALANCE_GDP").mapping_for("imf_weo")
    net_debt = indicators.get("GOV_NET_DEBT_GDP").mapping_for("imf_weo")
    assert revenue is not None and revenue.source_series_code == "GGR_G01_GDP_PT"
    assert expenditure is not None and expenditure.source_series_code == "G_X_G01_GDP_PT"
    assert primary is not None and primary.source_series_code == "GGXONLB_G01_GDP_PT"
    assert net_debt is not None and net_debt.source_series_code == "GGXWDN_G01_GDP_PT"
    for mapping in (revenue, expenditure, primary, net_debt):
        assert mapping.calendar_basis is CalendarBasis.FISCAL_YEAR
        assert mapping.year_label.value == "END_YEAR"
        assert mapping.forecast_policy is ForecastPolicy.WEO_PROJECTION

    # Calendar-year WEO mappings (reserves ratios, private debt) never use
    # the fiscal-year basis.
    for code, series in (
        ("FOREIGN_RESERVES_MONTHS_IMPORTS", "Reserves_M"),
        ("RESERVES_TO_BROAD_MONEY", "Reserves_M2"),
        ("RESERVES_TO_SHORT_TERM_DEBT", "Reserves_STD"),
        ("RESERVES_TO_ARA_METRIC", "Reserves_ARA"),
        ("PRIVATE_DEBT_GDP", "PVD_LS"),
    ):
        mapping = indicators.get(code).mapping_for("imf_weo")
        assert mapping is not None and mapping.source_series_code == series
        assert mapping.calendar_basis is CalendarBasis.CALENDAR_YEAR
        assert mapping.forecast_policy is ForecastPolicy.WEO_PROJECTION

    # Every mapped source participates in its indicator's source_priority so
    # observed pairs always have precedence rows.
    sources = SourceCatalog.load()
    active = indicators.active_mappings(sources)
    for indicator, mapping in active:
        assert mapping.source_id in indicator.source_priority, (
            f"{indicator.indicator_code} -> {mapping.source_id} missing from source_priority"
        )


def test_real_configs_match_temporary_fixture_shape(tmp_path: Path) -> None:
    # The temporary fixture helper produces a valid miniature catalog too.
    sources = SourceCatalog.load(_write_sources(tmp_path))
    indicators = IndicatorCatalog.load(
        _write_indicators(tmp_path, {"base.yaml": BASE_INDICATORS})
    )
    app = load_app_config()
    assert indicators.validate(sources, app) == []
    assert [spec.source_id for spec in sources.get("capmas").files] == ["capmas"]


# ---------------------------------------------------------------------------
# Value objects
# ---------------------------------------------------------------------------


def test_transform_parse_and_apply() -> None:
    assert parse_transform("identity").apply(2.5) == 2.5
    assert parse_transform(None).apply(-3.0) == -3.0
    assert parse_transform("sign_flip").apply(3.0) == -3.0
    assert parse_transform("percent_to_ratio").apply(12.5) == pytest.approx(0.125)
    assert parse_transform("ratio_to_percent").apply(0.125) == pytest.approx(12.5)

    scale = parse_transform({"kind": "scale", "factor": 1_000_000})
    assert scale.kind is TransformKind.SCALE
    assert scale.apply(2.0) == pytest.approx(2_000_000)
    assert scale.apply(None) is None
    assert Transform().apply(None) is None

    with pytest.raises(CatalogError, match="requires an explicit factor"):
        parse_transform("scale")
    with pytest.raises(CatalogError, match="scale factor must be > 0"):
        parse_transform({"kind": "scale", "factor": 0})
    with pytest.raises(CatalogError, match="factor is only valid for scale"):
        parse_transform({"kind": "identity", "factor": 2})
    with pytest.raises(CatalogError, match="unknown keys"):
        parse_transform({"kind": "scale", "factor": 2, "extra": 1})
    with pytest.raises(CatalogError, match="Unknown TransformKind"):
        parse_transform("explode")
    with pytest.raises(CatalogError, match="must be a number"):
        parse_transform({"kind": "scale", "factor": "big"})

    # Parsing is idempotent for already-parsed enums/instances.
    assert parse_transform("sum" if False else "identity").kind is TransformKind.IDENTITY


def test_formula_parse_and_evaluate() -> None:
    divide = parse_formula("GDP_CURRENT_USD / POPULATION")
    assert divide.operation == "divide"
    assert divide.left == "GDP_CURRENT_USD"
    assert divide.right == "POPULATION"
    assert divide.dependencies == frozenset({"GDP_CURRENT_USD", "POPULATION"})
    assert divide.evaluate(400, 2) == 200
    assert divide.evaluate(400, 0) is None
    assert divide.evaluate(None, 2) is None

    subtract = parse_formula("NOMINAL_INTEREST_RATE - CPI_INFLATION")
    assert subtract.operation == "subtract"
    assert subtract.evaluate(18.0, 12.0) == pytest.approx(6.0)
    assert subtract.evaluate(18.0, None) is None
    assert subtract.evaluate(5.0, 10.0) == pytest.approx(-5.0)

    for bad in ("A * B", "A / A", "A + B", "", "lower / UPPER", "A / B / C", 123):
        with pytest.raises(CatalogError):
            parse_formula(bad, context="test")  # type: ignore[arg-type]


def test_conflict_policy_tolerance() -> None:
    policy = ConflictPolicy()
    assert policy.is_conflict(100.0, 100.0) is False
    assert policy.is_conflict(100.0, 100.4) is False  # 0.4% relative < 0.5%
    assert policy.is_conflict(100.0, 101.0) is True  # 1% relative > 0.5%
    assert policy.is_conflict(0.0, 1e-9) is False  # within absolute tolerance
    assert policy.is_conflict(0.0, 1.0) is True


def test_canonical_unit_aliases() -> None:
    assert canonical_unit("percent") == "percent"
    assert canonical_unit("%") == "percent"
    assert canonical_unit("USD per Person") == "USD_per_person"
    assert canonical_unit("egp/usd") == "EGP_per_USD"
    assert canonical_unit("pct_gdp") == "percent_gdp"
    assert canonical_unit("intl_dollar") == "intl_dollar"
    assert canonical_unit("International Dollar") == "intl_dollar"
    assert canonical_unit("kwh_per_person") == "kWh_per_person"
    assert canonical_unit("EGP per Intl Dollar".replace("Intl", "international")) == (
        "EGP_per_intl_dollar"
    )
    assert canonical_unit("months") == "months"
    assert canonical_unit("per_100000") == "per_100000"
    with pytest.raises(CatalogError, match="unknown unit"):
        canonical_unit("barrels")
    with pytest.raises(CatalogError, match="non-empty string"):
        canonical_unit(None)


# ---------------------------------------------------------------------------
# Error cases and validation rules
# ---------------------------------------------------------------------------


def test_duplicate_indicator_code_rejected(tmp_path: Path) -> None:
    folder = _write_indicators(
        tmp_path,
        {
            "a.yaml": (
                "indicator_code: DUP\n"
                "label: A\n"
                "domain: growth\n"
                "frequency: annual\n"
                "unit: percent\n"
                "semantic_type: rate\n"
                "source_priority: [world_bank_wdi]\n"
            ),
            "b.yaml": (
                "indicator_code: DUP\n"
                "label: B\n"
                "domain: growth\n"
                "frequency: annual\n"
                "unit: percent\n"
                "semantic_type: rate\n"
                "source_priority: [world_bank_wdi]\n"
            ),
        },
    )
    with pytest.raises(CatalogError, match="Duplicate indicator_code"):
        IndicatorCatalog.load(folder)


def test_mixed_single_and_list_shapes_rejected(tmp_path: Path) -> None:
    folder = _write_indicators(
        tmp_path,
        {
            "bad.yaml": (
                "indicator_code: X\n"
                "indicators:\n"
                "  - indicator_code: Y\n"
            )
        },
    )
    with pytest.raises(CatalogError, match="either a single indicator root or an 'indicators' list"):
        IndicatorCatalog.load(folder)


def test_unknown_source_and_priority_errors(tmp_path: Path, ) -> None:
    sources_path = _write_sources(tmp_path)
    folder = _write_indicators(
        tmp_path,
        {
            "base.yaml": BASE_INDICATORS,
            "bad.yaml": (
                "indicator_code: BAD\n"
                "label: Bad\n"
                "domain: growth\n"
                "frequency: annual\n"
                "unit: percent\n"
                "semantic_type: rate\n"
                "source_priority: [no_such_source]\n"
            ),
        },
    )
    sources = SourceCatalog.load(sources_path)
    indicators = IndicatorCatalog.load(folder)
    with pytest.raises(CatalogError, match="unknown source"):
        indicators.validate(sources, load_app_config())


def test_mapping_unknown_source_rejected(tmp_path: Path) -> None:
    sources = SourceCatalog.load(_write_sources(tmp_path))
    folder = _write_indicators(
        tmp_path,
        {
            "base.yaml": BASE_INDICATORS,
            "bad.yaml": _single_indicator_file(
                """\
mappings:
  - source_id: ghost_source
    source_series_code: X
    source_unit: percent
    source_frequency: annual
    calendar_basis: CALENDAR_YEAR
"""
            ),
        },
    )
    indicators = IndicatorCatalog.load(folder)
    with pytest.raises(CatalogError, match="unknown source"):
        indicators.validate(sources, load_app_config())


def test_invalid_frequency_basis_pair_rejected(tmp_path: Path) -> None:
    folder = _write_indicators(
        tmp_path,
        {
            "bad.yaml": _single_indicator_file(
                """\
mappings:
  - source_id: world_bank_wdi
    source_series_code: X
    source_unit: percent
    source_frequency: monthly
    calendar_basis: FISCAL_YEAR
"""
            )
        },
    )
    with pytest.raises(CatalogError, match="not valid for source_frequency"):
        IndicatorCatalog.load(folder)


def test_monthly_source_for_annual_indicator_requires_aggregation(tmp_path: Path) -> None:
    file_without_aggregation = _single_indicator_file(
        """\
mappings:
  - source_id: world_bank_wdi
    source_series_code: X
    source_unit: percent
    source_frequency: monthly
    calendar_basis: CALENDAR_MONTH
"""
    )
    folder = _write_indicators(tmp_path, {"bad.yaml": file_without_aggregation})
    with pytest.raises(CatalogError, match="monthly_to_annual"):
        IndicatorCatalog.load(folder)


def test_monthly_source_with_aggregation_allowed(tmp_path: Path) -> None:
    folder = _write_indicators(
        tmp_path,
        {
            "ok.yaml": _single_indicator_file(
                """\
aggregation:
  monthly_to_annual: average
mappings:
  - source_id: world_bank_wdi
    source_series_code: X
    source_unit: percent
    source_frequency: monthly
    calendar_basis: CALENDAR_MONTH
"""
            )
        },
    )
    catalog = IndicatorCatalog.load(folder)
    indicator = catalog.get("TEST_INDICATOR")
    assert indicator.monthly_to_annual() is AnnualConvention.AVERAGE


def test_sum_aggregation_rejected_for_rate(tmp_path: Path) -> None:
    folder = _write_indicators(
        tmp_path,
        {
            "bad.yaml": _single_indicator_file(
                """\
aggregation:
  monthly_to_annual: sum
"""
            )
        },
    )
    with pytest.raises(CatalogError, match="not valid for semantic_type"):
        IndicatorCatalog.load(folder)


def test_forecast_policy_weo_requires_weo_source(tmp_path: Path) -> None:
    folder = _write_indicators(
        tmp_path,
        {
            "bad.yaml": _single_indicator_file(
                """\
mappings:
  - source_id: world_bank_wdi
    source_series_code: X
    source_unit: percent
    source_frequency: annual
    calendar_basis: CALENDAR_YEAR
    forecast_policy: weo_projection
"""
            )
        },
    )
    with pytest.raises(CatalogError, match="only valid for source imf_weo"):
        IndicatorCatalog.load(folder)


def test_start_year_only_for_fiscal(tmp_path: Path) -> None:
    folder = _write_indicators(
        tmp_path,
        {
            "bad.yaml": _single_indicator_file(
                """\
mappings:
  - source_id: world_bank_wdi
    source_series_code: X
    source_unit: percent
    source_frequency: annual
    calendar_basis: CALENDAR_YEAR
    year_label: start_year
"""
            )
        },
    )
    with pytest.raises(CatalogError, match="only valid for fiscal"):
        IndicatorCatalog.load(folder)


def test_derived_indicator_requires_formula_and_forbids_mappings(tmp_path: Path) -> None:
    no_formula = """\
indicator_code: DERIVED_NO_FORMULA
label: Derived
domain: growth
frequency: annual
unit: USD_per_person
semantic_type: derived
source_priority: []
"""
    with_mappings = """\
indicator_code: DERIVED_WITH_MAPPING
label: Derived
domain: growth
frequency: annual
unit: USD_per_person
semantic_type: derived
formula: GDP_CURRENT_USD / POPULATION
source_priority: []
mappings:
  - source_id: world_bank_wdi
    source_series_code: X
    source_unit: USD
    source_frequency: annual
    calendar_basis: CALENDAR_YEAR
"""
    folder = _write_indicators(tmp_path, {"a.yaml": no_formula, "b.yaml": with_mappings})
    with pytest.raises(CatalogError, match="derived indicators require a 'formula'"):
        IndicatorCatalog.load(folder)

    folder2 = tmp_path / "second"
    folder2.mkdir()
    (folder2 / "b.yaml").write_text(with_mappings, encoding="utf-8")
    with pytest.raises(CatalogError, match="must not define source mappings"):
        IndicatorCatalog.load(folder2)


def test_formula_unknown_operand_and_cycle_detection(tmp_path: Path) -> None:
    folder = _write_indicators(
        tmp_path,
        {
            "base.yaml": BASE_INDICATORS,
            "bad.yaml": (
                "indicator_code: BROKEN\n"
                "label: Broken\n"
                "domain: growth\n"
                "frequency: annual\n"
                "unit: percent\n"
                "semantic_type: derived\n"
                "formula: MISSING_IND - CPI_INFLATION\n"
                "source_priority: []\n"
            ),
        },
    )
    sources = SourceCatalog.load(_write_sources(tmp_path))
    indicators = IndicatorCatalog.load(folder)
    with pytest.raises(CatalogError, match="references unknown indicator"):
        indicators.validate(sources, load_app_config())

    cycle_dir = tmp_path / "cycle"
    cycle_dir.mkdir()
    (cycle_dir / "base.yaml").write_text(BASE_INDICATORS, encoding="utf-8")
    (cycle_dir / "cycle.yaml").write_text(
        """\
indicators:
  - indicator_code: CYCLE_A
    label: A
    domain: growth
    frequency: annual
    unit: percent
    semantic_type: derived
    formula: CYCLE_B - CPI_INFLATION
    source_priority: []
  - indicator_code: CYCLE_B
    label: B
    domain: growth
    frequency: annual
    unit: percent
    semantic_type: derived
    formula: CYCLE_A - CPI_INFLATION
    source_priority: []
""",
        encoding="utf-8",
    )
    catalog = IndicatorCatalog.load(cycle_dir)
    with pytest.raises(CatalogError, match="Circular indicator dependency"):
        catalog.validate(sources, load_app_config())


def test_formula_unit_mismatch_rejected(tmp_path: Path) -> None:
    folder = _write_indicators(
        tmp_path,
        {
            "base.yaml": BASE_INDICATORS,
            "bad.yaml": (
                "indicator_code: BAD_DIVIDE\n"
                "label: Bad\n"
                "domain: growth\n"
                "frequency: annual\n"
                "unit: USD_per_person\n"
                "semantic_type: derived\n"
                "formula: CPI_INFLATION / NOMINAL_INTEREST_RATE\n"
                "source_priority: []\n"
            ),
        },
    )
    sources = SourceCatalog.load(_write_sources(tmp_path))
    indicators = IndicatorCatalog.load(folder)
    with pytest.raises(CatalogError, match="requires USD / persons"):
        indicators.validate(sources, load_app_config())


def test_real_rate_wiring_validation(tmp_path: Path) -> None:
    sources = SourceCatalog.load(_write_sources(tmp_path))
    folder = _write_indicators(tmp_path, {"base.yaml": BASE_INDICATORS})
    indicators = IndicatorCatalog.load(folder)
    base_app = load_app_config()

    # Swapped nominal/inflation wiring no longer matches the REAL_INTEREST_RATE formula.
    swapped = replace(
        base_app,
        derived=DerivedSettings(
            real_interest_rate=RealInterestRateSettings(
                nominal_indicator="CPI_INFLATION",
                inflation_indicator="NOMINAL_INTEREST_RATE",
            )
        ),
    )
    with pytest.raises(CatalogError, match=r"does not match app\.yaml real-rate wiring"):
        indicators.validate(sources, swapped)

    # Referencing a missing indicator is a hard error.
    unknown = replace(
        base_app,
        derived=DerivedSettings(
            real_interest_rate=RealInterestRateSettings(
                nominal_indicator="NO_SUCH_NOMINAL",
                inflation_indicator="CPI_INFLATION",
            )
        ),
    )
    with pytest.raises(CatalogError, match="references unknown indicator"):
        indicators.validate(sources, unknown)

    # Both legs must carry role_for_real_rate: true.
    no_role = BASE_INDICATORS.replace("    role_for_real_rate: true\n", "", 1)
    folder2 = tmp_path / "norole"
    folder2.mkdir()
    (folder2 / "base.yaml").write_text(no_role, encoding="utf-8")
    catalog2 = IndicatorCatalog.load(folder2)
    with pytest.raises(CatalogError, match="role_for_real_rate"):
        catalog2.validate(sources, base_app)


def test_file_spec_validation_errors(tmp_path: Path) -> None:
    sources_yaml = BASE_SOURCES.replace(
        "indicator_code: CPI_INFLATION", "indicator_code: UNKNOWN_INDICATOR"
    )
    sources = SourceCatalog.load(_write_sources(tmp_path, sources_yaml))
    folder = _write_indicators(tmp_path, {"base.yaml": BASE_INDICATORS})
    indicators = IndicatorCatalog.load(folder)
    with pytest.raises(CatalogError, match="unknown indicator_code"):
        indicators.validate(sources, load_app_config())

    tmp2 = tmp_path / "unit"
    tmp2.mkdir()
    bad_unit = BASE_SOURCES.replace(
        "        unit: percent\n        enabled: false",
        "        unit: USD\n        enabled: false",
    )
    sources2 = SourceCatalog.load(_write_sources(tmp2, bad_unit))
    folder2 = tmp2 / "ind"
    folder2.mkdir()
    (folder2 / "base.yaml").write_text(BASE_INDICATORS, encoding="utf-8")
    indicators2 = IndicatorCatalog.load(folder2)
    with pytest.raises(CatalogError, match="does not match indicator canonical unit"):
        indicators2.validate(sources2, load_app_config())


def test_source_catalog_validation_errors(tmp_path: Path) -> None:
    bad_source_id = """\
version: 1
sources:
  Bad-Id:
    name: Bad
    tier: 1
    adapter: world_bank
"""
    with pytest.raises(CatalogError, match="lower_snake_case"):
        SourceCatalog.load(_write_sources(tmp_path, bad_source_id))

    bad_adapter = """\
version: 1
sources:
  ok:
    name: Ok
    tier: 1
    adapter: ftp
"""
    with pytest.raises(CatalogError, match="unknown adapter"):
        SourceCatalog.load(_write_sources(tmp_path, bad_adapter))

    bad_tier = """\
version: 1
sources:
  ok:
    name: Ok
    tier: 9
    adapter: world_bank
"""
    with pytest.raises(CatalogError, match="'tier' must be 1, 2 or 3"):
        SourceCatalog.load(_write_sources(tmp_path, bad_tier))

    bad_redistribution = """\
version: 1
sources:
  ok:
    name: Ok
    tier: 1
    adapter: world_bank
    redistribution: FREE
"""
    with pytest.raises(CatalogError, match="Unknown Redistribution"):
        SourceCatalog.load(_write_sources(tmp_path, bad_redistribution))


def test_semantic_type_and_annual_convention_guards(tmp_path: Path) -> None:
    bad_convention = _single_indicator_file(
        """\
mappings:
  - source_id: world_bank_wdi
    source_series_code: X
    source_unit: percent
    source_frequency: annual
    calendar_basis: CALENDAR_YEAR
    annual_convention: sum
"""
    )
    folder = _write_indicators(tmp_path, {"bad.yaml": bad_convention})
    with pytest.raises(CatalogError, match="annual_convention SUM is not valid"):
        IndicatorCatalog.load(folder)

    minimal = SourceCatalog.load(_write_sources(tmp_path))
    assert minimal.get("world_bank_wdi").adapter == "world_bank"
    assert minimal.by_tier(2)[0].source_id == "capmas"
    assert SemanticType.parse("stock") is SemanticType.STOCK
    assert Frequency.parse("annual") is Frequency.ANNUAL


# ---------------------------------------------------------------------------
# Phase 4: base_year and multi-sheet file specs
# ---------------------------------------------------------------------------


def test_real_catalog_gdp_base_year_mapping() -> None:
    indicators = IndicatorCatalog.load()
    wdi = indicators.get("GDP_REAL_GROWTH").mapping_for("world_bank_wdi")
    weo = indicators.get("GDP_REAL_GROWTH").mapping_for("imf_weo")
    assert wdi is not None and weo is not None
    assert wdi.base_year == 2015
    assert weo.base_year is None
    assert indicators.get("GDP_CURRENT_USD").mapping_for("world_bank_wdi").base_year is None


def _sources_with_file_block(tmp_path: Path, name: str, file_lines: list[str]) -> Path:
    folder = tmp_path / name
    folder.mkdir()
    body = "\n".join(
        [
            "version: 1",
            "sources:",
            "  capmas:",
            "    name: CAPMAS",
            "    tier: 2",
            "    adapter: file_drop",
            "    enabled: true",
            "    files:",
            "      - name: test_file",
            "        indicator_code: CPI_INFLATION",
            '        path_glob: "**/*.xlsx"',
            "        period_column: period",
            "        value_column: value",
            "        frequency: annual",
            "        calendar_basis: CALENDAR_YEAR",
            "        unit: percent",
            *[f"        {line}" for line in file_lines],
            "",
        ]
    )
    path = folder / "sources.yaml"
    path.write_text(body, encoding="utf-8")
    return path


def test_file_spec_parses_sheets_and_base_year(tmp_path: Path) -> None:
    path = _sources_with_file_block(
        tmp_path,
        "valid",
        ["sheets: [Data, 1]", "header_row: 2", "base_year: 2015", "enabled: true"],
    )
    sources = SourceCatalog.load(path)
    spec = sources.get("capmas").files[0]
    assert spec.sheets == ("Data", 1)
    assert spec.sheet is None
    assert spec.header_row == 2
    assert spec.base_year == 2015
    assert spec.to_mapping().base_year == 2015
    assert spec.to_mapping().source_series_code == "test_file"


def test_file_spec_sheets_and_base_year_errors(tmp_path: Path) -> None:
    cases: list[tuple[str, list[str], str]] = [
        ("both", ["sheet: Data", "sheets: [Data]", "base_year: 2015"], "not both"),
        ("empty_sheets", ["sheets: []"], "non-empty list"),
        ("bad_sheets_type", ["sheets: Data"], "non-empty list"),
        ("bool_sheet_entry", ["sheets: [true]"], "string names or integer indices"),
        ("blank_sheet_entry", ["sheets: ['   ']"], "must not be blank"),
        ("bad_sheet_single", ["sheet: true"], "'sheet' must be"),
        ("bad_base_year_low", ["base_year: 1800"], "plausible four-digit year"),
        ("bad_base_year_high", ["base_year: 2300"], "plausible four-digit year"),
        ("bad_base_year_str", ["base_year: '2015'"], "plausible four-digit year"),
        ("bad_base_year_bool", ["base_year: true"], "plausible four-digit year"),
    ]
    for name, lines, message in cases:
        path = _sources_with_file_block(tmp_path, name, lines)
        with pytest.raises(CatalogError, match=message):
            SourceCatalog.load(path)


def test_indicator_mapping_parses_base_year(tmp_path: Path) -> None:
    valid_folder = tmp_path / "valid"
    valid_folder.mkdir()
    valid = _single_indicator_file(
        """\
mappings:
  - source_id: world_bank_wdi
    source_series_code: X
    source_unit: percent
    source_frequency: annual
    calendar_basis: CALENDAR_YEAR
    base_year: 2015
"""
    )
    (valid_folder / "valid.yaml").write_text(valid, encoding="utf-8")
    indicators = IndicatorCatalog.load(valid_folder)
    mapping = indicators.get("TEST_INDICATOR").mapping_for("world_bank_wdi")
    assert mapping is not None
    assert mapping.base_year == 2015

    invalid_folder = tmp_path / "invalid"
    invalid_folder.mkdir()
    invalid = _single_indicator_file(
        """\
mappings:
  - source_id: world_bank_wdi
    source_series_code: X
    source_unit: percent
    source_frequency: annual
    calendar_basis: CALENDAR_YEAR
    base_year: 1700
"""
    )
    (invalid_folder / "invalid.yaml").write_text(invalid, encoding="utf-8")
    with pytest.raises(CatalogError, match="plausible four-digit year"):
        IndicatorCatalog.load(invalid_folder)
