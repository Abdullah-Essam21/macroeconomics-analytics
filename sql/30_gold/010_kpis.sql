-- Gold KPI mart (spec §3.10 - §3.12).  Joins by the full time identity
-- (freq, period_start, period_end, calendar_basis, fiscal_year, is_forecast)
-- and never by period_end alone.
CREATE SCHEMA IF NOT EXISTS gold;

CREATE TABLE IF NOT EXISTS gold.kpi_macro (
    period_start DATE NOT NULL,
    period_end DATE NOT NULL,
    freq VARCHAR NOT NULL,
    calendar_basis VARCHAR NOT NULL,
    fiscal_year INTEGER,
    is_forecast BOOLEAN NOT NULL,

    real_gdp_growth DOUBLE,
    inflation DOUBLE,
    unemployment_rate DOUBLE,
    nominal_interest_rate DOUBLE,
    real_interest_rate DOUBLE,
    exchange_rate_egp_usd DOUBLE,
    exports_usd DOUBLE,
    imports_usd DOUBLE,
    current_account_gdp DOUBLE,
    fdi_usd DOUBLE,
    remittances_usd DOUBLE,
    fiscal_balance_gdp DOUBLE,
    public_debt_gdp DOUBLE,

    -- Derived KPIs from spec §3.12 (same period identity as above).
    gdp_current_usd DOUBLE,
    population DOUBLE,
    gdp_per_capita_usd DOUBLE,
    trade_balance_usd DOUBLE,
    trade_openness_pct DOUBLE,
    fdi_gdp DOUBLE,
    remittances_gdp DOUBLE,
    exact_ex_post_real_rate DOUBLE,

    PRIMARY KEY (
        freq,
        period_end,
        calendar_basis,
        is_forecast
    )
);

DELETE FROM gold.kpi_macro;

WITH x AS (
    SELECT
        freq,
        period_start,
        period_end,
        calendar_basis,
        fiscal_year,
        is_forecast,

        MAX(CASE WHEN indicator_code = 'GDP_REAL_GROWTH'
            THEN value END) AS real_gdp_growth,

        MAX(CASE WHEN indicator_code = 'CPI_INFLATION'
            THEN value END) AS inflation,

        MAX(CASE WHEN indicator_code = 'UNEMPLOYMENT_RATE'
            THEN value END) AS unemployment_rate,

        MAX(CASE WHEN indicator_code = 'NOMINAL_INTEREST_RATE'
            THEN value END) AS nominal_interest_rate,

        MAX(CASE WHEN indicator_code = 'EXCHANGE_RATE_EGP_USD'
            THEN value END) AS exchange_rate_egp_usd,

        MAX(CASE WHEN indicator_code = 'EXPORTS_USD'
            THEN value END) AS exports_usd,

        MAX(CASE WHEN indicator_code = 'IMPORTS_USD'
            THEN value END) AS imports_usd,

        MAX(CASE WHEN indicator_code = 'CURRENT_ACCOUNT_GDP'
            THEN value END) AS current_account_gdp,

        MAX(CASE WHEN indicator_code = 'FDI_NET_INFLOW_USD'
            THEN value END) AS fdi_usd,

        MAX(CASE WHEN indicator_code = 'REMITTANCES_USD'
            THEN value END) AS remittances_usd,

        MAX(CASE WHEN indicator_code = 'GOV_BALANCE_GDP'
            THEN value END) AS fiscal_balance_gdp,

        MAX(CASE WHEN indicator_code = 'PUBLIC_DEBT_GDP'
            THEN value END) AS public_debt_gdp,

        MAX(CASE WHEN indicator_code = 'GDP_CURRENT_USD'
            THEN value END) AS gdp_current_usd,

        MAX(CASE WHEN indicator_code = 'POPULATION'
            THEN value END) AS population
    FROM gold.macro_series
    GROUP BY
        freq,
        period_start,
        period_end,
        calendar_basis,
        fiscal_year,
        is_forecast
),
y AS (
    SELECT
        *,
        CASE
            WHEN nominal_interest_rate IS NULL OR inflation IS NULL THEN NULL
            ELSE nominal_interest_rate - inflation
        END AS real_interest_rate
    FROM x
)
INSERT INTO gold.kpi_macro (
    period_start,
    period_end,
    freq,
    calendar_basis,
    fiscal_year,
    is_forecast,
    real_gdp_growth,
    inflation,
    unemployment_rate,
    nominal_interest_rate,
    real_interest_rate,
    exchange_rate_egp_usd,
    exports_usd,
    imports_usd,
    current_account_gdp,
    fdi_usd,
    remittances_usd,
    fiscal_balance_gdp,
    public_debt_gdp,
    gdp_current_usd,
    population,
    gdp_per_capita_usd,
    trade_balance_usd,
    trade_openness_pct,
    fdi_gdp,
    remittances_gdp,
    exact_ex_post_real_rate
)
SELECT
    period_start,
    period_end,
    freq,
    calendar_basis,
    fiscal_year,
    is_forecast,
    real_gdp_growth,
    inflation,
    unemployment_rate,
    nominal_interest_rate,
    real_interest_rate,
    exchange_rate_egp_usd,
    exports_usd,
    imports_usd,
    current_account_gdp,
    fdi_usd,
    remittances_usd,
    fiscal_balance_gdp,
    public_debt_gdp,
    gdp_current_usd,
    population,
    CASE
        WHEN gdp_current_usd IS NULL OR population IS NULL OR population = 0 THEN NULL
        ELSE gdp_current_usd / population
    END AS gdp_per_capita_usd,
    CASE
        WHEN exports_usd IS NULL OR imports_usd IS NULL THEN NULL
        ELSE exports_usd - imports_usd
    END AS trade_balance_usd,
    CASE
        WHEN exports_usd IS NULL OR imports_usd IS NULL
          OR gdp_current_usd IS NULL OR gdp_current_usd = 0 THEN NULL
        ELSE ((exports_usd + imports_usd) / gdp_current_usd) * 100.0
    END AS trade_openness_pct,
    CASE
        WHEN fdi_usd IS NULL OR gdp_current_usd IS NULL OR gdp_current_usd = 0 THEN NULL
        ELSE (fdi_usd / gdp_current_usd) * 100.0
    END AS fdi_gdp,
    CASE
        WHEN remittances_usd IS NULL OR gdp_current_usd IS NULL OR gdp_current_usd = 0 THEN NULL
        ELSE (remittances_usd / gdp_current_usd) * 100.0
    END AS remittances_gdp,
    CASE
        WHEN nominal_interest_rate IS NULL OR inflation IS NULL
          OR (1.0 + inflation / 100.0) = 0 THEN NULL
        ELSE ((1.0 + nominal_interest_rate / 100.0) / (1.0 + inflation / 100.0) - 1.0) * 100.0
    END AS exact_ex_post_real_rate
FROM y;
