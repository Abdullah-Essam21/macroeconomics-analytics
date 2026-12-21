-- Relationship engine (spec §3.13).  Pairwise complete observations only,
-- no interpolation, full time identity preserved (freq, calendar_basis,
-- is_forecast), descriptive only (correlation does not imply causation).
CREATE SCHEMA IF NOT EXISTS gold;

CREATE TABLE IF NOT EXISTS gold.relationship_correlations (
    relationship_name VARCHAR NOT NULL,
    indicator_x VARCHAR NOT NULL,
    indicator_y VARCHAR NOT NULL,
    freq VARCHAR NOT NULL,
    calendar_basis VARCHAR NOT NULL,
    is_forecast BOOLEAN NOT NULL,
    date_range_start DATE NOT NULL,
    date_range_end DATE NOT NULL,
    paired_observation_count BIGINT NOT NULL,
    correlation DOUBLE,
    missingness_treatment VARCHAR NOT NULL,
    source_resolution VARCHAR NOT NULL,
    PRIMARY KEY (relationship_name, freq, calendar_basis, is_forecast)
);

CREATE TABLE IF NOT EXISTS gold.relationship_rolling_correlations (
    relationship_name VARCHAR NOT NULL,
    indicator_x VARCHAR NOT NULL,
    indicator_y VARCHAR NOT NULL,
    freq VARCHAR NOT NULL,
    calendar_basis VARCHAR NOT NULL,
    is_forecast BOOLEAN NOT NULL,
    window_periods INTEGER NOT NULL,
    window_end DATE NOT NULL,
    date_range_start DATE NOT NULL,
    date_range_end DATE NOT NULL,
    paired_observation_count BIGINT NOT NULL,
    rolling_correlation DOUBLE,
    missingness_treatment VARCHAR NOT NULL,
    source_resolution VARCHAR NOT NULL,
    PRIMARY KEY (
        relationship_name,
        freq,
        calendar_basis,
        is_forecast,
        window_periods,
        window_end
    )
);

DELETE FROM gold.relationship_correlations;
DELETE FROM gold.relationship_rolling_correlations;

CREATE OR REPLACE TEMP TABLE _relationship_pairs AS
WITH base AS (
    SELECT
        *,
        CASE
            WHEN exchange_rate_egp_usd IS NOT NULL
             AND LAG(exchange_rate_egp_usd) OVER (
                    PARTITION BY freq, calendar_basis, is_forecast
                    ORDER BY period_end
                 ) > 0
            THEN (
                exchange_rate_egp_usd
                / LAG(exchange_rate_egp_usd) OVER (
                    PARTITION BY freq, calendar_basis, is_forecast
                    ORDER BY period_end
                  )
                - 1.0
            ) * 100.0
        END AS exchange_rate_change_pct
    FROM gold.kpi_macro
),
long_pairs AS (
    SELECT
        'gdp_growth_vs_inflation' AS relationship_name,
        'GDP_REAL_GROWTH' AS indicator_x,
        'CPI_INFLATION' AS indicator_y,
        freq, calendar_basis, fiscal_year, is_forecast,
        period_start, period_end,
        real_gdp_growth AS x,
        inflation AS y
    FROM base

    UNION ALL

    SELECT
        'inflation_vs_real_interest_rate',
        'CPI_INFLATION',
        'REAL_INTEREST_RATE',
        freq, calendar_basis, fiscal_year, is_forecast,
        period_start, period_end,
        inflation,
        real_interest_rate
    FROM base

    UNION ALL

    SELECT
        'exchange_rate_change_vs_inflation',
        'EXCHANGE_RATE_EGP_USD_CHANGE_PCT',
        'CPI_INFLATION',
        freq, calendar_basis, fiscal_year, is_forecast,
        period_start, period_end,
        exchange_rate_change_pct,
        inflation
    FROM base

    UNION ALL

    SELECT
        'fiscal_balance_vs_debt',
        'GOV_BALANCE_GDP',
        'PUBLIC_DEBT_GDP',
        freq, calendar_basis, fiscal_year, is_forecast,
        period_start, period_end,
        fiscal_balance_gdp,
        public_debt_gdp
    FROM base

    UNION ALL

    SELECT
        'exports_vs_gdp_growth',
        'EXPORTS_USD',
        'GDP_REAL_GROWTH',
        freq, calendar_basis, fiscal_year, is_forecast,
        period_start, period_end,
        exports_usd,
        real_gdp_growth
    FROM base

    UNION ALL

    SELECT
        'imports_vs_gdp_growth',
        'IMPORTS_USD',
        'GDP_REAL_GROWTH',
        freq, calendar_basis, fiscal_year, is_forecast,
        period_start, period_end,
        imports_usd,
        real_gdp_growth
    FROM base
)
SELECT *
FROM long_pairs
WHERE x IS NOT NULL AND y IS NOT NULL;

INSERT INTO gold.relationship_correlations (
    relationship_name,
    indicator_x,
    indicator_y,
    freq,
    calendar_basis,
    is_forecast,
    date_range_start,
    date_range_end,
    paired_observation_count,
    correlation,
    missingness_treatment,
    source_resolution
)
SELECT
    relationship_name,
    indicator_x,
    indicator_y,
    freq,
    calendar_basis,
    is_forecast,
    MIN(period_start) AS date_range_start,
    MAX(period_end) AS date_range_end,
    COUNT(*) AS paired_observation_count,
    CASE WHEN COUNT(*) >= 2 THEN corr(x, y) ELSE NULL END AS correlation,
    'PAIRWISE_COMPLETE_NO_INTERPOLATION' AS missingness_treatment,
    'GLOBAL_CURRENT_PRECEDENCE_WITH_DERIVED_KPIS' AS source_resolution
FROM _relationship_pairs
GROUP BY
    relationship_name,
    indicator_x,
    indicator_y,
    freq,
    calendar_basis,
    is_forecast
ORDER BY
    relationship_name,
    freq,
    calendar_basis,
    is_forecast;

INSERT INTO gold.relationship_rolling_correlations (
    relationship_name,
    indicator_x,
    indicator_y,
    freq,
    calendar_basis,
    is_forecast,
    window_periods,
    window_end,
    date_range_start,
    date_range_end,
    paired_observation_count,
    rolling_correlation,
    missingness_treatment,
    source_resolution
)
WITH paired AS (
    SELECT
        *,
        ROW_NUMBER() OVER (
            PARTITION BY relationship_name, freq, calendar_basis, is_forecast
            ORDER BY period_start, period_end
        ) AS rn
    FROM _relationship_pairs
),
windows AS (
    SELECT * FROM (VALUES (3), (5)) AS w(window_periods)
)
SELECT
    p.relationship_name,
    p.indicator_x,
    p.indicator_y,
    p.freq,
    p.calendar_basis,
    p.is_forecast,
    w.window_periods,
    p.period_end AS window_end,
    MIN(q.period_start) AS date_range_start,
    MAX(q.period_end) AS date_range_end,
    COUNT(*) AS paired_observation_count,
    corr(q.x, q.y) AS rolling_correlation,
    'PAIRWISE_COMPLETE_NO_INTERPOLATION' AS missingness_treatment,
    'GLOBAL_CURRENT_PRECEDENCE_WITH_DERIVED_KPIS' AS source_resolution
FROM paired AS p
JOIN windows AS w
  ON w.window_periods <= p.rn
JOIN paired AS q
  ON q.relationship_name = p.relationship_name
 AND q.indicator_x = p.indicator_x
 AND q.indicator_y = p.indicator_y
 AND q.freq = p.freq
 AND q.calendar_basis = p.calendar_basis
 AND q.is_forecast = p.is_forecast
 AND q.rn BETWEEN p.rn - w.window_periods + 1 AND p.rn
GROUP BY
    p.relationship_name,
    p.indicator_x,
    p.indicator_y,
    p.freq,
    p.calendar_basis,
    p.is_forecast,
    w.window_periods,
    p.period_end,
    p.rn
ORDER BY
    p.relationship_name,
    p.freq,
    p.calendar_basis,
    p.is_forecast,
    w.window_periods,
    p.period_end;
