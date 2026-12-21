-- Basic coverage summary per indicator/frequency/basis/forecast state.
-- (Phase 4 extends this with badges, gaps, reporting lag and freshness.)
CREATE SCHEMA IF NOT EXISTS gold;

CREATE TABLE IF NOT EXISTS gold.coverage (
    indicator_code VARCHAR NOT NULL,
    freq VARCHAR NOT NULL,
    calendar_basis VARCHAR NOT NULL,
    is_forecast BOOLEAN NOT NULL,
    first_period_start DATE,
    last_period_end DATE,
    observed_periods BIGINT NOT NULL,
    source_ids VARCHAR,
    latest_vintage_date DATE,
    PRIMARY KEY (indicator_code, freq, calendar_basis, is_forecast)
);

DELETE FROM gold.coverage;

INSERT INTO gold.coverage (
    indicator_code,
    freq,
    calendar_basis,
    is_forecast,
    first_period_start,
    last_period_end,
    observed_periods,
    source_ids,
    latest_vintage_date
)
SELECT
    indicator_code,
    freq,
    calendar_basis,
    is_forecast,
    MIN(period_start) AS first_period_start,
    MAX(period_end) AS last_period_end,
    COUNT(*) AS observed_periods,
    string_agg(DISTINCT source_id, ',' ORDER BY source_id) AS source_ids,
    MAX(vintage_date) AS latest_vintage_date
FROM gold.macro_series
GROUP BY indicator_code, freq, calendar_basis, is_forecast;
