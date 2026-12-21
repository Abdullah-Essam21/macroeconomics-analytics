-- Gold macro series (spec §3.8, §3.9).  Keeps the full time-basis and
-- forecast identity so FY2024, CY2024, Q4 2024 and Dec 2024 can never collide.
CREATE SCHEMA IF NOT EXISTS gold;

CREATE TABLE IF NOT EXISTS gold.macro_series (
    indicator_code VARCHAR NOT NULL,
    freq VARCHAR NOT NULL,
    period_start DATE NOT NULL,
    period_end DATE NOT NULL,
    calendar_basis VARCHAR NOT NULL,
    fiscal_year INTEGER,

    value DOUBLE,
    unit VARCHAR NOT NULL,

    source_id VARCHAR NOT NULL,
    vintage_date DATE NOT NULL,
    is_forecast BOOLEAN NOT NULL,

    PRIMARY KEY (
        indicator_code,
        freq,
        period_end,
        calendar_basis,
        is_forecast
    )
);

DELETE FROM gold.macro_series;

INSERT INTO gold.macro_series (
    indicator_code,
    freq,
    period_start,
    period_end,
    calendar_basis,
    fiscal_year,
    value,
    unit,
    source_id,
    vintage_date,
    is_forecast
)
SELECT
    indicator_code,
    freq,
    period_start,
    period_end,
    calendar_basis,
    fiscal_year,
    value,
    unit,
    source_id,
    vintage_date,
    is_forecast
FROM silver.v_current_observations;
