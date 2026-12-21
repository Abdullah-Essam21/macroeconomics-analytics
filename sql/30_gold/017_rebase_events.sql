-- GDP rebasing / level-break flags (spec §4.6).
-- Two independent sources of breaks are flagged:
--   * VINTAGE_REBASE: the same source period changed base_year across vintages.
--   * PERIOD_BOUNDARY_REBASE / SOURCE_SPLICE_REBASE: base_year changes across
--     adjacent periods (or sources) in the Gold preferred series.
CREATE SCHEMA IF NOT EXISTS gold;

CREATE TABLE IF NOT EXISTS gold.rebase_events (
    indicator_code VARCHAR NOT NULL,
    freq VARCHAR NOT NULL,
    period_start DATE NOT NULL,
    period_end DATE NOT NULL,
    calendar_basis VARCHAR NOT NULL,
    is_forecast BOOLEAN NOT NULL,
    event_type VARCHAR NOT NULL,
    event_code VARCHAR NOT NULL,
    previous_base_year INTEGER,
    new_base_year INTEGER,
    previous_source_id VARCHAR,
    new_source_id VARCHAR,
    previous_vintage_date DATE,
    new_vintage_date DATE
);

DELETE FROM gold.rebase_events;

WITH vintage_ranked AS (
    SELECT
        indicator_code,
        freq,
        period_start,
        period_end,
        calendar_basis,
        is_forecast,
        source_id,
        vintage_date,
        snapshot_hash,
        observation_id,
        base_year,
        LAG(base_year) OVER (
            PARTITION BY
                indicator_code,
                freq,
                period_start,
                period_end,
                calendar_basis,
                source_id,
                is_forecast
            ORDER BY vintage_date, snapshot_hash, observation_id
        ) AS previous_base_year,
        LAG(vintage_date) OVER (
            PARTITION BY
                indicator_code,
                freq,
                period_start,
                period_end,
                calendar_basis,
                source_id,
                is_forecast
            ORDER BY vintage_date, snapshot_hash, observation_id
        ) AS previous_vintage_date
    FROM silver.indicator_observations
),
period_ranked AS (
    SELECT
        indicator_code,
        freq,
        period_start,
        period_end,
        calendar_basis,
        is_forecast,
        source_id,
        vintage_date,
        base_year,
        LAG(base_year) OVER (
            PARTITION BY indicator_code, freq, calendar_basis, is_forecast
            ORDER BY period_start
        ) AS previous_base_year,
        LAG(source_id) OVER (
            PARTITION BY indicator_code, freq, calendar_basis, is_forecast
            ORDER BY period_start
        ) AS previous_source_id,
        LAG(vintage_date) OVER (
            PARTITION BY indicator_code, freq, calendar_basis, is_forecast
            ORDER BY period_start
        ) AS previous_vintage_date
    FROM gold.macro_series
)
INSERT INTO gold.rebase_events (
    indicator_code,
    freq,
    period_start,
    period_end,
    calendar_basis,
    is_forecast,
    event_type,
    event_code,
    previous_base_year,
    new_base_year,
    previous_source_id,
    new_source_id,
    previous_vintage_date,
    new_vintage_date
)
SELECT
    indicator_code,
    freq,
    period_start,
    period_end,
    calendar_basis,
    is_forecast,
    'VINTAGE_REBASE' AS event_type,
    'REBASE_EVENT' AS event_code,
    previous_base_year,
    base_year AS new_base_year,
    source_id AS previous_source_id,
    source_id AS new_source_id,
    previous_vintage_date,
    vintage_date AS new_vintage_date
FROM vintage_ranked
WHERE previous_base_year IS NOT NULL
  AND base_year IS NOT NULL
  AND previous_base_year <> base_year

UNION ALL

SELECT
    indicator_code,
    freq,
    period_start,
    period_end,
    calendar_basis,
    is_forecast,
    CASE
        WHEN source_id IS DISTINCT FROM previous_source_id THEN 'SOURCE_SPLICE_REBASE'
        ELSE 'PERIOD_BOUNDARY_REBASE'
    END AS event_type,
    'REBASE_EVENT' AS event_code,
    previous_base_year,
    base_year AS new_base_year,
    previous_source_id,
    source_id AS new_source_id,
    previous_vintage_date,
    vintage_date AS new_vintage_date
FROM period_ranked
WHERE previous_base_year IS NOT NULL
  AND base_year IS NOT NULL
  AND previous_base_year <> base_year

ORDER BY
    indicator_code,
    freq,
    calendar_basis,
    period_start,
    event_type,
    new_vintage_date;
