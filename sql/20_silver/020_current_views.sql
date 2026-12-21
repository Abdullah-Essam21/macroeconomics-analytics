-- Source-local is_current resolution (spec A3.2) followed by the source-local
-- current view (spec A3.4), the global preferred current view (spec A3.5),
-- and the all-vintage audit view (spec A3.7).
UPDATE silver.indicator_observations
SET is_current = FALSE;

WITH ranked AS (
    SELECT
        observation_id,
        ROW_NUMBER() OVER (
            PARTITION BY
                indicator_code,
                freq,
                period_start,
                period_end,
                calendar_basis,
                source_id,
                is_forecast
            ORDER BY
                vintage_date DESC,
                snapshot_hash DESC,
                observation_id DESC
        ) AS rn
    FROM silver.indicator_observations
)
UPDATE silver.indicator_observations AS o
SET is_current = TRUE
FROM ranked AS r
WHERE o.observation_id = r.observation_id
  AND r.rn = 1;

CREATE OR REPLACE VIEW silver.v_source_current_observations AS
SELECT
    observation_id,
    indicator_code,
    freq,
    period_start,
    period_end,
    calendar_basis,
    fiscal_year,
    source_id,
    source_series_code,
    source_unit,
    value,
    unit,
    is_forecast,
    vintage_date,
    snapshot_hash,
    ingestion_run_id,
    missingness_code,
    source_quality,
    source_column_name,
    base_year
FROM silver.indicator_observations
WHERE is_current = TRUE;

CREATE OR REPLACE VIEW silver.v_current_observations AS
WITH ranked AS (
    SELECT
        o.*,
        COALESCE(p.priority, 9999) AS source_priority,
        ROW_NUMBER() OVER (
            PARTITION BY
                o.indicator_code,
                o.freq,
                o.period_start,
                o.period_end,
                o.calendar_basis,
                o.is_forecast
            ORDER BY
                COALESCE(p.priority, 9999),
                o.vintage_date DESC,
                o.snapshot_hash DESC,
                o.source_id
        ) AS rn
    FROM silver.v_source_current_observations AS o
    LEFT JOIN silver.source_precedence AS p
      ON p.indicator_code = o.indicator_code
     AND p.source_id = o.source_id
)
SELECT * EXCLUDE (source_priority, rn)
FROM ranked
WHERE rn = 1;

CREATE OR REPLACE VIEW silver.v_all_vintages AS
SELECT
    indicator_code,
    freq,
    period_start,
    period_end,
    calendar_basis,
    fiscal_year,
    source_id,
    source_series_code,
    source_unit,
    value,
    unit,
    is_forecast,
    vintage_date,
    snapshot_hash,
    ingestion_run_id,
    is_current,
    missingness_code,
    source_quality,
    source_column_name,
    base_year
FROM silver.indicator_observations;
