-- Revision diffing across vintages per source identity (spec §4.5).
CREATE SCHEMA IF NOT EXISTS gold;

CREATE TABLE IF NOT EXISTS gold.revisions (
    indicator_code VARCHAR NOT NULL,
    freq VARCHAR NOT NULL,
    period_start DATE NOT NULL,
    period_end DATE NOT NULL,
    calendar_basis VARCHAR NOT NULL,
    source_id VARCHAR NOT NULL,
    is_forecast BOOLEAN NOT NULL,
    vintage_date DATE NOT NULL,
    value DOUBLE,
    previous_vintage DATE,
    previous_value DOUBLE,
    absolute_change DOUBLE,
    relative_change DOUBLE,
    revision_class VARCHAR NOT NULL,
    PRIMARY KEY (
        indicator_code,
        freq,
        period_start,
        period_end,
        calendar_basis,
        source_id,
        is_forecast,
        vintage_date
    )
);

DELETE FROM gold.revisions;

WITH per_vintage AS (
    -- Deterministic representative when a source has several same-vintage
    -- snapshots: latest snapshot_hash/observation_id wins for revision diffing
    -- so the (identity, vintage_date) primary key stays unique.
    SELECT
        indicator_code,
        freq,
        period_start,
        period_end,
        calendar_basis,
        source_id,
        is_forecast,
        vintage_date,
        snapshot_hash,
        observation_id,
        value,
        ROW_NUMBER() OVER (
            PARTITION BY
                indicator_code,
                freq,
                period_start,
                period_end,
                calendar_basis,
                source_id,
                is_forecast,
                vintage_date
            ORDER BY snapshot_hash DESC, observation_id DESC
        ) AS rn
    FROM silver.indicator_observations
),
ranked AS (
    SELECT
        indicator_code,
        freq,
        period_start,
        period_end,
        calendar_basis,
        source_id,
        is_forecast,
        vintage_date,
        value,
        LAG(value) OVER (
            PARTITION BY
                indicator_code,
                freq,
                period_start,
                period_end,
                calendar_basis,
                source_id,
                is_forecast
            ORDER BY vintage_date
        ) AS previous_value,
        LAG(vintage_date) OVER (
            PARTITION BY
                indicator_code,
                freq,
                period_start,
                period_end,
                calendar_basis,
                source_id,
                is_forecast
            ORDER BY vintage_date
        ) AS previous_vintage
    FROM per_vintage
    WHERE rn = 1
),
diffed AS (
    SELECT
        *,
        value - previous_value AS absolute_change,
        CASE
            WHEN previous_value IS NULL OR previous_value = 0 OR value IS NULL THEN NULL
            ELSE (value - previous_value) / ABS(previous_value)
        END AS relative_change
    FROM ranked
    WHERE previous_value IS NOT NULL
      AND value IS DISTINCT FROM previous_value
)
INSERT INTO gold.revisions (
    indicator_code,
    freq,
    period_start,
    period_end,
    calendar_basis,
    source_id,
    is_forecast,
    vintage_date,
    value,
    previous_vintage,
    previous_value,
    absolute_change,
    relative_change,
    revision_class
)
SELECT
    d.indicator_code,
    d.freq,
    d.period_start,
    d.period_end,
    d.calendar_basis,
    d.source_id,
    d.is_forecast,
    d.vintage_date,
    d.value,
    d.previous_vintage,
    d.previous_value,
    d.absolute_change,
    d.relative_change,
    CASE
        WHEN d.relative_change IS NULL THEN 'UNCLASSIFIED'
        WHEN ABS(d.relative_change) < t.minor_relative THEN 'NEGLIGIBLE'
        WHEN ABS(d.relative_change) < t.material_relative THEN 'MINOR'
        WHEN ABS(d.relative_change) < t.major_relative THEN 'MATERIAL'
        ELSE 'MAJOR'
    END AS revision_class
FROM diffed AS d
LEFT JOIN ops.revision_thresholds AS t
  ON t.threshold_id = 1
ORDER BY
    d.indicator_code,
    d.freq,
    d.calendar_basis,
    d.period_start,
    d.source_id,
    d.is_forecast,
    d.vintage_date;
