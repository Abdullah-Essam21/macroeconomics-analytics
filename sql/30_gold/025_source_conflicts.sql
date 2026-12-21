-- Source disagreements beyond the configured tolerances (spec §2.2, §3.5).
-- Losing observations are never deleted; conflicts are surfaced for review.
CREATE SCHEMA IF NOT EXISTS gold;

CREATE TABLE IF NOT EXISTS gold.source_conflicts (
    indicator_code VARCHAR NOT NULL,
    freq VARCHAR NOT NULL,
    period_start DATE NOT NULL,
    period_end DATE NOT NULL,
    calendar_basis VARCHAR NOT NULL,
    is_forecast BOOLEAN NOT NULL,
    preferred_source_id VARCHAR NOT NULL,
    preferred_value DOUBLE,
    preferred_vintage_date DATE,
    conflicting_source_id VARCHAR NOT NULL,
    conflicting_value DOUBLE,
    conflicting_vintage_date DATE,
    absolute_difference DOUBLE,
    relative_difference DOUBLE,
    status VARCHAR NOT NULL
);

DELETE FROM gold.source_conflicts;

INSERT INTO gold.source_conflicts (
    indicator_code,
    freq,
    period_start,
    period_end,
    calendar_basis,
    is_forecast,
    preferred_source_id,
    preferred_value,
    preferred_vintage_date,
    conflicting_source_id,
    conflicting_value,
    conflicting_vintage_date,
    absolute_difference,
    relative_difference,
    status
)
WITH comparable AS (
    SELECT
        p.indicator_code,
        p.freq,
        p.period_start,
        p.period_end,
        p.calendar_basis,
        p.is_forecast,
        p.source_id AS preferred_source_id,
        p.value AS preferred_value,
        p.vintage_date AS preferred_vintage_date,
        s.source_id AS conflicting_source_id,
        s.value AS conflicting_value,
        s.vintage_date AS conflicting_vintage_date,
        ABS(s.value - p.value) AS absolute_difference,
        CASE
            WHEN GREATEST(ABS(s.value), ABS(p.value)) > 0
                THEN ABS(s.value - p.value) / GREATEST(ABS(s.value), ABS(p.value))
            ELSE ABS(s.value - p.value)
        END AS relative_difference,
        cp.absolute_tolerance,
        cp.relative_tolerance,
        cp.status
    FROM silver.v_current_observations AS p
    JOIN silver.v_source_current_observations AS s
      ON s.indicator_code = p.indicator_code
     AND s.freq = p.freq
     AND s.period_start = p.period_start
     AND s.period_end = p.period_end
     AND s.calendar_basis = p.calendar_basis
     AND s.is_forecast = p.is_forecast
     AND s.source_id <> p.source_id
    CROSS JOIN ops.conflict_policy AS cp
    WHERE cp.policy_id = 1
      AND p.value IS NOT NULL
      AND s.value IS NOT NULL
)
SELECT
    indicator_code,
    freq,
    period_start,
    period_end,
    calendar_basis,
    is_forecast,
    preferred_source_id,
    preferred_value,
    preferred_vintage_date,
    conflicting_source_id,
    conflicting_value,
    conflicting_vintage_date,
    absolute_difference,
    relative_difference,
    status
FROM comparable
WHERE absolute_difference > absolute_tolerance
  AND relative_difference > relative_tolerance
ORDER BY
    indicator_code,
    freq,
    calendar_basis,
    period_start,
    is_forecast,
    conflicting_source_id;
