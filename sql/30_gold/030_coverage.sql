-- Coverage, completeness and freshness summary per indicator/frequency/basis
-- (spec §4.2 - §4.4).  Never mixes frequencies or calendar bases.
CREATE SCHEMA IF NOT EXISTS gold;

CREATE TABLE IF NOT EXISTS gold.coverage (
    indicator_code VARCHAR NOT NULL,
    freq VARCHAR NOT NULL,
    calendar_basis VARCHAR NOT NULL,
    first_period_start DATE,
    last_period_end DATE,
    observed_periods BIGINT NOT NULL,
    expected_periods BIGINT,
    coverage_pct DOUBLE,
    max_gap BIGINT,
    actual_observed_periods BIGINT NOT NULL,
    actual_expected_periods BIGINT,
    actual_coverage_pct DOUBLE,
    forecast_observed_periods BIGINT NOT NULL,
    forecast_expected_periods BIGINT,
    forecast_coverage_pct DOUBLE,
    coverage_badge VARCHAR NOT NULL,
    source_ids VARCHAR,
    latest_vintage_date DATE,
    latest_observation_period_end DATE,
    reporting_lag_days BIGINT,
    freshness_badge VARCHAR NOT NULL,
    as_of_date DATE,
    green_max_days INTEGER,
    yellow_max_days INTEGER,
    PRIMARY KEY (indicator_code, freq, calendar_basis)
);

DELETE FROM gold.coverage;

INSERT INTO gold.coverage (
    indicator_code,
    freq,
    calendar_basis,
    first_period_start,
    last_period_end,
    observed_periods,
    expected_periods,
    coverage_pct,
    max_gap,
    actual_observed_periods,
    actual_expected_periods,
    actual_coverage_pct,
    forecast_observed_periods,
    forecast_expected_periods,
    forecast_coverage_pct,
    coverage_badge,
    source_ids,
    latest_vintage_date,
    latest_observation_period_end,
    reporting_lag_days,
    freshness_badge,
    as_of_date,
    green_max_days,
    yellow_max_days
)
WITH base AS (
    SELECT
        *,
        CASE freq
            WHEN 'ANNUAL' THEN 12
            WHEN 'QUARTERLY' THEN 3
            WHEN 'MONTHLY' THEN 1
        END AS step_months
    FROM gold.macro_series
),
grouped AS (
    SELECT
        indicator_code,
        freq,
        calendar_basis,
        MIN(period_start) AS first_period_start,
        MAX(period_end) AS last_period_end,
        COUNT(DISTINCT period_start) AS observed_periods,
        COUNT(DISTINCT CASE WHEN NOT is_forecast THEN period_start END) AS actual_observed_periods,
        COUNT(DISTINCT CASE WHEN is_forecast THEN period_start END) AS forecast_observed_periods,
        MAX(CASE WHEN NOT is_forecast THEN period_end END) AS last_actual_period_end,
        MAX(period_end) AS last_any_period_end,
        string_agg(DISTINCT source_id, ',' ORDER BY source_id) AS source_ids,
        MAX(vintage_date) AS latest_vintage_date,
        MIN(step_months) AS step_months
    FROM base
    GROUP BY indicator_code, freq, calendar_basis
),
span AS (
    SELECT
        *,
        CAST(FLOOR(date_diff('month', first_period_start, last_period_end) / step_months) AS BIGINT)
            + 1 AS expected_periods
    FROM grouped
),
period_points AS (
    SELECT DISTINCT
        indicator_code,
        freq,
        calendar_basis,
        period_start,
        CASE freq
            WHEN 'ANNUAL' THEN 12
            WHEN 'QUARTERLY' THEN 3
            WHEN 'MONTHLY' THEN 1
        END AS step_months
    FROM base
),
indexed AS (
    SELECT
        indicator_code,
        freq,
        calendar_basis,
        CAST(
            FLOOR(
                date_diff(
                    'month',
                    MIN(period_start) OVER (
                        PARTITION BY indicator_code, freq, calendar_basis
                    ),
                    period_start
                ) / step_months
            ) AS BIGINT
        ) AS period_index
    FROM period_points
),
gap_diffs AS (
    SELECT
        indicator_code,
        freq,
        calendar_basis,
        period_index - LAG(period_index) OVER (
            PARTITION BY indicator_code, freq, calendar_basis
            ORDER BY period_index
        ) - 1 AS gap
    FROM indexed
),
gaps AS (
    SELECT
        indicator_code,
        freq,
        calendar_basis,
        COALESCE(MAX(CASE WHEN gap > 0 THEN gap ELSE 0 END), 0) AS max_gap
    FROM gap_diffs
    GROUP BY indicator_code, freq, calendar_basis
),
joined AS (
    SELECT
        s.indicator_code,
        s.freq,
        s.calendar_basis,
        s.first_period_start,
        s.last_period_end,
        s.observed_periods,
        s.expected_periods,
        CASE
            WHEN s.expected_periods IS NULL OR s.expected_periods <= 0 THEN NULL
            ELSE 100.0 * s.observed_periods / s.expected_periods
        END AS coverage_pct,
        COALESCE(g.max_gap, 0) AS max_gap,
        s.actual_observed_periods,
        s.expected_periods AS actual_expected_periods,
        CASE
            WHEN s.expected_periods IS NULL OR s.expected_periods <= 0 THEN NULL
            ELSE 100.0 * s.actual_observed_periods / s.expected_periods
        END AS actual_coverage_pct,
        s.forecast_observed_periods,
        s.expected_periods AS forecast_expected_periods,
        CASE
            WHEN s.expected_periods IS NULL OR s.expected_periods <= 0 THEN NULL
            ELSE 100.0 * s.forecast_observed_periods / s.expected_periods
        END AS forecast_coverage_pct,
        s.source_ids,
        s.latest_vintage_date,
        COALESCE(s.last_actual_period_end, s.last_any_period_end) AS latest_observation_period_end,
        pc.as_of_date,
        ft.green_max_days,
        ft.yellow_max_days
    FROM span AS s
    LEFT JOIN gaps AS g
      ON g.indicator_code = s.indicator_code
     AND g.freq = s.freq
     AND g.calendar_basis = s.calendar_basis
    LEFT JOIN ops.freshness_thresholds AS ft
      ON ft.freq = s.freq
    LEFT JOIN ops.pipeline_context AS pc
      ON pc.context_id = 1
),
lagged AS (
    SELECT
        *,
        CASE
            WHEN latest_observation_period_end IS NULL OR as_of_date IS NULL THEN NULL
            ELSE CAST(
                date_diff('day', latest_observation_period_end, as_of_date) AS BIGINT
            )
        END AS reporting_lag_days
    FROM joined
)
SELECT
    indicator_code,
    freq,
    calendar_basis,
    first_period_start,
    last_period_end,
    observed_periods,
    expected_periods,
    coverage_pct,
    max_gap,
    actual_observed_periods,
    actual_expected_periods,
    actual_coverage_pct,
    forecast_observed_periods,
    forecast_expected_periods,
    forecast_coverage_pct,
    CASE
        WHEN observed_periods IS NULL OR expected_periods IS NULL OR expected_periods <= 0
            THEN 'GRAY'
        WHEN observed_periods = 0 THEN 'GRAY'
        WHEN coverage_pct >= 95.0 AND max_gap <= 1 THEN 'GREEN'
        WHEN coverage_pct >= 80.0 OR max_gap <= 3 THEN 'YELLOW'
        ELSE 'RED'
    END AS coverage_badge,
    source_ids,
    latest_vintage_date,
    latest_observation_period_end,
    reporting_lag_days,
    CASE
        WHEN reporting_lag_days IS NULL
          OR green_max_days IS NULL
          OR yellow_max_days IS NULL THEN 'GRAY'
        WHEN reporting_lag_days <= green_max_days THEN 'GREEN'
        WHEN reporting_lag_days <= yellow_max_days THEN 'YELLOW'
        ELSE 'RED'
    END AS freshness_badge,
    as_of_date,
    green_max_days,
    yellow_max_days
FROM lagged
ORDER BY indicator_code, freq, calendar_basis;
