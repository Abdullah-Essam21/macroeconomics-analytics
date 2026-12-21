-- Phase 3 validation assertions (spec §3.14, §4.1).  The pipeline blocks
-- publishing whenever any check row has passed = FALSE.
CREATE SCHEMA IF NOT EXISTS ops;

CREATE OR REPLACE TABLE ops.validation_results AS
WITH checks AS (
    SELECT
        'silver_duplicate_observation_id' AS check_name,
        'silver' AS category,
        COALESCE((
            SELECT COUNT(*)
            FROM (
                SELECT observation_id
                FROM silver.indicator_observations
                GROUP BY observation_id
                HAVING COUNT(*) > 1
            ) AS d
        ), 0) AS violations,
        'observation_id must be unique' AS details

    UNION ALL

    SELECT
        'silver_invalid_period_bounds',
        'silver',
        (
            SELECT COUNT(*)
            FROM silver.indicator_observations
            WHERE period_end < period_start
        ),
        'period_end must not precede period_start'

    UNION ALL

    SELECT
        'silver_missing_calendar_basis',
        'silver',
        (
            SELECT COUNT(*)
            FROM silver.indicator_observations
            WHERE calendar_basis IS NULL OR trim(calendar_basis) = ''
        ),
        'calendar_basis is mandatory'

    UNION ALL

    SELECT
        'silver_invalid_frequency_basis',
        'silver',
        (
            SELECT COUNT(*)
            FROM silver.indicator_observations AS o
            WHERE NOT EXISTS (
                SELECT 1
                FROM (
                    VALUES
                        ('MONTHLY', 'CALENDAR_MONTH'),
                        ('QUARTERLY', 'CALENDAR_QUARTER'),
                        ('QUARTERLY', 'FISCAL_QUARTER'),
                        ('ANNUAL', 'CALENDAR_YEAR'),
                        ('ANNUAL', 'FISCAL_YEAR')
                ) AS v(freq, basis)
                WHERE v.freq = o.freq
                  AND v.basis = o.calendar_basis
            )
        ),
        'freq/calendar_basis must be a canonical pair'

    UNION ALL

    SELECT
        'silver_source_local_current_resolution',
        'silver',
        COALESCE((
            SELECT COUNT(*)
            FROM (
                SELECT 1
                FROM silver.indicator_observations
                GROUP BY
                    indicator_code,
                    freq,
                    period_start,
                    period_end,
                    calendar_basis,
                    source_id,
                    is_forecast
                HAVING SUM(CASE WHEN is_current THEN 1 ELSE 0 END) <> 1
            ) AS d
        ), 0),
        'exactly one source-local is_current row per observation identity'

    UNION ALL

    SELECT
        'silver_global_current_duplicates',
        'silver',
        COALESCE((
            SELECT COUNT(*)
            FROM (
                SELECT 1
                FROM silver.v_current_observations
                GROUP BY
                    indicator_code,
                    freq,
                    period_start,
                    period_end,
                    calendar_basis,
                    is_forecast
                HAVING COUNT(*) > 1
            ) AS d
        ), 0),
        'global current view must resolve one row per time identity'

    UNION ALL

    SELECT
        'gold_macro_series_duplicate_pk',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM (
                SELECT 1
                FROM gold.macro_series
                GROUP BY indicator_code, freq, period_end, calendar_basis, is_forecast
                HAVING COUNT(*) > 1
            ) AS d
        ), 0),
        'gold.macro_series primary key must be unique'

    UNION ALL

    SELECT
        'gold_kpi_macro_duplicate_pk',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM (
                SELECT 1
                FROM gold.kpi_macro
                GROUP BY freq, period_end, calendar_basis, is_forecast
                HAVING COUNT(*) > 1
            ) AS d
        ), 0),
        'gold.kpi_macro primary key must be unique'

    UNION ALL

    SELECT
        'gold_fiscal_calendar_separation',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.kpi_macro
            WHERE (calendar_basis LIKE 'FISCAL%' AND fiscal_year IS NULL)
               OR (calendar_basis LIKE 'CALENDAR%' AND fiscal_year IS NOT NULL)
        ), 0),
        'fiscal_year is only populated on fiscal-basis rows'

    UNION ALL

    SELECT
        'gold_real_interest_rate_formula',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.kpi_macro
            WHERE (
                    (nominal_interest_rate IS NULL OR inflation IS NULL)
                    AND real_interest_rate IS NOT NULL
                  )
               OR (
                    nominal_interest_rate IS NOT NULL
                    AND inflation IS NOT NULL
                    AND (
                        real_interest_rate IS NULL
                        OR abs(real_interest_rate - (nominal_interest_rate - inflation)) > 1e-9
                    )
                  )
        ), 0),
        'real_interest_rate must equal nominal_interest_rate - inflation'
)
SELECT
    check_name,
    category,
    violations,
    (violations = 0) AS passed,
    details,
    CURRENT_TIMESTAMP AS checked_at
FROM checks;
