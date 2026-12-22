-- Phase 3 + Phase 4 validation assertions (spec §3.14, §4.1 - §4.9).
-- The pipeline blocks publishing whenever any check row has passed = FALSE.
CREATE SCHEMA IF NOT EXISTS ops;

-- ---------------------------------------------------------------------------
-- Recomputed expectations used by the Phase 4 coverage/rebase/conflict checks.
-- Temp tables are replaced on every run so repeated validation runs on the
-- same connection stay deterministic.
-- ---------------------------------------------------------------------------

CREATE OR REPLACE TEMP TABLE _dq_coverage_expected AS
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
        COALESCE(s.last_actual_period_end, s.last_any_period_end) AS latest_observation_period_end
    FROM span AS s
    LEFT JOIN gaps AS g
      ON g.indicator_code = s.indicator_code
     AND g.freq = s.freq
     AND g.calendar_basis = s.calendar_basis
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
    latest_observation_period_end
FROM joined;

CREATE OR REPLACE TEMP TABLE _dq_expected_rebase AS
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
),
events AS (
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
)
SELECT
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
FROM events;

CREATE OR REPLACE TEMP TABLE _dq_expected_conflicts AS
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
  AND relative_difference > relative_tolerance;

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
        'silver_duplicate_identity',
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
                    is_forecast,
                    vintage_date
                HAVING COUNT(*) > 1
            ) AS d
        ), 0),
        'observation identity + source + vintage must be unique'

    UNION ALL

    SELECT
        'silver_missing_indicator',
        'silver',
        (
            SELECT COUNT(*)
            FROM silver.indicator_observations
            WHERE indicator_code IS NULL OR trim(indicator_code) = ''
        ),
        'indicator_code is mandatory'

    UNION ALL

    SELECT
        'silver_missing_frequency',
        'silver',
        (
            SELECT COUNT(*)
            FROM silver.indicator_observations
            WHERE freq IS NULL OR trim(freq) = ''
        ),
        'freq is mandatory'

    UNION ALL

    SELECT
        'silver_missing_period',
        'silver',
        (
            SELECT COUNT(*)
            FROM silver.indicator_observations
            WHERE period_start IS NULL OR period_end IS NULL
        ),
        'period_start and period_end are mandatory'

    UNION ALL

    SELECT
        'silver_invalid_frequency',
        'silver',
        (
            SELECT COUNT(*)
            FROM silver.indicator_observations
            WHERE freq IS NOT NULL
              AND freq NOT IN ('MONTHLY', 'QUARTERLY', 'ANNUAL')
        ),
        'freq must be MONTHLY, QUARTERLY or ANNUAL'

    UNION ALL

    SELECT
        'silver_invalid_unit',
        'silver',
        (
            SELECT COUNT(*)
            FROM silver.indicator_observations
            WHERE unit IS NULL
               OR trim(unit) = ''
               OR unit NOT IN (
                   'percent',
                   'percent_gdp',
                   'USD',
                   'USD_per_person',
                   'persons',
                   'EGP_per_USD',
                   'EGP',
                   'index',
                   'ratio',
                   'count',
                   'intl_dollar',
                   'intl_dollar_per_person',
                   'EGP_per_intl_dollar',
                   'years',
                   'per_1000',
                   'per_100000',
                   'births_per_woman',
                   'kWh_per_person',
                   'kg_oil_equivalent_per_person',
                   'per_100_people',
                   'months'
               )
        ),
        'unit must be one of the canonical units'

    UNION ALL

    SELECT
        'silver_source_precedence_exists',
        'silver',
        (
            SELECT COUNT(*)
            FROM silver.indicator_observations AS o
            WHERE NOT EXISTS (
                SELECT 1
                FROM silver.source_precedence AS p
                WHERE p.indicator_code = o.indicator_code
                  AND p.source_id = o.source_id
            )
        ),
        'every observed indicator/source pair must have source precedence'

    UNION ALL

    SELECT
        'silver_missing_is_forecast',
        'silver',
        (
            SELECT COUNT(*)
            FROM silver.indicator_observations
            WHERE is_forecast IS NULL
        ),
        'is_forecast must be explicit (TRUE or FALSE)'

    UNION ALL

    SELECT
        'silver_missing_snapshot_hash',
        'silver',
        (
            SELECT COUNT(*)
            FROM silver.indicator_observations
            WHERE snapshot_hash IS NULL OR trim(snapshot_hash) = ''
        ),
        'Silver rows must reference a Bronze snapshot hash'

    UNION ALL

    SELECT
        'bronze_missing_snapshot_hash',
        'bronze',
        COALESCE((
            SELECT COUNT(*)
            FROM bronze.snapshot_registry
            WHERE sha256 IS NULL OR trim(sha256) = ''
        ), 0)
        + COALESCE((
            SELECT COUNT(*)
            FROM bronze.observations_raw AS o
            WHERE NOT EXISTS (
                SELECT 1
                FROM bronze.snapshot_registry AS r
                WHERE r.snapshot_id = o.snapshot_id
                  AND r.sha256 IS NOT NULL
                  AND trim(r.sha256) <> ''
            )
        ), 0),
        'Bronze snapshots must carry SHA-256 hashes and raw rows must reference them'

    UNION ALL

    SELECT
        'silver_fiscal_calendar_identity',
        'silver',
        (
            SELECT COUNT(*)
            FROM silver.indicator_observations
            WHERE (calendar_basis LIKE 'FISCAL%' AND fiscal_year IS NULL)
               OR (
                   calendar_basis IS NOT NULL
                   AND calendar_basis NOT LIKE 'FISCAL%'
                   AND fiscal_year IS NOT NULL
               )
        ),
        'fiscal_year must be populated only for fiscal-basis rows'

    UNION ALL

    SELECT
        'silver_fiscal_calendar_boundaries',
        'silver',
        (
            SELECT COUNT(*)
            FROM silver.indicator_observations AS t
            WHERE (
                    t.freq = 'ANNUAL'
                AND t.calendar_basis = 'FISCAL_YEAR'
                AND t.fiscal_year IS NOT NULL
                AND (
                    t.period_start <> make_date(t.fiscal_year - 1, 7, 1)
                    OR t.period_end <> make_date(t.fiscal_year, 6, 30)
                )
            )
            OR (
                    t.freq = 'QUARTERLY'
                AND t.calendar_basis = 'FISCAL_QUARTER'
                AND t.fiscal_year IS NOT NULL
                AND (
                    EXTRACT(MONTH FROM t.period_end) NOT IN (3, 6, 9, 12)
                    OR t.period_end <> last_day(t.period_end)
                    OR t.period_start <> CAST(
                        date_trunc('month', t.period_end) - INTERVAL 2 MONTH AS DATE
                    )
                    OR t.fiscal_year <> CASE
                        WHEN EXTRACT(MONTH FROM t.period_end) >= 7
                            THEN CAST(EXTRACT(YEAR FROM t.period_end) AS INTEGER) + 1
                        ELSE CAST(EXTRACT(YEAR FROM t.period_end) AS INTEGER)
                    END
                )
            )
        ),
        'fiscal periods must preserve July-June bounds and fiscal_year'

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

    UNION ALL

    SELECT
        'gold_fiscal_calendar_identity',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.macro_series
            WHERE (calendar_basis LIKE 'FISCAL%' AND fiscal_year IS NULL)
               OR (
                   calendar_basis IS NOT NULL
                   AND calendar_basis NOT LIKE 'FISCAL%'
                   AND fiscal_year IS NOT NULL
               )
        ), 0)
        + COALESCE((
            SELECT COUNT(*)
            FROM gold.kpi_macro
            WHERE (calendar_basis LIKE 'FISCAL%' AND fiscal_year IS NULL)
               OR (
                   calendar_basis IS NOT NULL
                   AND calendar_basis NOT LIKE 'FISCAL%'
                   AND fiscal_year IS NOT NULL
               )
        ), 0),
        'Gold preserves fiscal/calendar identity (fiscal_year only on fiscal rows)'

    UNION ALL

    SELECT
        'gold_fiscal_calendar_boundaries',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.macro_series AS t
            WHERE (
                    t.freq = 'ANNUAL'
                AND t.calendar_basis = 'FISCAL_YEAR'
                AND t.fiscal_year IS NOT NULL
                AND (
                    t.period_start <> make_date(t.fiscal_year - 1, 7, 1)
                    OR t.period_end <> make_date(t.fiscal_year, 6, 30)
                )
            )
            OR (
                    t.freq = 'QUARTERLY'
                AND t.calendar_basis = 'FISCAL_QUARTER'
                AND t.fiscal_year IS NOT NULL
                AND (
                    EXTRACT(MONTH FROM t.period_end) NOT IN (3, 6, 9, 12)
                    OR t.period_end <> last_day(t.period_end)
                    OR t.period_start <> CAST(
                        date_trunc('month', t.period_end) - INTERVAL 2 MONTH AS DATE
                    )
                    OR t.fiscal_year <> CASE
                        WHEN EXTRACT(MONTH FROM t.period_end) >= 7
                            THEN CAST(EXTRACT(YEAR FROM t.period_end) AS INTEGER) + 1
                        ELSE CAST(EXTRACT(YEAR FROM t.period_end) AS INTEGER)
                    END
                )
            )
        ), 0)
        + COALESCE((
            SELECT COUNT(*)
            FROM gold.kpi_macro AS t
            WHERE (
                    t.freq = 'ANNUAL'
                AND t.calendar_basis = 'FISCAL_YEAR'
                AND t.fiscal_year IS NOT NULL
                AND (
                    t.period_start <> make_date(t.fiscal_year - 1, 7, 1)
                    OR t.period_end <> make_date(t.fiscal_year, 6, 30)
                )
            )
            OR (
                    t.freq = 'QUARTERLY'
                AND t.calendar_basis = 'FISCAL_QUARTER'
                AND t.fiscal_year IS NOT NULL
                AND (
                    EXTRACT(MONTH FROM t.period_end) NOT IN (3, 6, 9, 12)
                    OR t.period_end <> last_day(t.period_end)
                    OR t.period_start <> CAST(
                        date_trunc('month', t.period_end) - INTERVAL 2 MONTH AS DATE
                    )
                    OR t.fiscal_year <> CASE
                        WHEN EXTRACT(MONTH FROM t.period_end) >= 7
                            THEN CAST(EXTRACT(YEAR FROM t.period_end) AS INTEGER) + 1
                        ELSE CAST(EXTRACT(YEAR FROM t.period_end) AS INTEGER)
                    END
                )
            )
        ), 0),
        'Gold fiscal periods preserve July-June bounds and fiscal_year'

    UNION ALL

    SELECT
        'gold_macro_base_year_preserved',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.macro_series AS m
            WHERE NOT EXISTS (
                SELECT 1
                FROM silver.v_current_observations AS s
                WHERE s.indicator_code = m.indicator_code
                  AND s.freq = m.freq
                  AND s.period_start = m.period_start
                  AND s.period_end = m.period_end
                  AND s.calendar_basis = m.calendar_basis
                  AND s.fiscal_year IS NOT DISTINCT FROM m.fiscal_year
                  AND s.source_id = m.source_id
                  AND s.vintage_date = m.vintage_date
                  AND s.is_forecast = m.is_forecast
                  AND s.value IS NOT DISTINCT FROM m.value
                  AND s.unit = m.unit
                  AND s.base_year IS NOT DISTINCT FROM m.base_year
            )
        ), 0),
        'Gold macro rows must preserve Silver source metadata including base_year'

    UNION ALL

    SELECT
        'gold_kpi_required_inputs',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM (
                SELECT
                    period_start, period_end, freq, calendar_basis, fiscal_year, is_forecast,
                    'GDP_REAL_GROWTH' AS indicator_code, real_gdp_growth AS kpi_value
                FROM gold.kpi_macro
                UNION ALL
                SELECT
                    period_start, period_end, freq, calendar_basis, fiscal_year, is_forecast,
                    'CPI_INFLATION', inflation
                FROM gold.kpi_macro
                UNION ALL
                SELECT
                    period_start, period_end, freq, calendar_basis, fiscal_year, is_forecast,
                    'UNEMPLOYMENT_RATE', unemployment_rate
                FROM gold.kpi_macro
                UNION ALL
                SELECT
                    period_start, period_end, freq, calendar_basis, fiscal_year, is_forecast,
                    'NOMINAL_INTEREST_RATE', nominal_interest_rate
                FROM gold.kpi_macro
                UNION ALL
                SELECT
                    period_start, period_end, freq, calendar_basis, fiscal_year, is_forecast,
                    'EXCHANGE_RATE_EGP_USD', exchange_rate_egp_usd
                FROM gold.kpi_macro
                UNION ALL
                SELECT
                    period_start, period_end, freq, calendar_basis, fiscal_year, is_forecast,
                    'EXPORTS_USD', exports_usd
                FROM gold.kpi_macro
                UNION ALL
                SELECT
                    period_start, period_end, freq, calendar_basis, fiscal_year, is_forecast,
                    'IMPORTS_USD', imports_usd
                FROM gold.kpi_macro
                UNION ALL
                SELECT
                    period_start, period_end, freq, calendar_basis, fiscal_year, is_forecast,
                    'CURRENT_ACCOUNT_GDP', current_account_gdp
                FROM gold.kpi_macro
                UNION ALL
                SELECT
                    period_start, period_end, freq, calendar_basis, fiscal_year, is_forecast,
                    'FDI_NET_INFLOW_USD', fdi_usd
                FROM gold.kpi_macro
                UNION ALL
                SELECT
                    period_start, period_end, freq, calendar_basis, fiscal_year, is_forecast,
                    'REMITTANCES_USD', remittances_usd
                FROM gold.kpi_macro
                UNION ALL
                SELECT
                    period_start, period_end, freq, calendar_basis, fiscal_year, is_forecast,
                    'GOV_BALANCE_GDP', fiscal_balance_gdp
                FROM gold.kpi_macro
                UNION ALL
                SELECT
                    period_start, period_end, freq, calendar_basis, fiscal_year, is_forecast,
                    'PUBLIC_DEBT_GDP', public_debt_gdp
                FROM gold.kpi_macro
                UNION ALL
                SELECT
                    period_start, period_end, freq, calendar_basis, fiscal_year, is_forecast,
                    'GDP_CURRENT_USD', gdp_current_usd
                FROM gold.kpi_macro
                UNION ALL
                SELECT
                    period_start, period_end, freq, calendar_basis, fiscal_year, is_forecast,
                    'POPULATION', population
                FROM gold.kpi_macro
            ) AS k
            LEFT JOIN gold.macro_series AS m
              ON m.indicator_code = k.indicator_code
             AND m.freq = k.freq
             AND m.period_start = k.period_start
             AND m.period_end = k.period_end
             AND m.calendar_basis = k.calendar_basis
             AND m.fiscal_year IS NOT DISTINCT FROM k.fiscal_year
             AND m.is_forecast = k.is_forecast
            WHERE (
                    m.value IS NOT NULL
                    AND (
                        k.kpi_value IS NULL
                        OR ABS(k.kpi_value - m.value) > 1e-9
                    )
                  )
               OR (m.value IS NULL AND k.kpi_value IS NOT NULL)
        ), 0),
        'KPI input fields must match the full-identity Gold macro series'

    UNION ALL

    SELECT
        'gold_kpi_derived_formulas',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM (
                SELECT
                    gdp_per_capita_usd,
                    trade_balance_usd,
                    trade_openness_pct,
                    fdi_gdp,
                    remittances_gdp,
                    exact_ex_post_real_rate,
                    CASE
                        WHEN gdp_current_usd IS NULL OR population IS NULL OR population = 0
                            THEN NULL
                        ELSE gdp_current_usd / population
                    END AS exp_gdp_per_capita_usd,
                    CASE
                        WHEN exports_usd IS NULL OR imports_usd IS NULL THEN NULL
                        ELSE exports_usd - imports_usd
                    END AS exp_trade_balance_usd,
                    CASE
                        WHEN exports_usd IS NULL OR imports_usd IS NULL
                          OR gdp_current_usd IS NULL OR gdp_current_usd = 0 THEN NULL
                        ELSE ((exports_usd + imports_usd) / gdp_current_usd) * 100.0
                    END AS exp_trade_openness_pct,
                    CASE
                        WHEN fdi_usd IS NULL OR gdp_current_usd IS NULL OR gdp_current_usd = 0
                            THEN NULL
                        ELSE (fdi_usd / gdp_current_usd) * 100.0
                    END AS exp_fdi_gdp,
                    CASE
                        WHEN remittances_usd IS NULL OR gdp_current_usd IS NULL
                          OR gdp_current_usd = 0 THEN NULL
                        ELSE (remittances_usd / gdp_current_usd) * 100.0
                    END AS exp_remittances_gdp,
                    CASE
                        WHEN nominal_interest_rate IS NULL OR inflation IS NULL
                          OR (1.0 + inflation / 100.0) = 0 THEN NULL
                        ELSE (
                            (1.0 + nominal_interest_rate / 100.0)
                            / (1.0 + inflation / 100.0) - 1.0
                        ) * 100.0
                    END AS exp_exact_ex_post_real_rate
                FROM gold.kpi_macro
            ) AS k
            WHERE NOT (
                    (k.gdp_per_capita_usd IS NULL AND k.exp_gdp_per_capita_usd IS NULL)
                 OR (
                        k.gdp_per_capita_usd IS NOT NULL
                    AND k.exp_gdp_per_capita_usd IS NOT NULL
                    AND ABS(k.gdp_per_capita_usd - k.exp_gdp_per_capita_usd)
                        <= 1e-9 * GREATEST(1.0, ABS(k.exp_gdp_per_capita_usd))
                 )
            )
            OR NOT (
                    (k.trade_balance_usd IS NULL AND k.exp_trade_balance_usd IS NULL)
                 OR (
                        k.trade_balance_usd IS NOT NULL
                    AND k.exp_trade_balance_usd IS NOT NULL
                    AND ABS(k.trade_balance_usd - k.exp_trade_balance_usd)
                        <= 1e-9 * GREATEST(1.0, ABS(k.exp_trade_balance_usd))
                 )
            )
            OR NOT (
                    (k.trade_openness_pct IS NULL AND k.exp_trade_openness_pct IS NULL)
                 OR (
                        k.trade_openness_pct IS NOT NULL
                    AND k.exp_trade_openness_pct IS NOT NULL
                    AND ABS(k.trade_openness_pct - k.exp_trade_openness_pct)
                        <= 1e-9 * GREATEST(1.0, ABS(k.exp_trade_openness_pct))
                 )
            )
            OR NOT (
                    (k.fdi_gdp IS NULL AND k.exp_fdi_gdp IS NULL)
                 OR (
                        k.fdi_gdp IS NOT NULL
                    AND k.exp_fdi_gdp IS NOT NULL
                    AND ABS(k.fdi_gdp - k.exp_fdi_gdp)
                        <= 1e-9 * GREATEST(1.0, ABS(k.exp_fdi_gdp))
                 )
            )
            OR NOT (
                    (k.remittances_gdp IS NULL AND k.exp_remittances_gdp IS NULL)
                 OR (
                        k.remittances_gdp IS NOT NULL
                    AND k.exp_remittances_gdp IS NOT NULL
                    AND ABS(k.remittances_gdp - k.exp_remittances_gdp)
                        <= 1e-9 * GREATEST(1.0, ABS(k.exp_remittances_gdp))
                 )
            )
            OR NOT (
                    (k.exact_ex_post_real_rate IS NULL AND k.exp_exact_ex_post_real_rate IS NULL)
                 OR (
                        k.exact_ex_post_real_rate IS NOT NULL
                    AND k.exp_exact_ex_post_real_rate IS NOT NULL
                    AND ABS(k.exact_ex_post_real_rate - k.exp_exact_ex_post_real_rate)
                        <= 1e-9 * GREATEST(1.0, ABS(k.exp_exact_ex_post_real_rate))
                 )
            )
        ), 0),
        'Derived KPIs must follow their exact formulas with null-safe inputs'

    UNION ALL

    SELECT
        'gold_revision_diff_consistency',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.revisions AS r
            WHERE r.previous_value IS NULL
               OR r.previous_vintage IS NULL
               OR r.vintage_date IS NULL
               OR r.previous_vintage >= r.vintage_date
               OR r.value IS NOT DISTINCT FROM r.previous_value
               OR NOT (
                    (r.absolute_change IS NULL AND (r.value IS NULL OR r.previous_value IS NULL))
                 OR (
                        r.absolute_change IS NOT NULL
                    AND r.value IS NOT NULL
                    AND r.previous_value IS NOT NULL
                    AND ABS(r.absolute_change - (r.value - r.previous_value))
                        <= 1e-9 * GREATEST(1.0, ABS(r.value - r.previous_value))
                 )
               )
               OR NOT (
                    (
                        r.relative_change IS NULL
                        AND (
                            r.value IS NULL
                            OR r.previous_value IS NULL
                            OR r.previous_value = 0
                        )
                    )
                 OR (
                        r.relative_change IS NOT NULL
                    AND r.value IS NOT NULL
                    AND r.previous_value IS NOT NULL
                    AND r.previous_value <> 0
                    AND ABS(
                            r.relative_change
                            - (r.value - r.previous_value) / ABS(r.previous_value)
                        )
                        <= 1e-9 * GREATEST(
                            1.0,
                            ABS((r.value - r.previous_value) / ABS(r.previous_value))
                        )
                 )
               )
        ), 0),
        'Revision diffs must be arithmetically consistent across increasing vintages'

    UNION ALL

    SELECT
        'gold_revision_classification',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.revisions AS r
            LEFT JOIN ops.revision_thresholds AS t
              ON t.threshold_id = 1
            WHERE r.revision_class IS DISTINCT FROM (
                CASE
                    WHEN r.relative_change IS NULL THEN 'UNCLASSIFIED'
                    WHEN ABS(r.relative_change) < t.minor_relative THEN 'NEGLIGIBLE'
                    WHEN ABS(r.relative_change) < t.material_relative THEN 'MINOR'
                    WHEN ABS(r.relative_change) < t.major_relative THEN 'MATERIAL'
                    ELSE 'MAJOR'
                END
            )
        ), 0),
        'Revision classes must follow configured relative thresholds'

    UNION ALL

    SELECT
        'gold_revisions_duplicate_pk',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM (
                SELECT 1
                FROM gold.revisions
                GROUP BY
                    indicator_code,
                    freq,
                    period_start,
                    period_end,
                    calendar_basis,
                    source_id,
                    is_forecast,
                    vintage_date
                HAVING COUNT(*) > 1
            ) AS d
        ), 0),
        'gold.revisions primary key must be unique'

    UNION ALL

    SELECT
        'gold_rebase_event_validity',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.rebase_events AS e
            WHERE e.event_code IS DISTINCT FROM 'REBASE_EVENT'
               OR e.event_type IS NULL
               OR e.event_type NOT IN (
                   'VINTAGE_REBASE',
                   'PERIOD_BOUNDARY_REBASE',
                   'SOURCE_SPLICE_REBASE'
               )
               OR e.previous_base_year IS NULL
               OR e.new_base_year IS NULL
               OR e.previous_base_year = e.new_base_year
               OR e.new_vintage_date IS NULL
               OR (
                    e.event_type = 'VINTAGE_REBASE'
                    AND (
                        e.previous_source_id IS DISTINCT FROM e.new_source_id
                        OR e.previous_vintage_date IS NULL
                        OR e.previous_vintage_date > e.new_vintage_date
                    )
               )
               OR (
                    e.event_type = 'PERIOD_BOUNDARY_REBASE'
                    AND e.previous_source_id IS DISTINCT FROM e.new_source_id
               )
               OR (
                    e.event_type = 'SOURCE_SPLICE_REBASE'
                    AND (
                        e.previous_source_id IS NULL
                        OR e.new_source_id IS NULL
                        OR e.previous_source_id = e.new_source_id
                    )
               )
        ), 0),
        'Rebase events must flag real base-year breaks with valid event metadata'

    UNION ALL

    SELECT
        'gold_rebase_event_coverage',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM (
                (SELECT * FROM _dq_expected_rebase)
                EXCEPT
                (SELECT * FROM gold.rebase_events)
            ) AS missing
        ), 0)
        + COALESCE((
            SELECT COUNT(*)
            FROM (
                (SELECT * FROM gold.rebase_events)
                EXCEPT
                (SELECT * FROM _dq_expected_rebase)
            ) AS extra
        ), 0),
        'gold.rebase_events must exactly cover detected base-year transitions'

    UNION ALL

    SELECT
        'gold_source_conflict_validity',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.source_conflicts AS c
            CROSS JOIN ops.conflict_policy AS cp
            WHERE cp.policy_id = 1
              AND (
                    c.preferred_source_id = c.conflicting_source_id
                 OR c.preferred_value IS NULL
                 OR c.conflicting_value IS NULL
                 OR c.preferred_vintage_date IS NULL
                 OR c.conflicting_vintage_date IS NULL
                 OR c.status IS DISTINCT FROM cp.status
                 OR c.absolute_difference IS NULL
                 OR c.relative_difference IS NULL
                 OR ABS(
                        c.absolute_difference
                        - ABS(c.conflicting_value - c.preferred_value)
                    ) > 1e-9 * GREATEST(
                        1.0,
                        ABS(c.conflicting_value - c.preferred_value)
                    )
                 OR ABS(
                        c.relative_difference
                        - CASE
                            WHEN GREATEST(ABS(c.conflicting_value), ABS(c.preferred_value)) > 0
                                THEN ABS(c.conflicting_value - c.preferred_value)
                                    / GREATEST(
                                        ABS(c.conflicting_value),
                                        ABS(c.preferred_value)
                                    )
                            ELSE ABS(c.conflicting_value - c.preferred_value)
                          END
                    ) > 1e-9 * GREATEST(
                        1.0,
                        ABS(
                            CASE
                                WHEN GREATEST(ABS(c.conflicting_value), ABS(c.preferred_value)) > 0
                                    THEN ABS(c.conflicting_value - c.preferred_value)
                                        / GREATEST(
                                            ABS(c.conflicting_value),
                                            ABS(c.preferred_value)
                                        )
                                ELSE ABS(c.conflicting_value - c.preferred_value)
                            END
                        )
                    )
                 OR c.absolute_difference <= cp.absolute_tolerance
                 OR c.relative_difference <= cp.relative_tolerance
              )
        ), 0),
        'Source conflicts must exceed configured tolerances with consistent arithmetic'

    UNION ALL

    SELECT
        'gold_source_conflict_coverage',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM (
                (SELECT * FROM _dq_expected_conflicts)
                EXCEPT
                (SELECT * FROM gold.source_conflicts)
            ) AS missing
        ), 0)
        + COALESCE((
            SELECT COUNT(*)
            FROM (
                (SELECT * FROM gold.source_conflicts)
                EXCEPT
                (SELECT * FROM _dq_expected_conflicts)
            ) AS extra
        ), 0),
        'gold.source_conflicts must exactly cover configured tolerance conflicts'

    UNION ALL

    SELECT
        'fx_regime_valid_label',
        'fx',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.fx_regimes
            WHERE label IS NULL
               OR label NOT IN (
                   'MANAGED_FLOAT',
                   'FIXED_OR_PEGGED',
                   'DEVALUATION_PERIOD',
                   'FLOAT',
                   'MULTIPLE_RATE_PERIOD',
                   'UNKNOWN'
               )
        ), 0),
        'FX regime labels must use the documented analytical vocabulary'

    UNION ALL

    SELECT
        'fx_regime_valid_dates',
        'fx',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.fx_regimes
            WHERE regime_id IS NULL
               OR trim(regime_id) = ''
               OR start_date IS NULL
               OR (end_date IS NOT NULL AND end_date < start_date)
        ), 0),
        'FX regimes must have ids, start dates and non-inverted bounds'

    UNION ALL

    SELECT
        'fx_regime_non_overlapping',
        'fx',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.fx_regimes AS a
            JOIN gold.fx_regimes AS b
              ON a.regime_id < b.regime_id
             AND a.start_date <= COALESCE(b.end_date, DATE '9999-12-31')
             AND b.start_date <= COALESCE(a.end_date, DATE '9999-12-31')
        ), 0),
        'FX regime date ranges must not overlap'

    UNION ALL

    SELECT
        'gold_fx_regimes_match_silver',
        'fx',
        COALESCE((
            SELECT COUNT(*)
            FROM (
                (
                    SELECT regime_id, start_date, end_date, label, description
                    FROM gold.fx_regimes
                )
                EXCEPT
                (
                    SELECT regime_id, start_date, end_date, label, description
                    FROM silver.fx_regimes
                )
            ) AS missing
        ), 0)
        + COALESCE((
            SELECT COUNT(*)
            FROM (
                (
                    SELECT regime_id, start_date, end_date, label, description
                    FROM silver.fx_regimes
                )
                EXCEPT
                (
                    SELECT regime_id, start_date, end_date, label, description
                    FROM gold.fx_regimes
                )
            ) AS extra
        ), 0),
        'Gold FX regimes must mirror the Silver annotation table'

    UNION ALL

    SELECT
        'gold_coverage_duplicate_pk',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM (
                SELECT 1
                FROM gold.coverage
                GROUP BY indicator_code, freq, calendar_basis
                HAVING COUNT(*) > 1
            ) AS d
        ), 0),
        'gold.coverage primary key must be unique'

    UNION ALL

    SELECT
        'gold_coverage_row_coverage',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM (
                (
                    SELECT indicator_code, freq, calendar_basis
                    FROM _dq_coverage_expected
                )
                EXCEPT
                (
                    SELECT indicator_code, freq, calendar_basis
                    FROM gold.coverage
                )
            ) AS missing
        ), 0)
        + COALESCE((
            SELECT COUNT(*)
            FROM (
                (
                    SELECT indicator_code, freq, calendar_basis
                    FROM gold.coverage
                )
                EXCEPT
                (
                    SELECT indicator_code, freq, calendar_basis
                    FROM _dq_coverage_expected
                )
            ) AS extra
        ), 0),
        'gold.coverage must have one row per indicator/freq/calendar_basis group'

    UNION ALL

    SELECT
        'gold_coverage_expected_periods',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM _dq_coverage_expected AS e
            JOIN gold.coverage AS c
              ON c.indicator_code = e.indicator_code
             AND c.freq = e.freq
             AND c.calendar_basis = e.calendar_basis
            WHERE c.first_period_start IS DISTINCT FROM e.first_period_start
               OR c.last_period_end IS DISTINCT FROM e.last_period_end
               OR c.observed_periods IS DISTINCT FROM e.observed_periods
               OR c.expected_periods IS DISTINCT FROM e.expected_periods
               OR (c.coverage_pct IS NULL) <> (e.coverage_pct IS NULL)
               OR (
                    e.coverage_pct IS NOT NULL
                    AND ABS(c.coverage_pct - e.coverage_pct)
                        > 1e-9 * GREATEST(1.0, ABS(e.coverage_pct))
               )
        ), 0),
        'Coverage spans and percentages must match the Gold macro series'

    UNION ALL

    SELECT
        'gold_coverage_max_gap',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM _dq_coverage_expected AS e
            JOIN gold.coverage AS c
              ON c.indicator_code = e.indicator_code
             AND c.freq = e.freq
             AND c.calendar_basis = e.calendar_basis
            WHERE c.max_gap IS DISTINCT FROM e.max_gap
        ), 0),
        'Coverage max_gap must match missing expected periods'

    UNION ALL

    SELECT
        'gold_coverage_actual_forecast',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM _dq_coverage_expected AS e
            JOIN gold.coverage AS c
              ON c.indicator_code = e.indicator_code
             AND c.freq = e.freq
             AND c.calendar_basis = e.calendar_basis
            WHERE c.actual_observed_periods IS DISTINCT FROM e.actual_observed_periods
               OR c.actual_expected_periods IS DISTINCT FROM e.actual_expected_periods
               OR (c.actual_coverage_pct IS NULL) <> (e.actual_coverage_pct IS NULL)
               OR (
                    e.actual_coverage_pct IS NOT NULL
                    AND ABS(c.actual_coverage_pct - e.actual_coverage_pct)
                        > 1e-9 * GREATEST(1.0, ABS(e.actual_coverage_pct))
               )
               OR c.forecast_observed_periods IS DISTINCT FROM e.forecast_observed_periods
               OR c.forecast_expected_periods IS DISTINCT FROM e.forecast_expected_periods
               OR (c.forecast_coverage_pct IS NULL) <> (e.forecast_coverage_pct IS NULL)
               OR (
                    e.forecast_coverage_pct IS NOT NULL
                    AND ABS(c.forecast_coverage_pct - e.forecast_coverage_pct)
                        > 1e-9 * GREATEST(1.0, ABS(e.forecast_coverage_pct))
               )
        ), 0),
        'Actual and forecast coverage must be summarised independently'

    UNION ALL

    SELECT
        'gold_coverage_coverage_badge',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM _dq_coverage_expected AS e
            JOIN gold.coverage AS c
              ON c.indicator_code = e.indicator_code
             AND c.freq = e.freq
             AND c.calendar_basis = e.calendar_basis
            WHERE c.coverage_badge IS DISTINCT FROM e.coverage_badge
        ), 0),
        'Coverage badges must follow GREEN/YELLOW/RED/GRAY thresholds'

    UNION ALL

    SELECT
        'gold_coverage_provenance',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM _dq_coverage_expected AS e
            JOIN gold.coverage AS c
              ON c.indicator_code = e.indicator_code
             AND c.freq = e.freq
             AND c.calendar_basis = e.calendar_basis
            WHERE c.source_ids IS DISTINCT FROM e.source_ids
               OR c.latest_vintage_date IS DISTINCT FROM e.latest_vintage_date
               OR c.latest_observation_period_end IS DISTINCT FROM e.latest_observation_period_end
        ), 0),
        'Coverage rows must preserve source ids, latest vintage and latest period end'

    UNION ALL

    SELECT
        'gold_coverage_reporting_lag',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.coverage AS c
            WHERE c.as_of_date IS NULL
               OR (
                    c.latest_observation_period_end IS NULL
                    AND c.reporting_lag_days IS NOT NULL
                  )
               OR (
                    c.latest_observation_period_end IS NOT NULL
                    AND (
                        c.reporting_lag_days IS NULL
                        OR c.reporting_lag_days <> CAST(
                            date_diff(
                                'day',
                                c.latest_observation_period_end,
                                c.as_of_date
                            ) AS BIGINT
                        )
                    )
                  )
        ), 0),
        'Reporting lag must equal as_of_date minus latest observation period end'

    UNION ALL

    SELECT
        'gold_coverage_freshness_badge',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.coverage AS c
            WHERE c.freshness_badge IS DISTINCT FROM (
                CASE
                    WHEN c.reporting_lag_days IS NULL
                      OR c.green_max_days IS NULL
                      OR c.yellow_max_days IS NULL THEN 'GRAY'
                    WHEN c.reporting_lag_days <= c.green_max_days THEN 'GREEN'
                    WHEN c.reporting_lag_days <= c.yellow_max_days THEN 'YELLOW'
                    ELSE 'RED'
                END
            )
        ), 0),
        'Freshness badges must follow configured green/yellow lag thresholds'

    UNION ALL

    SELECT
        'gold_coverage_freshness_thresholds',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.coverage AS c
            LEFT JOIN ops.freshness_thresholds AS ft
              ON ft.freq = c.freq
            WHERE c.green_max_days IS NULL
               OR c.yellow_max_days IS NULL
               OR c.green_max_days > c.yellow_max_days
               OR ft.freq IS NULL
               OR c.green_max_days IS DISTINCT FROM ft.green_max_days
               OR c.yellow_max_days IS DISTINCT FROM ft.yellow_max_days
        ), 0),
        'Coverage freshness thresholds must match configured ops thresholds and be ordered'

    UNION ALL

    SELECT
        'gold_mped_duplicate_pk',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM (
                SELECT 1
                FROM gold.mped_series
                GROUP BY
                    series_code,
                    freq,
                    calendar_basis,
                    period_start,
                    period_end,
                    is_forecast
                HAVING COUNT(*) > 1
            ) AS d
        ), 0),
        'gold.mped_series primary key must be unique'

    UNION ALL

    SELECT
        'gold_mped_period_validity',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.mped_series AS m
            WHERE m.period_start IS NULL
               OR m.period_end IS NULL
               OR m.period_start > m.period_end
               OR m.fiscal_year IS NULL
               OR NOT (
                    (m.freq = 'ANNUAL' AND m.calendar_basis = 'FISCAL_YEAR')
                    OR (m.freq = 'QUARTERLY' AND m.calendar_basis = 'FISCAL_QUARTER')
               )
               OR (
                    m.freq = 'ANNUAL'
                    AND (
                        m.period_start <> make_date(m.fiscal_year - 1, 7, 1)
                        OR m.period_end <> make_date(m.fiscal_year, 6, 30)
                        OR m.quarter IS NOT NULL
                    )
               )
               OR (
                    m.freq = 'QUARTERLY'
                    AND (
                        m.quarter IS NULL
                        OR m.quarter NOT IN (1, 2, 3, 4)
                        OR EXTRACT(MONTH FROM m.period_end) NOT IN (3, 6, 9, 12)
                        OR m.period_end <> last_day(m.period_end)
                        OR m.period_start <> CAST(
                            date_trunc('month', m.period_end) - INTERVAL 2 MONTH AS DATE
                        )
                        OR m.fiscal_year <> CASE
                            WHEN EXTRACT(MONTH FROM m.period_end) >= 7
                                THEN CAST(EXTRACT(YEAR FROM m.period_end) AS INTEGER) + 1
                            ELSE CAST(EXTRACT(YEAR FROM m.period_end) AS INTEGER)
                        END
                        OR m.quarter <> CASE EXTRACT(MONTH FROM m.period_end)
                            WHEN 9 THEN 1
                            WHEN 12 THEN 2
                            WHEN 3 THEN 3
                            WHEN 6 THEN 4
                        END
                    )
               )
        ), 0),
        'MPED fiscal-year and fiscal-quarter periods must preserve exact bounds'

    UNION ALL

    SELECT
        'gold_mped_forecast_flag',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.mped_series AS m
            WHERE m.vintage_date IS NULL
               OR m.is_forecast IS NULL
               OR m.is_forecast <> (m.period_end > m.vintage_date)
        ), 0),
        'MPED forecast flags must be explicit and derived from period end vs vintage'

    UNION ALL

    SELECT
        'gold_mped_missingness',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.mped_series AS m
            WHERE m.missingness_code NOT IN (
                    'OBSERVED',
                    'MISSING_SOURCE',
                    'NOT_APPLICABLE',
                    'NOT_PUBLISHED',
                    'SUPPRESSED',
                    'INVALID_SOURCE_VALUE',
                    'PARSE_ERROR',
                    'FORECAST_NOT_AVAILABLE',
                    'AGGREGATION_NOT_DEFINED'
                  )
               OR (m.missingness_code = 'OBSERVED' AND m.value IS NULL)
               OR (m.missingness_code <> 'OBSERVED' AND m.value IS NOT NULL)
        ), 0),
        'MPED values are present iff observed and missingness codes are from the taxonomy'

    UNION ALL

    SELECT
        'gold_mped_units',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.mped_series AS m
            WHERE m.unit IS NULL
               OR m.unit NOT IN ('EGP', 'percent')
               OR m.source_unit IS NULL
               OR trim(m.source_unit) = ''
               OR m.scale_factor IS NULL
               OR (
                    m.unit = 'EGP'
                    AND NOT (
                        (
                            trim(replace(replace(m.source_unit, chr(13), ''), chr(10), '')) = 'Billion EGP'
                            AND m.scale_factor = 1000000000.0
                        )
                        OR (
                            trim(replace(replace(m.source_unit, chr(13), ''), chr(10), '')) = 'Million EGP'
                            AND m.scale_factor = 1000000.0
                        )
                        OR (
                            trim(replace(replace(m.source_unit, chr(13), ''), chr(10), '')) = 'One thousand EGP'
                            AND m.scale_factor = 1000.0
                        )
                    )
                  )
               OR (
                    m.unit = 'percent'
                    AND NOT (
                        trim(replace(replace(m.source_unit, chr(13), ''), chr(10), '')) = '%'
                        AND m.scale_factor = 1.0
                    )
                  )
        ), 0),
        'MPED source units must map to canonical unit and explicit scale factor'

    UNION ALL

    SELECT
        'gold_mped_provenance',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.mped_series AS m
            WHERE m.series_code IS NULL
               OR trim(m.series_code) = ''
               OR m.source_id IS NULL
               OR trim(m.source_id) = ''
               OR m.snapshot_hash IS NULL
               OR trim(m.snapshot_hash) = ''
               OR m.indicator_label IS NULL
               OR trim(m.indicator_label) = ''
               OR m.source_column_name IS NULL
               OR trim(m.source_column_name) = ''
               OR m.source_period IS NULL
               OR trim(m.source_period) = ''
               OR m.vintage_date IS NULL
        ), 0),
        'MPED rows must carry non-empty provenance and vintage metadata'

    UNION ALL

    SELECT
        'gold_mped_dimensions',
        'gold',
        COALESCE((
            SELECT COUNT(*)
            FROM gold.mped_series AS m
            WHERE m.dataset IS NULL
               OR m.metric IS NULL
               OR m.price_basis IS NULL
               OR m.sector IS NULL
               OR trim(m.sector) = ''
               OR m.price_basis NOT IN ('current', 'constant')
               OR NOT (
                    (
                        m.dataset = 'gross_domestic_expenditure'
                        AND m.metric = 'gdp_expenditure'
                        AND m.price_basis IN ('current', 'constant')
                    )
                    OR (
                        m.dataset = 'gross_domestic_activity'
                        AND m.metric = 'gva_at_factor_cost'
                        AND m.price_basis = 'current'
                    )
                    OR (
                        m.dataset = 'gross_domestic_growth'
                        AND m.metric = 'real_gdp_growth'
                        AND m.price_basis = 'constant'
                    )
                    OR (
                        m.dataset = 'gross_domestic_sector_growth'
                        AND m.metric = 'real_gva_growth'
                        AND m.price_basis = 'constant'
                    )
                    OR (
                        m.dataset = 'investment'
                        AND m.metric = 'public_investment'
                        AND m.price_basis = 'current'
                    )
                    OR (
                        m.dataset = 'governorate'
                        AND m.metric = 'governorate_gdp'
                        AND m.price_basis = 'current'
                    )
               )
               OR (
                    m.dataset = 'governorate'
                    AND (
                        m.governorate IS NULL
                        OR trim(m.governorate) = ''
                        OR m.region IS NULL
                        OR trim(m.region) = ''
                    )
               )
               OR (
                    m.dataset <> 'governorate'
                    AND (m.governorate IS NOT NULL OR m.region IS NOT NULL)
               )
               OR (m.freq = 'ANNUAL' AND m.quarter IS NOT NULL)
               OR (
                    m.freq = 'QUARTERLY'
                    AND (m.quarter IS NULL OR m.quarter NOT IN (1, 2, 3, 4))
               )
        ), 0),
        'MPED dataset/metric/price-basis, geography and quarter dimensions must be consistent'
)
SELECT
    check_name,
    category,
    violations,
    (violations = 0) AS passed,
    details,
    CURRENT_TIMESTAMP AS checked_at
FROM checks;
