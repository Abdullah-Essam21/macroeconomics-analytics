-- Silver canonical observations (spec A3.2).  Rows are loaded from normalized
-- adapter candidates between this script and 020_current_views.sql, which
-- resolves the source-local is_current flag.
CREATE SCHEMA IF NOT EXISTS silver;

CREATE TABLE IF NOT EXISTS silver.indicator_observations (
    observation_id VARCHAR PRIMARY KEY,

    indicator_code VARCHAR NOT NULL,
    freq VARCHAR NOT NULL,
    period_start DATE NOT NULL,
    period_end DATE NOT NULL,
    calendar_basis VARCHAR NOT NULL,
    fiscal_year INTEGER,

    source_id VARCHAR NOT NULL,
    source_series_code VARCHAR,
    source_unit VARCHAR,

    value DOUBLE,
    unit VARCHAR NOT NULL,

    is_forecast BOOLEAN NOT NULL DEFAULT FALSE,

    vintage_date DATE NOT NULL,
    snapshot_hash VARCHAR NOT NULL,
    ingestion_run_id VARCHAR NOT NULL,

    -- TRUE means the latest known vintage from this source for this
    -- source/indicator/period/forecast identity.
    is_current BOOLEAN NOT NULL DEFAULT FALSE,

    missingness_code VARCHAR,
    source_quality VARCHAR,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,

    -- Phase 4 provenance/rebasing metadata (nullable when unavailable).
    source_column_name VARCHAR,
    base_year INTEGER
);
