-- Silver dimensions and indicator-specific source precedence (spec §3.3, §3.5).
CREATE SCHEMA IF NOT EXISTS silver;

CREATE TABLE IF NOT EXISTS silver.dim_indicator (
    indicator_code VARCHAR PRIMARY KEY,
    label VARCHAR NOT NULL,
    domain VARCHAR NOT NULL,
    semantic_type VARCHAR NOT NULL,
    canonical_unit VARCHAR NOT NULL,
    description VARCHAR,
    enabled BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS silver.dim_source (
    source_id VARCHAR PRIMARY KEY,
    source_name VARCHAR NOT NULL,
    tier INTEGER NOT NULL,
    source_url VARCHAR,
    license_url VARCHAR,
    attribution_required BOOLEAN NOT NULL DEFAULT FALSE
);

-- The period key includes frequency and calendar basis because identical
-- period_end values can occur for monthly, quarterly, and annual observations.
CREATE TABLE IF NOT EXISTS silver.dim_period (
    period_end DATE NOT NULL,
    freq VARCHAR NOT NULL,
    calendar_basis VARCHAR NOT NULL,
    period_start DATE NOT NULL,
    fiscal_year INTEGER,
    PRIMARY KEY (period_end, freq, calendar_basis)
);

CREATE TABLE IF NOT EXISTS silver.source_precedence (
    indicator_code VARCHAR NOT NULL,
    source_id VARCHAR NOT NULL,
    priority INTEGER NOT NULL,
    PRIMARY KEY (indicator_code, source_id)
);
