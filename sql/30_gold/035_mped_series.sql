-- Gold MPED official accounts (dimensional series mart).
-- MPED matrices carry their own dimensions (dataset, price basis, sector,
-- governorate, base year) rather than the catalog indicator codes; rows are
-- parsed from immutable MPED Bronze snapshots by the dedicated adapter and
-- inserted into this table after the SQL DAG completes.
CREATE SCHEMA IF NOT EXISTS gold;

CREATE TABLE IF NOT EXISTS gold.mped_series (
    series_code VARCHAR NOT NULL,
    dataset VARCHAR NOT NULL,
    freq VARCHAR NOT NULL,
    calendar_basis VARCHAR NOT NULL,
    period_start DATE NOT NULL,
    period_end DATE NOT NULL,
    fiscal_year INTEGER,
    quarter INTEGER,
    price_basis VARCHAR NOT NULL,
    metric VARCHAR NOT NULL,
    sector VARCHAR,
    governorate VARCHAR,
    region VARCHAR,
    unit VARCHAR NOT NULL,
    source_unit VARCHAR NOT NULL,
    scale_factor DOUBLE NOT NULL,
    value DOUBLE,
    is_forecast BOOLEAN NOT NULL,
    base_year INTEGER,
    vintage_date DATE NOT NULL,
    snapshot_hash VARCHAR NOT NULL,
    source_id VARCHAR NOT NULL,
    indicator_label VARCHAR NOT NULL,
    source_column_name VARCHAR NOT NULL,
    missingness_code VARCHAR NOT NULL,
    source_period VARCHAR NOT NULL,

    PRIMARY KEY (
        series_code,
        freq,
        calendar_basis,
        period_start,
        period_end,
        is_forecast
    )
);

DELETE FROM gold.mped_series;
