-- Bronze schema (spec A3.1): immutable raw snapshots and source-shaped rows.
CREATE SCHEMA IF NOT EXISTS bronze;

CREATE TABLE IF NOT EXISTS bronze.snapshot_registry (
    snapshot_id VARCHAR PRIMARY KEY,
    source_id VARCHAR NOT NULL,
    source_url VARCHAR,
    source_file VARCHAR,
    retrieved_at TIMESTAMP NOT NULL,
    vintage_date DATE,
    sha256 VARCHAR NOT NULL,
    content_type VARCHAR,
    license_url VARCHAR,
    ingestion_run_id VARCHAR NOT NULL,
    row_count BIGINT,
    status VARCHAR NOT NULL,
    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS bronze.observations_raw (
    snapshot_id VARCHAR NOT NULL,
    source_id VARCHAR NOT NULL,
    source_series_code VARCHAR,
    source_series_name VARCHAR,
    source_period VARCHAR,
    source_frequency VARCHAR,
    source_value VARCHAR,
    source_column_name VARCHAR,
    source_unit VARCHAR,
    source_status VARCHAR,
    source_vintage_date DATE,
    raw_row_hash VARCHAR NOT NULL,
    loaded_at TIMESTAMP NOT NULL
);
