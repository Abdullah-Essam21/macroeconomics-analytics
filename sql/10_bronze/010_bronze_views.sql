-- Convenience views over Bronze metadata and source-shaped rows.
CREATE OR REPLACE VIEW bronze.v_snapshot_summary AS
SELECT
    source_id,
    COUNT(*) AS snapshot_count,
    MIN(vintage_date) AS first_vintage_date,
    MAX(vintage_date) AS latest_vintage_date,
    MAX(retrieved_at) AS latest_retrieved_at
FROM bronze.snapshot_registry
GROUP BY source_id;

CREATE OR REPLACE VIEW bronze.v_observations_raw_detailed AS
SELECT
    o.snapshot_id,
    o.source_id,
    o.source_series_code,
    o.source_series_name,
    o.source_period,
    o.source_frequency,
    o.source_value,
    o.source_column_name,
    o.source_unit,
    o.source_status,
    COALESCE(o.source_vintage_date, r.vintage_date) AS vintage_date,
    o.raw_row_hash,
    o.loaded_at,
    r.sha256,
    r.source_url,
    r.source_file,
    r.retrieved_at,
    r.ingestion_run_id,
    r.license_url
FROM bronze.observations_raw AS o
LEFT JOIN bronze.snapshot_registry AS r
  ON r.snapshot_id = o.snapshot_id;
