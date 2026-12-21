-- Analytical FX regime annotations (spec §4.7).  Rows are loaded from
-- config/app.yaml by the transform hook before 020_current_views.sql runs.
CREATE SCHEMA IF NOT EXISTS silver;

CREATE TABLE IF NOT EXISTS silver.fx_regimes (
    regime_id VARCHAR PRIMARY KEY,
    start_date DATE NOT NULL,
    end_date DATE,
    label VARCHAR NOT NULL,
    description VARCHAR
);

DELETE FROM silver.fx_regimes;
