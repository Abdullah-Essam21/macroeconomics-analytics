-- Gold copy of the analytical FX regime annotations (spec §4.7).
CREATE SCHEMA IF NOT EXISTS gold;

CREATE TABLE IF NOT EXISTS gold.fx_regimes (
    regime_id VARCHAR PRIMARY KEY,
    start_date DATE NOT NULL,
    end_date DATE,
    label VARCHAR NOT NULL,
    description VARCHAR
);

DELETE FROM gold.fx_regimes;

INSERT INTO gold.fx_regimes (
    regime_id,
    start_date,
    end_date,
    label,
    description
)
SELECT
    regime_id,
    start_date,
    end_date,
    label,
    description
FROM silver.fx_regimes
ORDER BY start_date, regime_id;
