-- Runtime configuration tables read by coverage, revision and conflict SQL.
-- The transform/validate pipeline overwrites these defaults from config/*.yaml
-- before the SQL stage that needs them; the seed rows keep the DAG runnable on
-- an empty database (e.g. SQL runner tests).
CREATE SCHEMA IF NOT EXISTS ops;

CREATE TABLE IF NOT EXISTS ops.freshness_thresholds (
    freq VARCHAR PRIMARY KEY,
    green_max_days INTEGER NOT NULL,
    yellow_max_days INTEGER NOT NULL
);
DELETE FROM ops.freshness_thresholds;
INSERT INTO ops.freshness_thresholds (freq, green_max_days, yellow_max_days) VALUES
    ('MONTHLY', 45, 90),
    ('QUARTERLY', 120, 210),
    ('ANNUAL', 450, 700);

CREATE TABLE IF NOT EXISTS ops.revision_thresholds (
    threshold_id INTEGER PRIMARY KEY,
    minor_relative DOUBLE NOT NULL,
    material_relative DOUBLE NOT NULL,
    major_relative DOUBLE NOT NULL
);
DELETE FROM ops.revision_thresholds;
INSERT INTO ops.revision_thresholds
    (threshold_id, minor_relative, material_relative, major_relative)
VALUES (1, 0.01, 0.05, 0.10);

CREATE TABLE IF NOT EXISTS ops.conflict_policy (
    policy_id INTEGER PRIMARY KEY,
    absolute_tolerance DOUBLE NOT NULL,
    relative_tolerance DOUBLE NOT NULL,
    status VARCHAR NOT NULL
);
DELETE FROM ops.conflict_policy;
INSERT INTO ops.conflict_policy
    (policy_id, absolute_tolerance, relative_tolerance, status)
VALUES (1, 0.000001, 0.005, 'REVIEW');

CREATE TABLE IF NOT EXISTS ops.pipeline_context (
    context_id INTEGER PRIMARY KEY,
    as_of_date DATE NOT NULL
);
DELETE FROM ops.pipeline_context;
INSERT INTO ops.pipeline_context (context_id, as_of_date)
VALUES (1, CURRENT_DATE);
