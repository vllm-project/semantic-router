"""Transactional Postgres schema for captured workloads; no legacy journal migration."""

PROJECT_MIGRATION = """
CREATE TABLE IF NOT EXISTS workload_schema (version INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS workload_projects (
 id TEXT PRIMARY KEY, owner TEXT NOT NULL, name TEXT NOT NULL,
 token_hash TEXT UNIQUE NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

ALTER TABLE workload_projects ADD COLUMN IF NOT EXISTS retention_days integer
 CHECK (retention_days BETWEEN 1 AND 365);
ALTER TABLE workload_projects ALTER COLUMN retention_days SET DEFAULT 30;
INSERT INTO workload_schema(version) VALUES(1) ON CONFLICT DO NOTHING;
"""

TRACE_MIGRATION = """
CREATE TABLE IF NOT EXISTS workload_traces (
 seq BIGSERIAL PRIMARY KEY, project_id TEXT NOT NULL REFERENCES workload_projects(id) ON DELETE CASCADE,
 event_id TEXT NOT NULL, payload JSONB NOT NULL, sha256 TEXT NOT NULL,
 replayable BOOLEAN NOT NULL, reasons JSONB NOT NULL,
 received_at TIMESTAMPTZ NOT NULL DEFAULT now(), UNIQUE(project_id,event_id)
);
CREATE INDEX IF NOT EXISTS workload_traces_project_seq ON workload_traces(project_id,seq DESC);
CREATE INDEX IF NOT EXISTS workload_traces_project_received ON workload_traces(project_id,received_at);
INSERT INTO workload_schema(version) VALUES(2) ON CONFLICT DO NOTHING;
"""

DATASET_MIGRATION = """
CREATE TABLE IF NOT EXISTS workload_datasets (
 id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES workload_projects(id) ON DELETE CASCADE,
 name TEXT NOT NULL, sha256 TEXT NOT NULL, case_count INTEGER NOT NULL,
 created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS workload_cases (
 dataset_id TEXT NOT NULL REFERENCES workload_datasets(id) ON DELETE CASCADE,
 ordinal INTEGER NOT NULL, event_id TEXT NOT NULL, payload JSONB NOT NULL,
 PRIMARY KEY(dataset_id,ordinal), UNIQUE(dataset_id,event_id)
);

ALTER TABLE workload_datasets ADD COLUMN IF NOT EXISTS curation JSONB;
INSERT INTO workload_schema(version) VALUES(3) ON CONFLICT DO NOTHING;
"""

PLAN_MIGRATION = """
CREATE TABLE IF NOT EXISTS workload_plans (
 id TEXT PRIMARY KEY, project_id TEXT NOT NULL REFERENCES workload_projects(id) ON DELETE CASCADE,
 dataset_id TEXT NOT NULL REFERENCES workload_datasets(id), payload JSONB NOT NULL,
 sha256 TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
INSERT INTO workload_schema(version) VALUES(4) ON CONFLICT DO NOTHING;
"""

MIGRATIONS = (
    PROJECT_MIGRATION,
    TRACE_MIGRATION,
    DATASET_MIGRATION,
    PLAN_MIGRATION,
)
