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

MIGRATIONS = (PROJECT_MIGRATION,)
