"""Postgres owner for workload capture and immutable, reproducible datasets."""

from __future__ import annotations

import hashlib
import secrets
import uuid
from contextlib import contextmanager

from .workload_schema import MIGRATIONS


def _project_name(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 120:
        raise ValueError("name must have 1 to 120 characters")
    return value.strip()


class WorkloadStore:
    def __init__(self, dsn):
        try:
            import psycopg
            from psycopg.rows import dict_row
            from psycopg.types.json import Jsonb
        except ImportError:
            raise RuntimeError(
                "Install vllm-sr[workloads] to enable workload capture"
            ) from None
        self._connect = psycopg.connect
        self._dict_row = dict_row
        self._json = Jsonb
        self._dsn = dsn
        with self.connection() as db:
            # Serialize schema setup across service processes.
            db.execute("SELECT pg_advisory_xact_lock(740520261118)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS workload_schema (version INTEGER PRIMARY KEY)"
            )
            installed = [
                row["version"]
                for row in db.execute(
                    "SELECT version FROM workload_schema ORDER BY version"
                )
            ]
            if len(installed) > len(MIGRATIONS) or installed != list(
                range(1, len(installed) + 1)
            ):
                raise RuntimeError("Unsupported workload database schema version")
            for migration in MIGRATIONS[len(installed) :]:
                db.execute(migration)

    @contextmanager
    def connection(self):
        with self._connect(
            self._dsn,
            connect_timeout=5,
            row_factory=self._dict_row,
            options="-c statement_timeout=10000 -c lock_timeout=3000",
        ) as db:
            yield db

    @staticmethod
    def _public(row):
        return {
            k: v.isoformat() if hasattr(v, "isoformat") else v
            for k, v in row.items()
            if k not in {"token_hash", "owner"}
        }

    def create_project(self, owner, name):
        token = "srw_" + secrets.token_urlsafe(32)
        with self.connection() as db:
            row = db.execute(
                "INSERT INTO workload_projects(id,owner,name,token_hash) VALUES(%s,%s,%s,%s) RETURNING *",
                (
                    "proj-" + uuid.uuid4().hex,
                    owner,
                    _project_name(name),
                    hashlib.sha256(token.encode()).hexdigest(),
                ),
            ).fetchone()
        return {**self._public(row), "ingest_token": token}

    def projects(self, owner):
        with self.connection() as db:
            rows = db.execute(
                "SELECT * FROM workload_projects WHERE owner=%s ORDER BY created_at DESC LIMIT 100",
                (owner,),
            ).fetchall()
        return [self._public(row) for row in rows]

    @staticmethod
    def _project(db, project_id, owner, *, lock=False):
        query = "SELECT id,name FROM workload_projects WHERE id=%s AND owner=%s"
        if lock:
            query += " FOR UPDATE"
        row = db.execute(
            query,
            (project_id, owner),
        ).fetchone()
        if not row:
            raise KeyError(project_id)
        return row

    def retention(self, owner, project_id, days):
        if days is not None and (type(days) is not int or not 1 <= days <= 365):
            raise ValueError("Retention must be 1–365 days or null to keep traces")
        with self.connection() as db:
            self._project(db, project_id, owner, lock=True)
            row = db.execute(
                "UPDATE workload_projects SET retention_days=%s WHERE id=%s RETURNING *",
                (days, project_id),
            ).fetchone()
        return self._public(row)

    def delete_project(self, owner, project_id, confirmed_name):
        with self.connection() as db:
            project = self._project(db, project_id, owner, lock=True)
            if confirmed_name != project["name"]:
                raise ValueError("Enter the exact project name to delete it")
            db.execute("DELETE FROM workload_projects WHERE id=%s", (project_id,))
        return {"deleted": True}
