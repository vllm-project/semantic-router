"""Postgres owner for workload capture and immutable, reproducible datasets."""

from __future__ import annotations

import hashlib
import logging
import secrets
import time
import uuid
from contextlib import contextmanager
from threading import Lock

from .workload_schema import MIGRATIONS

MAX_PROJECT_NAME_LENGTH = 120
MAX_RETENTION_DAYS = 365
WORKLOAD_RETRY_SECONDS = 5


def _project_name(value):
    if (
        not isinstance(value, str)
        or not 1 <= len(value.strip()) <= MAX_PROJECT_NAME_LENGTH
    ):
        raise ValueError(f"name must have 1 to {MAX_PROJECT_NAME_LENGTH} characters")
    return value.strip()


class WorkloadSetupError(Exception):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


class WorkloadStorage:
    """Initialize storage on demand without making sr-bench health depend on it."""

    def __init__(self, dsn, *, store=None):
        self._dsn = dsn
        self._store = store
        self._issue = None
        self._retry_at = 0.0
        self._lock = Lock()

    def get(self):
        if self._store is not None:
            return self._store, None
        if not self._dsn:
            return None, {
                "code": "workload_storage_unconfigured",
                "error": "Set SR_WORKLOAD_DATABASE_URL to enable workload evaluation.",
                "retryable": False,
            }
        with self._lock:
            if self._store is not None:
                return self._store, None
            if time.monotonic() < self._retry_at:
                return None, self._issue
            try:
                self._store = WorkloadStore(self._dsn)
            except WorkloadSetupError as exc:
                self._retry_at = time.monotonic() + WORKLOAD_RETRY_SECONDS
                self._issue = {"code": exc.code, "error": str(exc), "retryable": True}
                logging.getLogger(__name__).warning("Workload storage: %s", exc)
                return None, self._issue
            return self._store, None


class WorkloadStore:
    def __init__(self, dsn):
        # psycopg is optional for ordinary sr-bench installs.
        try:
            import psycopg  # noqa: PLC0415
            from psycopg.rows import dict_row  # noqa: PLC0415
            from psycopg.types.json import Jsonb  # noqa: PLC0415
        except ImportError:
            raise WorkloadSetupError(
                "workload_storage_dependency_missing",
                "Install vllm-sr[workloads] to enable workload evaluation.",
            ) from None
        self._connect = psycopg.connect
        self._dict_row = dict_row
        self._json = Jsonb
        self._dsn = dsn
        try:
            with self.connection() as db:
                try:
                    self._migrate(db)
                except psycopg.Error:
                    raise WorkloadSetupError(
                        "workload_storage_migration_failed",
                        "Workload database migration failed. Verify the workload role can create and update tables.",
                    ) from None
        except (psycopg.Error, ValueError):
            raise WorkloadSetupError(
                "workload_storage_connection_failed",
                "Could not connect to workload Postgres. Check the database URL, credentials, and availability.",
            ) from None

    @staticmethod
    def _migrate(db):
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
            raise WorkloadSetupError(
                "workload_storage_schema_unsupported",
                "The workload database schema version is unsupported.",
            )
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
        if days is not None and (
            type(days) is not int or not 1 <= days <= MAX_RETENTION_DAYS
        ):
            raise ValueError(
                f"Retention must be 1 to {MAX_RETENTION_DAYS} days or null to keep traces"
            )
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
