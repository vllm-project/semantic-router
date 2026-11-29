"""Postgres owner for workload capture and immutable, reproducible datasets."""

from __future__ import annotations

import hashlib
import secrets
import uuid
from contextlib import contextmanager

from . import workload_contracts as contract
from .workload_import import review_upload
from .workload_schema import MIGRATIONS


class EventConflict(ValueError):
    """An event ID is already bound to different captured content."""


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
                    contract.name(name),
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

    def ingest(self, token, body):
        if (
            not isinstance(token, str)
            or not token.startswith("srw_")
            or len(token) > 128
        ):
            raise PermissionError("A project ingest token is required")
        with self.connection() as db:
            project = db.execute(
                "SELECT id FROM workload_projects WHERE token_hash=%s FOR SHARE",
                (hashlib.sha256(token.encode()).hexdigest(),),
            ).fetchone()
            if not project:
                raise PermissionError("Invalid project ingest token")
            events = contract.validate_batch(body)
            added = 0
            for item in events:
                event = item["event"]
                row = db.execute(
                    """INSERT INTO workload_traces(project_id,event_id,payload,sha256,replayable,reasons)
                    VALUES(%s,%s,%s,%s,%s,%s) ON CONFLICT(project_id,event_id) DO NOTHING RETURNING seq""",
                    (
                        project["id"],
                        event["event_id"],
                        self._json(event),
                        item["sha256"],
                        item["replayable"],
                        self._json(item["reasons"]),
                    ),
                ).fetchone()
                if row:
                    added += 1
                else:
                    existing = db.execute(
                        "SELECT sha256 FROM workload_traces WHERE project_id=%s AND event_id=%s",
                        (project["id"], event["event_id"]),
                    ).fetchone()
                    if existing["sha256"] != item["sha256"]:
                        raise EventConflict(
                            "event_id already exists with different content; batch rolled back"
                        )
        return {
            "accepted": len(events),
            "inserted": added,
            "duplicates": len(events) - added,
        }

    def rotate_token(self, owner, project_id):
        token = "srw_" + secrets.token_urlsafe(32)
        with self.connection() as db:
            self._project(db, project_id, owner, lock=True)
            row = db.execute(
                "UPDATE workload_projects SET token_hash=%s WHERE id=%s RETURNING *",
                (hashlib.sha256(token.encode()).hexdigest(), project_id),
            ).fetchone()
        return {**self._public(row), "ingest_token": token}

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

    def prune_traces(self):
        with self.connection() as db:
            db.execute(
                """WITH expired AS (
                SELECT t.seq FROM workload_projects p JOIN workload_traces t ON t.project_id=p.id
                WHERE p.retention_days IS NOT NULL
                AND t.received_at < now() - p.retention_days * interval '1 day'
                ORDER BY t.received_at LIMIT 1000 FOR UPDATE OF t SKIP LOCKED
            )
            DELETE FROM workload_traces t USING expired WHERE t.seq=expired.seq"""
            )

    def delete_project(self, owner, project_id, confirmed_name):
        with self.connection() as db:
            project = self._project(db, project_id, owner, lock=True)
            if confirmed_name != project["name"]:
                raise ValueError("Enter the exact project name to delete it")
            db.execute("DELETE FROM workload_projects WHERE id=%s", (project_id,))
        return {"deleted": True}

    def traces(
        self, owner, project_id, before=None, limit=50, replayable=False, search=""
    ):
        if not 1 <= limit <= 100 or before is not None and before <= 0:
            raise ValueError("limit must be 1–100; before must be a positive cursor")
        if len(search) > 128:
            raise ValueError("Trace search must be at most 128 characters")
        with self.connection() as db:
            self._project(db, project_id, owner)
            rows = db.execute(
                """SELECT * FROM workload_traces WHERE project_id=%s
                AND (%s::bigint IS NULL OR seq<%s) AND (NOT %s OR replayable)
                AND (%s = '' OR strpos(lower(event_id), lower(%s)) > 0
                     OR strpos(lower(payload->>'model'), lower(%s)) > 0)
                ORDER BY seq DESC LIMIT %s""",
                (
                    project_id,
                    before,
                    before,
                    replayable,
                    search,
                    search,
                    search,
                    limit + 1,
                ),
            ).fetchall()
        return {
            "traces": [self._public(row) for row in rows[:limit]],
            "next_cursor": rows[limit - 1]["seq"] if len(rows) > limit else None,
        }

    def preview_upload(self, owner, project_id, text):
        with self.connection() as db:
            self._project(db, project_id, owner)
            preview, _ = review_upload(db, project_id, text)
            return preview
