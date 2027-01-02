"""Postgres owner for workload capture and immutable, reproducible datasets."""

from __future__ import annotations

import hashlib
import logging
import secrets
import time
import uuid
from contextlib import contextmanager
from threading import Lock

from . import workload_contracts as contract
from .workload_import import review_upload
from .workload_schema import MIGRATIONS

MAX_RETENTION_DAYS = 365
MAX_PROJECT_NAME_LENGTH = 120
WORKLOAD_RETRY_SECONDS = 5
MAX_INGEST_TOKEN_LENGTH = 128
MAX_TRACE_PAGE_SIZE = 100
MAX_TRACE_SEARCH_LENGTH = 128
MAX_REFERENCE_LENGTH = 4096


def browse_dataset(row, cases):
    """Show development cases while keeping holdout content out of browsing."""
    public = WorkloadStore._public(row)
    curation = public.get("curation")
    if not isinstance(curation, dict) or curation.get("split") == "exploratory":
        return {**public, "cases": cases}
    membership = curation.get("membership") or {}
    dev_ids = {identity for identity, split in membership.items() if split == "dev"}
    public["split_counts"] = {
        "dev": len(dev_ids),
        "holdout": row["case_count"] - len(dev_ids),
    }
    public["curation"] = {
        **curation,
        "membership": {k: v for k, v in membership.items() if k in dev_ids},
        "references": {
            k: v for k, v in (curation.get("references") or {}).items() if k in dev_ids
        },
    }
    return {
        **public,
        "cases": [case for case in cases if case["event_id"] in dev_ids],
    }


class EventConflictError(ValueError):
    """An event ID is already bound to different captured content."""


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

    @property
    def configured(self):
        return self._store is not None or bool(self._dsn)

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

    def ingest(self, token, body):
        if (
            not isinstance(token, str)
            or not token.startswith("srw_")
            or len(token) > MAX_INGEST_TOKEN_LENGTH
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
                        raise EventConflictError(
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
            if db.execute(
                """SELECT 1 FROM workload_runs r
                WHERE r.project_id=%s AND (r.status IN ('queued','running')
                   OR EXISTS(SELECT 1 FROM workload_jobs j WHERE j.run_id=r.id AND j.status='running'))
                LIMIT 1""",
                (project_id,),
            ).fetchone():
                raise ValueError(
                    "Wait for active evaluations to finish before deleting this project"
                )
            db.execute("DELETE FROM workload_runs WHERE project_id=%s", (project_id,))
            db.execute("DELETE FROM workload_plans WHERE project_id=%s", (project_id,))
            db.execute("DELETE FROM workload_projects WHERE id=%s", (project_id,))
        return {"deleted": True}

    def traces(
        self, owner, project_id, before=None, limit=50, replayable=False, search=""
    ):
        if not 1 <= limit <= MAX_TRACE_PAGE_SIZE or (
            before is not None and before <= 0
        ):
            raise ValueError("limit must be 1-100; before must be a positive cursor")
        if len(search) > MAX_TRACE_SEARCH_LENGTH:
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

    def create_dataset(
        self,
        owner,
        project_id,
        name,
        event_ids,
        *,
        upload=None,
        upload_ids=None,
        preview_sha256=None,
        references=None,
        split=False,
    ):
        name = contract.name(name)
        upload_ids = [] if upload_ids is None else upload_ids
        references = {} if references is None else references
        if not isinstance(event_ids, list) or not isinstance(upload_ids, list):
            raise ValueError("Trace and upload selections must be lists")
        selection = [*event_ids, *upload_ids]
        if not 1 <= len(selection) <= contract.MAX_DATASET_CASES:
            raise ValueError("Select between 1 and 2000 replayable cases")
        for identity in selection:
            contract.identifier(identity, "event_id")
        if len(set(selection)) != len(selection):
            raise ValueError("Select each event only once")
        if (
            type(split) is not bool
            or not isinstance(references, dict)
            or (set(references) - set(selection))
            or any(
                not isinstance(v, str)
                or not v.strip()
                or "\x00" in v
                or len(v) > MAX_REFERENCE_LENGTH
                for v in references.values()
            )
        ):
            raise ValueError(
                "References must be nonempty answers of up to 4096 characters for selected cases"
            )

        with self.connection() as db:
            self._project(db, project_id, owner)
            rows = db.execute(
                "SELECT event_id,payload,replayable FROM workload_traces WHERE project_id=%s AND event_id=ANY(%s)",
                (project_id, event_ids),
            ).fetchall()
            captured = {row["event_id"]: row for row in rows}
            if len(captured) != len(event_ids) or any(
                not row["replayable"] for row in rows
            ):
                raise ValueError(
                    "Some selected traces are unavailable or cannot be replayed"
                )
            cases = [captured[identity]["payload"] for identity in event_ids]
            provenance = {
                "captured_count": len(event_ids),
                "uploaded_count": len(upload_ids),
            }
            if upload_ids:
                preview, eligible = review_upload(db, project_id, upload)
                if preview["preview_sha256"] != preview_sha256:
                    raise ValueError(
                        "Upload preview changed. Preview the file again before saving."
                    )
                if set(upload_ids) - set(eligible):
                    raise ValueError("Some uploaded cases cannot be replayed")
                cases.extend(eligible[identity]["event"] for identity in upload_ids)
                provenance["upload"] = {
                    "sha256": preview["file_sha256"],
                    "counts": preview["counts"],
                    "unselected_replayable": len(eligible) - len(upload_ids),
                }

            membership = {}
            if split:
                for case in cases:
                    group = case.get("session_id") or contract.digest(
                        case["request"]["messages"]
                    )
                    membership[case["event_id"]] = (
                        "holdout"
                        if int(contract.digest(group)[:8], 16) % 5 == 0
                        else "dev"
                    )
                if set(membership.values()) != {"dev", "holdout"}:
                    raise ValueError(
                        "This selection does not populate both splits. Add more independent cases or save as exploratory."
                    )
            curation = {
                "version": "workload-curation-v1",
                "sources": provenance,
                "references": references,
                "split": "session-or-messages-hash-v1" if split else "exploratory",
                "membership": membership,
            }
            dataset_id = "data-" + uuid.uuid4().hex
            row = db.execute(
                """INSERT INTO workload_datasets(id,project_id,name,sha256,case_count,curation)
                VALUES(%s,%s,%s,%s,%s,%s) RETURNING *""",
                (
                    dataset_id,
                    project_id,
                    name,
                    contract.digest({"cases": cases, "curation": curation}),
                    len(cases),
                    self._json(curation),
                ),
            ).fetchone()
            with db.cursor() as cursor:
                cursor.executemany(
                    "INSERT INTO workload_cases(dataset_id,ordinal,event_id,payload) VALUES(%s,%s,%s,%s)",
                    [
                        (dataset_id, i, case["event_id"], self._json(case))
                        for i, case in enumerate(cases)
                    ],
                )
        return self._public(row)

    def dataset_preview(self, owner, project_id, dataset_id, offset):
        if not 0 <= offset < contract.MAX_DATASET_CASES:
            raise ValueError("Invalid case offset")
        with self.connection() as db:
            self._project(db, project_id, owner)
            row = db.execute(
                "SELECT * FROM workload_datasets WHERE project_id=%s AND id=%s",
                (project_id, dataset_id),
            ).fetchone()
            if not row:
                raise KeyError(dataset_id)
            cases = db.execute(
                """SELECT payload FROM workload_cases WHERE dataset_id=%s AND ordinal >= %s
                ORDER BY ordinal LIMIT 20""",
                (dataset_id, offset),
            ).fetchall()
        return {
            **browse_dataset(row, [item["payload"] for item in cases]),
            "next_offset": offset + 20 if offset + 20 < row["case_count"] else None,
        }

    def datasets(self, owner, project_id):
        with self.connection() as db:
            self._project(db, project_id, owner)
            rows = db.execute(
                "SELECT id,project_id,name,sha256,case_count,created_at FROM workload_datasets WHERE project_id=%s ORDER BY created_at DESC LIMIT 100",
                (project_id,),
            ).fetchall()
        return [self._public(row) for row in rows]

    def dataset(self, owner, project_id, dataset_id):
        with self.connection() as db:
            self._project(db, project_id, owner)
            row = db.execute(
                "SELECT * FROM workload_datasets WHERE project_id=%s AND id=%s",
                (project_id, dataset_id),
            ).fetchone()
            if not row:
                raise KeyError(dataset_id)
            cases = db.execute(
                "SELECT payload FROM workload_cases WHERE dataset_id=%s ORDER BY ordinal",
                (dataset_id,),
            ).fetchall()
        return {**self._public(row), "cases": [case["payload"] for case in cases]}
