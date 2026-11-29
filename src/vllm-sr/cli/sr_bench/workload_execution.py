"""Postgres transaction boundary for frozen plans, leased work and paid attempts."""

import uuid

from .workload_contracts import identifier


class DispatchStopped(RuntimeError):
    pass


class WorkloadExecution:
    def __init__(self, store):
        self.store = store

    def save_plan(self, owner, project, plan):
        with self.store.connection() as db:
            self.store._project(db, project, owner)
            row = db.execute(
                "INSERT INTO workload_plans(id,project_id,dataset_id,payload,sha256) VALUES(%s,%s,%s,%s,%s) RETURNING id,sha256,created_at",
                (
                    "plan-" + uuid.uuid4().hex,
                    project,
                    plan["dataset_id"],
                    self.store._json(plan),
                    plan["sha256"],
                ),
            ).fetchone()
        return self.store._public(row)

    def plan(self, owner, project, identity):
        with self.store.connection() as db:
            self.store._project(db, project, owner)
            row = db.execute(
                "SELECT * FROM workload_plans WHERE id=%s AND project_id=%s",
                (identity, project),
            ).fetchone()
            if not row:
                raise KeyError(identity)
        return {
            **self.store._public({k: v for k, v in row.items() if k != "payload"}),
            "plan": row["payload"],
        }
