"""Postgres transaction boundary for frozen plans, leased work and paid attempts."""

import uuid

from .workload_contracts import identifier


class DispatchStoppedError(RuntimeError):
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

    def start(self, owner, project, plan_id, request_key):
        identifier(request_key, "request_key")
        with self.store.connection() as db:
            self.store._project(db, project, owner, lock=True)
            plan = db.execute(
                "SELECT payload FROM workload_plans WHERE id=%s AND project_id=%s",
                (plan_id, project),
            ).fetchone()
            if not plan:
                raise KeyError(plan_id)
            identity = "eval-" + uuid.uuid4().hex
            row = db.execute(
                "INSERT INTO workload_runs(id,project_id,plan_id,request_key) VALUES(%s,%s,%s,%s) ON CONFLICT(project_id,request_key) DO NOTHING RETURNING *",
                (identity, project, plan_id, request_key),
            ).fetchone()
            if row:
                with db.cursor() as cursor:
                    cursor.executemany(
                        "INSERT INTO workload_jobs(run_id,ordinal) VALUES(%s,%s)",
                        [(identity, i) for i in range(len(plan["payload"]["cases"]))],
                    )
            else:
                row = db.execute(
                    "SELECT * FROM workload_runs WHERE project_id=%s AND request_key=%s",
                    (project, request_key),
                ).fetchone()
                if row["plan_id"] != plan_id:
                    raise ValueError("request_key is already bound to a different plan")
        return self.store._public(row)

    def runs(self, owner, project):
        with self.store.connection() as db:
            self.store._project(db, project, owner)
            rows = db.execute(
                "SELECT r.*,p.payload->>'name' AS name,(SELECT count(*) FROM workload_jobs j WHERE j.run_id=r.id) AS total,(SELECT count(*) FROM workload_jobs j WHERE j.run_id=r.id AND j.status IN ('completed','failed','cancelled')) AS finished FROM workload_runs r JOIN workload_plans p ON p.id=r.plan_id WHERE r.project_id=%s ORDER BY r.created_at DESC LIMIT 100",
                (project,),
            ).fetchall()
        return [self.store._public(r) for r in rows]

    def run(self, owner, project, identity):
        with self.store.connection() as db:
            self.store._project(db, project, owner)
            row = db.execute(
                "SELECT r.*,p.payload AS plan FROM workload_runs r JOIN workload_plans p ON p.id=r.plan_id WHERE r.id=%s AND r.project_id=%s",
                (identity, project),
            ).fetchone()
            if not row:
                raise KeyError(identity)
            jobs = db.execute(
                "SELECT id,ordinal,status,attempt,result FROM workload_jobs WHERE run_id=%s ORDER BY ordinal",
                (identity,),
            ).fetchall()
            attempts = db.execute(
                "SELECT a.* FROM workload_attempts a JOIN workload_jobs j ON j.id=a.job_id WHERE j.run_id=%s ORDER BY a.created_at",
                (identity,),
            ).fetchall()
        return {
            **self.store._public(row),
            "jobs": jobs,
            "attempts": [self.store._public(a) for a in attempts],
        }

    def cancel(self, owner, project, identity, *, include_details=True):
        with self.store.connection() as db:
            self.store._project(db, project, owner)
            row = db.execute(
                "SELECT id,status FROM workload_runs WHERE id=%s AND project_id=%s FOR UPDATE",
                (identity, project),
            ).fetchone()
            if not row:
                raise KeyError(identity)
            if row["status"] in {"queued", "running"}:
                self._stop(db, identity, "cancelled", "user_cancelled")
        if include_details:
            return self.run(owner, project, identity)

    @staticmethod
    def _stop(db, identity, status, reason):
        db.execute(
            "UPDATE workload_runs SET status=%s,stop_reason=%s,updated_at=now() WHERE id=%s",
            (status, reason, identity),
        )
        db.execute(
            "UPDATE workload_jobs SET status='cancelled' WHERE run_id=%s AND status='queued'",
            (identity,),
        )

    @staticmethod
    def _finalize(db, identity):
        counts = db.execute(
            "SELECT status,count(*) AS n FROM workload_jobs WHERE run_id=%s GROUP BY status",
            (identity,),
        ).fetchall()
        states = {r["status"]: r["n"] for r in counts}
        if not states.get("queued") and not states.get("running"):
            status = (
                "completed"
                if set(states) == {"completed"}
                else "partial" if states.get("completed") else "failed"
            )
            db.execute(
                "UPDATE workload_runs SET status=%s,updated_at=now() WHERE id=%s AND status IN ('running','queued')",
                (status, identity),
            )

    def claim(self):
        with self.store.connection() as db:
            # Settle expired leases in stopped runs without restarting any work.
            db.execute(
                """WITH expired AS (
                UPDATE workload_jobs j SET status='cancelled',lease_until=NULL
                FROM workload_runs r WHERE r.id=j.run_id
                AND r.status IN ('partial','cancelled','failed')
                AND j.status='running' AND j.lease_until<now() RETURNING j.id
            )
            UPDATE workload_attempts a SET status='interrupted',finished_at=now()
            FROM expired WHERE a.job_id=expired.id AND a.status='dispatched'"""
            )
            run = db.execute(
                """SELECT r.*,p.payload AS plan FROM workload_runs r JOIN workload_plans p ON p.id=r.plan_id
              WHERE r.status IN ('queued','running')
              AND EXISTS(SELECT 1 FROM workload_jobs j WHERE j.run_id=r.id AND (j.status='queued' OR (j.status='running' AND j.lease_until<now())))
              AND NOT EXISTS(SELECT 1 FROM workload_jobs j WHERE j.run_id=r.id AND j.status='running' AND j.lease_until>=now())
              ORDER BY r.created_at FOR UPDATE OF r SKIP LOCKED LIMIT 1"""
            ).fetchone()
            if not run:
                return None
            limits = run["plan"]["limits"]
            expired = db.execute(
                "SELECT %s::timestamptz IS NOT NULL AND now() > %s::timestamptz + %s * interval '1 second' AS expired",
                (run["started_at"], run["started_at"], limits["max_run_seconds"]),
            ).fetchone()["expired"]
            if expired:
                self._stop(db, run["id"], "partial", "run_deadline")
                db.execute(
                    """UPDATE workload_attempts a SET status='interrupted',finished_at=now()
                    FROM workload_jobs j WHERE j.id=a.job_id AND j.run_id=%s
                    AND a.status='dispatched'""",
                    (run["id"],),
                )
                db.execute(
                    "UPDATE workload_jobs SET status='failed',lease_until=NULL WHERE run_id=%s AND status='running'",
                    (run["id"],),
                )
                return None
            job = db.execute(
                "SELECT * FROM workload_jobs WHERE run_id=%s AND (status='queued' OR (status='running' AND lease_until<now())) ORDER BY (status='running') DESC, ordinal FOR UPDATE SKIP LOCKED LIMIT 1",
                (run["id"],),
            ).fetchone()
            if not job:
                return None
            if job["status"] == "running":
                db.execute(
                    "UPDATE workload_attempts SET status='interrupted',finished_at=now() WHERE job_id=%s AND status='dispatched'",
                    (job["id"],),
                )
            dispatched = db.execute(
                "SELECT role,status,payload FROM workload_attempts WHERE job_id=%s",
                (job["id"],),
            ).fetchall()
            if dispatched:
                arms = {
                    attempt["role"]: {
                        **(attempt["payload"] or {}),
                        "status": attempt["status"],
                    }
                    for attempt in dispatched
                }
                db.execute(
                    "UPDATE workload_jobs SET status='failed',result=%s WHERE id=%s",
                    (
                        self.store._json(
                            {
                                "error": "Worker interrupted after dispatch. The original calls were not repeated.",
                                "arms": arms,
                            }
                        ),
                        job["id"],
                    ),
                )
                self._finalize(db, run["id"])
                return None
            lease = uuid.uuid4().hex
            db.execute(
                "UPDATE workload_jobs SET status='running',attempt=attempt+1,lease_token=%s,lease_until=now()+interval '30 seconds' WHERE id=%s",
                (lease, job["id"]),
            )
            db.execute(
                "UPDATE workload_runs SET status='running',started_at=COALESCE(started_at,now()),updated_at=now() WHERE id=%s",
                (run["id"],),
            )
            return {
                "id": job["id"],
                "run_id": run["id"],
                "ordinal": job["ordinal"],
                "lease_token": lease,
                "plan": run["plan"],
            }

    def alive(self, job, heartbeat=False):
        with self.store.connection() as db:
            row = db.execute(
                "SELECT j.id FROM workload_jobs j JOIN workload_runs r ON r.id=j.run_id JOIN workload_plans p ON p.id=r.plan_id WHERE j.id=%s AND j.lease_token=%s AND j.status='running' AND j.lease_until>now() AND r.status='running' AND now()<r.started_at + (p.payload->'limits'->>'max_run_seconds')::int * interval '1 second'",
                (job["id"], job["lease_token"]),
            ).fetchone()
            if row and heartbeat:
                db.execute(
                    "UPDATE workload_jobs SET lease_until=now()+interval '30 seconds' WHERE id=%s AND lease_token=%s",
                    (job["id"], job["lease_token"]),
                )
        return bool(row)

    def before_call(self, job, role, reservation):
        stopped = None
        identity = "call-" + uuid.uuid4().hex
        with self.store.connection() as db:
            run = db.execute(
                "SELECT status FROM workload_runs WHERE id=%s FOR UPDATE",
                (job["run_id"],),
            ).fetchone()
            lease = db.execute(
                "SELECT id FROM workload_jobs WHERE id=%s AND lease_token=%s AND status='running' AND lease_until>now()",
                (job["id"], job["lease_token"]),
            ).fetchone()
            if not run or run["status"] != "running" or not lease:
                raise DispatchStoppedError("Run cancelled or worker lease expired")
            budget = job["plan"]["limits"]["max_cost_usd"]
            totals = db.execute(
                "SELECT count(*) AS calls,COALESCE(sum(COALESCE(a.cost_usd,a.reservation)),0) AS spend,count(*) FILTER(WHERE a.status IN ('interrupted','failed','completed') AND a.cost_usd IS NULL) AS unknown FROM workload_attempts a JOIN workload_jobs j ON j.id=a.job_id WHERE j.run_id=%s",
                (job["run_id"],),
            ).fetchone()
            maximum = (
                len(job["plan"]["cases"])
                * len(job["plan"]["targets"])
                * job["plan"]["limits"]["max_attempts"]
            )
            if totals["calls"] >= maximum:
                stopped = "call_limit"
            elif budget is not None and (
                reservation is None
                or totals["unknown"]
                or totals["spend"] + reservation > budget
            ):
                stopped = "budget_or_unknown_spend"
            if stopped:
                self._stop(db, job["run_id"], "partial", stopped)
            else:
                db.execute(
                    "INSERT INTO workload_attempts(id,job_id,lease_token,role,reservation) VALUES(%s,%s,%s,%s,%s)",
                    (identity, job["id"], job["lease_token"], role, reservation),
                )
        if stopped:
            raise DispatchStoppedError(stopped)
        return identity

    def after_call(self, identity, status, payload):
        # Even a late old worker can settle its own spend; it cannot overwrite a newer job result.
        with self.store.connection() as db:
            db.execute(
                "UPDATE workload_attempts SET status=%s,payload=%s,cost_usd=%s,finished_at=now() WHERE id=%s",
                (status, self.store._json(payload), payload.get("cost_usd"), identity),
            )

    def release_undispatched(self, job):
        """Requeue this lease only if no call was ever recorded for the job."""
        with self.store.connection() as db:
            run = db.execute(
                "SELECT status FROM workload_runs WHERE id=%s FOR UPDATE",
                (job["run_id"],),
            ).fetchone()
            if not run or run["status"] not in {"queued", "running"}:
                return False
            held = db.execute(
                "SELECT id FROM workload_jobs WHERE id=%s AND lease_token=%s AND status='running' FOR UPDATE",
                (job["id"], job["lease_token"]),
            ).fetchone()
            if not held:
                return False
            attempted = db.execute(
                "SELECT id FROM workload_attempts WHERE job_id=%s LIMIT 1",
                (job["id"],),
            ).fetchone()
            if attempted:
                return False
            db.execute(
                "UPDATE workload_jobs SET status='queued',lease_token=NULL,lease_until=NULL WHERE id=%s",
                (job["id"],),
            )
        return True

    def finish(self, job, status, result):
        with self.store.connection() as db:
            db.execute(
                "SELECT id FROM workload_runs WHERE id=%s FOR UPDATE", (job["run_id"],)
            )
            db.execute(
                "UPDATE workload_jobs SET status=%s,result=%s,lease_until=NULL WHERE id=%s AND lease_token=%s AND status='running'",
                (status, self.store._json(result), job["id"], job["lease_token"]),
            )
            self._finalize(db, job["run_id"])
