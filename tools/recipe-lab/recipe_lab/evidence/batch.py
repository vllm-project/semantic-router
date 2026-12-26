"""Drive one candidate with an external evaluator and a single schedule writer."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import SimpleQueue

from recipe_lab.core.loop_evidence import check, sha
from recipe_lab.evidence.schedule import _slots, canonical


def save_completion(inbox, slot, result):
    """Durable before returning to the single writer. Identical receipts are safe."""
    from recipe_lab.loop import publish_config  # noqa: PLC0415

    key = sha(slot["assignment_id"])
    check(
        isinstance(result, dict) and result.get("assignment_id") == key,
        "completion must bind its assignment",
    )
    path = Path(inbox) / (key + ".json")
    data = canonical(result) + "\n"
    try:
        publish_config(path, data)
    except FileExistsError:
        check(
            path.read_text(encoding="utf-8") == data, "conflicting completion receipt"
        )
    return path


def run_batch(plan, *, prepare, execute, submit, claim=None):
    """Consume a verified-parent schedule, including retries and draining.

    The caller owns the card exclusively. prepare(config_sha256, width) is a
    context manager for the whole batch. execute(resource, slot) runs in a
    worker and must retain its evidence by assignment ID. submit(slot, result)
    runs on the calling thread and returns the updated schedule. An exception
    stops dispatch and joins running workers before releasing the resource.
    Recover their receipts before resuming. Never infer a grade from an error.
    """
    if plan["status"] != "run":
        return plan
    checkpoint = plan.get("checkpoint")
    if checkpoint:
        check(
            claim and not checkpoint["completed"] and not checkpoint["unresolved"],
            "reconcile open assignments before starting a batch",
        )

    def perform(resource, slot):
        result = execute(resource, slot)
        if checkpoint:
            save_completion(checkpoint["inbox"], slot, result)
        return result

    width = plan.get("max_concurrency", 1)
    check(type(width) is int and width > 0, "invalid batch width")
    slots = _slots(plan)
    check(slots and plan.get("reused_parent"), "batch requires a verified parent")
    config = slots[0]["config_sha256"]
    completed = SimpleQueue()
    active = {}
    seen = set()

    def pending(snapshot):
        rows = _slots(snapshot)
        by_id = {row["assignment_id"]: row for row in rows}
        check(
            snapshot.get("max_concurrency", 1) == width
            and 0 < len(rows) <= width
            and len(rows) == len(by_id)
            and all(
                row["role"] == "candidate" and row["config_sha256"] == config
                for row in rows
            )
            and all(by_id.get(key) == row for key, row in active.items()),
            "inconsistent batch assignments",
        )
        eligible = snapshot.get("checkpoint", {}).get("assigned", by_id)
        new = {k: row for k, row in by_id.items() if k not in active and k in eligible}
        check(not seen.intersection(new), "completed assignment reissued")
        return new

    new = pending(plan)
    with prepare(config, width) as resource, ThreadPoolExecutor(width) as pool:
        while True:
            for key, slot in new.items():
                seen.add(key)
                if checkpoint:
                    claim(resource, dict(slot))
                active[key] = slot
                future = pool.submit(perform, resource, dict(slot))
                future.add_done_callback(
                    lambda done, assignment=key: completed.put((assignment, done))
                )
            check(active, "no dispatchable assignments, reconcile the schedule")
            key, future = completed.get()
            plan = submit(active.pop(key), future.result())
            if plan["status"] != "run" or (
                checkpoint
                and checkpoint["generation"] != plan["checkpoint"]["generation"]
            ):
                check(not active, "trial closed with outstanding assignments")
                return plan
            new = pending(plan)
