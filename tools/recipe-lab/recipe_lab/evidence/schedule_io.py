"""Stable JSON encoding and receipt parsing shared by the schedule readers."""

import json
from pathlib import Path

from recipe_lab.core.loop_evidence import check, digest
from recipe_lab.planning.headroom import unique_fields


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique_fields)


def canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)


def episode_ids(row):
    seen = set()
    for name, value in row["evidence"].items():
        path = Path(name)
        if path.name != "result.json":
            continue
        requests = row["evidence"].get(str(path.with_name("requests.jsonl")))
        if requests:
            seen.add(
                digest(
                    canonical(
                        {"result.json": value, "requests.jsonl": requests}
                    ).encode()
                )
            )
    return seen


def meaningful(value):
    return isinstance(value, str) and bool(value.strip())


def assignment_ids(row):
    for name, fingerprint in row["evidence"].items():
        path = Path(name)
        if path.parent.parent.name == "bindings" and path.suffix == ".json":
            raw = path.read_bytes()
            check(digest(raw) == fingerprint, "development binding changed")
            assignment = json.loads(raw).get("assignment_id")
            if assignment:
                yield assignment
