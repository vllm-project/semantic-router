"""Compare prior deliveries on common dev prefixes, never across unmatched masks."""

import json
import tempfile
from pathlib import Path

import yaml

from recipe_lab.core import workset
from recipe_lab.core.loop_evidence import check, digest, require_isolated
from recipe_lab.evidence import replay_export
from recipe_lab.search import delivery_replay as native


def references(ledger, events, closed, current):
    """Use only admitted stage parents and closed trials, including rejected edits."""
    from recipe_lab import loop  # noqa: PLC0415

    rows = []
    for event in events:
        source = (
            loop.Ledger(Path(event["workspace"])) if "workspace" in event else ledger
        )
        row = source.measure(event["parent"]["measurement"])
        check(
            row["config_sha256"] == event["parent"]["config_sha256"],
            "changed stage parent",
        )
        rows.append(row)
    configs = {}
    for row in rows:
        loop.verify(row)
        loop.same_deployment(current, row)
        check(row["split"] == "dev", "expected a development stage")
        configs[row["config_sha256"]] = loop.baseline_config(row)
    for trial in closed.values():
        key = trial["candidate_sha256"]
        if key in configs or trial["status"] == "defer":
            continue
        path = Path(trial["card_path"])
        raw = path.read_bytes()
        check(digest(raw) == trial["card_sha256"], "historical trial card changed")
        config = (path.parent / json.loads(raw)["candidate"]).read_bytes()
        check(digest(config) == key, "historical candidate changed")
        configs[key] = yaml.safe_load(config)
    configs.pop(current["config_sha256"], None)
    return rows[0], configs


def _models(route):
    # Legacy packets predate the full delivery vector.
    return route.get("models", route["strong_mask"])


def _screen(current, historical):
    """Compare full model vectors in the *same* packet. Never threshold small changes."""
    matches, distance = {}, {}
    for key, value in current.items():
        mask = _models(value)
        for old, other in sorted(historical.items()):
            delta = sum(a != b for a, b in zip(mask, _models(other), strict=True))
            distance[key] = min(distance.get(key, delta), delta)
            if not delta:
                matches.setdefault(key, []).append(old)
    return matches, distance


def _reversion(parent, candidate, historical, previous=None):
    """Count local model changes returning to a *single* observed policy."""
    changed = [
        i for i, (a, b) in enumerate(zip(parent, candidate, strict=True)) if a != b
    ]
    best = previous
    for key, route in historical.items():
        models = _models(route)
        restored = sum(models[i] == candidate[i] for i in changed)
        if best and (-best["restored"], best["reference"]) <= (-restored, key):
            continue
        best = {
            "scope": "model",
            "reference": key,
            "changed": len(changed),
            "restored": restored,
            "novel": len(changed) - restored,
            "ratio": restored / len(changed) if changed else 0.0,
        }
    return best


def _confirm(matches, first, second):
    # The same historical policy must match on both packets, including window
    # transitions. An alias with a different confirmation stays executable.
    return {
        key: old
        for key, refs in matches.items()
        for old in sorted(refs, reverse=True)
        if all(v[key]["behavior"] == v[old]["behavior"] for v in (first, second))
    }


@workset.operation("history_replay")
def _vectors(row, packet, configs, helper):
    proof = packet["delivery_replay"]
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder) / "dev"
        replay_export.export(row, dest, user_agent=packet.get("_declared_user_agent"))
        _, rows = native.load_packet(
            dest / "signals.json", expected_config=row["config_sha256"]
        )
        if "prefixes_sha256" not in packet:
            # Pre-binding packets did not export generation.caller.
            for current, original in zip(rows, packet["requests"], strict=True):
                if "caller" not in original.get("generation", {}):
                    current.get("generation", {}).pop("caller", None)
                    if not current.get("generation"):
                        current.pop("generation", None)
        check(
            native.fingerprint(rows) == proof["requests_sha256"]
            and digest((dest / "prefixes.jsonl").read_bytes())
            == proof["prefixes_sha256"],
            "historical replay does not match the frozen development packet",
        )
        doc = yaml.safe_load(Path(row["config"]).read_bytes())
        public = row["public_model"]
        base = {row["config_sha256"]: doc}
        routes, _ = native.route_vectors(
            {**base, **configs},
            rows,
            dest / "prefixes.jsonl",
            helper,
            public,
            proof["strong"],
        )
        return routes


def _update(parent, packet, policies, candidates, helper, original, anchor, old):
    """Only new references need screening. Confirm model matches on two packets."""
    proof = packet["delivery_replay"]
    # An old summary lacking per-candidate metrics requires a one-time rebuild.
    if not (
        old.get("reversion_basis") == "model_vectors"
        and candidates.keys() <= old.get("reversions", {}).keys()
        and set(old.get("references", ())) <= policies.keys()
    ):
        old = {}
    pending = policies.keys() - set(old.get("references", ()))
    routes = proof["routes"]
    missing = {k: policies[k] for k in sorted(pending - routes.keys())}
    replayed = (
        _vectors(parent, packet, missing, helper) if missing and candidates else {}
    )
    current = (
        {k: routes[k] if k in routes else replayed[k] for k in pending}
        if candidates
        else {}
    )
    matches, distance = _screen(candidates, current)
    confirmed = {}
    if matches:
        inventory = native.inventory(
            yaml.safe_load(Path(parent["config"]).read_bytes()),
            proof["public"],
            proof["strong"],
            proof["fast"],
            parent["config_sha256"],
            search=native.recorded_options(proof),
            rows=packet["requests"],
        )
        subset = {h: policies[h] for refs in matches.values() for h in refs}
        subset.update({key: inventory[key]["config"] for key in matches})
        primary = _vectors(parent, packet, subset, helper)
        secondary = _vectors(original, anchor, subset, helper)
        confirmed = _confirm(matches, primary, secondary)
    # Entries for candidates that have become references drop out here.
    reversions = {}
    for key, candidate in candidates.items():
        reversions[key] = _reversion(
            _models(routes[parent["config_sha256"]]),
            _models(candidate),
            current,
            old.get("reversions", {}).get(key),
        )
        if old:
            distance[key] = min(
                distance.get(key, len(packet["requests"])),
                old["nearest_model_changes"][key],
            )
            if key in old["possible_matches"]:
                matches[key] = sorted(
                    old["possible_matches"][key] + matches.get(key, [])
                )
            if key in old["duplicates"]:
                ref = old["duplicates"][key]
                confirmed[key] = min(ref, confirmed.get(key, ref))
    return {
        "references": sorted(policies),
        "nearest_model_changes": distance,
        "reversion_basis": "model_vectors",
        "reversions": reversions,
        "possible_matches": matches,
        "duplicates": confirmed,
    }


def compare(
    ledger,
    events,
    closed,
    parent,
    packet_path,
    helper,
    eligible,
    *,
    previous=None,
    prior=(),
):
    """Refresh historical comparisons for one frozen parent on stage transitions."""
    raw = packet_path.read_bytes()
    packet_sha = digest(raw)
    packet = json.loads(raw)
    proof = packet.get("delivery_replay")
    old = previous if previous and previous.get("status") == "compared" else {}
    if old:
        check(
            events
            and proof
            and old["packets"][0] == proof["prefixes_sha256"]
            and old.get("packet_sha256", packet_sha) == packet_sha,
            "stage packet changed during history refresh",
        )
    if prior:
        # Archived parents provide witnesses, never active search branches.
        archived = {
            ref["packet"]["sha256"]: {
                "parent": ref["parent"],
                "inputs": {"packet": ref["packet"]},
                "workspace": ref["workspace"],
            }
            for ref in prior
        }
        events = [*events, *archived.values()]
        closed = {**closed, **{("prior", i): row for i, row in enumerate(prior)}}
    if not events or not proof or (not helper and not old):
        return {"status": "exact_only"}
    # A reopened root uses the earliest distinct stage as its second witness.
    # Keep that witness fixed when new parents are appended.
    witness = next(
        (
            e
            for e in events
            if e["inputs"]["packet"]["sha256"] != packet_sha
            and (
                not old.get("anchor_sha256")
                or e["inputs"]["packet"]["sha256"] == old["anchor_sha256"]
            )
        ),
        None,
    )
    if not witness:
        check(not old, "history anchor is missing")
        return {"status": "single_packet"}
    first = witness["inputs"]["packet"]
    anchor_raw = Path(first["path"]).read_bytes()
    check(digest(anchor_raw) == first["sha256"], "initial stage packet changed")
    anchor = json.loads(anchor_raw)
    prior = anchor.get("delivery_replay")
    if old:
        check(
            prior
            and old["packets"][1] == prior["prefixes_sha256"]
            and old.get("anchor_sha256", first["sha256"]) == first["sha256"],
            "history anchor changed",
        )
    if not helper:
        return old or {"status": "exact_only"}
    if not prior:
        return {"status": "missing_anchor"}
    if not all(p.get("requests") for p in (packet, anchor)):
        return old or {"status": "incomplete_sessions"}
    helper = Path(helper).resolve(strict=True)
    binary = digest(helper.read_bytes())
    check(
        proof["helper_sha256"] == binary,
        "history replay binary differs from current packet",
    )
    if prior["helper_sha256"] != binary:
        return old or {"status": "incompatible_replay"}
    keys = ("public", "strong", "fast")
    if any(proof[k] != prior[k] for k in keys):
        return old or {"status": "incompatible_models"}
    if hasattr(ledger, "path"):
        for data, workspace in (
            (packet, ledger.path.parent),
            (anchor, witness.get("workspace", ledger.path.parent)),
        ):
            client = replay_export.client_path(
                workspace, data["delivery_replay"]["prefixes_sha256"]
            )
            if client.is_file():
                data["_declared_user_agent"] = client.read_text(encoding="utf-8")
    ordered = [witness, *(e for e in events if e is not witness)]
    original, docs = references(ledger, ordered, closed, parent)
    if original["cases"].keys() != parent["cases"].keys() or any(
        original["cases"][t]["controls"] != v["controls"]
        for t, v in parent["cases"].items()
    ):
        return old or {"status": "incomparable_tasks"}
    if prior["prefixes_sha256"] == proof["prefixes_sha256"]:
        return {"status": "single_packet"}
    args = [proof[k] for k in keys]
    policies = docs
    for doc in policies.values():
        require_isolated(doc, args[0])
    candidates = {
        k: proof["routes"][k]
        for k in sorted(set(eligible) & proof["routes"].keys())
        if k not in policies
    }
    return {
        "status": "compared",
        "helper_sha256": binary,
        "packet_sha256": packet_sha,
        "anchor_sha256": first["sha256"],
        "packets": [proof["prefixes_sha256"], prior["prefixes_sha256"]],
        "requests": len(packet["requests"]),
        **_update(parent, packet, policies, candidates, helper, original, anchor, old),
    }
