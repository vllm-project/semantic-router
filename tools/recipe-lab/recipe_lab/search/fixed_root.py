"""Reproduce one fixed-root slot using its enrolled tree and its own closed trials."""

from pathlib import Path

from recipe_lab.core.loop_evidence import check, digest, pinned_file
from recipe_lab.evidence import decision_summary
from recipe_lab.evidence.schedule_io import parse
from recipe_lab.search import (
    allocator,
    mode_control,
    parameter_space,
    search_state,
    search_tree,
)


def pin(ledger, report, protocol_path):
    ref = parse(protocol_path.read_bytes())["tree"]
    check(
        ref and ref["sha256"] == report["comparison"]["tree_sha256"],
        "fixed-root tree_guided requires a pinned search tree",
    )
    parent = ledger.measure(report["based_on"])
    fixed = {
        "parent": report["based_on"],
        "config_sha256": parent["config_sha256"],
        "path": str((protocol_path.parent / ref["file"]).resolve()),
        "sha256": ref["sha256"],
        "allocator_version": allocator.VERSION,
        "tasks": sorted(
            t["task"]
            for t in report["target_development"]["tasks_by_instruction"].values()
        ),
        "classes": {
            a["class_id"]: a["config_sha256"]
            for a in report["target_development"]["actions"]
            if a["class_id"] in report["comparison"]["shared_class_representatives"]
        },
    }
    _load(fixed)
    return fixed


def _load(fixed):
    path = Path(fixed["path"])
    tree = parse(pinned_file(path.parent, path.name, fixed["sha256"]))
    root = tree["root"]
    check(
        tree.get("schema") == search_tree.SCHEMA
        and fixed["allocator_version"] == allocator.VERSION
        and root.get("record_id") == fixed["parent"]
        and root.get("config_sha256") == fixed["config_sha256"],
        "pinned allocator tree differs from measured parent",
    )
    return tree


def decide(ledger, folder, enrollment, *, slot=None):
    fixed = enrollment["fixed_tree"]
    tree = _load(fixed)
    by_class = {}
    for family in tree["root"]["families"]:
        for node in family["classes"]:
            eligible = [
                c
                for c in parameter_space.coordinates(node)
                if c.get("config_sha256")
                and fixed["classes"].get(c["class_id"]) == c["config_sha256"]
            ]
            if not eligible:
                node["stage_exclusion"] = "outside_enrolled_behaviors"
            else:
                if len(eligible) != len(parameter_space.coordinates(node)):
                    node["coordinates"] = eligible
                for coord in eligible:
                    by_class[coord["class_id"]] = node
    check(by_class, "tree has no enrolled candidates")
    for index, name in enumerate(enrollment["methods"]["tree_guided"]):
        path = folder / (name + ".closed.json")
        if name == slot or (slot is None and not path.is_file()):
            break
        check(path.is_file(), "previous trial slot is still open")
        closed = parse(path.read_bytes())
        card_path = Path(closed["card_path"])
        raw = card_path.read_bytes()
        check(
            digest(raw) == closed["card_sha256"]
            and closed["enrollment"] == enrollment["enrollment"],
            "previous allocator trial changed",
        )
        card = parse(raw)
        summary = decision_summary.summarize(ledger, card_path)
        check(
            summary["study"] == name
            and summary["complete"]
            and summary["candidate_sha256"] == closed["candidate_sha256"]
            and summary["decision"] == closed["status"],
            "closed allocator outcome changed",
        )
        key = card["tree_node"]["class_id"]
        node = by_class[key]
        trial = search_tree._study(summary, card)
        trial.update(
            class_id=key,
            family=node["family"],
            order=index,
            order_source="method_slot",
            parameter_key=node["parameter_key"],
            parameter_value=node["representative"],
            reward=search_tree._reward(summary, ledger.measure(fixed["parent"])),
        )
        node["trials"].append(trial)
        search_tree._aggregate(node)
        node["untried"] = False
        node["stage_exclusion"] = "executed_slot"
    else:
        return {"status": "budget_exhausted"}
    state = search_state.build(tree)
    mode = mode_control.diagnose(
        state, mode_control.previous_from_tree(tree), tree=tree
    )
    return {
        "schema": "recipe-lab-decide-v1",
        "study": name,
        "mode": mode,
        "receipt": allocator.select(tree, state, mode),
    }


def verify(ledger, folder, enrollment, card, candidate, slot):
    fixed = enrollment.get("fixed_tree")
    check(
        fixed
        and card
        and card["schema"] == "recipe-lab-schedule-v3"
        and card["study"] == slot
        and card["based_on"] == fixed["parent"]
        and card["tree_node"].get("config_sha256") == candidate
        and fixed["classes"].get(card["tree_node"]["class_id"]) == candidate,
        "tree_guided requires a v3 card bound to its enrolled tree, parent and edit",
    )
    expected = decide(ledger, folder, enrollment, slot=slot)["receipt"]
    check(
        expected == card["allocator_receipt"],
        "trial differs from fixed-root allocator decision",
    )
