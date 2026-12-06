"""Export and merge workspace casebook cards without rewriting evidence silently."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

from recipe_lab.core.loop_evidence import check, digest

CASEBOOK_FILE = "casebook.jsonl"


def _read_jsonl(path):
    cards = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            card = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid casebook line {number}: {error}") from error
        check(isinstance(card, dict), f"casebook line {number} is not an object")
        cards.append(card)
    return cards


def _validate(card):
    check(
        isinstance(card.get("id"), str) and card["id"].strip(),
        "casebook card needs an id",
    )
    check(
        isinstance(card.get("title"), str) and card["title"].strip(),
        "casebook card needs a title",
    )
    check(
        isinstance(card.get("tags"), list)
        and card["tags"]
        and all(isinstance(tag, str) and tag.strip() for tag in card["tags"]),
        "casebook card needs tags",
    )
    check(
        isinstance(card.get("applies_when"), str) and card["applies_when"].strip(),
        "casebook card needs applies_when",
    )
    check(
        isinstance(card.get("verify"), str) and card["verify"].strip(),
        "casebook card needs verify",
    )
    check(
        isinstance(card.get("card_sha256"), str)
        or isinstance(card.get("historical_evidence_sha256"), list),
        "casebook card needs evidence hashes",
    )
    outcome = card.get("outcome") or {}
    if isinstance(outcome, dict) and outcome.get("decision") == "drop":
        check(
            card.get("rules_out") and card.get("reopen_if"),
            "a drop card needs rules_out and reopen_if",
        )
    return card


def _rules_out(value):
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    if (
        isinstance(value, list)
        and value
        and all(isinstance(item, str) and item.strip() for item in value)
    ):
        return [item.strip() for item in value]
    return None


def _predicted_change(summary, detail):
    """The predicted change: prediction_detail first, then the v2 string."""
    if isinstance(detail, dict):
        expected = detail.get("expected_change")
        if isinstance(expected, str) and expected.strip():
            return expected.strip()
    prediction = summary.get("prediction")
    if isinstance(prediction, str) and prediction.strip():
        return prediction.strip()
    return None


def _observed_change(summary):
    """The observed prefix change counts recorded by the decision summary."""
    fixed = summary.get("fixed_prefixes")
    if not isinstance(fixed, dict):
        return None
    rows = {
        task: {key: row.get(key) for key in ("observed", "unknown", "changed")}
        for task, row in fixed.items()
        if isinstance(row, dict)
    }
    return rows or None


def _record_card(summary):
    detail = summary.get("prediction_detail")
    detail = detail if isinstance(detail, dict) else None
    action = summary.get("action")
    action = action if isinstance(action, dict) else {}
    action_name = action.get("action")
    tree = summary.get("tree_node")
    tree = tree if isinstance(tree, dict) else {}
    family = tree.get("family") or action_name or "unknown family"
    class_id = tree.get("class_id")
    applies = f"parent={summary.get('parent_config_sha256')}; family={family}"
    if class_id:
        applies += f"; class={class_id}"
    if action_name:
        applies += f"; action={action_name}"
    rules_out = _rules_out(summary.get("rules_out"))
    reopen_if = summary.get("reopen_if") or summary.get("reopen_when")
    decision = summary["decision"]
    if decision == "drop" and not (rules_out and reopen_if):
        return None
    card_sha = summary.get("card_sha256")
    case_id = f"study:{summary['study']}"
    if isinstance(card_sha, str) and card_sha:
        case_id = f"study:{summary['study']}:{card_sha[:12]}"
    return {
        "id": case_id,
        "study": summary["study"],
        "title": f"{summary['study']} {decision} on {family}",
        "tags": [tag for tag in (family, summary["explanation_class"]) if tag],
        "outcome": {"decision": decision, "reason": summary.get("reason")},
        "explanation_class": summary["explanation_class"],
        "hypotheses": summary.get("hypotheses"),
        "predicted_change": _predicted_change(summary, detail),
        "observed_change": _observed_change(summary),
        "applies_when": applies,
        "limitations": (
            summary.get("limitations")
            or "Single development study; transfer requires independent tasks."
        ),
        "verify": reopen_if or "Repeat the discriminating task with the same controls.",
        "rules_out": rules_out,
        "reopen_if": reopen_if,
        "tree_node": summary.get("tree_node"),
        "allocator_receipt": summary.get("allocator_receipt"),
        "prediction_detail": detail,
        "card_sha256": card_sha,
    }


def record(workspace, summary):
    """Append one completed reflection card to the workspace casebook."""
    explanation = summary.get("explanation_class")
    if (
        not summary.get("complete")
        or not isinstance(explanation, str)
        or not explanation
    ):
        return None
    card = _record_card(summary)
    if card is None:
        return None
    check(
        isinstance(card.get("card_sha256"), str) and card["card_sha256"],
        "casebook card needs a card digest",
    )
    path = Path(workspace) / CASEBOOK_FILE
    existing = _read_jsonl(path) if path.is_file() else []
    if any(
        item.get("study") == card["study"]
        and item.get("card_sha256") == card["card_sha256"]
        for item in existing
    ):
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(card, sort_keys=True, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return card


def export(workspace, output):
    path = Path(workspace) / CASEBOOK_FILE
    check(path.is_file(), "workspace casebook is missing")
    cards = [_validate(card) for card in _read_jsonl(path)]
    ids = [card["id"] for card in cards]
    check(len(ids) == len(set(ids)), "workspace casebook repeats a case id")
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(
            json.dumps(card, sort_keys=True, ensure_ascii=False) + "\n"
            for card in cards
        ),
        encoding="utf-8",
    )
    return {
        "schema": "recipe-lab-casebook-export-v1",
        "cards": len(cards),
        "output": str(target),
        "output_sha256": digest(target.read_bytes()),
    }


def merge(input_path, cases_path, *, apply=False, expect_sha256=None):
    input_path, cases_path = Path(input_path), Path(cases_path)
    check(cases_path.is_file(), f"repository cases file not found: {cases_path}")
    incoming = [_validate(card) for card in _read_jsonl(input_path)]
    incoming_ids = [card["id"] for card in incoming]
    check(
        len(incoming_ids) == len(set(incoming_ids)),
        "casebook merge input repeats a case id",
    )
    current_raw = cases_path.read_bytes()
    current = json.loads(current_raw)
    check(isinstance(current, list), "repository cases must be a list")
    known = {card.get("id") for card in current}
    conflicts = [card for card in incoming if card.get("id") in known]
    check(not conflicts, "casebook merge would duplicate a case id")
    merged = current + incoming
    if not apply:
        return {
            "schema": "recipe-lab-casebook-merge-v1",
            "applied": False,
            "incoming": len(incoming),
            "existing": len(current),
            "added": [card["id"] for card in incoming],
            "conflicts": [],
            "cases_sha256": digest(current_raw),
        }
    check(expect_sha256, "casebook merge apply needs --expect-sha256")
    check(
        digest(current_raw) == expect_sha256,
        "repository cases changed since review",
    )
    cases_path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        dir=cases_path.parent, prefix=".casebook-", suffix=".json"
    )
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            json.dump(merged, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(temporary, cases_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {
        "schema": "recipe-lab-casebook-merge-v1",
        "applied": True,
        "incoming": len(incoming),
        "existing": len(current),
        "added": [card["id"] for card in incoming],
        "conflicts": [],
        "previous_sha256": digest(current_raw),
        "cases_sha256": digest(cases_path.read_bytes()),
    }
