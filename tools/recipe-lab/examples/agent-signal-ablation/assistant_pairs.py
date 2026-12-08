"""Build local /v1/decisions input pairs from a single-task DSH session."""

import argparse
import json
from pathlib import Path

import yaml
from generate import DIFFICULTY, PHASE, named, signal

OPENING_MESSAGES = 2


def text_parts(message):
    return "\n".join(p["text"] for p in message["content"] if p["type"] == "text")


def last_action(message):
    parts = [text_parts(message)]
    for part in message["content"]:
        if part["type"] != "tool-call":
            continue
        arguments = part.get("arguments", {})
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                arguments = {}
        description = (
            arguments.get("description", "") if isinstance(arguments, dict) else ""
        )
        parts.append(f"{part['name']} {description}".strip())
    return "\n".join(parts).strip().encode()[-1024:].decode(errors="ignore")


def pairs(events, questions):
    # DSH records the opening user messages after step/start. Snapshot immediately
    # before each assistant response so its action cannot enter its own input.
    users = []
    tools = b""
    previous = ""
    step = 0
    for event in events:
        kind = event["type"]
        if kind == "user/message":
            if step:
                raise ValueError("Expected a single task with no later user messages")
            users.append(text_parts(event["data"]))
        elif kind == "tool/result":
            result = text_parts(event["data"]["message"])
            tools = (tools + b"\n" + result.encode())[-8192:]
        elif kind == "assistant/message":
            if len(users) != OPENING_MESSAGES or not users[0].strip():
                raise ValueError("Expected task text followed by a runtime snapshot")
            step += 1
            task = users[0].encode()[:6144].decode(errors="ignore")
            state = {
                "task": task,
                "recent_results": tools.decode(errors="ignore").strip(),
            }
            enriched = dict(state)
            if previous:
                enriched["previous_action"] = previous
            yield {
                "step": step,
                "control": {"state": state, "questions": questions},
                "assistant": {"state": enriched, "questions": questions},
            }
            previous = last_action(event["data"]["message"])
    if not step:
        raise ValueError("No assistant responses in session")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("session", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--recipe", default="default")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    recipe = named(config["recipes"], args.recipe)
    questions = {name: signal(recipe, name)["question"] for name in (DIFFICULTY, PHASE)}
    with args.session.open(encoding="utf-8") as source:
        rows = list(pairs(map(json.loads, source), questions))
    with args.output.open("x", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
