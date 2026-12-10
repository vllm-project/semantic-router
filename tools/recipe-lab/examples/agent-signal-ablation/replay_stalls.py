"""Find next-turn escalation opportunities in DSH stdout event logs."""

if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
from pathlib import Path

from recipe_lab.adapters.tool_stall import ToolWindow


def opportunities(events):
    window = ToolWindow()
    pending = {}
    step = None
    for event in events:
        kind = event.get("type")
        if kind == "session":
            window = ToolWindow()
            pending.clear()
        elif kind == "status" and event.get("phase") == "step_start":
            if window.trigger and not pending:
                yield step
            window.trigger = False
            step = event["step"]
        elif kind == "tool_call":
            command = (
                (event.get("input") or {}).get("command")
                if event.get("tool") == "bash"
                else None
            )
            pending[event["callId"]] = (
                command.strip() if isinstance(command, str) else ""
            )
        elif kind == "tool_result":
            command = pending.pop(event.get("callId"), "")
            result = event.get("result")
            window.observe(command, result.strip() if isinstance(result, str) else "")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.logs:
        with path.open(encoding="utf-8") as source:
            steps = list(
                opportunities(json.loads(line) for line in source if line.strip())
            )
        print(json.dumps({"log": str(path), "after_steps": steps}))


if __name__ == "__main__":
    main()
