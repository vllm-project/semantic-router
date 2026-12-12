"""Mark the first stalled step in a chat prefix for a paired routing study."""

import json
from collections import deque
from hashlib import sha256

KEY = "swe_tool_stalled"
WINDOW = 9
MAX_COMMANDS = 3


def _text(content):
    if isinstance(content, str):
        return content.strip()
    if not isinstance(content, list) or not all(
        isinstance(part, dict)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
        for part in content
    ):
        return ""
    return "\n".join(part["text"] for part in content).strip()


def _command(call):
    function = call.get("function")
    if not isinstance(function, dict) or function.get("name") != "bash":
        return ""
    arguments = function.get("arguments")
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return ""
    command = arguments.get("command") if isinstance(arguments, dict) else None
    return command.strip() if isinstance(command, str) else ""


class ToolWindow:
    """Fire once per uninterrupted run of matching observations."""

    def __init__(self):
        self.commands = deque(maxlen=WINDOW)
        self.previous = None
        self.fired = False
        self.trigger = False

    def observe(self, command, result):
        digest = sha256(result.encode()).digest() if command and result else None
        if digest is None or digest != self.previous:
            self.commands.clear()
            self.previous = digest
            self.fired = False
            self.trigger = False
        if digest is None:
            return
        self.commands.append(command)
        if (
            not self.fired
            and len(self.commands) == WINDOW
            and len(set(self.commands)) <= MAX_COMMANDS
        ):
            self.trigger = True
            self.fired = True


def stalled(messages):
    """Join completed calls by ID. Replaying a request gives the same result."""
    if not isinstance(messages, list):
        return False
    window = ToolWindow()
    pending = {}
    for message in messages:
        role = message.get("role") if isinstance(message, dict) else None
        if role == "assistant":
            # The previous batch's routing opportunity has passed.
            window.trigger = False
            calls = message.get("tool_calls")
            if pending or not isinstance(calls, list) or not calls:
                window = ToolWindow()
            pending.clear()
            for call in calls if isinstance(calls, list) else []:
                if isinstance(call, dict) and isinstance(call.get("id"), str):
                    pending[call["id"]] = _command(call)
        elif role == "tool":
            call_id = message.get("tool_call_id")
            command = pending.pop(call_id, "") if isinstance(call_id, str) else ""
            window.observe(command, _text(message.get("content")))
        else:
            pending.clear()
            window = ToolWindow()
    return not pending and window.trigger


def annotate_chat(payload):
    """Return the outgoing request with the experiment's reserved metadata derived locally."""
    metadata = dict(payload.get("metadata") or {})
    metadata.pop(KEY, None)
    if stalled(payload.get("messages")):
        metadata[KEY] = "true"
    result = dict(payload)
    if metadata:
        result["metadata"] = metadata
    else:
        result.pop("metadata", None)
    return result
