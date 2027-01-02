"""The agent scenario: answers like a model driving an agent harness, so a
harness's own check (`vllm-sr connect <harness> --check`) can run its tool round
trip through the Router with no model behind it.

- A request whose last message is a tool result is answered with that result's
  text, so a harness that ran `cat vsr-check.txt` gets the file's token back.
- A request with tools whose user messages ask to run a shell command in
  backticks is answered with a call to the harness's own shell tool, its
  arguments built from that tool's JSON schema.
- A request with tools that says "Use the tool" (the Dashboard's and connect's
  probes) is answered with a call to its first tool.
- A request to reply with OK gets OK; anything else gets a reply that says it
  comes from the mock.
"""

import json
import re

MOCK_REPLY = (
    "A mock answer from the provider mocker's agent scenario; no model is behind it."
)
OK_REQUEST = re.compile(r"\breply\b.*\bOK\b", re.I)

SHELL_NAMES = (
    "bash",
    "Bash",
    "exec_command",
    "exec",
    "shell",
    "run_command",
    "run_shell_command",
    "execute_command",
    "terminal",
    "run_terminal_cmd",
)
COMMAND_KEYS = ("command", "cmd", "CommandLine", "commandLine", "script", "commands")
SHELL_REQUEST = re.compile(r"Run the shell command `([^`]+)`")


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(text_of(part) for part in content)
    if isinstance(content, dict):
        return text_of(content.get("text") or content.get("content") or "")
    return ""


def tool_spec(tool) -> dict:
    if not isinstance(tool, dict):
        return {}
    return tool.get("function") or tool


def shell_tool(tools) -> dict | None:
    specs = [tool_spec(tool) for tool in tools]
    by_name = {spec.get("name"): spec for spec in specs if spec.get("name")}
    for name in SHELL_NAMES:
        if name in by_name:
            return by_name[name]
    for spec in specs:
        if re.search(r"bash|shell|exec|command|terminal", str(spec.get("name")), re.I):
            return spec
    return None


def arguments_for(spec: dict, command: str) -> dict:
    """The shell tool's arguments for command, with each other required field
    given a harmless value of its type."""
    schema = spec.get("parameters") or spec.get("input_schema") or {}
    props = schema.get("properties") or {}
    args = {}
    key = next((name for name in COMMAND_KEYS if name in props), None)
    if key is None:
        key = next(
            (name for name in props if re.search(r"command|cmd", name, re.I)), None
        )
    if key is None and props:
        key = next(iter(props))
    if key is not None:
        args[key] = (
            [command] if (props.get(key) or {}).get("type") == "array" else command
        )
    for name in schema.get("required") or []:
        if name in args:
            continue
        prop = props.get(name) or {}
        kind = prop.get("type")
        if "enum" in prop:
            args[name] = prop["enum"][0]
        elif kind == "boolean":
            args[name] = False
        elif kind in ("integer", "number"):
            args[name] = 30000 if re.search(r"time|ms|wait", name, re.I) else 1
        elif kind == "array":
            args[name] = []
        elif kind == "object":
            args[name] = {}
        elif re.search(r"cwd|dir|path", name, re.I):
            args[name] = "."
        else:
            args[name] = "Show the check file"
    return args


def agent_message(req) -> tuple[dict, str, tuple[int, int]]:
    messages = req.messages
    last = messages[-1] if messages else None
    if last is not None and last.role == "tool":
        content = text_of(last.content).strip() or "done"
        return {"role": "assistant", "content": content}, "stop", (60, 10)
    tools = req.tools or []
    asked = " ".join(text_of(m.content) for m in messages if m.role == "user")
    command = SHELL_REQUEST.search(asked)
    spec = shell_tool(tools) if tools and command else None
    arguments: dict = {}
    if spec is not None:
        arguments = arguments_for(spec, command.group(1))
    elif tools and "Use the tool" in asked:
        spec = tool_spec(tools[0])
    if spec is not None and spec.get("name"):
        call = {
            "id": "call_fixture_agent",
            "type": "function",
            "function": {"name": spec["name"], "arguments": json.dumps(arguments)},
        }
        return (
            {"role": "assistant", "content": None, "tool_calls": [call]},
            "tool_calls",
            (50, 10),
        )
    content = "OK" if OK_REQUEST.search(asked) else MOCK_REPLY
    return {"role": "assistant", "content": content}, "stop", (30, len(content.split()))
