"""Path addressing for recipe documents.

Grammar: ``key(.key)*`` where a key may carry one selector:

* ``[name=value]``  list of mappings, match on ``name``
* ``[index]``       list position
* ``[key=value]``   dict member (for keys that contain dots or slashes)
* ``[field=value]`` list of mappings, match on any other field (e.g. ``model``);
  a missing item is appended when the path is written

Dots inside brackets are part of the selector value.
"""

from __future__ import annotations

from typing import Any

Segment = tuple[str, "str | int | tuple[str, str] | None"]


def parse_path(path: str) -> list[Segment]:
    parts: list[str] = []
    buf: list[str] = []
    depth = 0
    for ch in path:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "." and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    parts.append("".join(buf))

    out: list[Segment] = []
    for part in parts:
        if not part:
            raise ValueError(f"empty segment in path {path!r}")
        if part.endswith("]") and "[" in part:
            key, sel = part[:-1].split("[", 1)
            if sel.startswith("key="):
                out.append((key, ("key", sel[len("key=") :])))
            elif sel.startswith("name="):
                out.append((key, sel[len("name=") :]))
            elif "=" in sel:
                field, value = sel.split("=", 1)
                out.append((key, ("by:" + field, value)))
            else:
                out.append((key, int(sel)))
        else:
            out.append((part, None))
    return out


def _select(container: Any, key: str, sel: "str | int | None") -> Any:
    if not isinstance(container, dict) or key not in container:
        raise KeyError(key)
    node = container[key]
    if sel is None:
        return node
    if isinstance(sel, tuple) and sel[0].startswith("by:"):
        field = sel[0][3:]
        for item in node if isinstance(node, list) else []:
            if isinstance(item, dict) and str(item.get(field)) == sel[1]:
                return item
        raise KeyError(f"{key}[{field}={sel[1]}]")
    if isinstance(sel, tuple):
        if not isinstance(node, dict) or sel[1] not in node:
            raise KeyError(f"{key}[key={sel[1]}]")
        return node[sel[1]]
    if not isinstance(node, list):
        raise KeyError(f"{key} is not a list")
    if isinstance(sel, int):
        return node[sel]
    for item in node:
        if isinstance(item, dict) and item.get("name") == sel:
            return item
    raise KeyError(f"{key}[name={sel}]")


def get_path(document: dict[str, Any], path: str) -> Any:
    node: Any = document
    for key, sel in parse_path(path):
        node = _select(node, key, sel)
    return node


def set_path(document: dict[str, Any], path: str, value: Any) -> None:
    """Set ``path`` in place. Missing plain-key parents are created.

    Raises KeyError/IndexError when a selector does not resolve; callers
    decide whether that is a hard error.
    """
    segments = parse_path(path)
    node: Any = document
    for key, sel in segments[:-1]:
        if (
            isinstance(node, dict)
            and key not in node
            and (
                sel is None or (isinstance(sel, tuple) and not sel[0].startswith("by:"))
            )
        ):
            node[key] = {}
        if isinstance(sel, tuple) and sel[0].startswith("by:"):
            items = node.setdefault(key, [])
            field = sel[0][3:]
            if not any(
                isinstance(i, dict) and str(i.get(field)) == sel[1] for i in items
            ):
                items.append({field: sel[1]})
        elif isinstance(sel, tuple):
            node[key].setdefault(sel[1], {})
        node = _select(node, key, sel)
    key, sel = segments[-1]
    if not isinstance(node, dict):
        raise KeyError(key)
    if sel is None:
        node[key] = value
        return
    if isinstance(sel, tuple) and not sel[0].startswith("by:"):
        node.setdefault(key, {})[sel[1]] = value
        return
    if isinstance(sel, tuple):
        raise KeyError("set the field of a [field=value] item, not the item")
    target = _select(node, key, None)
    if isinstance(sel, int):
        target[sel] = value
        return
    for i, item in enumerate(target):
        if isinstance(item, dict) and item.get("name") == sel:
            target[i] = value
            return
    raise KeyError(f"{key}[name={sel}]")
