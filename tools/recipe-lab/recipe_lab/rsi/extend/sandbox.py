"""Run untrusted plugin code in a child process with hard limits.

Layers, outermost first: an optional ``wrapper`` command (for example ``bwrap``
or ``docker run``) the operator supplies for real isolation; resource limits
(CPU, memory, file size, process count); a cleared environment and an empty
working directory; and, inside the child, an audit hook that refuses network,
process creation, and file access outside the temp dir. The hook is a strong
guard against accidents and naive abuse, not a proof against a determined
attacker; use ``wrapper`` when the code is not at least semi-trusted.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from typing import Any

MAX_OUTPUT_BYTES = 2_000_000
MARK = "@@RSI_PLUGIN_RESULT@@"


class SandboxError(RuntimeError):
    pass


_DETECTED: list[str] | None = None


def isolation_wrapper() -> list[str]:
    """A command prefix giving the child its own empty network namespace, or ``[]``.

    Tries ``bwrap`` (no network, read-only filesystem), then ``unshare``. The
    in-process audit hook still applies on top, so this adds a kernel-level
    network cut that a plugin cannot undo from inside Python.
    """
    global _DETECTED
    if _DETECTED is not None:
        return _DETECTED
    candidates = [
        [
            "bwrap",
            "--unshare-all",
            "--die-with-parent",
            "--ro-bind",
            "/",
            "/",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
        ],
        ["unshare", "--net", "--pid", "--fork"],
        ["unshare", "--map-root-user", "--net", "--pid", "--fork"],
    ]
    for c in candidates:
        try:
            r = subprocess.run(
                [*c, "true"], capture_output=True, timeout=5, check=False
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode == 0:
            _DETECTED = c
            return c
    _DETECTED = []
    return _DETECTED


_RUNNER = r"""
import json, os, resource, sys
spec = json.loads(sys.stdin.readline())
cpu, mem = spec["cpu"], spec["mem_mb"] * 1024 * 1024
resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
resource.setrlimit(resource.RLIMIT_NPROC, (0, 0)) if spec.get("no_proc", True) else None
root = os.path.realpath(os.getcwd())
sysroots = tuple(os.path.realpath(p) for p in set(sys.path) if p)
sysroots += (os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix))
BAD = {"socket.connect", "socket.bind", "socket.getaddrinfo", "subprocess.Popen", "os.system",
       "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty", "ctypes.dlopen",
       "os.remove", "os.rename", "os.rmdir", "os.mkdir", "shutil.rmtree", "os.symlink", "os.chmod"}
def hook(event, args):
    if event in BAD or event.startswith("os.exec") or event.startswith("os.spawn"):
        raise RuntimeError("blocked: " + event)
    if event == "open":
        path, mode = args[0], (args[1] or "r")
        if isinstance(path, int):
            return
        p = os.path.realpath(os.fspath(path))
        write = any(c in str(mode) for c in "wax+")
        if write and not p.startswith(root):
            raise RuntimeError("blocked write: " + p)
        if not write and not (p.startswith(root) or p.startswith(sysroots)):
            raise RuntimeError("blocked read: " + p)
sys.addaudithook(hook)
src = spec["source"]
ns = {"__name__": "rsi_plugin"}
exec(compile(src, "plugin.py", "exec"), ns)
fn = ns.get("propose")
if not callable(fn):
    raise RuntimeError("plugin defines no propose(request)")
out = fn(spec["request"])
sys.stdout.write("\n" + spec["mark"] + json.dumps(out) + "\n")
"""


def run_plugin(
    source: str,
    request: dict[str, Any],
    *,
    timeout: float = 20.0,
    mem_mb: int = 1024,
    wrapper: Sequence[str] | None = None,
    require_isolation: bool = False,
) -> list[dict[str, Any]]:
    """``wrapper=None`` auto-detects kernel isolation; ``require_isolation`` refuses without it."""
    if wrapper is None:
        wrapper = isolation_wrapper()
    if require_isolation and not wrapper:
        raise SandboxError(
            "no kernel isolation available (bwrap or unshare); refusing untrusted code"
        )
    spec = {
        "source": source,
        "request": request,
        "cpu": int(timeout) + 1,
        "mem_mb": mem_mb,
        "mark": MARK,
    }
    with tempfile.TemporaryDirectory(prefix="rsi-plugin-") as tmp:
        cmd = [*wrapper, sys.executable, "-I", "-S", "-c", _RUNNER]
        try:
            proc = subprocess.run(
                cmd,
                input=json.dumps(spec) + "\n",
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmp,
                env={"PYTHONHASHSEED": "0"},
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            raise SandboxError(f"timeout after {timeout}s") from e
    if proc.returncode != 0:
        tail = (proc.stderr or "").strip().splitlines()[-3:]
        raise SandboxError("plugin failed: " + " | ".join(tail))
    out = proc.stdout
    if len(out) > MAX_OUTPUT_BYTES:
        raise SandboxError("output too large")
    idx = out.rfind(MARK)
    if idx < 0:
        raise SandboxError("plugin produced no result")
    try:
        res = json.loads(out[idx + len(MARK) :].strip())
    except json.JSONDecodeError as e:
        raise SandboxError(f"result is not JSON: {e}") from e
    if not isinstance(res, list):
        raise SandboxError("propose() must return a list")
    return res
