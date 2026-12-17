"""Cross-process coordination for local container stack lifecycle operations."""

from __future__ import annotations

import grp
import hashlib
import json
import os
import pwd
import signal
import stat
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path

try:
    import fcntl
except ImportError:  # pragma: no cover - native Windows local serve is unsupported.
    fcntl = None  # type: ignore[assignment]

from cli.consts import SUPPORTED_CONTAINER_RUNTIMES
from cli.pending_activation import HEARTBEAT_SECONDS, SERVE_WAITING, process_start_ticks
from cli.runtime_stack import normalize_stack_name

_PRIVATE_DIRECTORY_MODE = 0o700
_PRIVATE_FILE_MODE = 0o600
_TAKEOVER_TIMEOUT_SECONDS = 5.0
_MAX_OWNER_BYTES = 4096


class RuntimeLifecycleLockError(RuntimeError):
    """Raised when a local stack lifecycle operation cannot be serialized."""


@dataclass
class RuntimeLifecycleLock:
    """Owned file-lock token for one container runtime and stack identity."""

    runtime: str
    stack_name: str
    lock_path: Path
    _directory_fd: int
    _lock_fd: int
    _closed: bool = False

    def __enter__(self) -> RuntimeLifecycleLock:
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if fcntl is not None:
                os.ftruncate(self._lock_fd, 0)
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
        finally:
            try:
                os.close(self._lock_fd)
            finally:
                os.close(self._directory_fd)


def acquire_runtime_lifecycle_lock(
    *,
    runtime: str,
    stack_name: str,
    timeout_seconds: float = 0.0,
    lock_root: str | Path | None = None,
    command: str = "vllm-sr lifecycle",
    state: str = "active",
    heartbeat_path: str | Path | None = None,
    take_over_waiting: bool = False,
) -> RuntimeLifecycleLock:
    """Acquire the host-wide mutation lock for one local runtime stack."""

    if fcntl is None:
        raise RuntimeLifecycleLockError(
            "Local runtime lifecycle coordination requires a POSIX host."
        )
    if timeout_seconds < 0:
        raise ValueError("Runtime lifecycle lock timeout must not be negative")

    normalized_runtime = Path(str(runtime).strip()).name.lower()
    if normalized_runtime not in SUPPORTED_CONTAINER_RUNTIMES:
        raise ValueError(f"Unsupported container runtime: {runtime}")
    normalized_stack = normalize_stack_name(stack_name)
    lock_directory = (
        Path(lock_root).expanduser()
        if lock_root is not None
        else _default_lock_directory()
    )
    if not lock_directory.is_absolute():
        raise RuntimeLifecycleLockError(
            "The runtime lifecycle lock directory must be absolute."
        )

    directory_fd = _open_private_directory(lock_directory)
    lock_fd = -1
    digest = hashlib.sha256(
        f"{normalized_runtime}\0{normalized_stack}".encode()
    ).hexdigest()
    lock_name = f"{digest}.lock"
    lock_path = lock_directory / lock_name
    try:
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        flags |= getattr(os, "O_CLOEXEC", 0)
        try:
            lock_fd = os.open(lock_name, flags, _PRIVATE_FILE_MODE, dir_fd=directory_fd)
        except OSError as error:
            raise RuntimeLifecycleLockError(
                "The runtime lifecycle lock cannot be opened safely."
            ) from error
        info = os.fstat(lock_fd)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1
            or info.st_uid != os.geteuid()
        ):
            raise RuntimeLifecycleLockError(
                "The runtime lifecycle lock must be a private regular file."
            )
        os.fchmod(lock_fd, _PRIVATE_FILE_MODE)
        os.set_inheritable(lock_fd, False)
        _acquire_file_lock(
            lock_fd,
            timeout_seconds=timeout_seconds,
            runtime=normalized_runtime,
            stack_name=normalized_stack,
            take_over_waiting=take_over_waiting,
        )
        owner = {
            "pid": os.getpid(),
            "command": command,
            "state": state,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "start_ticks": process_start_ticks(os.getpid()),
            "heartbeat_path": str(heartbeat_path) if heartbeat_path else None,
        }
        encoded = json.dumps(owner).encode("utf-8")
        os.ftruncate(lock_fd, 0)
        os.pwrite(lock_fd, encoded, 0)
        return RuntimeLifecycleLock(
            runtime=normalized_runtime,
            stack_name=normalized_stack,
            lock_path=lock_path,
            _directory_fd=directory_fd,
            _lock_fd=lock_fd,
        )
    except Exception:
        if lock_fd >= 0:
            os.close(lock_fd)
        os.close(directory_fd)
        raise


def _acquire_file_lock(
    lock_fd: int,
    *,
    timeout_seconds: float,
    runtime: str,
    stack_name: str,
    take_over_waiting: bool,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    attempted_takeover = False
    while True:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError as error:
            if take_over_waiting and not attempted_takeover:
                attempted_takeover = True
                if _stop_waiting_holder(lock_fd):
                    deadline = time.monotonic() + _TAKEOVER_TIMEOUT_SECONDS
                    continue
            if time.monotonic() >= deadline:
                raise RuntimeLifecycleLockError(
                    f"Stack {stack_name!r} on {runtime} has another lifecycle "
                    "operation in progress. "
                    f"{_holder_message(lock_fd, take_over_waiting)}"
                ) from error
            time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))


def _read_owner(lock_fd: int) -> dict | None:
    try:
        owner = json.loads(os.pread(lock_fd, _MAX_OWNER_BYTES, 0))
    except (OSError, ValueError):
        return None
    return owner if isinstance(owner, dict) else None


def _waiting_heartbeat(owner: dict) -> bool:
    path = owner.get("heartbeat_path")
    pid = owner.get("pid")
    start_ticks = owner.get("start_ticks")
    if not isinstance(path, str) or not Path(path).is_absolute():
        return False
    if not isinstance(pid, int) or not isinstance(start_ticks, int):
        return False
    if process_start_ticks(pid) != start_ticks:
        return False
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        try:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.geteuid()
                or info.st_size > _MAX_OWNER_BYTES
                or time.time() - info.st_mtime > 3 * HEARTBEAT_SECONDS
            ):
                return False
            heartbeat = json.loads(os.read(fd, _MAX_OWNER_BYTES))
        finally:
            os.close(fd)
    except (OSError, ValueError):
        return False
    return (
        isinstance(heartbeat, dict)
        and heartbeat.get("state") == SERVE_WAITING
        and heartbeat.get("pid") == pid
        and heartbeat.get("start_ticks") == start_ticks
    )


def _is_serve_process(pid: int) -> bool:
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return (
        any(Path(os.fsdecode(arg)).name == "vllm-sr" for arg in args)
        and b"serve" in args
    )


def _stop_waiting_holder(lock_fd: int) -> bool:
    owner = _read_owner(lock_fd)
    if (
        owner is None
        or owner.get("command") != "vllm-sr serve"
        or not _waiting_heartbeat(owner)
    ):
        return False
    pid = owner["pid"]
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        return False
    try:
        pidfd = os.pidfd_open(pid)
        try:
            if (
                process_start_ticks(pid) != owner["start_ticks"]
                or not _is_serve_process(pid)
                or not _waiting_heartbeat(owner)
            ):
                return False
            signal.pidfd_send_signal(pidfd, signal.SIGTERM)
            return True
        finally:
            os.close(pidfd)
    except OSError:
        return False


def _holder_message(lock_fd: int, take_over_waiting: bool) -> str:
    owner = _read_owner(lock_fd)
    if owner is None:
        return "Wait for the holder to finish, then retry."
    pid = owner.get("pid")
    command = owner.get("command")
    started_at = owner.get("started_at")
    if (
        not isinstance(pid, int)
        or not isinstance(command, str)
        or not isinstance(started_at, str)
    ):
        return "Wait for the holder to finish, then retry."
    waiting = _waiting_heartbeat(owner)
    state = SERVE_WAITING if waiting else owner.get("state", "active")
    if waiting and not take_over_waiting:
        hint = "Run `vllm-sr stop` to end its setup wait, then retry."
    elif command == "vllm-sr serve":
        hint = (
            "If it is only waiting for Dashboard setup, end it with "
            f"`kill -TERM {pid}`; otherwise wait for it to finish, then retry."
        )
    else:
        hint = "Wait for it to finish, then retry."
    return (
        f"Holder: pid {pid}, command {command!r}, state {state}, "
        f"started {started_at}. {hint}"
    )


def _default_lock_directory() -> Path:
    return _resolve_lock_directory(
        Path(f"/run/user/{os.geteuid()}"),
        os.getenv("XDG_RUNTIME_DIR", "").strip(),
        os.getenv("XDG_STATE_HOME", "").strip(),
    )


def _resolve_lock_directory(
    linux_runtime: Path, xdg_runtime: str, xdg_state: str
) -> Path:
    if _is_safe_owned_directory(linux_runtime):
        return linux_runtime / "vllm-sr" / "locks"

    if xdg_runtime:
        runtime_path = Path(xdg_runtime).expanduser()
        if runtime_path.is_absolute() and _is_safe_owned_directory(runtime_path):
            return runtime_path / "vllm-sr" / "locks"
        # A set-but-unusable XDG_RUNTIME_DIR (for example the /run/user/<uid>
        # value WSL images commonly carry without a systemd session, where the
        # directory is exported but never created) falls through to the
        # state-home fallback below instead of aborting. The fallback only
        # fails when it is itself unusable.

    state_path = (
        Path(xdg_state).expanduser() if xdg_state else Path.home() / ".local" / "state"
    )
    if not state_path.is_absolute():
        raise RuntimeLifecycleLockError("XDG_STATE_HOME must be an absolute path.")
    return state_path / "vllm-sr" / "locks"


def _is_safe_owned_directory(path: Path) -> bool:
    try:
        info = path.lstat()
    except OSError:
        return False
    return (
        stat.S_ISDIR(info.st_mode)
        and not stat.S_ISLNK(info.st_mode)
        and info.st_uid == os.geteuid()
        and not (stat.S_IMODE(info.st_mode) & 0o022)
    )


def _writable_only_by_user(info: os.stat_result) -> bool:
    """Nobody else can write here: no other-write, and group-write only for the
    user's own private group, which Ubuntu gives every user under umask 002."""

    mode = stat.S_IMODE(info.st_mode)
    if mode & 0o002:
        return False
    if not mode & 0o020:
        return True
    try:
        user = pwd.getpwuid(os.geteuid()).pw_name
        group = grp.getgrgid(info.st_gid)
    except KeyError:
        return False
    return (
        info.st_uid == os.geteuid()
        and group.gr_name == user
        and set(group.gr_mem) <= {user}
    )


def _open_private_directory(path: Path) -> int:
    """Open an absolute directory without following any path-component symlink."""

    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(path.anchor, flags)
    components = path.parts[1:]
    try:
        for index, component in enumerate(components):
            is_private_tail = index >= max(0, len(components) - 2)
            with suppress(FileExistsError):
                os.mkdir(component, _PRIVATE_DIRECTORY_MODE, dir_fd=descriptor)
            next_descriptor = os.open(component, flags, dir_fd=descriptor)
            info = os.fstat(next_descriptor)
            if not stat.S_ISDIR(info.st_mode):
                os.close(next_descriptor)
                raise RuntimeLifecycleLockError(
                    "The runtime lifecycle lock path must contain only directories."
                )
            if info.st_uid not in {0, os.geteuid()} or not _writable_only_by_user(info):
                os.close(next_descriptor)
                raise RuntimeLifecycleLockError(
                    "The runtime lifecycle lock path is not safely owned."
                )
            if is_private_tail:
                if info.st_uid != os.geteuid():
                    os.close(next_descriptor)
                    raise RuntimeLifecycleLockError(
                        "The runtime lifecycle lock directory must be user-owned."
                    )
                os.fchmod(next_descriptor, _PRIVATE_DIRECTORY_MODE)
            os.close(descriptor)
            descriptor = next_descriptor
        os.set_inheritable(descriptor, False)
        return descriptor
    except RuntimeLifecycleLockError:
        os.close(descriptor)
        raise
    except OSError as error:
        os.close(descriptor)
        raise RuntimeLifecycleLockError(
            "The runtime lifecycle lock path cannot be opened safely."
        ) from error
