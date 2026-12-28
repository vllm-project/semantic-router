"""Short-lived derived data and opt-in sidecar metrics. Never enter a proof."""

import json
import os
import time
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

from recipe_lab.core import durable

_current = ContextVar("recipe_lab_work", default=None)


def count(name, value=1):
    current = _current.get()
    if current is not None:
        counters = current["metrics"]
        counters[name] = counters.get(name, 0) + value


@contextmanager
def phase(name):
    started = time.monotonic()
    try:
        yield
    finally:
        count(name + "_s", time.monotonic() - started)


@contextmanager
def scope(*, metrics=None, **options):
    """Share work within one operation, never across scheduler invocations."""
    if _current.get() is not None and not options and metrics is None:
        yield
        return
    values = Counter() if metrics is None else metrics
    token = _current.set({"metrics": values, "memo": {}, **options})
    try:
        with phase("wall"):
            yield
    finally:
        _current.reset(token)
        folder = os.getenv("RECIPE_LAB_TIMINGS_DIR")
        if folder:
            path = Path(folder)
            path.mkdir(parents=True, exist_ok=True)
            durable.publish(
                path / f"{time.time_ns()}-{os.getpid()}.json",
                json.dumps(dict(values), sort_keys=True).encode(),
            )


def operation(name):
    def decorate(fn):
        @wraps(fn)
        def run(*args, **kwargs):
            with scope(), phase(name):
                return fn(*args, **kwargs)

        return run

    return decorate


def option(name):
    return (_current.get() or {}).get(name)


def reuse(group, key, build):
    """The caller owns invalidation and must not mutate a shared result."""
    memo = option("memo")
    if memo is None:
        return build()
    if (group, key) not in memo:
        count(group + "_misses")
        with phase(group):
            memo[group, key] = build()
    else:
        count(group + "_hits")
    return memo[group, key]


def identity(path):
    info = path.stat()
    return (
        path.absolute(),
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )
