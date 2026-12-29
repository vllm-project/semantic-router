"""Start a single-NPU worker on distinct cores of one allowed Linux NUMA node."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

CPU_ROOT = Path("/sys/devices/system/cpu")


def select_cpus(
    root: Path, allowed: set[int], cores: int, node: int | None
) -> tuple[int, list[int]]:
    """Pick the lowest allowed CPU per physical core, then the first fitting node."""
    if cores < 1 or (node is not None and node < 0):
        raise ValueError("--cores must be positive and --node must be nonnegative")

    groups: dict[int, dict[str, int]] = {}
    for cpu in sorted(allowed):
        path = root / f"cpu{cpu}"
        nodes = [int(p.name[4:]) for p in path.glob("node*") if p.name[4:].isdigit()]
        if len(nodes) != 1:
            raise ValueError(f"cannot identify the NUMA node of CPU {cpu}")
        if node is not None and nodes[0] != node:
            continue
        # Linux reports the same canonical sibling list for every thread of
        # one core, including siblings outside the job's inherited affinity.
        siblings = (path / "topology/thread_siblings_list").read_text().strip()
        if not siblings:
            raise ValueError(f"missing SMT topology for CPU {cpu}")
        groups.setdefault(nodes[0], {}).setdefault(siblings, cpu)

    for idx in sorted(groups):
        if len(groups[idx]) >= cores:
            return idx, list(groups[idx].values())[:cores]
    where = "a single NUMA node" if node is None else f"NUMA node {node}"
    raise ValueError(f"need {cores} allowed physical cores on {where}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--cores", required=True, type=int, help="physical core count")
    parser.add_argument(
        "--node", type=int, help="NUMA node ID (default: first that fits)"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the CPU selection and exit"
    )
    parser.add_argument(
        "command", nargs=argparse.REMAINDER, help="-- PROGRAM [ARGS...]"
    )
    args = parser.parse_args(argv)
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command and not args.dry_run:
        parser.error("provide -- PROGRAM [ARGS...] or --dry-run")
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        parser.error("Linux CPU affinity support is required")

    try:
        node, cpus = select_cpus(
            CPU_ROOT, os.sched_getaffinity(0), args.cores, args.node
        )
        plan = json.dumps({"node": node, "cpus": cpus})
        if args.dry_run:
            print(plan)
            return
        # Apply to this launcher thread only. exec keeps its affinity, and the
        # worker creates its threads and subprocesses with that initial mask.
        if not set(cpus) <= os.sched_getaffinity(0):
            parser.error("allowed CPUs changed during topology discovery")
        os.sched_setaffinity(0, cpus)
        if os.sched_getaffinity(0) != set(cpus):
            parser.error("the kernel could not grant the requested CPU mask")
        print(plan, file=sys.stderr, flush=True)
        os.execvp(command[0], command)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
