"""Check a staged release against the client matrix, beside the last stable release.

The staged vllm-sr wheel names the Router image it starts. The matrix runs
that image, then the image the last stable release's wheel starts, with the
same pinned clients on the same replayed captures, and reports what changed
row by row. No live canary runs here: every row is replayed.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import venv
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import client_matrix as matrix
from packaging.version import Version

PYPI_PROJECT = "https://pypi.org/pypi/vllm-sr/json"
PYPI_SECONDS = 30
ROUTER_IMAGE = "ghcr.io/vllm-project/semantic-router/vllm-sr"
CATALOG = matrix.ROOT / "website/static/model-catalog/catalog.json"
STABLE_VERSION = re.compile(r"\d+\.\d+\.\d+")
REPORT = "client-matrix.json"
LIVE_NOT_RUN = "no live canary ran; every row replayed recorded provider captures"
# Every row and control the matrix defines: a release has a result for each.
INVENTORY = {"rows": matrix.ROWS, "controls": matrix.CONTROLS}


@dataclass
class Release:
    """One release the matrix ran against: its wheel, its Router and the report."""

    version: str | None
    wheel: dict[str, str] = field(default_factory=dict)
    report: dict[str, Any] | None = None
    problem: str | None = None

    def record(self) -> dict[str, Any]:
        return {
            "release": self.version,
            "wheel": self.wheel,
            "router": self.report["router"] if self.report else None,
            "matrix": "ran" if self.report else "not_run",
            "problem": self.problem,
        }


def command_output(command: Sequence[str | Path], cwd: Path | None = None) -> str:
    completed = subprocess.run(
        [str(part) for part in command],
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode:
        output = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(
            f"{Path(str(command[0])).name} exited {completed.returncode}: "
            f"{output[-matrix.LOG_TAIL_CHARACTERS:]}"
        )
    return completed.stdout


def wheel_version(wheel: Path) -> str:
    return wheel.name.split("-")[1]


def wheel_router_image(wheel: Path) -> str:
    """Install the wheel on its own and ask it which Router image it starts."""
    with tempfile.TemporaryDirectory(prefix="client-matrix-wheel-") as workdir:
        environment = Path(workdir) / "venv"
        venv.EnvBuilder(with_pip=True).create(environment)
        python = environment / "bin" / "python"
        command_output(
            [
                python,
                "-m",
                "pip",
                "install",
                "--quiet",
                "--disable-pip-version-check",
                wheel,
            ]
        )
        # Isolated, so neither the working directory nor PYTHONPATH can supply
        # this checkout's CLI in place of the wheel's.
        probe = "from cli import consts; print(consts.VLLM_SR_CONTAINER_IMAGE_DEFAULT)"
        return command_output([python, "-I", "-c", probe], cwd=Path(workdir)).strip()


def pypi_versions() -> list[str]:
    """The vllm-sr versions on PyPI with at least one file that is not yanked."""
    with urlopen(PYPI_PROJECT, timeout=PYPI_SECONDS) as response:
        releases = json.load(response)["releases"]
    return [
        version
        for version, files in releases.items()
        if any(not file.get("yanked") for file in files)
    ]


def last_stable_release(versions: Iterable[str], candidate: str) -> str | None:
    """The highest stable X.Y.Z release below the candidate."""
    ceiling = Version(candidate)
    stable = [
        Version(version)
        for version in versions
        if STABLE_VERSION.fullmatch(version) and Version(version) < ceiling
    ]
    return str(max(stable)) if stable else None


def download_wheel(version: str, directory: Path) -> Path:
    command_output(
        [
            sys.executable,
            "-m",
            "pip",
            "download",
            "--quiet",
            "--no-deps",
            "--disable-pip-version-check",
            "--only-binary=:all:",
            "--dest",
            directory,
            f"vllm-sr=={version}",
        ]
    )
    [wheel] = directory.glob(f"vllm_sr-{version}-*.whl")
    return wheel


def recorded(report: dict[str, Any], kind: str) -> dict[str, dict[str, Any]]:
    return {record["row"]: record for record in report[kind]}


def disagreement(report: dict[str, Any], returncode: int) -> str | None:
    """Why pytest's verdict on a run and the run's report disagree, if they do.

    pytest fails a case exactly when its row or control does not hold, so a
    failed run needs a row in the report that did not hold, or one it lacks,
    and a passed run needs every row and control in the report, held.
    """
    if returncode not in (0, 1):
        return f"pytest exited {returncode} before it judged every case"
    unheld = sum(
        not recorded(report, kind).get(row.name, {}).get("held", False)
        for kind, rows in INVENTORY.items()
        for row in rows
    )
    if returncode == 1 and not unheld:
        return "pytest failed a case that the report records as held"
    if returncode == 0 and unheld:
        cases = sum(len(rows) for rows in INVENTORY.values())
        return (
            "pytest passed every case it ran, but the report lacks or did not "
            f"hold {unheld} of the {cases} rows and controls"
        )
    return None


def run_matrix(image: str, report: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Run the matrix against one Router image: its report, and what is wrong with it."""
    report.unlink(missing_ok=True)
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-v",
            "-p",
            "no:cacheprovider",
            "test_client_matrix.py",
        ],
        cwd=matrix.HERE,
        env={
            **os.environ,
            "CLIENT_MATRIX_ROUTER_IMAGE": image,
            "CLIENT_MATRIX_REPORT": str(report),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    output = completed.stdout + completed.stderr
    report.with_suffix(".pytest.log").write_text(output)
    print(output, end="", flush=True)
    if not report.exists():
        errors = [line for line in output.splitlines() if line.startswith("ERROR ")]
        return None, errors[0] if errors else output[-matrix.LOG_TAIL_CHARACTERS :]
    written = json.loads(report.read_text())
    return written, disagreement(written, completed.returncode)


def check_release(
    wheel: Path,
    directory: Path,
    image: str | None = None,
    tag: str | None = None,
    pull: bool = False,
) -> Release:
    """Run the matrix against the Router image a release's wheel starts.

    ``image`` is that image under the name the local image store holds it by,
    for a candidate that is not published yet; ``tag`` is the release tag it
    was built for, ``v<wheel version>`` by default.
    """
    release = Release(wheel_version(wheel))
    release.wheel = {"file": wheel.name, "sha256": matrix.sha256(wheel)}
    try:
        starts = wheel_router_image(wheel)
    except (OSError, RuntimeError) as error:
        release.problem = (
            f"could not ask the wheel which Router image it starts: {error}"
        )
        return release
    release.wheel["router_image"] = starts
    expected = f"{ROUTER_IMAGE}:{tag or 'v' + release.version}"
    if starts != expected:
        release.problem = (
            f"the wheel starts {starts}, not its release's Router image {expected}"
        )
        return release
    if pull:
        try:
            matrix.docker("pull", "--quiet", starts)
        except RuntimeError as error:
            release.problem = str(error)
            return release
    directory.mkdir(parents=True, exist_ok=True)
    release.report, release.problem = run_matrix(image or starts, directory / REPORT)
    return release


def check_baseline(requested: str, candidate: str, directory: Path) -> Release:
    """Run the matrix against the last stable release, as PyPI and GHCR publish it."""
    version = requested
    if requested == "auto":
        try:
            found = last_stable_release(pypi_versions(), candidate)
        except (OSError, ValueError, KeyError) as error:
            return Release(None, problem=f"could not list vllm-sr on PyPI: {error}")
        if found is None:
            return Release(
                None, problem=f"PyPI has no stable vllm-sr below {candidate}"
            )
        version = found
    with tempfile.TemporaryDirectory(prefix="client-matrix-baseline-") as download:
        try:
            wheel = download_wheel(version, Path(download))
        except (RuntimeError, ValueError) as error:
            return Release(version, problem=f"could not download its wheel: {error}")
        return check_release(wheel, directory, pull=True)


def change(
    row: matrix.Row, record: dict[str, Any] | None, previous: dict[str, Any] | None
) -> dict[str, Any]:
    """A candidate row beside the same row of the last stable release.

    The two compare only when the same client version ran the same backend and
    operation, so a run that recorded no client version, as when the client
    could not start, compares with nothing. A row the candidate's run did not
    record did not hold.
    """
    entry: dict[str, Any] = {
        "row": row.name,
        "client": row.client.name,
        "backend": row.backend.name,
        "operation": row.operation,
    }
    if record is None:
        return {
            **entry,
            "candidate": "not run",
            "held": False,
            "problems": ["the matrix recorded no result for it"],
            "change": "not_compared",
            "reason": "the candidate did not run it",
        }
    for key in (
        "client_package",
        "client_version",
        "client_runtime",
        "obtained",
        "expected_result",
        "expected_error",
    ):
        if key in record:
            entry[key] = record[key]
    entry.update(
        candidate=record["result"], held=record["held"], problems=record["problems"]
    )
    if previous is None:
        return {
            **entry,
            "change": "not_compared",
            "reason": "the baseline recorded no result for it",
        }
    entry["baseline"] = previous["result"]
    unversioned = [
        side
        for side, run in (("the candidate", record), ("the baseline", previous))
        if run["client_version"] is None
    ]
    if unversioned:
        reason = " and ".join(unversioned) + " recorded no client version"
        return {**entry, "change": "not_compared", "reason": reason}
    if previous["client_version"] != record["client_version"]:
        reason = f"the baseline ran {previous['client_package']} {previous['client_version']}"
        return {**entry, "change": "not_compared", "reason": reason}
    if previous["held"] == record["held"]:
        return {**entry, "change": "unchanged"}
    return {**entry, "change": "fixed" if record["held"] else "regressed"}


def live_canaries() -> dict[str, Any]:
    """No live canary ran; each backend keeps the verification date the catalog has."""
    conformance = {
        provider["id"]: provider.get("conformance") or {}
        for provider in json.loads(CATALOG.read_text())["providers"]
    }
    return {
        "obtained": "not_run",
        "reason": LIVE_NOT_RUN,
        "backends": [
            {
                "backend": backend.name,
                "provider": backend.provider,
                "catalog_status": conformance[backend.provider].get("status"),
                "catalog_verified_at": conformance[backend.provider].get("verified_at"),
            }
            for backend in matrix.BACKENDS
        ],
    }


def compare(candidate: Release, baseline: Release | None) -> dict[str, Any]:
    """Every row and control beside the baseline's, and the live canaries."""
    usable = baseline and baseline.report and not baseline.problem
    before = baseline.report if usable else None

    def beside(kind: str) -> list[dict[str, Any]]:
        if candidate.report is None:
            return []
        now = recorded(candidate.report, kind)
        then = recorded(before, kind) if before else {}
        return [
            change(row, now.get(row.name), then.get(row.name))
            for row in INVENTORY[kind]
        ]

    return {
        "candidate": candidate.record(),
        "baseline": baseline.record() if baseline else None,
        "rows": beside("rows"),
        "controls": beside("controls"),
        "live_canaries": live_canaries(),
    }


def broken(comparison: dict[str, Any]) -> list[dict[str, Any]]:
    """The candidate's rows and controls that did not have the result they must have."""
    return [
        entry
        for entry in comparison["rows"] + comparison["controls"]
        if not entry["held"]
    ]


def candidate_passed(comparison: dict[str, Any]) -> bool:
    candidate = comparison["candidate"]
    return (
        candidate["matrix"] == "ran"
        and candidate["problem"] is None
        and not broken(comparison)
    )


def label(release: dict[str, Any]) -> str:
    return f"vllm-sr {release['release']}" if release["release"] else "baseline"


def table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return lines + ["| " + " | ".join(row) + " |" for row in rows]


def verdict(comparison: dict[str, Any]) -> str:
    candidate, baseline = comparison["candidate"], comparison["baseline"]
    rows, controls = comparison["rows"], comparison["controls"]
    failed = broken(comparison)
    held = len(rows) + len(controls) - len(failed)
    text = (
        f"{held} of {len(rows) + len(controls)} rows and controls had the result "
        f"they must have through the Router image the {label(candidate)} wheel "
        "starts."
    )
    if candidate["problem"]:
        text += f" The run can't stand for the release: {candidate['problem']}."
    if baseline is None:
        return text + " No stable release was compared."
    if baseline["matrix"] != "ran" or baseline["problem"]:
        return text + f" Not compared with {label(baseline)}: {baseline['problem']}"
    counts = {
        name: sum(entry["change"] == name for entry in rows + controls)
        for name in ("regressed", "fixed", "unchanged", "not_compared")
    }
    return (
        text
        + f" Against {label(baseline)}, the last stable release: "
        + ", ".join(
            f"{count} {name.replace('_', ' ')}" for name, count in counts.items()
        )
        + "."
    )


def identity_table(releases: Sequence[dict[str, Any]]) -> list[str]:
    fields = (
        ("Wheel", lambda release: release["wheel"]["file"]),
        ("Router image it starts", lambda release: release["wheel"]["router_image"]),
        ("Image run", lambda release: release["router"]["artifact"]),
        ("Image ID", lambda release: release["router"]["image_id"]),
        ("Router SHA-256", lambda release: release["router"]["sha256"]),
    )
    return table(
        ["", *(label(release) for release in releases)],
        [
            [name, *(f"`{value(release)}`" for release in releases)]
            for name, value in fields
        ],
    )


def client_cell(entry: dict[str, Any]) -> str:
    if entry.get("client_version") is None:
        return f"{entry['client']}: no client ran"
    return (
        f"{entry['client_package']} {entry['client_version']} "
        f"({entry['client_runtime']})"
    )


def must(entry: dict[str, Any]) -> str:
    if "expected_error" in entry:
        return f" (must fail with {entry['expected_error']})"
    if "expected_result" in entry:
        return f" (must be {entry['expected_result']})"
    return ""


def rows_table(entries: Sequence[dict[str, Any]], old: str, new: str) -> list[str]:
    return table(
        ["Row", "Client", old, new, "Change"],
        [
            [
                f"`{entry['row']}`",
                client_cell(entry),
                entry.get("baseline", "not run"),
                entry["candidate"] + must(entry),
                entry["change"].replace("_", " "),
            ]
            for entry in entries
        ],
    )


def broken_line(entry: dict[str, Any]) -> str:
    reason = "; ".join(entry["problems"]) or "it passed"
    if "expected_error" in entry:
        reason = f"want the client to raise {entry['expected_error']}; {reason}"
    return f"- `{entry['row']}`: {reason}"


def live_paragraph(live: dict[str, Any]) -> str:
    dates = ", ".join(
        f"`{backend['backend']}` {backend['catalog_status']} on "
        f"{backend['catalog_verified_at']}"
        for backend in live["backends"]
    )
    return (
        "Not run. No row reached a live backend: each one replays recorded "
        "provider captures, and a canary that did not run is not a pass. Replay "
        f"does not renew a verification date, so the catalog's stand: {dates}."
    )


def markdown(comparison: dict[str, Any]) -> str:
    """The comparison as a job summary or a release asset."""
    candidate, baseline = comparison["candidate"], comparison["baseline"]
    new = label(candidate)
    lines = [f"## Client matrix: {new}", ""]
    if candidate["matrix"] != "ran":
        lines.append(f"The matrix did not run against {new}: {candidate['problem']}")
    else:
        old = label(baseline) if baseline else "baseline"
        releases = [candidate] + ([baseline] if baseline and baseline["router"] else [])
        lines += [verdict(comparison), "", *identity_table(releases)]
        for title, kind in (("Rows", "rows"), ("Controls", "controls")):
            lines += ["", f"### {title}", "", *rows_table(comparison[kind], old, new)]
        failed = broken(comparison)
        if failed:
            lines += ["", "### Broken rows", ""]
            lines += [broken_line(entry) for entry in failed]
            lines += [
                "",
                "Reproduce a row against the same Router image, once it is "
                "published or loaded from this run's `ci-image-vllm-sr` artifact "
                "(see tools/test/clients/README.md):",
                "",
                "```bash",
                f"make test-client-matrix CLIENT_MATRIX_ROUTER_IMAGE="
                f"{candidate['wheel']['router_image']} "
                f"CLIENT_MATRIX_ROW='{failed[0]['row']}'",
                "```",
            ]
    live = comparison["live_canaries"]
    lines += ["", "### Live canaries", "", live_paragraph(live)]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wheel", type=Path, required=True, help="the staged vllm-sr wheel"
    )
    parser.add_argument(
        "--image",
        help="the Router image the wheel starts, as the local image store names it; "
        "by default the wheel's own reference",
    )
    parser.add_argument("--tag", help="the release tag; v<wheel version> by default")
    parser.add_argument(
        "--baseline",
        default="auto",
        help="the stable release to compare with: auto (the last one on PyPI "
        "below the candidate), a version, or none",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    wheel = args.wheel.resolve()
    candidate = check_release(
        wheel, output / "candidate", image=args.image, tag=args.tag
    )
    baseline = (
        None
        if args.baseline == "none" or candidate.report is None
        else check_baseline(args.baseline, candidate.version, output / "baseline")
    )
    comparison = compare(candidate, baseline)
    summary = markdown(comparison)
    (output / "client-matrix-release.json").write_text(
        json.dumps(comparison, indent=2) + "\n"
    )
    (output / "client-matrix-release.md").write_text(summary)
    print(summary)
    return 0 if candidate_passed(comparison) else 1


if __name__ == "__main__":
    raise SystemExit(main())
