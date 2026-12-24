"""Read the original invalid_run packet format for existing schedule clients."""

from pathlib import Path

from recipe_lab.core.loop_evidence import (
    check,
    check_client,
    component,
    digest,
    packet_split,
    sha,
)
from recipe_lab.evidence import execution_usage
from recipe_lab.evidence.schedule_io import canonical, meaningful, parse


def invalid_attempt(attempt, parent, config_hash):
    task, arm = component(attempt["task"]), component(attempt["arm"])
    root = Path(attempt["invalid_run"]).resolve() / "dsh"
    folder = root / "runs" / task / arm / "main"
    meta = {}

    def read(file):
        raw = file.read_bytes()
        meta[str(file.relative_to(root))] = digest(raw)
        return parse(raw)

    frozen = read(root / "frozen.json")
    # Reject sealed evaluation data before any other invalid-run evidence is used.
    packet_split(frozen, "dev")
    binding = read(root / "bindings" / task / (arm + ".json"))
    controls = parent["cases"][task]["controls"]
    stable = {
        k: frozen["cases"][task][k]
        for k in (
            "expected_criteria",
            "instruction_sha256",
            "image",
            "author_agent_timeout_s",
            "author_verifier_timeout_s",
        )
    }
    check(
        canonical(stable) == canonical(controls["case"]),
        "invalid-run task mismatch",
    )
    assignment = attempt["assignment_id"]
    check(
        binding.get("assignment_id") == assignment,
        "invalid run binding lacks the matching prospective assignment",
    )
    check(
        binding["model"] == parent["public_model"]
        and binding["source_sha256"] == config_hash
        and binding["client_window"] == controls["client_window"],
        "invalid attempt is not from the scheduled deployment",
    )
    sha(binding["active_runtime_hash"])
    start = read(folder / "execution-start.json")
    end = read(folder / "execution-end.json")
    check(
        start["assignment_id"] == end["assignment_id"] == assignment
        and start["controls_sha256"] == digest(canonical(controls).encode())
        and start["clock"] == end["clock"] == "CLOCK_BOOTTIME"
        and meaningful(start["boot_id"])
        and start["boot_id"] == end["boot_id"]
        and type(start["monotonic_ns"]) is int
        and type(end["monotonic_ns"]) is int
        and 0 <= start["monotonic_ns"] < end["monotonic_ns"],
        "invalid attempt lacks matching launch controls and a same-boot execution span",
    )
    runner_exit, judge_exit, reason = (
        end["runner_exit"],
        end["judge_exit"],
        end["status"],
    )
    check(
        type(runner_exit) is int and (judge_exit is None or type(judge_exit) is int),
        "invalid runner or judge exit evidence",
    )
    native = read(folder / "result.json") if (folder / "result.json").is_file() else {}
    if reason == "model_endpoint_error":
        check(native.get("termination") == reason, "missing native endpoint error")
    elif reason == "runner_error":
        check(
            runner_exit != 0
            or native.get("runner_error")
            or native.get("termination") == "dsh_error",
            "missing runner failure evidence",
        )
    elif reason == "grader_error":
        check(
            (judge_exit is not None and judge_exit != 0)
            or (
                judge_exit is None
                and native.get("judge_error") == "official_verifier_timeout"
            ),
            "missing independent grader failure evidence",
        )
        if "judge_exit" in native:
            check(native["judge_exit"] == judge_exit, "conflicting native grader exit")
    else:
        raise ValueError("unsupported invalid-attempt reason")
    if (folder / "protocol.json").is_file():
        proto = read(folder / "protocol.json")
        check(
            proto["model"] == parent["public_model"]
            and proto["arm"] == arm
            and proto["verified_task_packet_sha256"] == meta["frozen.json"]
            and proto["prompt_sha256"] == controls["case"]["instruction_sha256"],
            "invalid attempt uses a different packet or arm",
        )
        for key, val in controls.items():
            if key not in ("case", "client_window"):
                check(
                    canonical(proto[key]) == canonical(val),
                    f"invalid attempt control differs: {key}",
                )
    else:
        check(reason == "runner_error", "native execution protocol missing")
    if (folder / "provider.json").is_file():
        check_client(folder, parent["public_model"], controls["client_window"])
    files = {}
    requests = None
    for name in ("result.json", "requests.jsonl"):
        if (folder / name).is_file():
            raw = (folder / name).read_bytes()
            files[name] = digest(raw)
            if name == "requests.jsonl":
                requests = raw
    if len(files) != 2:  # noqa: PLR2004
        files.update(
            {
                n: meta[str((folder / n).relative_to(root))]
                for n in ("execution-start.json", "execution-end.json")
            }
        )
    return {
        "valid": False,
        "reason": reason,
        "seconds": (end["monotonic_ns"] - start["monotonic_ns"]) / 1_000_000_000,
        "timing_source": "driver_attempt_wall_seconds",
        "termination": reason,
        "usage": execution_usage.receipt(
            dsh=requests,
            config=config_hash,
            roles={
                parent["strong_model"]: "strong",
                **({parent["fast_model"]: "fast"} if parent.get("fast_model") else {}),
            },
            **execution_usage.native_sources(
                root.parent, task, len(frozen["cases"]) == 1, Path.read_bytes
            ),
        ),
        "run_fingerprints": files,
        "evidence": {"invalid_run": str(root.parent), "arm": arm, "file_sha256": meta},
    }
