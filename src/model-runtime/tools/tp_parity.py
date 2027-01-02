"""Capture one native MOBIUS-1 placement per process and compare NPU runs offline.

Run capture separately with --device npu:0 and --device npu:0,1 or npu:0,1,2,3.
Compare exits 1 for drift or invalid evidence, 2 for capacity refusals alone.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from bench_answers import validate_answers
from single_card import difference, encoded, read_requests, require
from vllm_srun.supervision.readiness import GPU_TOLERANCE

PROBES = (2048, 4095, 4096, 4097)
VERSIONS = ("runtime", "torch", "torch_npu")


def panel(extra):
    from vllm_srun.families.mobius.family import GOLDEN_QUESTIONS, GOLDEN_STATE

    yield "golden", {"state": GOLDEN_STATE, "questions": GOLDEN_QUESTIONS}
    # The pinned tokenizer adds 338 tokens for the wrapper and three questions.
    # Verify the actual usage instead of assuming that every revision does so.
    for word in ("article", "report"):
        for length in PROBES:
            yield f"{word}-{length}", {
                "state": f" {word}" * (length - 338),
                "questions": GOLDEN_QUESTIONS,
            }
    for i, body in enumerate(extra):
        yield f"extra-{i}", body


def validate(case):
    source = case["source"]
    keys = case["questions"]
    require(keys and case["request_sha256"], f"{source}: missing request")
    if case["status"] == 413:
        return
    require(case["status"] == 200, f"{source}: HTTP {case['status']}")
    reply = case["reply"]
    validate_answers(reply["answers"], dict.fromkeys(keys), "online", source)
    require(list(reply["answers"]) == keys, f"{source}: question order changed")
    for field in ("input_tokens", "output_tokens"):
        count = reply["usage"][field]
        require(type(count) is int and count >= 0, f"{source}: invalid usage")
    if source.startswith(("article-", "report-")):
        length = int(source.split("-")[1])
        require(reply["usage"]["input_tokens"] == length, "probe length changed")


async def replay(runtime, extra):
    cases = []
    for source, body in panel(extra):
        payload = encoded(body)
        case = {
            "source": source,
            "request_sha256": hashlib.sha256(payload).hexdigest(),
            "questions": list(body["questions"]),
        }
        status, response = await runtime.call("decisions", body, size=len(payload))
        case["status"] = status
        case["reply"] = {
            k: v for k, v in response.items() if k not in ("meta", "model")
        }
        validate(case)
        cases.append(case)
    return cases


def hardware(device):
    import torch
    import torch_npu
    import vllm_srun

    names = {torch.npu.get_device_name(int(i)) for i in device[4:].split(",")}
    require(len(names) == 1, "expected identical NPU models")
    return {
        "chip": names.pop(),
        "runtime": vllm_srun.__version__,
        "torch": str(torch.__version__),
        "torch_npu": str(torch_npu.__version__),
    }


def capture(args):
    from vllm_srun.config import ModelConfig, ServeConfig
    from vllm_srun.registry import builtin
    from vllm_srun.runtime import Runtime

    require(args.model.is_dir(), "provide a local MOBIUS-1 directory")
    require(not args.output.exists(), "output already exists")
    require(args.device.startswith("npu:"), "expected explicit NPU placement")
    extra = read_requests(args.requests)
    model = ModelConfig(
        model=str(args.model.resolve()),
        device=args.device,
        engine="native",
        tensor_parallel_size=len(args.device.split(",")),
    )
    runtime = Runtime(
        ServeConfig(
            models=(model,),
            offline=True,
            threads=2,
            digest_cache=args.digest_cache,
            result_cache_entries=0,
            media_workers=0,
            exit_on_device_error=False,
        )
    )
    try:
        runtime.start(background=False)
        card = runtime.lookup(None).card([])
        require(card["ready"] and card["device"] == args.device, "wrong placement")
        release = builtin.lookup("vllm-sr/mobius-1")
        require(card["model_sha256"] == release.model_sha256, "wrong MOBIUS release")
        identity = {k: card[k] for k in ("model_sha256", "family", "engine", "dtype")}
        result = {
            "identity": identity,
            "device": card["device"],
            "golden": card["golden"],
            "cases": asyncio.run(replay(runtime, extra)),
        }
    finally:
        errors = runtime.stop()
        require(not errors, f"shutdown failed: {errors}")
    # Keep device discovery out of the parent while TP workers own the NPUs.
    identity.update(hardware(args.device))
    check_reference(result)
    with args.output.open("xb") as output:
        output.write(encoded(result) + b"\n")


def check_reference(run):
    from vllm_srun.accel.npu_fused import soc_name

    record = run["golden"]
    if record["status"] == "unverified":
        require(
            record["reference"] is None and record["checked"] == record["matched"] == 0,
            "unexpected reference",
        )
        return
    arch = soc_name(run["identity"]["chip"])
    require(
        record["status"] == "matched"
        and record["reference"] == f"npu:{arch}"
        and record["checked"] == record["matched"] > 0,
        "failed or mismatched NPU reference",
    )


def compare(single, parallel):
    identity = single["identity"]
    require(identity == parallel["identity"], "capture identity changed")
    require(
        identity["family"] == "mobius"
        and identity["engine"] == "native"
        and identity["dtype"] == "bf16/fp32-readout"
        and all(identity.get(k) for k in ("chip", "model_sha256", *VERSIONS)),
        "expected native MOBIUS-1 with published precision",
    )
    require(single["golden"] == parallel["golden"], "startup verification changed")
    for run, sizes in ((single, (1,)), (parallel, (2, 4))):
        encoded(run)  # Reject non-finite numbers even in edited captures.
        check_reference(run)
        device = run["device"]
        require(
            device.startswith("npu:") and len(device.split(",")) in sizes,
            "compare a single NPU with TP2 or TP4",
        )
    rows = []
    refusals = []
    failed = False
    require(single["cases"], "empty replay")
    for a, b in zip(single["cases"], parallel["cases"], strict=True):
        validate(a)
        validate(b)
        for key in ("source", "request_sha256", "questions"):
            require(a[key] == b[key], f"{key} changed")
        if 413 in (a["status"], b["status"]):
            refusals.append((a["source"], a["status"], b["status"]))
            continue
        delta = difference(a["reply"], b["reply"], GPU_TOLERANCE, [])
        if a["reply"].get("thresholds") != b["reply"].get("thresholds"):
            delta["changes"].append("$.thresholds")
        rows.append({"source": a["source"], **delta})
        failed |= bool(delta["changes"])
    report = {
        "identity": identity,
        "golden": single["golden"],
        "cases": rows,
        "refusals": refusals,
    }
    return report, 1 if failed else 2 if refusals else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("capture")
    record.add_argument("--model", type=Path, required=True)
    record.add_argument("--device", required=True)
    record.add_argument("--output", type=Path, required=True)
    record.add_argument("--digest-cache")
    record.add_argument("--requests", type=Path, help="extra bodies as a JSON array")
    check = commands.add_parser("compare")
    check.add_argument("captures", nargs=2, type=Path, help="single NPU, then TP")
    args = parser.parse_args()
    if args.command == "capture":
        capture(args)
    else:
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in args.captures]
        report, status = compare(*runs)
        print(json.dumps(report, indent=2))
        raise SystemExit(status)


if __name__ == "__main__":
    main()
