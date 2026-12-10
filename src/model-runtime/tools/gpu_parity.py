"""Parity of an engine (native by default) with the released packages' runtime on the four scored panels (GPU records).

    python3 tools/gpu_parity.py --package DIR --released ANSWERS.jsonl --panel NAME:PROMPTS:COUNT ...
        --output OUT.json [--answers NATIVE.jsonl] [--device rocm:0] [--base-path DIR] [--engine native]
        [--shared-context] [--no-graphs] [--no-fused]

``--panel NAME:REQUESTS.jsonl:COUNT`` takes any JSONL of ``{"id", "state", "questions"}`` requests; with
``--shared-context`` the released answers are the released runtime's with ``share_context=True``.

The package is verified and loaded through the decision2 family and the ``--engine`` plugin; no package code runs.
Every prompt is answered as one request in the released forwards (the golden check's reference: the request's
questions in one padded batch, split only by the forward token budget), or as one shared-context tree where the
shared-context policy shares it, and compared with the released runtime's answers for the
same panel and prompt ID (the ``--answers`` file of ``v2/release/examples.py parity``, produced on the same device
class with the same autotune cache; a built-in model runs with its pinned kernel choices, the released runtime's).
Per panel: prompts, identical prompts (canonical JSON equality), category changes, missing answers and the largest
absolute difference of any probability, Noul or Score value. Exits 1 unless every prompt is identical.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vllm_srun.accel.autotune import KernelChoices  # noqa: E402
from vllm_srun.accel.cpu import CPUAccelerator  # noqa: E402
from vllm_srun.accel.cuda import CUDAAccelerator  # noqa: E402
from vllm_srun.accel.npu import NPUAccelerator  # noqa: E402
from vllm_srun.accel.rocm import ROCmAccelerator  # noqa: E402
from vllm_srun.families.decision2.family import Decision2Family  # noqa: E402
from vllm_srun.plugins import registry  # noqa: E402
from vllm_srun.plugins.base import (  # noqa: E402
    Batch,
    EngineOptions,
    Job,
    PackageRef,
    RegistryOptions,
)
from vllm_srun.registry import builtin  # noqa: E402
from vllm_srun.scheduler.batching import (  # noqa: E402
    SharedContext,
    SharePolicy,
    reference,
)

ACCELERATORS = {
    "cpu": CPUAccelerator,
    "cuda": CUDAAccelerator,
    "npu": NPUAccelerator,
    "rocm": ROCmAccelerator,
}


def canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def category(answer: Any) -> tuple:
    if not isinstance(answer, dict) or "error" in answer:
        return ("invalid", answer.get("error") if isinstance(answer, dict) else None)
    if answer.get("type") == "noul" or "noul" in answer:
        value = answer.get("noul")
        return ("noul", None if value is None or value == 0.5 else value > 0.5)
    if "choice" in answer:
        return ("choice", answer["choice"])
    probabilities = answer.get("probabilities") or {}
    if probabilities:
        best = max(probabilities.values())
        winners = sorted(k for k, v in probabilities.items() if abs(v - best) <= 1e-8)
        return ("score", winners[0] if len(winners) == 1 else None)
    return ("score", None)


def numbers(answer: Any) -> dict[str, float]:
    if not isinstance(answer, dict):
        return {}
    out = {}
    for key in ("noul", "score", "confidence"):
        if isinstance(answer.get(key), (int, float)):
            out[key] = float(answer[key])
    for key, value in (answer.get("probabilities") or {}).items():
        if isinstance(value, (int, float)):
            out[f"p/{key}"] = float(value)
    return out


def load(args: argparse.Namespace, engine: str = "native"):
    family = Decision2Family(RegistryOptions(base_path=args.base_path, offline=True))
    package = family.verify(PackageRef(root=Path(args.package)))
    spec = family.describe(package)
    kind, _, index = args.device.partition(":")
    accelerator = ACCELERATORS[kind]()
    devices = accelerator.devices()
    device = devices[int(index or 0)] if kind != "cpu" else devices[0]
    recorded = builtin.kernel_choices(
        package.model_sha256, device.accelerator, device.arch
    ) or family.kernel_choices(package, device)
    if recorded:
        choices = KernelChoices(recorded)
        if choices.install() is None:
            choices.pin_thread()
    options = EngineOptions(graphs=not args.no_graphs, fused_kernels=not args.no_fused)
    plugin = registry.plugin("engines", engine).load()
    engine_model = plugin().load(spec, accelerator, device, options)
    return family.load(package, spec, engine_model)


def batches(model: Any, sharing: SharedContext | None, job: Job) -> list[Batch]:
    """One request's forwards: a shared-context tree where the policy shares it, else its released forwards."""
    budget = model.forward_token_budget()
    prefix = sharing.share(job.items, budget) if sharing else 0
    if prefix:
        return [Batch(parts=[(job, list(range(len(job.items))))], shared_prefix=prefix)]
    return reference(model, [job], budget)


def system_one(
    model: Any, sharing: SharedContext | None, state: Any, questions: dict[str, Any]
) -> dict[str, Any]:
    plan = model.plan(state, questions)
    job = Job(items=plan.items, deadline=None, enqueued=time.monotonic())
    logits: dict[int, list[float] | None] = {}
    for batch in batches(model, sharing, job):
        indices = [index for _, part in batch.parts for index in part]
        items = [plan.items[i] for i in indices]
        if batch.shared_prefix:
            values = model.run_shared(items, batch.shared_prefix)
        else:
            values = model.run(items)
        for index, value in zip(indices, values, strict=True):
            logits[index] = value
    answers = dict(plan.errors)
    for index, item in enumerate(plan.items):
        answers[item.question_id] = model.answer(item, logits.get(index))
    return {
        "answers": {qid: answers[qid] for qid in plan.question_ids},
        "usage": {"input_tokens": plan.input_tokens, "output_tokens": 0},
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--package", required=True)
    parser.add_argument("--released", type=Path, required=True)
    parser.add_argument("--panel", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--answers", type=Path)
    parser.add_argument("--device", default="rocm:0")
    parser.add_argument("--base-path")
    parser.add_argument("--engine", default="native")
    parser.add_argument("--shared-context", action="store_true")
    parser.add_argument(
        "--share-policy",
        default="{}",
        help="SharePolicy fields as JSON (--shared-context)",
    )
    parser.add_argument("--no-graphs", action="store_true")
    parser.add_argument("--no-fused", action="store_true")
    args = parser.parse_args()
    released = {}
    with args.released.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            released[(row["panel"], row["id"])] = row["answers"]
    started = time.perf_counter()
    model = load(args, args.engine)
    sharing = None
    if args.shared_context:
        sharing = SharedContext(SharePolicy(**json.loads(args.share_policy)))
        unavailable = sharing.unavailable(model)
        if unavailable:
            raise SystemExit(f"shared context is unavailable: {unavailable}")
        sharing.bind(model)
    load_seconds = time.perf_counter() - started
    sink = args.answers.open("x", encoding="utf-8") if args.answers else None
    panels = {}
    for spec in args.panel:
        name, prompts_path, count = spec.split(":")
        prompts = [json.loads(line) for line in open(prompts_path, encoding="utf-8")][
            : int(count)
        ]
        totals = {
            "prompts": 0,
            "identical_prompts": 0,
            "category_changes": 0,
            "missing": 0,
            "max_abs_drift": 0.0,
        }
        for prompt in prompts:
            response = system_one(model, sharing, prompt["state"], prompt["questions"])
            answers = response["answers"]
            if sink is not None:
                sink.write(
                    json.dumps({"panel": name, "id": prompt["id"], "answers": answers})
                    + "\n"
                )
            reference = released.get((name, prompt["id"]))
            totals["prompts"] += 1
            if reference is None:
                totals["missing"] += 1
                continue
            totals["identical_prompts"] += canonical(answers) == canonical(reference)
            for qid in set(answers) | set(reference):
                if qid not in answers or qid not in reference:
                    totals["missing"] += 1
                    continue
                totals["category_changes"] += category(answers[qid]) != category(
                    reference[qid]
                )
                a, b = numbers(answers[qid]), numbers(reference[qid])
                for key in set(a) & set(b):
                    totals["max_abs_drift"] = max(
                        totals["max_abs_drift"], abs(a[key] - b[key])
                    )
        panels[name] = totals
        print(json.dumps({name: totals}), flush=True)
    if sink is not None:
        sink.close()
    engine = model.engine_model
    passed = all(
        p["prompts"] == p["identical_prompts"] and not p["missing"]
        for p in panels.values()
    )
    result = {
        "schema": "model-runtime-gpu-parity/1",
        "package": str(args.package),
        "model": model.info.id,
        "model_sha256": model.info.model_sha256,
        "device": engine.device_info.name,
        "engine": args.engine,
        "kernels": engine.kernels.describe() if hasattr(engine, "kernels") else None,
        "fast_path": engine.receipt() if hasattr(engine, "receipt") else None,
        "options": {"graphs": not args.no_graphs, "fused_kernels": not args.no_fused},
        "load_seconds": load_seconds,
        "panels": panels,
        "passed": passed,
    }
    with args.output.open("x", encoding="utf-8") as sink:
        json.dump(result, sink, indent=1)
    print(json.dumps({"passed": passed}))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
