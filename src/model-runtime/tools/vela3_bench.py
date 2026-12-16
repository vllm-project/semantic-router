"""Latency and throughput of the Vela 3 families against each package's own runtime.

    python3 tools/vela3_bench.py --package DIR --device cpu|cuda:0|rocm:0 --output OUT.json
        [--base DIR] [--tokens 32,512] [--requests 40] [--warmup 5] [--rounds 10] [--seed 0]

Workload: ``vela2_bench.py``'s router signals as one request over a prompt of about N tokens (the
package's tokenizer), without its Set question (the d3 sizes take none), its Noul asked as a Choice
over the same two descriptions (its text is a trained router question, which the encoders' router
adapter answers as a Choice) and the PII preset written out as the package's trained span question;
every request has its own prompt. The sides take
turns per request in rotating order, at concurrency 1, so a drift of the machine's speed during the
run reaches both alike:

- ``runtime``: the package's family (vela3, vela3_pico or vela3_d3) through the runtime's scheduler,
  each request alone in its released forwards, with the kernels and copies ``--dtype auto`` serves
  and the recorded kernel choices;
- ``reference``: the package's own runtime on the same device class: ``vela3_encoder.Vela3Encoder``,
  or for a d3 size ``modeling_vela3.Vela3MiniModel`` over ``--base`` (its pinned d3 snapshot).

Each response of the warm-up must answer every question; a side that answers an error stops the run.
``intervals`` holds, per row, runtime minus reference over the rounds (p50, p95, mean, req/s): the
mean, its 95% t interval and the verdict (``bench_stats.minus_baseline``).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parent))
sys.path.insert(0, str(TOOLS))

from bench_stats import minus_baseline  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from vela2_bench import (  # noqa: E402
    METRICS,
    ROUTER_QUESTIONS,
    interleaved,
    prompts,
    runtime_side,
)
from vela2_parity import device_executor, pin_choices  # noqa: E402
from vela3_d3_parity import package_question  # noqa: E402
from vela3_parity import ACCELERATORS, expand_presets  # noqa: E402
from vela3_parity import load_reference as load_encoder  # noqa: E402
from vela3_pico_parity import package_request  # noqa: E402
from vllm_srun.families.vela3.family import Vela3Family  # noqa: E402
from vllm_srun.families.vela3_d3.family import Vela3D3Family  # noqa: E402
from vllm_srun.families.vela3_pico.family import Vela3PicoFamily  # noqa: E402
from vllm_srun.plugins.base import (  # noqa: E402
    EngineOptions,
    PackageRef,
    RegistryOptions,
)
from vllm_srun.plugins.registry import instantiate  # noqa: E402

FAMILIES = (Vela3Family, Vela3PicoFamily, Vela3D3Family)


def questions(schemas: dict[str, Any]) -> dict[str, Any]:
    """The router signals every Vela 3 family answers, over a text state, as both sides read them."""
    asked = {}
    for qid, question in ROUTER_QUESTIONS.items():
        if question.get("type") == "set":
            continue
        asked[qid] = {k: v for k, v in question.items() if k != "over"}
        if question.get("type") == "noul":
            asked[qid]["type"] = "choice"
    return expand_presets(asked, schemas)


def family_of(package: Path, base: Path | None) -> Any:
    options = RegistryOptions(base_path=base)
    return next(
        family
        for family in (cls(options) for cls in FAMILIES)
        if family.detect(PackageRef(package))
    )


def load_runtime(family: Any, package: Path, device: str) -> Any:
    accelerator = ACCELERATORS[device.split(":", maxsplit=1)[0]]()
    index = int(device.split(":")[1]) if ":" in device else 0
    verified = family.verify(PackageRef(package))
    spec = family.describe(verified)
    engine_model = instantiate("engines", "native").load(
        spec,
        accelerator,
        accelerator.devices()[index],
        EngineOptions(exact_kernels_only=False, reduced_precision=True),
    )
    return family.load(verified, spec, engine_model)


def load_reference(
    family: Any, package: Path, base: Path | None, device: str, schemas: dict[str, Any]
) -> Any:
    """The package's own runtime, as a call of (state, questions)."""
    if isinstance(family, Vela3D3Family):
        spec = importlib.util.spec_from_file_location(
            "modeling_vela3", package / "modeling_vela3.py"
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules["modeling_vela3"] = module
        spec.loader.exec_module(module)
        model = module.Vela3MiniModel.from_pretrained(
            str(package), base_path=str(base), device=device.replace("rocm", "cuda")
        )
        return lambda state, asked: model.system_one(
            state=state, questions={k: package_question(q) for k, q in asked.items()}
        )
    encoder = load_encoder(package, device)
    if isinstance(family, Vela3PicoFamily):
        return lambda state, asked: encoder.system_one(
            *package_request(state, asked, schemas)
        )
    return encoder.system_one


def errors(response: dict[str, Any]) -> list[str]:
    return [qid for qid, answer in response["answers"].items() if "error" in answer]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base", type=Path, help="a d3 size's base snapshot")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tokens", default="32,512")
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    schemas = json.loads(
        (args.package / "vela3_config.json").read_text(encoding="utf-8")
    )["span"]["schemas"]
    asked = questions(schemas)
    ROUTER_QUESTIONS.clear()
    ROUTER_QUESTIONS.update(asked)
    family = family_of(args.package, args.base)
    pin_choices(args.package, args.device, family)
    execute = device_executor(args.device)
    model = execute(lambda: load_runtime(family, args.package, args.device))
    reference = execute(
        lambda: load_reference(family, args.package, args.base, args.device, schemas)
    )
    runtime_call, _ = runtime_side(model, "alone", execute)
    callers = {
        "runtime": runtime_call,
        "reference": lambda state: execute(lambda: reference(state, asked)),
    }
    root = args.package if (args.package / "tokenizer.json").exists() else args.base
    encode = Tokenizer.from_file(str(root / "tokenizer.json")).encode
    runs: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for tokens in (int(x) for x in args.tokens.split(",")):
        texts = prompts(encode, tokens, args.requests + args.warmup, args.seed + tokens)
        for text in texts[: args.warmup]:
            for side, call in callers.items():
                if failed := errors(call(text)):
                    raise RuntimeError(f"{side} answered errors for {failed}")
        rounds: dict[str, list[dict[str, Any]]] = {side: [] for side in callers}
        for turn in range(args.rounds):
            for side, (result, _) in interleaved(
                callers, texts[args.warmup :], turn
            ).items():
                result.update(side=side, tokens=tokens, concurrency=1, round=turn)
                print(json.dumps(result), flush=True)
                runs.append(result)
                rounds[side].append(result)
        rows.append(
            {
                "tokens": tokens,
                "concurrency": 1,
                "runtime_minus_reference": minus_baseline(
                    rounds["runtime"], rounds["reference"], METRICS
                ),
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    report = {
        "package": str(args.package),
        "family": family.name,
        "device": args.device,
        "questions": asked,
        "fast_path": model.engine_model.receipt(),
        "runs": runs,
        "intervals": rows,
    }
    args.output.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
