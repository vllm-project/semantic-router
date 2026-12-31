"""Run one short MOBIUS-1 text request offline on two visible CUDA devices.

This uses the runtime's internal group binding. It neither enables CUDA TP
in the serving CLI nor records the result as a single-GPU reference.
"""

import argparse
import asyncio
import json
from http import HTTPStatus
from pathlib import Path

from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.distributed.cuda import CUDADevices
from vllm_srun.engines.native.parallel.devices import CUDABackend
from vllm_srun.families.mobius.family import (
    GOLDEN_QUESTIONS,
    GOLDEN_STATE,
    MobiusFamily,
)
from vllm_srun.parallel.mobius import text_binding
from vllm_srun.plugins.binding import Reference
from vllm_srun.plugins.decisions import well_formed
from vllm_srun.registry import builtin
from vllm_srun.registry.resolve import resolve
from vllm_srun.runtime import Runtime
from vllm_srun.supervision.readiness import GoldenResult, golden_check

MODEL = "vllm-sr/mobius-1"


def cuda_group(model: str):
    family = MobiusFamily()
    release = builtin.lookup(MODEL)
    package = family.verify(resolve(model))
    if release is None or package.model_sha256 != release.model_sha256:
        raise ValueError(f"Expected the complete pinned {MODEL} package")

    def verify(reference: Reference) -> GoldenResult:
        # Run the ordinary CUDA checks twice. With no CUDA recording, the
        # result remains unverified even if both responses are identical.
        def run(surface, body):
            values = binding.frontend.golden_values(surface, reference(surface, body))
            if values.keys() != body["questions"].keys():
                raise ValueError("Incomplete startup answers")
            return values

        return golden_check(
            run, binding.frontend.golden_compare, family.golden(package), "cuda"
        )

    binding = text_binding(
        package,
        CUDABackend(CUDADevices((0, 1))),
        limits=((1 << 63) - 1,) * 2,  # Each rank still checks its device capacity.
        output_rank=1,
        max_forward_tokens=2048,
        verify=verify,
    )
    return binding


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir", type=Path, help="Complete local MOBIUS-1 package"
    )
    parser.add_argument(
        "--state", default=GOLDEN_STATE, help="A short text to classify"
    )
    args = parser.parse_args()
    model = str(args.model_dir.resolve()) if args.model_dir else MODEL
    config = ServeConfig(
        models=(ModelConfig(model=model, name="mobius"),),
        exit_on_device_error=False,
    )
    runtime = Runtime(config, group_bindings={"mobius": lambda: cuda_group(model)})
    try:
        runtime.start(background=False)
        body = {
            "state": args.state,
            "questions": GOLDEN_QUESTIONS,
            "options": {"return_meta": True},
        }
        status, result = asyncio.run(runtime.call("decisions", body))
        answers = result.get("answers", {})
        if (
            status != HTTPStatus.OK
            or answers.keys() != GOLDEN_QUESTIONS.keys()
            or not all(well_formed(answer) for answer in answers.values())
        ):
            raise RuntimeError(result)
        print(
            json.dumps(
                {
                    "golden": runtime.lookup(None).health.golden.status,
                    "device": result["meta"]["device"],
                    "answers": answers,
                },
                indent=2,
            )
        )
    finally:
        runtime.stop()


if __name__ == "__main__":
    main()
