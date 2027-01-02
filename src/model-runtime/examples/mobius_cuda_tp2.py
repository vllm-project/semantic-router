"""Run the public MOBIUS-1 CUDA TP2 configuration without an HTTP listener."""

import argparse
import asyncio
import json
from http import HTTPStatus
from pathlib import Path

from vllm_srun.config import ModelConfig, ServeConfig
from vllm_srun.families.mobius.family import GOLDEN_QUESTIONS, GOLDEN_STATE
from vllm_srun.plugins.decisions import well_formed
from vllm_srun.runtime import Runtime

MODEL = "vllm-sr/mobius-1"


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
        models=(
            ModelConfig(
                model=model, name="mobius", device="cuda:0,1", tensor_parallel_size=2
            ),
        ),
        exit_on_device_error=False,
    )
    runtime = Runtime(config)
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
