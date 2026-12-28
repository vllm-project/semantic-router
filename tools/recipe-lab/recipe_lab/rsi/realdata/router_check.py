"""Check evolved recipes with the real router's own config validator.

Embeds a recipe document into a full router config (providers for the replay
models, evaluation records from train-fold priors) and runs
``extproc -validate-config`` inside the router image. Needs docker and the
image; nothing here is imported by the experiments.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import yaml

from recipe_lab.rsi.realdata.universe import Universe

IMAGE = "ghcr.io/vllm-project/semantic-router/vllm-sr-rocm:latest"


def build_router_config(doc: dict[str, Any], uni: Universe) -> dict[str, Any]:
    models = []
    for i, m in enumerate(uni.models):
        models.append(
            {
                "name": m,
                "provider_model_id": m,
                "backend_refs": [
                    {
                        "name": f"rb-{i}",
                        "endpoint": "provider:8000",
                        "protocol": "http",
                        "provider": "vllm",
                        "weight": 1,
                    }
                ],
            }
        )
    pri = uni.priors()["*"]
    recipe = dict((doc.get("recipes") or [{}])[0])
    recipe["name"] = "rsi"
    return {
        "version": "v0.5",
        "listeners": [
            {
                "name": "http-8899",
                "address": "0.0.0.0",
                "port": 8899,
                "timeout": "1200s",
            }
        ],
        "providers": {"defaults": {"model": uni.models[0]}, "models": models},
        "evaluation": {
            "records": [
                {
                    "model": m,
                    "benchmark": "vllm-sr/routerbench@1.0.0",
                    "metrics": {"score": round(pri[m][0], 4)},
                }
                for m in uni.models
            ]
        },
        "entrypoints": [
            {"model_names": ["vllm-sr/auto"], "recipe": "rsi", "default": True}
        ],
        "recipes": [{"name": "default", "strategy": "priority"}, recipe],
    }


def validate_in_docker(
    config: dict[str, Any], *, image: str = IMAGE, binary: str = "/usr/local/bin/router"
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.yaml"
        path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        proc = subprocess.run(
            [
                "docker",
                "run",
                "--rm",
                "--entrypoint",
                binary,
                "-v",
                f"{tmp}:/cfg:ro",
                image,
                "-validate-config",
                "-config",
                "/cfg/config.yaml",
            ],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    out = proc.stdout.strip().splitlines()
    try:
        return (
            json.loads(out[-1])
            if out
            else {"valid": False, "error": proc.stderr[-500:]}
        )
    except json.JSONDecodeError:
        return {"valid": False, "error": (proc.stdout + proc.stderr)[-500:]}
