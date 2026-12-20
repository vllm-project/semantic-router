"""Every config.yaml the site's links compose is one `vllm-sr config validate` accepts.

`npm run build` (or `node scripts/render-configs.mjs DIR`) renders each selection a recipe page
offers into RECIPES_SITE_CONFIGS with an index.json. Each case runs the CLI on one file; when
VLLM_SR_ROUTER_BINARY names a Router binary, the Router's own load-time validation must have
checked the file as well.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parents[1]
CONFIGS = Path(os.environ.get("RECIPES_SITE_CONFIGS", SITE / "public" / "configs"))
INDEX = CONFIGS / "index.json"
CASES = json.loads(INDEX.read_text()) if INDEX.exists() else []
ROUTER = os.environ.get("VLLM_SR_ROUTER_BINARY")


def test_the_matrix_was_rendered():
    assert (
        CASES
    ), f"no rendered configs at {INDEX}; run `npm run build` in recipes/site first"


def test_every_selection_has_one_file():
    paths = [case["path"] for case in CASES]
    assert len(paths) == len(set(paths))
    assert all((CONFIGS / p).is_file() for p in paths)


@pytest.mark.parametrize("case", CASES, ids=[case["path"] for case in CASES])
def test_config_validates(case):
    cli = shutil.which("vllm-sr")
    assert cli, "the vllm-sr CLI is not on PATH"
    command = [cli, "config", "validate", "--config", str(CONFIGS / case["path"])]
    command += ["--router-binary", ROUTER] if ROUTER else ["--offline"]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=120, check=False
    )
    output = result.stdout + result.stderr
    assert result.returncode == 0, output
    if ROUTER:
        assert "Checked by the Router binary" in output, output
