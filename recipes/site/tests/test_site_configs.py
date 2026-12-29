"""Every config.yaml the site's links compose is one `vllm-sr config validate` accepts.

`node scripts/render-configs.mjs DIR` renders each recipe's defaults and each selection a recipe
page offers into RECIPES_SITE_CONFIGS with an index.json (`make recipes-site-test` does). Without
it, the site build's defaults are checked. Each case runs the CLI's `config validate`
command on one file, in this process; one file per recipe also goes through the installed
`vllm-sr` executable. When VLLM_SR_ROUTER_BINARY names a Router binary, the Router's own
load-time validation must have checked every file as well.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from cli.main import main as vllm_sr

SITE = Path(__file__).resolve().parents[1]
CONFIGS = Path(os.environ.get("RECIPES_SITE_CONFIGS", SITE / "public" / "configs"))
INDEX = CONFIGS / "index.json"
CASES = json.loads(INDEX.read_text()) if INDEX.exists() else []
ROUTER = os.environ.get("VLLM_SR_ROUTER_BINARY")
pytestmark = pytest.mark.filterwarnings(
    "ignore:'get_text_stream' is deprecated:DeprecationWarning"
)


def validate_args(path: Path) -> list[str]:
    args = ["config", "validate", "--config", str(path)]
    return args + (["--router-binary", ROUTER] if ROUTER else ["--offline"])


def assert_accepted(code: int, output: str) -> None:
    assert code == 0, output
    if ROUTER:
        assert "Checked by the Router binary" in output, output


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
    result = CliRunner().invoke(vllm_sr, validate_args(CONFIGS / case["path"]))
    assert_accepted(result.exit_code, result.output)


FIRST_OF_EACH_RECIPE = list({case["recipe"]: case for case in reversed(CASES)}.values())


@pytest.mark.parametrize(
    "case", FIRST_OF_EACH_RECIPE, ids=[case["path"] for case in FIRST_OF_EACH_RECIPE]
)
def test_the_installed_cli_agrees(case):
    cli = shutil.which("vllm-sr")
    assert cli, "the vllm-sr CLI is not on PATH"
    result = subprocess.run(
        [cli, *validate_args(CONFIGS / case["path"])],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert_accepted(result.returncode, result.stdout + result.stderr)
