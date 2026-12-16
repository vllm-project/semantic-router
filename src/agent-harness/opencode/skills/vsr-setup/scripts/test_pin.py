import ast
import json
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import detect
import local

CLAUDE_CODE_SCRIPTS = (
    Path(__file__).resolve().parents[4] / "claude-code/skills/setup/scripts"
)
CLAUDE_CODE_SETUP = CLAUDE_CODE_SCRIPTS / "local.py"
# Run in its own interpreter: its detect and runtime modules share these scripts' names.
CLAUDE_CODE_UNITS = """
import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[4])
import local
venv, model, port = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
units = {}
for kind in ("systemd", "launchd"):
    for device in ("cpu", "cuda", "rocm"):
        path, text = local.unit_text(
            kind, local.serve_command(venv, model, device, port), local.HOME / "runtime.log"
        )
        units[f"{kind} {device}"] = [str(path), text]
print(json.dumps(units))
"""


def pinned(path: Path) -> str:
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "COMMIT" for t in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"no COMMIT in {path}")


class Pin(unittest.TestCase):
    def test_both_plugins_install_one_runtime(self):
        # Both plugins install into one venv and one vsr-runtime service.
        self.assertEqual(detect.COMMIT, pinned(CLAUDE_CODE_SETUP))
        self.assertNotIn(detect.COMMIT, detect.OLDER)

    def test_both_plugins_write_one_service(self):
        # A unit that differs by a byte is rewritten and the runtime restarted, each time setup
        # runs from the other plugin.
        venv, model, port = detect.VENV, detect.MODEL, 8765
        found = subprocess.run(
            [
                sys.executable,
                "-c",
                CLAUDE_CODE_UNITS,
                str(venv),
                model,
                str(port),
                str(CLAUDE_CODE_SCRIPTS),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(found.returncode, 0, found.stderr)
        for name, (path, text) in json.loads(found.stdout).items():
            kind, device = name.split()
            mine = local.unit_text(
                kind,
                local.serve_command(venv, model, device, port),
                local.HOME / "runtime.log",
            )
            self.assertEqual((str(mine[0]), mine[1]), (path, text), name)


if __name__ == "__main__":
    unittest.main()
