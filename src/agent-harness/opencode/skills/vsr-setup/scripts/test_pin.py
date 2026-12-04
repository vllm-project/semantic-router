import ast
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import detect

CLAUDE_CODE_SETUP = (
    Path(__file__).resolve().parents[4] / "claude-code/skills/setup/scripts/local.py"
)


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


if __name__ == "__main__":
    unittest.main()
