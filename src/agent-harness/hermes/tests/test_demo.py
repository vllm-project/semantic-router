"""The quick demo must not borrow a profile, model account or project files."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))

import try_vsr as demo


class QuickDemoTest(unittest.TestCase):
    @unittest.skipUnless(
        sys.platform.startswith("linux"), "Linux/WSL demo uses symlinks"
    )
    def test_only_temp_home_and_loopback_reach_hermes(self):
        url = "http://127.0.0.1:12345/v1"
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()

            def invoke(cmd, *, env, cwd, **kwargs):
                self.assertEqual(Path(env["HOME"]), root / "home")
                profile = Path(env["HERMES_HOME"])
                self.assertEqual(profile, root / "home/.hermes")
                self.assertEqual(cwd, root / "chat")
                self.assertTrue(
                    all(Path(p).is_absolute() for p in os.get_exec_path(env))
                )
                self.assertNotIn("private", str(env))
                self.assertEqual(env["OPENAI_BASE_URL"], url)
                config = json.loads((profile / "config.yaml").read_text())
                self.assertEqual(config["model"]["base_url"], url)
                delegation = config["delegation"]
                self.assertEqual(delegation["gateway_mode"], "inline")
                self.assertEqual(
                    delegation["backends"]["vsr"]["endpoint"], url + "/decisions"
                )
                self.assertEqual((profile / "plugins/vsr").resolve(), demo.PLUGIN)
                return subprocess.CompletedProcess(cmd, 0)

            with patch.dict(
                os.environ,
                {
                    "HERMES_HOME": "private",
                    "HERMES_PROFILE": "private",
                    "OPENAI_API_KEY": "private",
                    "OTHER_API_KEY": "private",
                    "PYTHONPATH": "private",
                    "PATH": "private" + os.pathsep + str(root),
                },
            ), patch.object(subprocess, "run", side_effect=invoke) as run:
                self.assertEqual(demo.run("hermes", root, url), 0)
                self.assertEqual(run.call_count, 2)
                self.assertIn("--require-sdk", run.call_args_list[0].args[0])
                self.assertIn("delegation,skills", run.call_args_list[1].args[0])
                self.assertEqual(os.environ["HERMES_HOME"], "private")
        self.assertFalse(root.exists())

    def test_refuses_to_show_scripted_success_without_receipts(self):
        def summary(entries):
            result = {"role": "tool", "content": json.dumps({"results": entries})}
            return demo.script(demo.MODELS[0], [result], False, [])["content"]

        first = {
            "task_index": 0,
            "status": "completed",
            "exit_reason": "completed",
            "summary": "8801",
            "truncated": False,
        }
        second = {
            "task_index": 1,
            "status": "completed",
            "exit_reason": "max_iterations",
            "truncated": True,
        }
        self.assertIn("audit is unfinished", summary([second, first]))
        for entries in (
            [],
            [first],
            [first, first],
            [first, {**second, "truncated": False}],
        ):
            self.assertNotIn("8801", summary(entries))

    def test_decisions_are_explicitly_scripted(self):
        self.assertEqual(demo.choice(demo.GOALS[0]), ("light", 0.95))
        self.assertEqual(demo.choice(demo.GOALS[1]), ("strong", 0.95))
        self.assertLess(demo.choice("anything else")[1], 0.5)
