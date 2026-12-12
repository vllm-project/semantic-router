"""Serve -> Helm -> Deployment -> standard scheduler, without GPU hardware.

Run only against a dedicated kind or agentless k3s cluster. Synthetic CPU/GPU Nodes
have no kubelets: this checks scheduling, not device plugins or image execution.
See README.md for the explicit opt-in and disposable cluster commands.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]
DEDICATED = {"key": "dedicated", "value": "training", "effect": "NoSchedule"}


@unittest.skipUnless(
    os.environ.get("KUBERNETES_PLATFORM_TEST_KUBECONFIG"),
    "Requires an explicitly designated disposable test cluster",
)
class TestKubernetesPlatform(unittest.TestCase):
    @classmethod
    def command(cls, *args, document=None, allow_no_pods=False):
        result = subprocess.run(
            args,
            input=json.dumps(document) if document is not None else None,
            capture_output=True,
            text=True,
            env=cls.env,
            timeout=180,
            check=False,
        )
        output = result.stdout + result.stderr
        # Zero replicas let Helm commit without requiring a kubelet or GPU
        # runtime. The CLI's subsequent Pod wait currently reports no Pods;
        # require that exact boundary before scaling the committed Deployment.
        committed_without_pods = (
            allow_no_pods
            and "Helm release deployed successfully" in output
            and "kubectl wait failed" in output
            and "no matching resources found" in output
        )
        if result.returncode and not committed_without_pods:
            raise AssertionError(f"{args}: {result.stdout}\n{result.stderr}")
        return result.stdout

    @classmethod
    def kubectl(cls, *args, document=None):
        return cls.command("kubectl", *args, document=document)

    @classmethod
    def setUpClass(cls):
        cls.env = dict(os.environ)
        cls.env["KUBECONFIG"] = os.environ["KUBERNETES_PLATFORM_TEST_KUBECONFIG"]
        cls.env["PYTHONPATH"] = str(ROOT / "src/vllm-sr")
        for name in ("VLLM_SR_PLATFORM", "DASHBOARD_PLATFORM", "VLLM_SR_IMAGE"):
            cls.env.pop(name, None)
        cluster = os.environ["KUBERNETES_PLATFORM_TEST_CLUSTER"]
        if not cluster.startswith("sr-"):
            raise AssertionError("Use a dedicated test cluster named sr-*")
        context = cls.kubectl("config", "current-context").strip()
        nodes = json.loads(cls.kubectl("get", "nodes", "-o", "json"))["items"]
        cls.control = f"{cluster}-control-plane"
        kind = context == f"kind-{cluster}" and [
            n["metadata"]["name"] for n in nodes
        ] == [cls.control]
        k3s = context == f"k3s-{cluster}" and not nodes
        if not (kind or k3s):
            raise AssertionError(
                "Expected a designated single-node kind or agentless k3s test cluster"
            )
        cls.work = tempfile.TemporaryDirectory(prefix="sr-platform-")
        cls.addClassCleanup(cls.work.cleanup)
        cls.chart = Path(cls.work.name) / "chart"
        shutil.copytree(ROOT / "deploy/helm/semantic-router", cls.chart)
        cls.config = Path(cls.work.name) / "config.yaml"
        cls.config.write_text("version: v0.5\nlisteners:\n- name: http\n  port: 8899\n")
        if kind:
            cls.kubectl("cordon", cls.control)
            cls.addClassCleanup(cls.kubectl, "uncordon", cls.control)
        cls.addClassCleanup(
            cls.kubectl, "delete", "node", "sr-cpu", "sr-gpu", "--ignore-not-found"
        )
        for name in ("sr-cpu", "sr-gpu"):
            cls.kubectl(
                "apply",
                "-f",
                "-",
                document={
                    "apiVersion": "v1",
                    "kind": "Node",
                    "metadata": {
                        "name": name,
                        "labels": {"kubernetes.io/hostname": name},
                    },
                },
            )

    def inventory(self, taints):
        now = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        for name in ("sr-cpu", "sr-gpu"):
            self.kubectl(
                "patch",
                "node",
                name,
                "--type=merge",
                "-p",
                json.dumps(
                    {
                        "spec": {
                            "taints": taints if name == "sr-gpu" else [],
                            "unschedulable": False,
                        },
                    }
                ),
            )
            resources = {"cpu": "8", "memory": "16Gi", "pods": "100"}
            if name == "sr-gpu":
                resources["nvidia.com/gpu"] = "1"
            self.kubectl(
                "patch",
                "node",
                name,
                "--subresource=status",
                "--type=merge",
                "-p",
                json.dumps(
                    {
                        "status": {
                            "capacity": resources,
                            "allocatable": resources,
                            "conditions": [
                                {
                                    "type": "Ready",
                                    "status": "True",
                                    "lastHeartbeatTime": now,
                                    "lastTransitionTime": now,
                                }
                            ],
                        },
                    }
                ),
            )

    def check_placement(self, *, taints, tolerations, expected, platform="auto"):
        self.inventory(taints)
        namespace = "sr-platform-" + os.urandom(4).hex()
        self.addCleanup(
            self.kubectl,
            "delete",
            "namespace",
            namespace,
            "--ignore-not-found",
            "--wait=false",
        )
        self.addCleanup(
            self.command,
            "helm",
            "uninstall",
            "semantic-router",
            "--namespace",
            namespace,
            "--ignore-not-found",
        )
        profile = {
            "fullnameOverride": namespace,
            "replicaCount": 0,
            "tolerations": tolerations,
            "persistence": {"enabled": False},
            "probes": {"startup": {"enabled": False}},
        }
        (self.chart / "values-placement.yaml").write_text(yaml.safe_dump(profile))
        output = self.command(
            sys.executable,
            "-m",
            "cli.main",
            "serve",
            "--target",
            "kubernetes",
            "--platform",
            platform,
            "--minimal",
            "--namespace",
            namespace,
            "--chart-dir",
            str(self.chart),
            "--profile",
            "placement",
            "--config",
            str(self.config),
            allow_no_pods=True,
        )
        deployments = json.loads(
            self.kubectl("get", "deployment", "-n", namespace, "-o", "json")
        )["items"]
        self.assertEqual(len(deployments), 1, output)
        deployment = deployments[0]
        name = deployment["metadata"]["name"]
        template = deployment["spec"]["template"]["spec"]
        router = next(
            c for c in template["containers"] if c["name"] == "semantic-router"
        )
        limits = router.get("resources", {}).get("limits", {})
        self.kubectl("scale", "deployment", name, "-n", namespace, "--replicas=1")
        deadline = time.monotonic() + 35
        scheduled = ""
        events = ""
        while time.monotonic() < deadline:
            pods = json.loads(
                self.kubectl("get", "pods", "-n", namespace, "-o", "json")
            )["items"]
            if pods:
                scheduled = pods[0]["spec"].get("nodeName", "")
                events = self.kubectl("get", "events", "-n", namespace, "-o", "json")
                if scheduled or "FailedScheduling" in events:
                    break
            time.sleep(0.5)
        print(
            json.dumps(
                {
                    "platform": platform,
                    "tolerations": tolerations,
                    "taints": taints,
                    "image": router["image"],
                    "limits": limits,
                    "node": scheduled,
                    "events": json.loads(events or "{}"),
                }
            ),
            flush=True,
        )
        self.kubectl("scale", "deployment", name, "-n", namespace, "--replicas=0")
        self.kubectl(
            "delete", "pods", "-n", namespace, "--all", "--force", "--grace-period=0"
        )
        self.command("helm", "uninstall", "semantic-router", "--namespace", namespace)
        if expected == "pending":
            self.assertFalse(scheduled)
            self.assertIn("untolerated taint", events)
            self.assertIn("Insufficient nvidia.com/gpu", events)
        else:
            self.assertEqual(scheduled, f"sr-{expected}", events)
        gpu = expected in {"gpu", "pending"}
        self.assertEqual(int(limits.get("nvidia.com/gpu", 0)), int(gpu))
        self.assertEqual("/vllm-sr-cuda:" in router["image"], gpu)

    def test_untolerated_gpu_pool(self):
        self.check_placement(taints=[DEDICATED], tolerations=[], expected="cpu")

    def test_toleration_semantics_and_explicit_override(self):
        cases = [
            ([DEDICATED], [{"key": "dedicated", "value": "training"}], "auto", "gpu"),
            ([DEDICATED], [{"key": "dedicated", "value": "other"}], "auto", "cpu"),
            ([DEDICATED], [{"key": "dedicated", "operator": "Exists"}], "auto", "gpu"),
            ([DEDICATED], [{"key": "other", "operator": "Exists"}], "auto", "cpu"),
            (
                [DEDICATED],
                [{"operator": "Exists", "effect": "NoExecute"}],
                "auto",
                "cpu",
            ),
            ([{**DEDICATED, "effect": "PreferNoSchedule"}], [], "auto", "gpu"),
            ([], [], "auto", "gpu"),
            (
                [DEDICATED, {"key": "reserved", "effect": "NoExecute"}],
                [{"key": "dedicated", "operator": "Exists"}],
                "auto",
                "cpu",
            ),
            (
                [DEDICATED, {"key": "reserved", "effect": "NoExecute"}],
                [{"operator": "Exists"}],
                "auto",
                "gpu",
            ),
            ([DEDICATED], [], "cuda", "pending"),
            ([DEDICATED], [], "cpu", "cpu"),
        ]
        for taints, tolerations, platform, expected in cases:
            with self.subTest(
                taints=taints, tolerations=tolerations, platform=platform
            ):
                self.check_placement(
                    taints=taints,
                    tolerations=tolerations,
                    expected=expected,
                    platform=platform,
                )


if __name__ == "__main__":
    unittest.main()
