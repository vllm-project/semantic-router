"""The Kubernetes status command must work with the Helm it supports."""

import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from cli.k8s_backend import K8sBackend  # noqa: E402


def test_status_does_not_pass_flags_helm_4_removed(monkeypatch):
    backend = K8sBackend.__new__(K8sBackend)
    backend.namespace = "vllm-semantic-router-system"
    backend.release_name = "vllm-semantic-router"
    backend.context = None

    commands = []

    def run_display(command):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(backend, "_require_tool", lambda name: None)
    monkeypatch.setattr(backend, "_run_display", run_display)
    monkeypatch.setattr(backend, "_live_decision_model", lambda: None)
    monkeypatch.setattr(backend, "_label_for_service", lambda service: "app=x")

    backend.status()

    helm = next(command for command in commands if command[1:2] == ["status"])
    assert "--show-desc" not in helm
