"""Loopback PVC and Helm release storage for install/upgrade/rollback tests."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from http import HTTPStatus
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

import yaml
from test_data_volume import CHART, RELEASE


@contextmanager
def model_charts() -> Iterator[tuple[Path, Path]]:
    with TemporaryDirectory() as directory:
        current = Path(directory) / "current"
        templates = current / "templates"
        templates.mkdir(parents=True)
        metadata = yaml.safe_load((CHART / "Chart.yaml").read_text())
        del metadata["dependencies"]
        (current / "Chart.yaml").write_text(yaml.safe_dump(metadata))
        shutil.copy(CHART / "values.yaml", current)
        shutil.copy(CHART / "templates" / "_helpers.tpl", templates)
        shutil.copy(CHART / "templates" / "pvc.yaml", templates)

        legacy = Path(directory) / "legacy"
        shutil.copytree(current, legacy)
        shutil.copy(
            CHART.parent / "testdata" / "legacy-model-pvc.tpl",
            legacy / "templates" / "pvc.yaml",
        )
        values = yaml.safe_load((legacy / "values.yaml").read_text())
        values["persistence"]["storageClassName"] = "standard"
        (legacy / "values.yaml").write_text(yaml.safe_dump(values))
        yield legacy, current


def run_release(endpoint: str, *args: str, stdin: str | None = None) -> str:
    with TemporaryDirectory() as home:
        result = subprocess.run(
            ["helm", *args, "--kube-apiserver", endpoint, "--namespace", "default"],
            env={"HOME": home, "PATH": os.environ["PATH"], "HELM_DRIVER": "secret"},
            input=stdin,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
    if result.returncode:
        raise AssertionError(f"helm {args[0]}: {result.stderr}")
    return result.stdout


def release_manifest(
    endpoint: str, action: str, chart: Path, persistence: dict
) -> dict:
    flags = ("--reset-values",) if action == "upgrade" else ()
    result = run_release(
        endpoint,
        action,
        RELEASE,
        str(chart),
        *flags,
        "--disable-openapi-validation",
        "--output",
        "json",
        "--values",
        "-",
        stdin=yaml.safe_dump({"persistence": persistence}),
    )
    return yaml.safe_load(json.loads(result)["manifest"])


class ModelRelease:
    def __init__(self) -> None:
        self.claim: dict = {}
        self.secrets: dict[str, dict] = {}

    def respond(self, method: str, url: str, data: dict) -> tuple[HTTPStatus, dict]:
        request = urlsplit(url)
        prefix = "/api/v1/namespaces/default/"
        resource, _, name = request.path.removeprefix(prefix).partition("/")
        if resource == "secrets":
            if method == "GET" and not name:
                selector = parse_qs(request.query).get("labelSelector", [""])[0]
                labels = dict(
                    pair.split("=", 1) for pair in selector.split(",") if pair
                )
                return HTTPStatus.OK, {
                    "apiVersion": "v1",
                    "kind": "SecretList",
                    "items": [
                        s
                        for s in self.secrets.values()
                        if labels.items() <= s["metadata"]["labels"].items()
                    ],
                }
            if method == "GET" and name in self.secrets:
                return HTTPStatus.OK, self.secrets[name]
            if method in ("POST", "PUT"):
                self.secrets[data["metadata"]["name"]] = data
                return HTTPStatus.CREATED if method == "POST" else HTTPStatus.OK, data
        if resource == "persistentvolumeclaims":
            if method == "POST" and not name:
                # The apiserver records the client's fields before DefaultStorageClass admission.
                spec = data["spec"]
                data["metadata"]["managedFields"] = [
                    {
                        "manager": parse_qs(request.query)["fieldManager"][0],
                        "operation": "Update",
                        "apiVersion": "v1",
                        "fieldsType": "FieldsV1",
                        "fieldsV1": {"f:spec": {f"f:{key}": {} for key in spec}},
                    }
                ]
                spec.setdefault("storageClassName", "standard")
                spec["volumeName"] = "model-pv"
                data["status"] = {"phase": "Bound"}
                self.claim = data
                return HTTPStatus.CREATED, data
            if self.claim and name == self.claim["metadata"]["name"]:
                if method == "GET":
                    return HTTPStatus.OK, self.claim
                if method == "PATCH":
                    spec = data.get("spec", {})
                    if (
                        "storageClassName" in spec
                        and spec["storageClassName"]
                        != self.claim["spec"]["storageClassName"]
                    ):
                        return HTTPStatus.UNPROCESSABLE_ENTITY, {
                            "reason": "Invalid",
                            "message": f"bound PVC storageClassName is immutable: {json.dumps(data)}",
                        }
                    for key, value in (
                        data.get("metadata", {}).get("annotations", {}).items()
                    ):
                        annotations = self.claim["metadata"]["annotations"]
                        if value is None:
                            annotations.pop(key, None)
                        else:
                            annotations[key] = value
                    return HTTPStatus.OK, self.claim
        return HTTPStatus.NOT_FOUND, {}
