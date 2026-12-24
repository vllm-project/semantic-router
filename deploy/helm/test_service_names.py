"""Helm-gate contracts for Service names and the workloads that use them."""

from __future__ import annotations

import hashlib
import subprocess
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlparse

import yaml

CHART = Path(__file__).resolve().parent / "semantic-router"
# Kubernetes Service names are DNS labels: at most 63 characters.
LIMIT = 63
# The longest release name Helm accepts.
LONGEST_RELEASE = "r" * 52 + "x"
EVERY_SERVICE = {"gateway": {"mode": "extproc"}, "dashboard": {"enabled": True}}


def render(release: str, values: dict, namespace: str | None = None) -> list[dict]:
    with tempfile.TemporaryDirectory() as directory:
        values_file = Path(directory) / "values.yaml"
        values_file.write_text(yaml.safe_dump(values), encoding="utf-8")
        command = ["helm", "template", release, str(CHART), "-f", str(values_file)]
        if namespace is not None:
            command.extend(["--namespace", namespace])
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode != 0:
        raise AssertionError(result.stderr)
    return [doc for doc in yaml.safe_load_all(result.stdout) if isinstance(doc, dict)]


def name_hash(name: str) -> str:
    """The 8 characters of sha256 the chart adds to a shortened name."""
    return hashlib.sha256(name.encode()).hexdigest()[:8]


def metrics(enabled: bool) -> dict:
    return {"service": {"metrics": {"enabled": enabled}}}


def service_names(docs: list[dict]) -> list[str]:
    return [doc["metadata"]["name"] for doc in docs if doc.get("kind") == "Service"]


def named(docs: list[dict], kind: str, suffix: str) -> dict:
    matches = [
        doc
        for doc in docs
        if doc.get("kind") == kind and doc["metadata"]["name"].endswith(suffix)
    ]
    if len(matches) != 1:
        raise AssertionError(f"expected one {kind} ending in {suffix}, got {matches}")
    return matches[0]


class ServiceNamesTest(unittest.TestCase):
    def test_release_names_from_the_issue_install_every_service(self):
        # Each release name produced a 64-character Service before the fix.
        cases = (
            ("team-a-model-routing-integration-staging", {}, "-metrics"),
            (
                "team-b-model-routing-integration-stage1",
                {"gateway": {"mode": "extproc"}},
                "-headless",
            ),
            (
                "team-c-model-routing-integration-stage",
                {"dashboard": {"enabled": True}},
                "-dashboard",
            ),
        )
        for release, values, suffix in cases:
            with self.subTest(release=release, suffix=suffix):
                names = service_names(render(release, values))
                self.assertTrue(any(name.endswith(suffix) for name in names), names)
                for name in names:
                    self.assertLessEqual(len(name), LIMIT, name)

    def test_names_that_already_fit_are_unchanged(self):
        # An upgrade must not rename a Service that installs today: Kubernetes
        # would replace it, and whatever reaches it by name would break.
        for suffix in ("-metrics", "-headless", "-dashboard"):
            # A short name, and the longest release whose name is exactly 63.
            longest = "x" * (LIMIT - len("-semantic-router") - len(suffix))
            for release in ("demo", longest):
                expected = f"{release}-semantic-router{suffix}"
                with self.subTest(name=expected, length=len(expected)):
                    names = service_names(render(release, EVERY_SERVICE))
                    self.assertIn(expected, names)
        self.assertEqual(len(f"{longest}-semantic-router-dashboard"), LIMIT)

    def test_longest_release_name_fits_every_service(self):
        names = service_names(render(LONGEST_RELEASE, EVERY_SERVICE))
        self.assertEqual(len(names), len(set(names)), names)
        for suffix in ("-metrics", "-headless", "-dashboard"):
            with self.subTest(suffix=suffix):
                matches = [name for name in names if name.endswith(suffix)]
                self.assertEqual(len(matches), 1, names)
                self.assertLessEqual(len(matches[0]), LIMIT, matches[0])

    def test_release_named_after_the_chart_keeps_its_names(self):
        # A release that contains the chart name is the fullname on its own, and
        # Helm's 53-character release limit leaves room for every suffix.
        release = "semantic-router-" + "x" * 37
        names = service_names(render(release, EVERY_SERVICE))
        for suffix in ("-metrics", "-headless", "-dashboard"):
            with self.subTest(suffix=suffix):
                self.assertIn(f"{release}{suffix}", names)

    def test_name_override_fits_every_service(self):
        # nameOverride replaces "semantic-router" in the fullname.
        values = {**EVERY_SERVICE, "nameOverride": "n" * 60}
        names = service_names(render("demo", values))
        for suffix in ("-metrics", "-headless", "-dashboard"):
            with self.subTest(suffix=suffix):
                matches = [name for name in names if name.endswith(suffix)]
                self.assertEqual(len(matches), 1, names)
                self.assertLessEqual(len(matches[0]), LIMIT, matches[0])

    def test_shortened_name_drops_a_dash_left_at_the_cut(self):
        # Shortening for -metrics keeps 46 characters, which end in a dash here.
        override = "a" * 45 + "-" + "b" * 17
        names = service_names(render("demo", {"fullnameOverride": override}))
        self.assertIn(f"{'a' * 45}-{name_hash(override + '-metrics')}-metrics", names)

    def test_shortened_name_cannot_take_the_primary_service_name(self):
        # A valid fullname that ends in a suffix: shortening "<fullname>-metrics"
        # without a hash produced the fullname itself.
        override = "a" * 55 + "-metrics"
        before = service_names(
            render("demo", {"fullnameOverride": override, **metrics(False)})
        )
        self.assertEqual(before, [override])
        # An existing release that turns metrics on during an upgrade.
        values = {**EVERY_SERVICE, "fullnameOverride": override, **metrics(True)}
        after = service_names(render("demo", values))
        self.assertIn(override, after)
        self.assertEqual(len(after), len(set(after)), after)
        for name in after:
            self.assertLessEqual(len(name), LIMIT, name)
        self.assertIn(f"{'a' * 46}-{name_hash(override + '-metrics')}-metrics", after)

    def test_shortened_names_differ_between_releases(self):
        # Two releases in one namespace whose fullnames differ only past the
        # part a shortened name keeps: the hash keeps their Services apart.
        names = [
            set(
                service_names(
                    render(release, {**EVERY_SERVICE, "fullnameOverride": override})
                )
            )
            for release, override in (
                ("one", "f" * 60 + "one"),
                ("two", "f" * 60 + "two"),
            )
        ]
        self.assertFalse(names[0] & names[1], names[0] & names[1])

    def test_references_reach_the_shortened_services(self):
        docs = render(
            LONGEST_RELEASE,
            {"dashboard": {"enabled": True, "httpRoute": {"enabled": True}}},
        )
        metrics = named(docs, "Service", "-metrics")["metadata"]["name"]
        dashboard = named(docs, "Service", "-dashboard")["metadata"]["name"]

        deployment = named(docs, "Deployment", "-dashboard")
        container = deployment["spec"]["template"]["spec"]["containers"][0]
        env = {item["name"]: item.get("value") for item in container["env"]}
        self.assertEqual(urlparse(env["TARGET_ROUTER_METRICS_URL"]).hostname, metrics)

        rules = named(docs, "HTTPRoute", "-dashboard")["spec"]["rules"]
        backends = [ref["name"] for rule in rules for ref in rule["backendRefs"]]
        self.assertEqual(backends, [dashboard])


class ObservabilityNamespaceTest(unittest.TestCase):
    bundles = ("prometheus", "grafana", "jaeger")

    def values(self, *bundles: str) -> dict:
        return {
            "dashboard": {"enabled": True},
            "dependencies": {"observability": {b: {"enabled": True} for b in bundles}},
            "config": {
                "global": {
                    "services": {"observability": {"tracing": {"enabled": True}}}
                }
            },
        }

    def tracing_endpoint(self, docs: list[dict]) -> str:
        configmap = named(docs, "ConfigMap", "-semantic-router-config")
        config = yaml.safe_load(configmap["data"]["config.yaml"])
        tracing = config["global"]["services"]["observability"]["tracing"]
        return tracing["exporter"]["endpoint"]

    def test_targets_reach_the_rendered_services_from_each_client_namespace(self):
        for release_ns, workload_ns, overrides in (
            ("default", None, {}),
            ("release-fixture", None, {}),
            ("release-fixture", "release-fixture", {}),
            ("release-fixture", "workload-fixture", {}),
            (
                "release-fixture",
                "workload-fixture",
                {
                    "prometheus": {
                        "forceNamespace": "metrics",
                        "server": {
                            "fullnameOverride": "metrics-api",
                            "service": {"servicePort": 8088},
                        },
                    },
                    "grafana": {
                        "namespaceOverride": "monitoring",
                        "fullnameOverride": "graphs",
                        "service": {"port": 3001},
                    },
                    "jaeger": {
                        "fullnameOverride": "traces",
                        "jaeger": {
                            "oAuthSidecar": {"enabled": True, "containerPort": 14180}
                        },
                    },
                },
            ),
        ):
            with self.subTest(
                release_ns=release_ns, workload_ns=workload_ns, overrides=overrides
            ):
                values = {**self.values(*self.bundles), **overrides}
                if workload_ns is not None:
                    values["global"] = {"namespace": workload_ns}
                docs = render("obs", values, release_ns)
                services = {
                    doc["metadata"]["labels"]["app.kubernetes.io/name"]: doc
                    for doc in docs
                    if doc["kind"] == "Service"
                }
                dashboard = named(docs, "Deployment", "-semantic-router-dashboard")
                router = named(docs, "Deployment", "-semantic-router")
                for workload in (router, dashboard):
                    self.assertEqual(
                        workload["metadata"]["namespace"], workload_ns or release_ns
                    )
                grafana = named(
                    docs, "Deployment", services["grafana"]["metadata"]["name"]
                )
                datasource = named(docs, "ConfigMap", "-grafana-datasource")
                with self.subTest(resource="datasource ConfigMap"):
                    self.assertEqual(
                        datasource["metadata"]["namespace"],
                        grafana["metadata"]["namespace"],
                    )
                env = dashboard["spec"]["template"]["spec"]["containers"][0]["env"]
                urls = {e["name"]: e.get("value") for e in env}
                source = yaml.safe_load(
                    datasource["data"]["prometheus-datasource.yaml"]
                )
                proxy = (
                    overrides.get("jaeger", {})
                    .get("jaeger", {})
                    .get("oAuthSidecar", {})
                )
                for caller, target, app, port_name in (
                    (dashboard, urls["TARGET_PROMETHEUS_URL"], "prometheus", "http"),
                    (dashboard, urls["TARGET_GRAFANA_URL"], "grafana", "service"),
                    (dashboard, urls["TARGET_JAEGER_URL"], "jaeger", "http-query"),
                    (router, self.tracing_endpoint(docs), "jaeger", "otlp-grpc"),
                    (grafana, source["datasources"][0]["url"], "prometheus", "http"),
                ):
                    with self.subTest(target=target):
                        service = services[app]
                        host = service["metadata"]["name"]
                        service_ns = service["metadata"].get("namespace", release_ns)
                        if service_ns != caller["metadata"]["namespace"]:
                            host = f"{host}.{service_ns}"
                        port = next(
                            p
                            for p in service["spec"]["ports"]
                            if p["name"] == port_name
                        )
                        if port_name == "http-query" and proxy.get("enabled"):
                            self.assertEqual(port["targetPort"], proxy["containerPort"])
                        scheme = "" if port_name == "otlp-grpc" else "http://"
                        self.assertEqual(target, f"{scheme}{host}:{port['port']}")

    def test_explicit_exporter_addresses_stay_unchanged(self):
        endpoint = "collector.telemetry:14317"
        for bundled in (False, True):
            with self.subTest(bundled=bundled):
                values = self.values()
                values["global"] = {"namespace": "workload-fixture"}
                if bundled:
                    values["dependencies"]["observability"]["jaeger"] = {
                        "enabled": True,
                        "serviceName": "collector.telemetry",
                        "otlpGrpcPort": 14317,
                    }
                else:
                    tracing = values["config"]["global"]["services"]["observability"][
                        "tracing"
                    ]
                    tracing["exporter"] = {"endpoint": endpoint}
                self.assertEqual(
                    self.tracing_endpoint(render("obs", values, "release-fixture")),
                    endpoint,
                )


if __name__ == "__main__":
    unittest.main()
