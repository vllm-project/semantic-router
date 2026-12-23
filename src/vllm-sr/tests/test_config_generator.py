import re
import sys
from pathlib import Path

import pytest
import yaml

CLI_ROOT = Path(__file__).resolve().parents[1]
if str(CLI_ROOT) not in sys.path:
    sys.path.insert(0, str(CLI_ROOT))

from cli.catalog_provider_projection import (  # noqa: E402
    CatalogProviderProjectionError,
)
from cli.config_generator import (  # noqa: E402
    _model_cluster_id,
    generate_envoy_config_from_user_config,
)
from cli.parser import parse_user_config  # noqa: E402
from cli.validator import validate_user_config  # noqa: E402

REPO_ROOT = CLI_ROOT.parents[1]


def _render_envoy_config(
    tmp_path, monkeypatch, config_text, *, extproc_host, router_api_host
):
    config_path = tmp_path / "config.yaml"
    output_path = tmp_path / "envoy.yaml"
    config_path.write_text(config_text)

    monkeypatch.setenv("ENVOY_EXTPROC_ADDRESS", extproc_host)
    monkeypatch.setenv("ENVOY_ROUTER_API_ADDRESS", router_api_host)

    user_config = parse_user_config(str(config_path))
    generate_envoy_config_from_user_config(user_config, str(output_path))
    return yaml.safe_load(output_path.read_text())


def _cluster_by_name(rendered_config, cluster_name):
    for cluster in rendered_config["static_resources"]["clusters"]:
        if cluster["name"] == cluster_name:
            return cluster
    raise AssertionError(f"cluster {cluster_name!r} not found")


def _ext_proc_config(rendered_config):
    listener = rendered_config["static_resources"]["listeners"][0]
    filters = listener["filter_chains"][0]["filters"][0]["typed_config"]["http_filters"]
    for http_filter in filters:
        if http_filter["name"] == "envoy.filters.http.ext_proc":
            return http_filter["typed_config"]
    raise AssertionError("ext_proc filter not found")


def test_helm_backend_target_fixture_is_valid_canonical_config(tmp_path):
    fixture = yaml.safe_load(
        (REPO_ROOT / "deploy/helm/testdata/backend-target-values.yaml").read_text()
    )
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(fixture["configOverride"]))

    config = parse_user_config(str(config_path))

    errors = validate_user_config(config, log_summary=False)
    assert [str(error) for error in errors] == []


def test_maintained_dynamo_values_preserve_backend_identity(tmp_path, monkeypatch):
    fixture = yaml.safe_load(
        (
            REPO_ROOT / "deploy/kubernetes/dynamo/semantic-router-values/values.yaml"
        ).read_text()
    )
    config_text = yaml.safe_dump(fixture["config"])
    config_path = tmp_path / "dynamo-config.yaml"
    config_path.write_text(config_text)

    config = parse_user_config(str(config_path))
    errors = validate_user_config(config, log_summary=False)
    assert [str(error) for error in errors] == []

    rendered = _render_envoy_config(
        tmp_path,
        monkeypatch,
        config_text,
        extproc_host="localhost",
        router_api_host="localhost",
    )
    assert _ext_proc_config(rendered)["response_attributes"] == [
        'xds.upstream_host_metadata.filter_metadata["semantic-router"]["backend_name"]',
        'xds.upstream_host_metadata.filter_metadata["semantic-router"]["backend_type"]',
    ]

    backend_identities = []
    for cluster in rendered["static_resources"]["clusters"]:
        load_assignment = cluster.get("load_assignment")
        if load_assignment is None:
            continue
        for locality in load_assignment["endpoints"]:
            for endpoint in locality["lb_endpoints"]:
                metadata = endpoint.get("metadata", {}).get("filter_metadata", {})
                identity = metadata.get("semantic-router")
                if identity is not None:
                    backend_identities.append(identity)
    assert {
        "backend_name": "dynamo-frontend",
        "backend_type": "dynamo",
    } in backend_identities


def test_maintained_dynamo_gateway_exposes_eds_backend_identity():
    manifests = list(
        yaml.safe_load_all(
            (
                REPO_ROOT
                / "deploy/kubernetes/dynamo/dynamo-resources/gwapi-resources.yaml"
            ).read_text()
        )
    )
    patch_policy = next(
        manifest
        for manifest in manifests
        if manifest.get("kind") == "EnvoyPatchPolicy"
        and manifest["metadata"]["name"] == "semantic-router-extproc-patch-policy"
    )
    patches = patch_policy["spec"]["jsonPatches"]

    listener_patch = next(
        patch
        for patch in patches
        if patch["type"] == "type.googleapis.com/envoy.config.listener.v3.Listener"
    )
    assert listener_patch["operation"]["value"]["typedConfig"][
        "response_attributes"
    ] == [
        'xds.upstream_host_metadata.filter_metadata["semantic-router"]["backend_name"]',
        'xds.upstream_host_metadata.filter_metadata["semantic-router"]["backend_type"]',
    ]

    dynamo_resource = "httproute/default/semantic-router-to-dynamo/rule/0"
    endpoint_patch = next(
        patch
        for patch in patches
        if patch["name"] == dynamo_resource
        and patch["type"]
        == "type.googleapis.com/envoy.config.endpoint.v3.ClusterLoadAssignment"
    )
    assert endpoint_patch["operation"] == {
        "op": "add",
        "jsonPath": "..lb_endpoints[*]",
        "path": "metadata",
        "value": {
            "filter_metadata": {
                "semantic-router": {
                    "backend_name": "dynamo-frontend",
                    "backend_type": "dynamo",
                }
            }
        },
    }

    cluster_operations = [
        patch["operation"]
        for patch in patches
        if patch["name"] == dynamo_resource
        and patch["type"] == "type.googleapis.com/envoy.config.cluster.v3.Cluster"
    ]
    assert not any(
        operation.get("path") in {"/type", "/eds_cluster_config", "/load_assignment"}
        for operation in cluster_operations
    )


def test_envoy_exposes_actual_backend_type_to_response_processor(tmp_path, monkeypatch):
    rendered = _render_envoy_config(
        tmp_path,
        monkeypatch,
        """
version: v0.3
listeners:
  - name: "http-8899"
    address: "0.0.0.0"
    port: 8899
providers:
  defaults:
    model: "dynamo-model"
  models:
    - name: "dynamo-model"
      backend_refs:
        - name: "dynamo-a"
          endpoint: "10.0.0.1:8000"
          provider: dynamo
routing:
  modelCards:
    - name: "dynamo-model"
  decisions:
    - name: "default-route"
      description: "default route"
      priority: 100
      rules:
        operator: "AND"
        conditions: []
      modelRefs:
        - model: "dynamo-model"
          use_reasoning: false
""",
        extproc_host="localhost",
        router_api_host="localhost",
    )

    ext_proc = _ext_proc_config(rendered)
    assert ext_proc["response_attributes"] == [
        'xds.upstream_host_metadata.filter_metadata["semantic-router"]["backend_name"]',
        'xds.upstream_host_metadata.filter_metadata["semantic-router"]["backend_type"]',
    ]

    cluster = _cluster_by_name(rendered, f"{_model_cluster_id('dynamo-model')}_cluster")
    endpoints = cluster["load_assignment"]["endpoints"][0]["lb_endpoints"]
    identities = [
        endpoint["metadata"]["filter_metadata"]["semantic-router"]
        for endpoint in endpoints
    ]
    assert identities == [
        {"backend_name": "dynamo-a", "backend_type": "dynamo"},
    ]


def test_generate_envoy_config_uses_logical_dns_for_split_extproc_host(
    tmp_path, monkeypatch
):
    rendered = _render_envoy_config(
        tmp_path,
        monkeypatch,
        """
version: v0.5
listeners:
  - name: "http-8899"
    address: "0.0.0.0"
    port: 8899
providers:
  defaults:
    model: "test-model"
  models:
    - name: "test-model"
      backend_refs:
        - name: "primary"
          endpoint: "host.docker.internal:8000"
          protocol: "http"
          provider: "vllm"
          weight: 100
recipes:
  - name: default
    decisions:
      - name: "default-route"
        description: "default route"
        priority: 100
        rules:
          operator: "AND"
          conditions: []
        modelRefs:
          - model: "test-model"
            use_reasoning: false
""",
        extproc_host="vllm-sr-router-container",
        router_api_host="vllm-sr-router-container",
    )

    cluster = _cluster_by_name(rendered, "extproc_service")

    assert cluster["type"] == "LOGICAL_DNS"
    assert cluster["dns_lookup_family"] == "V4_ONLY"
    endpoint = cluster["load_assignment"]["endpoints"][0]["lb_endpoints"][0]["endpoint"]
    assert (
        endpoint["address"]["socket_address"]["address"] == "vllm-sr-router-container"
    )
    assert endpoint["hostname"] == "vllm-sr-router-container"


def _model_route(rendered_config, model_name):
    """Find the route entry whose x-vsr-route-model header matches *model_name*."""
    listener = rendered_config["static_resources"]["listeners"][0]
    hcm = listener["filter_chains"][0]["filters"][0]["typed_config"]
    routes = hcm["route_config"]["virtual_hosts"][0]["routes"]
    for route in routes:
        headers = route.get("match", {}).get("headers", [])
        for h in headers:
            if (
                h.get("name") == "x-vsr-route-model"
                and h.get("string_match", {}).get("exact") == model_name
            ):
                return route
    raise AssertionError(f"route for model {model_name!r} not found")


def _default_route(rendered_config):
    """Find the fallback route without an x-vsr-route-model header match."""
    listener = rendered_config["static_resources"]["listeners"][0]
    hcm = listener["filter_chains"][0]["filters"][0]["typed_config"]
    routes = hcm["route_config"]["virtual_hosts"][0]["routes"]
    for route in reversed(routes):
        if not route.get("match", {}).get("headers"):
            return route
    raise AssertionError("default route not found")


def test_listener_api_key_is_removed_before_no_auth_upstream(tmp_path, monkeypatch):
    rendered = _render_envoy_config(
        tmp_path,
        monkeypatch,
        """
version: v0.5
listeners:
  - name: http-8899
    address: 0.0.0.0
    port: 8899
    api_keys:
      - router-client-secret
providers:
  defaults:
    model: local-model
  models:
    - name: local-model
      backend_refs:
        - provider: vllm
          endpoint: 127.0.0.1:8000
recipes:
  - name: default
""",
        extproc_host="localhost",
        router_api_host="localhost",
    )

    listener = rendered["static_resources"]["listeners"][0]
    http_filters = listener["filter_chains"][0]["filters"][0]["typed_config"][
        "http_filters"
    ]
    inline_code = next(
        item["typed_config"]["inline_code"]
        for item in http_filters
        if "inline_code" in item.get("typed_config", {})
    )
    azure_key = 'token = request_handle:headers():get("api-key")'
    accepted = "if token and VALID_KEYS[token] then"
    assert azure_key in inline_code
    assert accepted in inline_code
    accepted_at = inline_code.index(accepted)
    returned_at = inline_code.index("return", accepted_at)
    assert inline_code.index(azure_key) < accepted_at
    for header in ("authorization", "api-key"):
        strip = f'request_handle:headers():remove("{header}")'
        assert strip in inline_code
        assert accepted_at < inline_code.index(strip) < returned_at


def test_envoy_mode_refuses_a_tls_listener(tmp_path, monkeypatch):
    with pytest.raises(
        ValueError, match="listener 'https-8443': tls is served in standalone mode"
    ):
        _render_envoy_config(
            tmp_path,
            monkeypatch,
            """
version: v0.5
listeners:
  - name: https-8443
    address: 0.0.0.0
    port: 8443
    tls:
      cert_file: certs/tls.crt
      key_file: certs/tls.key
providers:
  defaults:
    model: local-model
  models:
    - name: local-model
      backend_refs:
        - provider: vllm
          endpoint: 127.0.0.1:8000
recipes:
  - name: default
""",
            extproc_host="localhost",
            router_api_host="localhost",
        )


def test_envoy_mode_refuses_a_listener_model_allow_list(tmp_path, monkeypatch):
    with pytest.raises(
        ValueError,
        match=re.escape(
            "listener 'public': apis.chat_completions.models is enforced in standalone mode"
        ),
    ):
        _render_envoy_config(
            tmp_path,
            monkeypatch,
            """
version: v0.5
listeners:
  - name: public
    address: 0.0.0.0
    port: 8899
    api_keys: [workshop-key]
    apis:
      openai: {models: [vllm-sr/auto]}
providers:
  defaults:
    model: local-model
  models:
    - name: local-model
      backend_refs:
        - provider: vllm
          endpoint: 127.0.0.1:8000
recipes:
  - name: default
""",
            extproc_host="localhost",
            router_api_host="localhost",
        )


def test_envoy_mode_refuses_a_listener_system_one_api(tmp_path, monkeypatch):
    # ext_proc answers /v1/systemone with 404, so a published model would be
    # unreachable behind the generated Envoy listener.
    with pytest.raises(
        ValueError,
        match=re.escape(
            "listener 'public': apis.systemone is served in standalone mode"
        ),
    ):
        _render_envoy_config(
            tmp_path,
            monkeypatch,
            """
version: v0.5
listeners:
  - name: public
    address: 0.0.0.0
    port: 8899
    apis:
      openai: {}
      systemone:
        models: [vllm-sr/d3-ultra]
providers:
  defaults:
    model: local-model
  models:
    - name: local-model
      backend_refs:
        - provider: vllm
          endpoint: 127.0.0.1:8000
recipes:
  - name: default
""",
            extproc_host="localhost",
            router_api_host="localhost",
        )


def test_envoy_listener_names_itself_to_the_router_and_leaves_it_the_apis(
    tmp_path, monkeypatch
):
    # The Router applies a listener's apis to the client's path. A route that
    # matched them would read the provider path the body phase sets instead
    # (#7447), so every route matches any path.
    rendered = _render_envoy_config(
        tmp_path,
        monkeypatch,
        """
version: v0.5
listeners:
  - name: public
    address: 0.0.0.0
    port: 8899
    apis:
      openai: {}
      messages: {}
  - name: open
    address: 0.0.0.0
    port: 8900
providers:
  defaults:
    model: local-model
  models:
    - name: local-model
      backend_refs:
        - provider: vllm
          endpoint: 127.0.0.1:8000
recipes:
  - name: default
""",
        extproc_host="localhost",
        router_api_host="localhost",
    )
    listeners = rendered["static_resources"]["listeners"][:2]
    assert [listener["name"] for listener in listeners] == ["public", "open"]
    for listener in listeners:
        manager = listener["filter_chains"][0]["filters"][0]["typed_config"]
        assert _listener_name_mutations(manager) == [
            {
                "append": {
                    "header": {"key": "x-vsr-listener", "value": listener["name"]},
                    "append_action": "OVERWRITE_IF_EXISTS_OR_ADD",
                }
            }
        ]
        virtual_host = manager["route_config"]["virtual_hosts"][0]
        assert "x-vsr-listener" in virtual_host["request_headers_to_remove"]
        routes = virtual_host["routes"]
        assert routes and all(
            route["match"]["prefix"] == "/" and "safe_regex" not in route["match"]
            for route in routes
        )
        assert not any("direct_response" in route for route in routes)


def test_default_envoy_listener_names_no_listener_to_the_router(tmp_path, monkeypatch):
    # The Router's config has no listener of that name, and answers 503 for a
    # listener it does not know, so a client's value is removed too.
    rendered = _render_envoy_config(
        tmp_path,
        monkeypatch,
        """
version: v0.5
providers:
  defaults:
    model: local-model
  models:
    - name: local-model
      backend_refs:
        - provider: vllm
          endpoint: 127.0.0.1:8000
recipes:
  - name: default
""",
        extproc_host="localhost",
        router_api_host="localhost",
    )
    (listener,) = rendered["static_resources"]["listeners"]
    manager = listener["filter_chains"][0]["filters"][0]["typed_config"]
    assert _listener_name_mutations(manager) == [{"remove": "x-vsr-listener"}]


def _listener_name_mutations(manager):
    """The x-vsr-listener mutations of the filter that names the listener ahead of ext_proc."""
    names = [f["name"] for f in manager["http_filters"]]
    at = names.index("name-listener")
    assert at < names.index("envoy.filters.http.ext_proc"), names
    mutations = manager["http_filters"][at]["typed_config"]["mutations"]
    return mutations["request_mutations"]


def test_weighted_backend_refs_preserve_weights_and_shared_path(tmp_path, monkeypatch):
    """Weighted refs should retain endpoint weights and one shared route path."""
    rendered = _render_envoy_config(
        tmp_path,
        monkeypatch,
        """
version: v0.5
listeners:
  - name: "http-8899"
    address: "0.0.0.0"
    port: 8899
providers:
  defaults:
    model: "test-model"
  models:
    - name: "test-model"
      backend_refs:
        - name: "primary"
          endpoint: "http://10.0.0.1:8000/v1"
          provider: "vllm"
          weight: 75
        - name: "secondary"
          endpoint: "http://10.0.0.2:8001/v1"
          provider: "vllm"
          weight: 25
recipes:
  - name: default
    decisions:
      - name: "default-route"
        description: "default route"
        priority: 100
        rules:
          operator: "AND"
          conditions: []
        modelRefs:
          - model: "test-model"
            use_reasoning: false
""",
        extproc_host="localhost",
        router_api_host="localhost",
    )

    # --- cluster assertions ---
    cluster = _cluster_by_name(rendered, "model_test_2dmodel_cluster")
    assert cluster["connect_timeout"] == "10s"
    assert cluster["type"] == "STATIC"
    assert "dns_lookup_family" not in cluster
    # an idle connection closes before a 5s keep-alive backend closes it
    options = cluster["typed_extension_protocol_options"][
        "envoy.extensions.upstreams.http.v3.HttpProtocolOptions"
    ]
    assert options["common_http_protocol_options"]["idle_timeout"] == "4s"
    lb_endpoints = cluster["load_assignment"]["endpoints"][0]["lb_endpoints"]
    assert [endpoint["load_balancing_weight"] for endpoint in lb_endpoints] == [
        75,
        25,
    ]
    addresses = [
        endpoint["endpoint"]["address"]["socket_address"] for endpoint in lb_endpoints
    ]
    assert addresses == [
        {"address": "10.0.0.1", "port_value": 8000},
        {"address": "10.0.0.2", "port_value": 8001},
    ]
    assert [endpoint["endpoint"]["hostname"] for endpoint in lb_endpoints] == [
        "10.0.0.1:8000",
        "10.0.0.2:8001",
    ]

    # --- route assertions ---
    route = _model_route(rendered, "test-model")
    route_action = route["route"]
    assert route_action["auto_host_rewrite"] is True
    assert "host_rewrite_literal" not in route_action
    assert "regex_rewrite" not in route_action

    default_route_action = _default_route(rendered)["route"]
    assert default_route_action["auto_host_rewrite"] is True
    assert "host_rewrite_literal" not in default_route_action
    assert (
        default_route_action["regex_rewrite"]["pattern"]["regex"] == r"^/v1([/?].*)?$"
    )
    assert default_route_action["regex_rewrite"]["substitution"] == "/v1\\1"


def test_base_url_path_rewrite_is_idempotent(tmp_path, monkeypatch):
    rendered = _render_envoy_config(
        tmp_path,
        monkeypatch,
        """
version: v0.5
listeners:
  - name: "http-8899"
    address: "0.0.0.0"
    port: 8899
providers:
  defaults:
    model: "gemini-model"
  models:
    - name: "gemini-model"
      provider_model_id: "gemini-model"
      backend_refs:
        - name: "gemini"
          endpoint: "https://generativelanguage.googleapis.com/v1beta/openai"
          provider: "openai"
          weight: 100
recipes:
  - name: default
    decisions:
      - name: "default-route"
        description: "default route"
        priority: 100
        rules:
          operator: "AND"
          conditions: []
        modelRefs:
          - model: "gemini-model"
            use_reasoning: false
""",
        extproc_host="localhost",
        router_api_host="localhost",
    )

    # ext_proc owns the complete path after model selection. The fallback route
    # still rewrites the original ingress path when semantic processing is skipped.
    assert "regex_rewrite" not in _model_route(rendered, "gemini-model")["route"]

    rewrite = _default_route(rendered)["route"]["regex_rewrite"]
    pattern = rewrite["pattern"]["regex"]
    substitution = rewrite["substitution"]
    assert pattern == r"^/v1([/?].*)?$"
    for request_path, upstream_path in (
        ("/v1", "/v1beta/openai"),
        (
            "/v1/chat/completions",
            "/v1beta/openai/chat/completions",
        ),
        (
            "/v1?api-version=test",
            "/v1beta/openai?api-version=test",
        ),
    ):
        rewritten_path = re.sub(pattern, substitution, request_path)
        assert rewritten_path == upstream_path
        assert re.sub(pattern, substitution, rewritten_path) == upstream_path


@pytest.mark.parametrize(
    "prefix",
    [
        "/v1/chat",
        "/v1/provider",
        "/v1/provider.v2",
        "/v1/provider+api",
        "/v1/provider/nested",
    ],
)
def test_selected_model_route_does_not_rewrite_overlapping_provider_path(
    tmp_path, monkeypatch, prefix
):
    """Do not confuse an overlapping provider prefix with an ingress path."""
    rendered = _render_envoy_config(
        tmp_path,
        monkeypatch,
        """
version: v0.5
listeners:
  - name: "http-8899"
    address: "0.0.0.0"
    port: 8899
providers:
  defaults:
    model: "provider-model"
  models:
    - name: "provider-model"
      provider_model_id: "provider-model"
      backend_refs:
        - name: "provider"
          endpoint: "https://api.example.com/v1/chat"
          provider: "openai"
          weight: 100
recipes:
  - name: default
    decisions:
      - name: "default-route"
        description: "default route"
        priority: 100
        rules:
          operator: "AND"
          conditions: []
        modelRefs:
          - model: "provider-model"
            use_reasoning: false
""".replace(
            "https://api.example.com/v1/chat", "https://api.example.com" + prefix
        ),
        extproc_host="localhost",
        router_api_host="localhost",
    )

    assert "regex_rewrite" not in _model_route(rendered, "provider-model")["route"]

    rewrite = _default_route(rendered)["route"]["regex_rewrite"]
    assert rewrite["pattern"]["regex"] == r"^/v1([/?].*)?$"
    assert rewrite["substitution"] == prefix + "\\1"
    for suffix in (
        "",
        "?key=value",
        "/chat/completions",
        "/responses?stream=true",
        "/providers/chat",
    ):
        assert (
            re.sub(
                rewrite["pattern"]["regex"],
                rewrite["substitution"],
                "/v1" + suffix,
            )
            == prefix + suffix
        )


def test_provider_reliability_renders_retry_outlier_and_least_request(
    tmp_path, monkeypatch
):
    rendered = _render_envoy_config(
        tmp_path,
        monkeypatch,
        """
version: v0.5
listeners:
  - name: http-8899
    address: 0.0.0.0
    port: 8899
providers:
  defaults:
    model: test-model
  models:
    - name: test-model
      reliability:
        lb_policy: least_request
        retry_count: 2
        retry_on: connect-failure,refused-stream
        consecutive_5xx: 5
        base_ejection_time: 45s
        max_ejection_percent: 25
        health_check_path: /health
        health_check_interval: 15s
        health_check_timeout: 3s
      backend_refs:
        - endpoint: 10.0.0.1:8000
          provider: vllm
        - endpoint: 10.0.0.2:8000
          provider: vllm
recipes:
  - name: default
    decisions:
      - name: default-route
        description: default route
        priority: 100
        rules:
          operator: AND
          conditions: []
        modelRefs:
          - model: test-model
""",
        extproc_host="localhost",
        router_api_host="localhost",
    )

    route = _model_route(rendered, "test-model")["route"]
    # Retries prefer an endpoint the request has not tried, as the native
    # gateway's do.
    assert route["retry_policy"] == {
        "retry_on": "connect-failure,refused-stream",
        "num_retries": 2,
        "retry_host_predicate": [
            {
                "name": "envoy.retry_host_predicates.previous_hosts",
                "typed_config": {
                    "@type": "type.googleapis.com/envoy.extensions.retry.host."
                    "previous_hosts.v3.PreviousHostsPredicate"
                },
            }
        ],
        "host_selection_retry_max_attempts": 3,
    }
    cluster = _cluster_by_name(rendered, "model_test_2dmodel_cluster")
    assert cluster["lb_policy"] == "LEAST_REQUEST"
    assert cluster["least_request_lb_config"]["choice_count"] == 2
    assert cluster["outlier_detection"]["consecutive_5xx"] == 5
    assert cluster["outlier_detection"]["base_ejection_time"] == "45s"
    assert cluster["outlier_detection"]["max_ejection_percent"] == 25
    assert cluster["health_checks"][0]["http_health_check"]["path"] == "/health"
    assert cluster["health_checks"][0]["interval"] == "15s"
    assert cluster["health_checks"][0]["timeout"] == "3s"
    assert cluster["circuit_breakers"]["thresholds"][0]["max_requests"] == 4096


def test_backend_ref_domain_with_path_produces_correct_envoy_cluster_and_route(
    tmp_path, monkeypatch
):
    """Backend ref https://api.example.com/compatible-mode/v1 should produce
    address=api.example.com, port=443, host_authority=api.example.com (standard
    port omitted), LOGICAL_DNS cluster, and a fallback path-prefix rewrite."""
    rendered = _render_envoy_config(
        tmp_path,
        monkeypatch,
        """
version: v0.5
listeners:
  - name: "http-8899"
    address: "0.0.0.0"
    port: 8899
providers:
  defaults:
    model: "test-model"
  models:
    - name: "test-model"
      backend_refs:
        - name: "primary"
          endpoint: "https://api.example.com/compatible-mode/v1/"
          provider: "vllm"
          weight: 100
recipes:
  - name: default
    decisions:
      - name: "default-route"
        description: "default route"
        priority: 100
        rules:
          operator: "AND"
          conditions: []
        modelRefs:
          - model: "test-model"
            use_reasoning: false
""",
        extproc_host="localhost",
        router_api_host="localhost",
    )

    # --- cluster assertions ---
    cluster = _cluster_by_name(rendered, "model_test_2dmodel_cluster")
    assert cluster["type"] == "LOGICAL_DNS"
    assert cluster["dns_lookup_family"] == "V4_PREFERRED"
    ep = cluster["load_assignment"]["endpoints"][0]["lb_endpoints"][0]["endpoint"]
    assert ep["address"]["socket_address"]["address"] == "api.example.com"
    assert ep["address"]["socket_address"]["port_value"] == 443
    assert ep["hostname"] == "api.example.com"

    # --- route assertions ---
    route = _model_route(rendered, "test-model")
    route_action = route["route"]
    # standard port 443 → host_authority should omit port
    assert route_action["host_rewrite_literal"] == "api.example.com"
    assert "regex_rewrite" not in route_action
    default_route_action = _default_route(rendered)["route"]
    assert (
        default_route_action["regex_rewrite"]["pattern"]["regex"] == r"^/v1([/?].*)?$"
    )
    assert (
        default_route_action["regex_rewrite"]["substitution"]
        == "/compatible-mode/v1\\1"
    )


def test_hostname_backend_pool_uses_strict_dns_preferring_ipv4(tmp_path, monkeypatch):
    """Two hostname backends should render a STRICT_DNS cluster with V4_PREFERRED."""
    rendered = _render_envoy_config(
        tmp_path,
        monkeypatch,
        """
version: v0.5
listeners:
  - name: "http-8899"
    address: "0.0.0.0"
    port: 8899
providers:
  defaults:
    model: "test-model"
  models:
    - name: "test-model"
      backend_refs:
        - name: "primary"
          endpoint: "http://host.docker.internal:8000/v1"
          provider: "vllm"
          weight: 1
        - name: "secondary"
          endpoint: "http://host.docker.internal:8001/v1"
          provider: "vllm"
          weight: 1
recipes:
  - name: default
    decisions:
      - name: "default-route"
        description: "default route"
        priority: 100
        rules:
          operator: "AND"
          conditions: []
        modelRefs:
          - model: "test-model"
            use_reasoning: false
""",
        extproc_host="localhost",
        router_api_host="localhost",
    )

    cluster = _cluster_by_name(rendered, "model_test_2dmodel_cluster")
    assert cluster["type"] == "STRICT_DNS"
    assert cluster["dns_lookup_family"] == "V4_PREFERRED"


def test_backend_ref_https_base_url_uses_tls_and_explicit_extra_headers(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-openrouter")
    rendered = _render_envoy_config(
        tmp_path,
        monkeypatch,
        """
version: v0.5
listeners:
  - name: "http-8899"
    address: "0.0.0.0"
    port: 8899
providers:
  defaults:
    model: "test-model"
  models:
    - name: "test-model"
      provider_model_id: "openai/gpt-4o-mini"
      backend_refs:
        - name: "openrouter"
          endpoint: "https://openrouter.ai/api/v1"
          provider: "openai"
          auth: {header: "Authorization", prefix: "Bearer", api_key_env: "OPENROUTER_API_KEY"}
          headers:
            X-Test-Trace: "router-flow"
            X-Test-Tenant: "eval"
          weight: 1
recipes:
  - name: default
    decisions:
      - name: "default-route"
        description: "default route"
        priority: 100
        rules:
          operator: "AND"
          conditions: []
        modelRefs:
          - model: "test-model"
            use_reasoning: false
""",
        extproc_host="localhost",
        router_api_host="localhost",
    )

    cluster = _cluster_by_name(rendered, "model_test_2dmodel_cluster")
    assert cluster["type"] == "LOGICAL_DNS"
    assert cluster["transport_socket"]["name"] == "envoy.transport_sockets.tls"
    tls_context = cluster["transport_socket"]["typed_config"]
    assert tls_context["sni"] == "openrouter.ai"
    assert tls_context["auto_sni_san_validation"] is True
    assert (
        tls_context["common_tls_context"]["validation_context"]["trusted_ca"][
            "filename"
        ]
        == "/etc/ssl/certs/ca-certificates.crt"
    )
    # the TLS backend stays on HTTP/1.1: only the idle timeout is set
    options = cluster["typed_extension_protocol_options"][
        "envoy.extensions.upstreams.http.v3.HttpProtocolOptions"
    ]
    assert options["explicit_http_config"] == {"http_protocol_options": {}}

    route = _model_route(rendered, "test-model")
    route_action = route["route"]
    assert route_action["host_rewrite_literal"] == "openrouter.ai"
    assert "regex_rewrite" not in route_action
    assert (
        _default_route(rendered)["route"]["regex_rewrite"]["substitution"]
        == "/api/v1\\1"
    )

    headers = {
        item["header"]["key"]: item["header"]["value"]
        for item in route["request_headers_to_add"]
    }
    assert headers["X-Test-Trace"] == "router-flow"
    assert headers["X-Test-Tenant"] == "eval"
    assert "Authorization" not in headers
    assert "sk-test-openrouter" not in yaml.safe_dump(rendered)


def test_https_pool_rejects_distinct_tls_server_names(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="TLS server name differ"):
        _render_envoy_config(
            tmp_path,
            monkeypatch,
            """
version: v0.5
listeners:
  - name: "http-8899"
    address: "0.0.0.0"
    port: 8899
providers:
  defaults:
    model: "test-model"
  models:
    - name: "test-model"
      provider_model_id: "openai/gpt-4o-mini"
      backend_refs:
        - name: "primary"
          endpoint: "https://primary.example.com/v1"
          provider: "openai"
          auth: {api_key_env: "OPENAI_API_KEY"}
          weight: 1
        - name: "secondary"
          endpoint: "https://secondary.example.com/v1"
          provider: "openai"
          auth: {api_key_env: "OPENAI_API_KEY"}
          weight: 1
recipes:
  - name: default
    decisions:
      - name: "default-route"
        description: "default route"
        priority: 100
        rules:
          operator: "AND"
          conditions: []
        modelRefs:
          - model: "test-model"
            use_reasoning: false
""",
            extproc_host="localhost",
            router_api_host="localhost",
        )


def test_https_backend_rejects_ip_literal_certificate_identity(tmp_path, monkeypatch):
    with pytest.raises(
        ValueError,
        match="HTTPS endpoint must use a DNS hostname",
    ):
        _render_envoy_config(
            tmp_path,
            monkeypatch,
            """
version: v0.5
listeners:
  - name: http-8899
    address: 0.0.0.0
    port: 8899
providers:
  defaults:
    model: test-model
  models:
    - name: test-model
      backend_refs:
        - provider: openai-compatible
          endpoint: https://192.0.2.1/v1
recipes:
  - name: default
""",
            extproc_host="localhost",
            router_api_host="localhost",
        )


def test_generate_envoy_config_custom_anthropic_upstream_rewrites_host(
    tmp_path, monkeypatch
):
    rendered = _render_envoy_config(
        tmp_path,
        monkeypatch,
        """
version: v0.5
listeners:
  - name: "http-8899"
    address: "0.0.0.0"
    port: 8899
providers:
  defaults:
    model: "claude-sonnet-4.6"
  models:
    - name: "claude-sonnet-4.6"
      api_format: "anthropic"
      backend_refs:
        - name: "anthropic-primary"
          weight: 100
          endpoint: "https://domain.com/Anthropic"
          provider: "anthropic"
recipes:
  - name: default
    decisions:
      - name: "default-route"
        description: "default route"
        priority: 100
        rules:
          operator: "AND"
          conditions: []
        modelRefs:
          - model: "claude-sonnet-4.6"
            use_reasoning: false
""",
        extproc_host="vllm-sr-router-container",
        router_api_host="vllm-sr-router-container",
    )

    route = _model_route(rendered, "claude-sonnet-4.6")
    assert route["route"]["cluster"] == "model_claude_2dsonnet_2d4_2e6_cluster"
    assert route["route"]["host_rewrite_literal"] == "domain.com"

    with pytest.raises(AssertionError):
        _cluster_by_name(rendered, "anthropic_api_cluster")


def test_generate_envoy_config_rejects_backendless_physical_model(
    tmp_path, monkeypatch
):
    with pytest.raises(
        CatalogProviderProjectionError,
        match="must define backend_refs with an explicit Provider ID",
    ):
        _render_envoy_config(
            tmp_path,
            monkeypatch,
            """
version: v0.5
listeners:
  - name: "http-8899"
    address: "0.0.0.0"
    port: 8899
providers:
  defaults:
    model: "claude-test"
  models:
    - name: "claude-test"
      api_format: "anthropic"
recipes:
  - name: default
    decisions:
      - name: "default-route"
        description: "default route"
        priority: 100
        rules:
          operator: "AND"
          conditions: []
        modelRefs:
          - model: "claude-test"
            use_reasoning: false
""",
            extproc_host="vllm-sr-router-container",
            router_api_host="vllm-sr-router-container",
        )


def test_envoy_template_has_no_provider_specific_anthropic_inventory():
    template = (REPO_ROOT / "src/vllm-sr/cli/templates/envoy.template.yaml").read_text()

    assert "anthropic_models" not in template
    assert "anthropic_api_cluster" not in template
    assert "api.anthropic.com" not in template
