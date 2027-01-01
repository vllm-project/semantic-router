package config

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	yamlv3 "gopkg.in/yaml.v3"
)

var maintainedFullConfigAssets = []string{
	"deploy/kubernetes/istio/config.yaml",
	"deploy/kubernetes/llmd-base/llmd+public-llm/config.yaml.local",
	"deploy/kubernetes/llmd-base/llmd+public-llm/config.yaml.openai",
	"deploy/kubernetes/observability/dashboard/config.yaml",
	"deploy/openshift/config-openshift.yaml",
	repoRel("e2e", "config", "config.agent-smoke.amd.yaml"),
	repoRel("e2e", "config", "config.agent-smoke.cpu.yaml"),
	repoRel("e2e", "config", "config.authz-rbac-demo.yaml"),
	repoRel("e2e", "config", "config.authz-rbac.yaml"),
	repoRel("e2e", "config", "config.e2e.yaml"),
	repoRel("e2e", "config", "config.hallucination.yaml"),
	repoRel("e2e", "config", "config.memory-user.yaml"),
	repoRel("e2e", "config", "config.modality-routing.yaml"),
	repoRel("e2e", "config", "config.multi-endpoint.yaml"),
	repoRel("e2e", "config", "config.multi-provider.yaml"),
	repoRel("e2e", "config", "config.response-api-redis.yaml"),
	repoRel("e2e", "config", "config.response-api.yaml"),
	repoRel("e2e", "config", "config.testing.yaml"),
	repoRel("e2e", "profiles", "routing-strategies", "config-with-embedding.yaml"),
	repoRel("bench", "hallucination", "config.yaml"),
	repoRel("bench", "hallucination", "config-7b.yaml"),
}

var maintainedEmbeddedConfigAssets = []string{
	"deploy/kserve/configmap-router-config.yaml",
	"deploy/kserve/configmap-router-config-simulator.yaml",
	"deploy/kserve/example-multi-model-config.yaml",
}

var maintainedValuesConfigAssets = []string{
	"deploy/helm/semantic-router/values.yaml",
	"deploy/kubernetes/agentgateway/semantic-router-values/values.yaml",
	"deploy/kubernetes/ai-gateway/semantic-router-values/responses-state.yaml",
	"deploy/kubernetes/ai-gateway/semantic-router-values/values.yaml",
	"deploy/kubernetes/aibrix/semantic-router-values/values.yaml",
	"deploy/kubernetes/dynamo/semantic-router-values/values.yaml",
	"deploy/kubernetes/istio/semantic-router-values/values.yaml",
	"deploy/kubernetes/llm-d/semantic-router-values/values.yaml",
	repoRel("e2e", "profiles", "ai-gateway", "values.yaml"),
	repoRel("e2e", "profiles", "authz-rbac", "values.yaml"),
	repoRel("e2e", "profiles", "dashboard", "values.yaml"),
	repoRel("e2e", "profiles", "dynamic-config", "values.yaml"),
	repoRel("e2e", "profiles", "multi-endpoint", "values.yaml"),
	repoRel("e2e", "profiles", "production-stack", "values.yaml"),
	repoRel("e2e", "profiles", "rag-hybrid-search", "values.yaml"),
	repoRel("e2e", "profiles", "response-api-redis-cluster", "values.yaml"),
	repoRel("e2e", "profiles", "response-api-redis", "values.yaml"),
	repoRel("e2e", "profiles", "response-api", "values.yaml"),
	repoRel("e2e", "profiles", "routing-strategies", "values.yaml"),
	repoRel("e2e", "profiles", "selector-algorithms", "values.yaml"),
	repoRel("e2e", "profiles", "streaming", "values.yaml"),
}

func TestMaintainedConfigAssetsUseCanonicalV05Contract(t *testing.T) {
	for _, rel := range maintainedFullConfigAssets {
		t.Run(rel, func(t *testing.T) {
			validateMaintainedConfigAsset(t, rel, readMaintainedConfigAsset(t, rel))
		})
	}

	for _, rel := range maintainedEmbeddedConfigAssets {
		t.Run(rel, func(t *testing.T) {
			validateMaintainedConfigAsset(t, rel, readEmbeddedConfigAsset(t, rel))
		})
	}

	for _, rel := range maintainedValuesConfigAssets {
		t.Run(rel, func(t *testing.T) {
			validateMaintainedConfigAsset(t, rel, readValuesConfigAsset(t, rel))
		})
	}
}

func TestIstioEnvoyFilterRouterNameIsUnique(t *testing.T) {
	const rel = "deploy/kubernetes/istio/envoyfilter.yaml"
	root := decodeYAMLMap(t, mustReadRepoFile(t, rel), rel)
	patches, ok := mustAssetMapValue(t, root, "spec", rel)["configPatches"].([]interface{})
	if !ok || len(patches) == 0 {
		t.Fatalf("%s has no configPatches", rel)
	}
	routerFilters := 0
	for i, item := range patches {
		patch, ok := item.(map[string]interface{})
		if !ok {
			t.Fatalf("%s configPatches[%d] is not a map", rel, i)
		}
		value := mustAssetMapValue(t, mustAssetMapValue(t, patch, "patch", rel), "value", rel)
		typed, _ := value["typed_config"].(map[string]interface{})
		if typed["@type"] != "type.googleapis.com/envoy.extensions.filters.http.ext_proc.v3.ExternalProcessor" {
			continue
		}
		routerFilters++
		// Istio keys InferencePool per-route ext_proc config by this name.
		name, _ := value["name"].(string)
		if name == "" || name == "envoy.filters.http.ext_proc" {
			t.Fatalf("%s configPatches[%d] names the router filter %q; it needs a unique name or InferencePool routes override it", rel, i, name)
		}
	}
	if routerFilters == 0 {
		t.Fatalf("%s has no ext_proc router filter patch", rel)
	}
}

var maintainedStandaloneEnvoyAssets = []string{
	"deploy/local/envoy.yaml",
	"deploy/openshift/envoy-openshift.yaml",
	"deploy/kserve/configmap-envoy-config.yaml",
	"deploy/kserve/configmap-envoy-config-simulator.yaml",
}

var requiredStrippedClientIdentityHeaders = []string{
	"x-authz-user-id",
	"x-authz-user-groups",
	"x-authz-team-id",
	"x-authz-tenant-id",
	"x-vsr-delegated-credential",
	"x-vsr-listener",
}

var (
	envoyTemplatePlaceholderPattern = regexp.MustCompile(`\{\{[A-Z0-9_]+\}\}`)
	luaHeaderRemovePattern          = regexp.MustCompile(`request_handle:headers\(\):remove\(["']([^"']+)["']\)`)
)

func TestMaintainedStandaloneEnvoyConfigsStripClientIdentityHeaders(t *testing.T) {
	for _, rel := range maintainedStandaloneEnvoyAssets {
		t.Run(rel, func(t *testing.T) {
			envoyDoc := decodeMaintainedStandaloneEnvoyAsset(t, rel)
			listeners, hasListeners := mustAssetMapValue(t, envoyDoc, "static_resources", rel)["listeners"].([]interface{})
			if !hasListeners || len(listeners) == 0 {
				t.Fatalf("%s has no static_resources.listeners", rel)
			}
			for listenerIdx, item := range listeners {
				listener, isListener := item.(map[string]interface{})
				if !isListener {
					t.Fatalf("%s listeners[%d] is not a map", rel, listenerIdx)
				}
				chains, hasChains := listener["filter_chains"].([]interface{})
				if !hasChains || len(chains) == 0 {
					continue
				}
				for chainIdx, chainItem := range chains {
					chain, isChain := chainItem.(map[string]interface{})
					if !isChain {
						continue
					}
					filters, hasFilters := chain["filters"].([]interface{})
					if !hasFilters {
						continue
					}
					for filterIdx, filterItem := range filters {
						filterMap, isFilter := filterItem.(map[string]interface{})
						if !isFilter || filterMap["name"] != "envoy.filters.network.http_connection_manager" {
							continue
						}
						hcm := mustAssetMapValue(t, filterMap, "typed_config", rel)
						httpFilters, hasHTTPFilters := hcm["http_filters"].([]interface{})
						if !hasHTTPFilters {
							t.Fatalf("%s listeners[%d].filter_chains[%d].filters[%d] has no http_filters", rel, listenerIdx, chainIdx, filterIdx)
						}
						extProcIdx := -1
						for i, hfItem := range httpFilters {
							if hf, isExtProc := hfItem.(map[string]interface{}); isExtProc && hf["name"] == "envoy.filters.http.ext_proc" {
								extProcIdx = i
								break
							}
						}
						if extProcIdx < 0 {
							continue
						}
						stripped := collectHeadersStrippedBeforeExtProc(httpFilters[:extProcIdx])
						for _, header := range requiredStrippedClientIdentityHeaders {
							if !stripped[header] {
								t.Errorf("%s does not strip client header %q ahead of envoy.filters.http.ext_proc", rel, header)
							}
						}

						routeConfig := mustAssetMapValue(t, hcm, "route_config", rel)
						virtualHosts, hasVirtualHosts := routeConfig["virtual_hosts"].([]interface{})
						if !hasVirtualHosts || len(virtualHosts) == 0 {
							t.Fatalf("%s has no route_config.virtual_hosts", rel)
						}
						for vhIdx, vhItem := range virtualHosts {
							vh, isVH := vhItem.(map[string]interface{})
							if !isVH {
								continue
							}
							removed := collectLowercaseStrings(vh["request_headers_to_remove"])
							for _, header := range requiredStrippedClientIdentityHeaders {
								if !removed[header] {
									t.Errorf("%s virtual_hosts[%d].request_headers_to_remove is missing %q", rel, vhIdx, header)
								}
							}
						}
					}
				}
			}
		})
	}
}

func decodeMaintainedStandaloneEnvoyAsset(t *testing.T, rel string) map[string]interface{} {
	t.Helper()
	root := decodeYAMLMap(t, mustReadRepoFile(t, rel), rel)
	if root["kind"] == "ConfigMap" {
		data := mustAssetMapValue(t, root, "data", rel)
		rawEnvoy, hasEnvoy := data["envoy.yaml"].(string)
		if !hasEnvoy || rawEnvoy == "" {
			t.Fatalf("%s is missing data.envoy.yaml", rel)
		}
		sanitized := envoyTemplatePlaceholderPattern.ReplaceAllString(rawEnvoy, "placeholder")
		return decodeYAMLMap(t, []byte(sanitized), rel)
	}
	return root
}

func collectHeadersStrippedBeforeExtProc(filters []interface{}) map[string]bool {
	stripped := make(map[string]bool)
	for _, item := range filters {
		filterMap, isFilter := item.(map[string]interface{})
		if !isFilter {
			continue
		}
		typed, _ := filterMap["typed_config"].(map[string]interface{})
		switch typed["@type"] {
		case "type.googleapis.com/envoy.extensions.filters.http.header_mutation.v3.HeaderMutation":
			mutations, _ := typed["mutations"].(map[string]interface{})
			reqMutations, _ := mutations["request_mutations"].([]interface{})
			for _, mutItem := range reqMutations {
				if mut, isMut := mutItem.(map[string]interface{}); isMut {
					if header, hasHeader := mut["remove"].(string); hasHeader && header != "" {
						stripped[strings.ToLower(header)] = true
					}
				}
			}
		case "type.googleapis.com/envoy.extensions.filters.http.lua.v3.Lua":
			code, _ := typed["inline_code"].(string)
			for _, match := range luaHeaderRemovePattern.FindAllStringSubmatch(code, -1) {
				if len(match) > 1 && match[1] != "" {
					stripped[strings.ToLower(match[1])] = true
				}
			}
		}
	}
	return stripped
}

func collectLowercaseStrings(raw interface{}) map[string]bool {
	items, ok := raw.([]interface{})
	if !ok {
		return nil
	}
	out := make(map[string]bool, len(items))
	for _, item := range items {
		if s, ok := item.(string); ok && s != "" {
			out[strings.ToLower(s)] = true
		}
	}
	return out
}

func readMaintainedConfigAsset(t *testing.T, rel string) []byte {
	t.Helper()
	return mustReadRepoFile(t, rel)
}

func readEmbeddedConfigAsset(t *testing.T, rel string) []byte {
	t.Helper()
	root := decodeYAMLMap(t, mustReadRepoFile(t, rel), rel)
	data := mustAssetMapValue(t, root, "data", rel)
	rawConfig, ok := data["config.yaml"].(string)
	if !ok || rawConfig == "" {
		t.Fatalf("%s is missing data.config.yaml", rel)
	}
	return []byte(rawConfig)
}

func readValuesConfigAsset(t *testing.T, rel string) []byte {
	t.Helper()
	root := decodeYAMLMap(t, mustReadRepoFile(t, rel), rel)
	rawConfig, ok := root["configOverride"]
	if !ok || rawConfig == nil {
		rawConfig, ok = root["config"]
	}
	if !ok {
		t.Fatalf("%s is missing top-level config or configOverride block", rel)
	}
	data, err := yamlv3.Marshal(rawConfig)
	if err != nil {
		t.Fatalf("failed to marshal %s config block: %v", rel, err)
	}
	return data
}

func validateMaintainedConfigAsset(t *testing.T, rel string, data []byte) {
	t.Helper()
	raw := decodeYAMLMap(t, data, rel)
	assertNoLegacySteadyStateKeys(t, rel, raw)
	assertNoRemovedDomainPolicyKeys(t, rel, raw)
	if _, err := ParseYAMLBytes(data); err != nil {
		t.Fatalf("%s no longer parses as a maintained canonical config asset: %v", rel, err)
	}
}

// removedDomainPolicyKeys are per-domain policy keys from the pre-plugin config
// schema. #681 moved these behaviours onto decision plugins and reduced
// recipes[default].signals.domains to metadata plus model scores, so the loader has
// ignored them ever since. A shipped asset that still sets one advertises a
// knob the router does not have.
var removedDomainPolicyKeys = []string{
	"system_prompt_enabled",
	"system_prompt_mode",
	"semantic_cache_enabled",
	"semantic_cache_similarity_threshold",
	"jailbreak_enabled",
	"jailbreak_threshold",
	"pii_enabled",
	"pii_threshold",
}

func assertNoRemovedDomainPolicyKeys(t *testing.T, rel string, raw map[string]interface{}) {
	t.Helper()
	for _, domain := range assetDomainEntries(raw) {
		name, _ := domain["name"].(string)
		for _, key := range removedDomainPolicyKeys {
			if _, ok := domain[key]; ok {
				t.Errorf("%s sets removed per-domain policy key %q on domain %q; the router ignores it, configure the matching decision plugin instead", rel, key, name)
			}
		}
	}
}

// assetDomainEntries returns the domain signals of every recipe of the asset.
func assetDomainEntries(raw map[string]interface{}) []map[string]interface{} {
	recipes, _ := raw["recipes"].([]interface{})
	var entries []map[string]interface{}
	for _, item := range recipes {
		recipe, _ := item.(map[string]interface{})
		signals, _ := recipe["signals"].(map[string]interface{})
		domains, _ := signals["domains"].([]interface{})
		for _, domain := range domains {
			if typed, ok := domain.(map[string]interface{}); ok {
				entries = append(entries, typed)
			}
		}
	}
	return entries
}

func assertNoLegacySteadyStateKeys(t *testing.T, rel string, raw map[string]interface{}) {
	t.Helper()
	for _, key := range []string{
		"signals",
		"decisions",
		"keyword_rules",
		"embedding_rules",
		"categories",
		"fact_check_rules",
		"user_feedback_rules",
		"reask_rules",
		"preference_rules",
		"language_rules",
		"context_rules",
		"complexity_rules",
		"modality_rules",
		"role_bindings",
		"jailbreak",
		"pii",
		"default_model",
		"reasoning_families",
		"default_reasoning_effort",
		"model_config",
		"vllm_endpoints",
		"provider_profiles",
		"strategy",
		"bert_model",
	} {
		if _, ok := raw[key]; ok {
			t.Fatalf("%s still uses legacy top-level key %q; migrate it to canonical providers/routing/global", rel, key)
		}
	}
}

func mustReadRepoFile(t *testing.T, rel string) []byte {
	t.Helper()
	path := filepath.Join("..", "..", "..", "..", rel)
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("failed to read %s: %v", rel, err)
	}
	return data
}

func decodeYAMLMap(t *testing.T, data []byte, rel string) map[string]interface{} {
	t.Helper()
	var root map[string]interface{}
	if err := yamlv3.Unmarshal(data, &root); err != nil {
		t.Fatalf("failed to decode %s: %v", rel, err)
	}
	return root
}

func mustAssetMapValue(t *testing.T, root map[string]interface{}, key, rel string) map[string]interface{} {
	t.Helper()
	value, ok := root[key]
	if !ok {
		t.Fatalf("%s is missing %s", rel, key)
	}
	typed, ok := value.(map[string]interface{})
	if !ok {
		t.Fatalf("%s %s is not a map", rel, key)
	}
	return typed
}
