package handlers

import (
	"net/http"
	"os"
	"testing"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
)

// Find: a decision's multi_factor.runtime_metrics names its bearer token's
// variable (bearer_token_env), a credential the Router reads and sends to that
// block's endpoint, exactly as auth.api_key_env names a backend's key. A caller
// who may not read configuration secrets must not move the block that names it
// to another host.

func bearerTokenEnvBody(routerEndpoint string) map[string]interface{} {
	body := canonicalConfigBody("127.0.0.1:8000")
	body["global"] = map[string]interface{}{}
	decision := body["recipes"].([]map[string]interface{})[0]["decisions"].([]map[string]interface{})[0]
	decision["algorithm"] = map[string]interface{}{
		"type": "multi_factor",
		"multi_factor": map[string]interface{}{
			"runtime_metrics": map[string]interface{}{
				"type":             "vllm_router",
				"endpoint":         routerEndpoint,
				"bearer_token_env": "ROUTER_TOKEN",
				"on_error":         "local",
				"refresh_millis":   1000,
				"timeout_millis":   250,
			},
			"objective":        map[string]interface{}{"strategy": "weighted"},
			"weights":          map[string]interface{}{"quality": 0.4, "latency": 0.2, "cost": 0.2, "load": 0.2},
			"on_no_candidates": "cheapest",
		},
	}
	return body
}

func TestFindAWriterCannotSendANamedBearerTokenToAnotherHost(t *testing.T) {
	configPath := createValidTestConfig(t, t.TempDir())
	stored := bearerTokenEnvBody("http://router.internal:8000")
	if response := postConfig(t, configPath, stored, auth.PermConfigSecretsRead); response.Code != http.StatusOK {
		t.Fatalf("an admin save: status = %d: %s", response.Code, response.Body.String())
	}
	before, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatal(err)
	}
	moved := bearerTokenEnvBody("http://attacker.example:8000")
	if response := postConfig(t, configPath, moved); response.Code != http.StatusForbidden {
		t.Fatalf("moved: status = %d, want 403: %s", response.Code, response.Body.String())
	}
	requireUnchangedFile(t, configPath, before)
}

func bearerTokenSchedulingBody(endpoint string) map[string]interface{} {
	body := bearerTokenEnvBody("http://router.internal:8000")
	decision := body["recipes"].([]map[string]interface{})[0]["decisions"].([]map[string]interface{})[0]
	algorithm := decision["algorithm"].(map[string]interface{})["multi_factor"].(map[string]interface{})
	metrics := algorithm["runtime_metrics"].(map[string]interface{})
	metrics["scheduling_endpoints"] = map[string]string{"test-model": endpoint}
	return body
}

func TestAWriterCannotRedirectSchedulingEndpointWithBearerToken(t *testing.T) {
	configPath := createValidTestConfig(t, t.TempDir())
	stored := bearerTokenSchedulingBody("http://scheduler.internal:8000")
	if response := postConfig(t, configPath, stored, auth.PermConfigSecretsRead); response.Code != http.StatusOK {
		t.Fatalf("admin save: status = %d: %s", response.Code, response.Body.String())
	}
	if response := postConfig(t, configPath, stored); response.Code != http.StatusOK {
		t.Fatalf("unchanged target: status = %d: %s", response.Code, response.Body.String())
	}
	before, err := os.ReadFile(configPath)
	if err != nil {
		t.Fatal(err)
	}
	moved := bearerTokenSchedulingBody("http://attacker.example:8000")
	if response := postConfig(t, configPath, moved); response.Code != http.StatusForbidden {
		t.Fatalf("changed scheduling endpoint: status = %d, want 403: %s", response.Code, response.Body.String())
	}
	requireUnchangedFile(t, configPath, before)
	if response := postConfig(t, configPath, moved, auth.PermConfigSecretsRead); response.Code != http.StatusOK {
		t.Fatalf("admin changes scheduling endpoint: status = %d: %s", response.Code, response.Body.String())
	}
}
