package config

import (
	"reflect"
	"strings"
	"testing"

	"gopkg.in/yaml.v2"
)

const clientAuthRecipeYAML = `
  - name: privacy
`

func clientAuthDocument(auth string) []byte {
	return []byte(recipeTestBaseYAML + clientAuthRecipeYAML + `
entrypoints:
  - model_names: [vllm-sr/default-alias]
    recipe: default
    default: true
  - model_names: [company/fast]
    recipe: privacy
    client_auth: ` + auth + `
`)
}

func TestRemovedListenerKeys(t *testing.T) {
	for _, field := range []string{"api_keys", "api_key_files"} {
		for _, value := range []string{"[]", "null", "[legacy-canary]"} {
			document := []byte("version: v0.5\nlisteners:\n  - name: http\n    port: 8899\n    " + field + ": " + value + "\n")
			if value == "[legacy-canary]" {
				_, _, migrationErr := MigrateConfig(document)
				if migrationErr == nil || !strings.Contains(migrationErr.Error(), "client_auth") || strings.Contains(migrationErr.Error(), "legacy-canary") {
					t.Fatalf("migration must preserve a nonempty gate until the operator replaces it: %v", migrationErr)
				}
			}
			_, err := ParseYAMLBytes(document)
			if err == nil || !strings.Contains(err.Error(), field) || !strings.Contains(err.Error(), "client_auth") || strings.Contains(err.Error(), "legacy-canary") {
				t.Fatalf("expected safe migration diagnostic for %s, got %v", field, err)
			}
		}
	}
}

func TestRoutingFragmentRejectsInvalidClientAuth(t *testing.T) {
	const fragment = `recipes:
  - name: default
entrypoints:
  - model_names: [company/fast]
    recipe: default
    client_auth: `
	for _, tc := range []struct {
		name string
		auth string
		want string
	}{
		{"policy", "{type: bearer_api_key}", "api_key_envs"},
		{"scalar", "invalid", "must be a mapping"},
		{"scalar variables", "{type: bearer_api_key, api_key_envs: invalid}", "api_key_envs must be a list of strings"},
		{"null", "null", "expected a bearer_api_key policy"},
		{"empty", "", "expected a bearer_api_key policy"},
		{"env reference", `{type: bearer_api_key, api_key_envs: ["${FAST_KEY}"]}`, "must not contain $ references"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseRoutingYAMLBytes([]byte(fragment + tc.auth + "\n"))
			if err == nil || !strings.Contains(err.Error(), "entrypoints[0].client_auth") || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("ParseRoutingYAMLBytes() = %v, want client_auth rejected with %q", err, tc.want)
			}
		})
	}
}

func TestEntrypointClientAuthNeverExpandsAKeyIntoAnError(t *testing.T) {
	t.Setenv("FAST_KEY", "expanded-secret")
	for _, auth := range []string{
		`{type: bearer_api_key, api_key_envs: ["${FAST_KEY}"]}`,
		`{type: bearer_api_key, api_key_envs: "${FAST_KEY}"}`,
		`{type: bearer_api_key, api_key_envs: [[$FAST_KEY]]}`,
		`{type: "${FAST_KEY}", api_key_envs: [FAST_KEY]}`,
		`{type: bearer_api_key, api_key_envs: [FAST_KEY], extra: {nested: "${FAST_KEY}"}}`,
		`"${FAST_KEY}"`,
	} {
		_, err := ParseYAMLBytes(clientAuthDocument(auth))
		if err == nil || !strings.Contains(err.Error(), "entrypoints[1].client_auth must not contain $ references") {
			t.Fatalf("client_auth: %s gave error %v, want the reference rejected", auth, err)
		}
		if strings.Contains(err.Error(), "expanded-secret") {
			t.Fatalf("error %q quotes the expanded key", err)
		}
	}
}

func TestEntrypointClientAuthValidation(t *testing.T) {
	for _, tc := range []struct {
		name    string
		auth    string
		wantErr string
		secret  string
	}{
		{"scalar policy", "pasted-key", "client_auth must be a mapping", "pasted"},
		{"list policy", "[pasted-key]", "client_auth must be a mapping", "pasted"},
		{"scalar variables", "{type: bearer_api_key, api_key_envs: pasted-key}", "client_auth.api_key_envs must be a list of strings", "pasted"},
		{"null variables", "{type: bearer_api_key, api_key_envs: null}", "client_auth.api_key_envs must be a list of strings", ""},
		{"nested variable", "{type: bearer_api_key, api_key_envs: [FAST_KEY, [pasted-key]]}", "client_auth.api_key_envs[1] must be a string", "pasted"},
		{"boolean variable", "{type: bearer_api_key, api_key_envs: [true]}", "client_auth.api_key_envs[0] must be a string", ""},
		{"missing type", `{api_key_envs: [FAST_KEY]}`, `client_auth.type must be "bearer_api_key"`, ""},
		{"unsupported type", `{type: pasted-key, api_key_envs: [FAST_KEY]}`, `client_auth.type must be "bearer_api_key"`, "pasted-key"},
		{"no variables", `{type: bearer_api_key}`, "client_auth.api_key_envs must name at least one environment variable", ""},
		{"empty variables", `{type: bearer_api_key, api_key_envs: []}`, "client_auth.api_key_envs must name at least one environment variable", ""},
		{"key written as a name", `{type: bearer_api_key, api_key_envs: [FAST_KEY, sk-live-secret]}`, "client_auth.api_key_envs[1] must be an environment variable name", "sk-live-secret"},
		{"leading digit", `{type: bearer_api_key, api_key_envs: [1KEY]}`, "client_auth.api_key_envs[0] must be an environment variable name", ""},
		{"repeated variable", `{type: bearer_api_key, api_key_envs: [FAST_KEY, FAST_KEY]}`, "client_auth.api_key_envs[1] repeats api_key_envs[0]", ""},
		{"unknown field", `{type: bearer_api_key, api_key_envs: [FAST_KEY], api_keys: [inline]}`, "api_keys", ""},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := ParseYAMLBytes(clientAuthDocument(tc.auth))
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("error = %v, want %q", err, tc.wantErr)
			}
			if tc.secret != "" && strings.Contains(err.Error(), tc.secret) {
				t.Fatalf("error %q quotes a value that may be a key", err)
			}
		})
	}
}

func TestEntrypointClientAuthKeepsDeclarationsIndependent(t *testing.T) {
	const secret = "entrypoint-round-trip-fixture"
	t.Setenv("FAST_KEY_CURRENT", secret)
	cfg, err := ParseYAMLBytes([]byte(recipeTestBaseYAML + clientAuthRecipeYAML + `
entrypoints:
  - model_names: [vllm-sr/default-alias]
    recipe: default
    default: true
  - model_names: [company/fast, company/fast-v2]
    recipe: privacy
    client_auth:
      type: bearer_api_key
      api_key_envs: [FAST_KEY_CURRENT, FAST_KEY_NEXT]
  - model_names: [company/public]
    recipe: privacy
`))
	if err != nil {
		t.Fatal(err)
	}
	want := &EntrypointClientAuth{Type: ClientAuthBearerAPIKey, APIKeyEnvs: []string{"FAST_KEY_CURRENT", "FAST_KEY_NEXT"}}
	for _, name := range []string{"company/fast", "company/fast-v2"} {
		entry, ok := cfg.ResolveEntrypoint(ChatAPI, name)
		if !ok || !reflect.DeepEqual(entry.ClientAuth, want) {
			t.Fatalf("%s resolved to %+v (found=%v), want policy %+v", name, entry, ok, want)
		}
	}
	for _, name := range []string{"company/public", "vllm-sr/default-alias"} {
		entry, ok := cfg.ResolveEntrypoint(ChatAPI, name)
		if !ok || entry.ClientAuth != nil {
			t.Fatalf("%s resolved to %+v (found=%v), want a public entrypoint", name, entry, ok)
		}
	}

	exported, err := yaml.Marshal(CanonicalConfigFromRouterConfig(cfg))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(exported), secret) {
		t.Fatal("canonical export included an environment value")
	}
	again, err := ParseYAMLBytes(exported)
	if err != nil {
		t.Fatalf("exported config does not parse: %v\n%s", err, exported)
	}
	if !reflect.DeepEqual(cfg.Entrypoints, again.Entrypoints) {
		t.Fatalf("round trip changed entrypoints: before=%+v after=%+v", cfg.Entrypoints, again.Entrypoints)
	}

	exportedAuth := CanonicalConfigFromRouterConfig(cfg).Entrypoints[1].ClientAuth
	exportedAuth.APIKeyEnvs[0] = "CHANGED"
	resolved, _ := cfg.ResolveEntrypoint(ChatAPI, "company/fast")
	resolved.ClientAuth.APIKeyEnvs[1] = "CHANGED"
	if !reflect.DeepEqual(cfg.Entrypoints[1].ClientAuth, want) {
		t.Fatalf("export or resolution shares the normalized policy: %+v", cfg.Entrypoints[1].ClientAuth)
	}
}

func TestValidateRawFieldsSeesFieldsDecodingDrops(t *testing.T) {
	if err := ValidateRawFields(clientAuthDocument("null")); err == nil || !strings.Contains(err.Error(), "entrypoints[1].client_auth: expected a bearer_api_key policy") {
		t.Fatalf("ValidateRawFields(client_auth: null) = %v, want the client_auth rejection", err)
	}
	if err := ValidateRawFields([]byte("global:\n  router:\n    auto_model_names: null\n")); err == nil || !strings.Contains(err.Error(), "global.router.auto_model_names: removed_field: the auto model names are removed") {
		t.Fatalf("ValidateRawFields(removed field) = %v, want it rejected", err)
	}
	if err := ValidateRawFields([]byte(recipeTestBaseYAML)); err != nil {
		t.Fatalf("ValidateRawFields(valid config) = %v", err)
	}
}
