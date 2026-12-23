package dsl

import (
	"encoding/json"
	"reflect"
	"strings"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestEntrypointClientAuthRoundTripsThroughDSL(t *testing.T) {
	const secret = "entrypoint-dsl-secret-fixture"
	t.Setenv("FAST_CURRENT", secret)
	source := `ENTRYPOINT {
  model_names: ["fast", "fast-alias"]
  recipe: "default"
  client_auth: { type: "bearer_api_key", api_key_envs: ["FAST_CURRENT", "FAST_NEXT"] }
}
ENTRYPOINT {
  model_names: ["public"]
  recipe: "default"
}`
	cfg, errs := Compile(source)
	if len(errs) != 0 {
		t.Fatal(errs)
	}
	want := &config.EntrypointClientAuth{Type: config.ClientAuthBearerAPIKey, APIKeyEnvs: []string{"FAST_CURRENT", "FAST_NEXT"}}
	if len(cfg.Entrypoints) != 2 || !reflect.DeepEqual(cfg.Entrypoints[0].ClientAuth, want) || cfg.Entrypoints[1].ClientAuth != nil {
		t.Fatalf("unexpected entrypoints: %+v", cfg.Entrypoints)
	}

	dslSource, err := Decompile(cfg)
	if err != nil {
		t.Fatal(err)
	}
	again, errs := Compile(dslSource)
	if len(errs) != 0 || !reflect.DeepEqual(again.Entrypoints, cfg.Entrypoints) || strings.Contains(dslSource, secret) {
		t.Fatalf("compile after decompile changed the policy: %v\n%s", errs, dslSource)
	}
	ast, err := json.Marshal(ProgramToJSON(DecompileToAST(cfg)))
	if err != nil || !strings.Contains(string(ast), `"clientAuth":{"type":"bearer_api_key","api_key_envs":["FAST_CURRENT","FAST_NEXT"]}`) || strings.Contains(string(ast), secret) {
		t.Fatalf("AST did not preserve the policy references: %v %s", err, ast)
	}

	fragment, err := EmitRoutingYAMLFromConfig(cfg)
	if err != nil {
		t.Fatal(err)
	}
	values, err := EmitHelm(cfg)
	if err != nil {
		t.Fatal(err)
	}
	var routing config.CanonicalConfig
	var helm struct {
		Config config.CanonicalConfig
	}
	if err := yaml.Unmarshal(fragment, &routing); err != nil {
		t.Fatal(err)
	}
	if err := yaml.Unmarshal(values, &helm); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(routing.Entrypoints, helm.Config.Entrypoints) || !reflect.DeepEqual(routing.Entrypoints[0].ClientAuth, want) ||
		strings.Contains(string(fragment), secret) || strings.Contains(string(values), secret) {
		t.Fatal("routing YAML and Helm values must preserve only the key references")
	}
	if err := config.ValidateRawFields(fragment); err == nil || !strings.Contains(err.Error(), "entrypoint client authentication is not available yet") {
		t.Fatalf("the Router's publication gate must still reject the fragment, got %v", err)
	}
}

func TestDSLRejectsInvalidEntrypointClientAuth(t *testing.T) {
	for _, policy := range []string{
		`{type: "bearer_api_key", api_key_envs: []}`,
		`{type: "bearer_api_key", api_key_envs: ["FAST", "FAST"]}`,
		`{type: "bearer_api_key", api_key_envs: ["FAST", 1]}`,
		`{type: "bearer_api_key", api_key_envs: ["FAST", "pasted-key"]}`,
		`{type: "pasted-key", api_key_envs: ["FAST"]}`,
		`{type: "bearer_api_key", api_key_envs: ["${FAST}"]}`,
		`{type: "bearer_api_key", api_keys: ["pasted-key"]}`,
		`{type: "bearer_api_key", type: "bearer_api_key", api_key_envs: ["FAST"]}`,
		`{type: "bearer_api_key", api_key_envs: ["FAST"]} client_auth: {type: "bearer_api_key", api_key_envs: ["OTHER"]}`,
	} {
		_, errs := Compile(`ENTRYPOINT {model_names: ["fast"] recipe: "default" client_auth: ` + policy + `}`)
		if len(errs) == 0 || !strings.Contains(errs[0].Error(), "client_auth") || strings.Contains(errs[0].Error(), "pasted-key") {
			t.Fatalf("expected a safe validation error, got %v", errs)
		}
	}
	_, errs := Compile(`ENTRYPOINT {model_names: ["fast"] recipe: "default" client_aut: {type: "bearer_api_key", api_key_envs: ["FAST"]}}`)
	if len(errs) == 0 || !strings.Contains(errs[0].Error(), "unknown ENTRYPOINT field") {
		t.Fatalf("a misspelled client_auth must not turn into a public entrypoint: %v", errs)
	}
}
