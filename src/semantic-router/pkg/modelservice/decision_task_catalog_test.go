package modelservice

import (
	"reflect"
	"slices"
	"testing"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

func TestTaskCatalogProjectsDeploymentModalities(t *testing.T) {
	cfg := config.DefaultGlobalConfig()
	cfg.ModelDeployments["video"] = config.ModelDeployment{Provider: config.ModelRuntimeProvider, Artifact: "vllm-sr/mobius-1-flash", Fallbacks: []string{"vision"}}
	cfg.ModelDeployments["vision"] = config.ModelDeployment{Provider: config.ModelRuntimeProvider, Artifact: "vllm-sr/vela3-fast-vision", Fallbacks: []string{"attached", "unknown"}}
	cfg.ModelDeployments["external"] = config.ModelDeployment{Provider: config.SystemOneProvider, Capabilities: &config.DeploymentCapabilities{Modalities: []string{"text", "image"}}}
	cfg.ModelDeployments["unknown"] = config.ModelDeployment{Provider: config.SystemOneProvider}
	cfg.ModelDeployments["attached"] = config.ModelDeployment{Provider: config.ModelRuntimeProvider, Endpoint: "http://localhost:8100"}
	card := ModelCard{Surfaces: []string{"decisions"}, Modalities: []string{"text", "image"}}
	response := ProjectTaskCatalog(&cfg, []DeploymentStatus{{Name: "external"}, {Name: "attached", Ready: true, Card: &card}})
	wantFallbacks := []TaskCatalogAnswerer{
		{Deployment: "vision", Modalities: []string{"text", "image"}},
		{Deployment: "attached", Modalities: []string{"text", "image"}},
		{Deployment: "unknown", SchemaExcludesVideo: true},
	}
	got := map[string][]string{}
	for _, deployment := range response.Deployments {
		got[deployment.Deployment] = deployment.Modalities
		if (deployment.Deployment == "external" || deployment.Deployment == "unknown") && !deployment.TaskCapabilitiesUnknown {
			t.Errorf("%s should have unknown task capabilities", deployment.Deployment)
		}
		if deployment.Deployment == "video" && !reflect.DeepEqual(deployment.FallbackModalities, wantFallbacks) {
			t.Errorf("fallback capabilities: got %+v, want %+v", deployment.FallbackModalities, wantFallbacks)
		}
	}
	for name, want := range map[string][]string{"primary": {"text"}, "video": {"text", "image", "video"}, "vision": {"text", "image"}, "external": {"text", "image"}, "unknown": nil, "attached": {"text", "image"}} {
		value, ok := got[name]
		if !ok || !slices.Equal(value, want) {
			t.Errorf("%s modalities = %v (present %v), want %v", name, value, ok, want)
		}
	}
}

func TestTaskCatalogSeparatesAvailableTasksFromActiveBindings(t *testing.T) {
	cfg := config.DefaultGlobalConfig()
	response := ProjectTaskCatalog(&cfg, nil)
	if len(response.Bindings) != 0 {
		t.Fatalf("unused task rows: %+v", response.Bindings)
	}
	if response.DefaultDeployment != "primary" || len(response.Tasks) != len(BuiltinTasks()) || len(response.Models) != 42 {
		t.Fatalf("catalog unavailable: %d %d", len(response.Tasks), len(response.Models))
	}
	// The Vela 3.1 models answer every task vela3-fast answers.
	supported := map[string]map[string]bool{}
	for _, model := range response.Models {
		supported[model.Model] = map[string]bool{}
		for _, task := range model.Tasks {
			supported[model.Model][task.TaskID] = task.Supported
		}
	}
	for _, pico := range []string{"vllm-sr/vela3.1-fast", "vllm-sr/vela3.1-pico-380m", "vllm-sr/vela3.1-pico-150m"} {
		if len(supported[pico]) == 0 || len(supported[pico]) != len(supported["vllm-sr/vela3-fast"]) {
			t.Fatalf("%s tasks: %v", pico, supported[pico])
		}
		for task, ok := range supported["vllm-sr/vela3-fast"] {
			if supported[pico][task] != ok {
				t.Fatalf("%s %s: %v, vela3-fast %v", pico, task, supported[pico][task], ok)
			}
		}
	}
	if response.DefaultBindings[config.SignalTypePII].Deployment != "primary" {
		t.Fatal("the decision model does not answer the pii signal by default")
	}
	for _, model := range response.Models {
		for _, task := range model.Tasks {
			if task.TaskID == "pii_presence" && !task.Supported {
				t.Fatalf("family gate: %s", model.Model)
			}
		}
	}
	for _, deployment := range response.Deployments {
		if deployment.Ready {
			t.Fatal("declared inventory pretended ready")
		}
	}
	for _, task := range response.Tasks {
		if task.ID == "pii_spans" && (len(task.Consumers) != 1 || task.Consumers[0].Binding != "pii") {
			t.Fatal("a pii rule requires span answers")
		}
	}
}

func TestTaskCatalogKeepsADeclaredVela3D3Deployment(t *testing.T) {
	cfg := config.DefaultGlobalConfig()
	cfg.ModelDeployments["mini"] = config.ModelDeployment{Provider: config.ModelRuntimeProvider, Artifact: "vllm-sr/vela3-mini"}
	response := ProjectTaskCatalog(&cfg, nil)
	for _, deployment := range response.Deployments {
		if deployment.Deployment != "mini" {
			continue
		}
		if deployment.Model != "vllm-sr/vela3-mini" || deployment.Ready {
			t.Fatalf("declared vela3-mini deployment: %+v", deployment.TaskCatalogModel)
		}
		for _, kind := range deployment.NativeQuestionTypes {
			if kind == "span" {
				return
			}
		}
		t.Fatalf("vela3-mini answers span questions: %v", deployment.NativeQuestionTypes)
	}
	t.Fatalf("declared vela3-mini deployment dropped: %+v", response.Deployments)
}

func TestTaskCatalogPreservesExplicitSpecialistBindingAndDemand(t *testing.T) {
	cfg := config.DefaultGlobalConfig()
	cfg.GlobalModelBindings = map[string]config.ModelBinding{config.SignalTypePII: {Deployment: "specialist"}}
	cfg.ModelDeployments["specialist"] = config.ModelDeployment{Provider: config.ModelRuntimeProvider, Artifact: "org/pii-specialist"}
	cfg.PIIRules = []config.PIIRule{{Name: "personal"}}
	cfg.Decisions = []config.Decision{{Name: "route", Rules: config.RuleCombination{Operator: "AND", Conditions: []config.RuleNode{{Type: "pii", Name: "personal"}}}}}
	card := ModelCard{ID: "org/pii-specialist", Surfaces: []string{"classify"}, Heads: []HeadCard{{Kind: "token", Labels: []string{"O", "PERSON"}}}}
	response := ProjectTaskCatalog(&cfg, []DeploymentStatus{{Name: "specialist", Model: card.ID, Ready: true, Card: &card}})
	if len(response.Bindings) != 1 || response.Bindings[0].Deployment != "specialist" || response.Bindings[0].Source != "global" || !response.Bindings[0].Ready || response.Bindings[0].Binding.Deployment != "specialist" {
		t.Fatalf("specialist provenance lost: %+v", response.Bindings)
	}
	if response.GlobalBindings[config.SignalTypePII].Deployment != "specialist" {
		t.Fatal("inactive authored defaults unavailable to editor")
	}
}

func TestTaskCatalogDisplaysArtifactWithoutChangingDeploymentIdentity(t *testing.T) {
	for _, tc := range []struct {
		name, observedRepo, observedArtifact, declaredArtifact, want string
	}{
		{"observed model", "org/actual", "org/active", "org/declared", "org/actual"},
		{"active artifact", "", "org/active", "org/declared", "org/active"},
		{"declared artifact", "", "", "org/declared", "org/declared"},
		{"legacy served identity", "", "", "", "primary"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := config.DefaultGlobalConfig()
			cfg.ModelDeployments["primary"] = config.ModelDeployment{Provider: config.ModelRuntimeProvider, Artifact: tc.declaredArtifact}
			cfg.GlobalModelBindings = map[string]config.ModelBinding{config.SignalTypePII: {Deployment: "primary"}}
			cfg.PIIRules = []config.PIIRule{{Name: "personal"}}
			cfg.Decisions = []config.Decision{{Name: "route", Rules: config.RuleCombination{Operator: "AND", Conditions: []config.RuleNode{{Type: "pii", Name: "personal"}}}}}
			card := ModelCard{ID: "primary", Repo: tc.observedRepo, Surfaces: []string{"decisions"}, QuestionTypes: []string{"choice", "noul", "score"}}
			status := DeploymentStatus{Name: "primary", Model: "served-alias", Artifact: tc.observedArtifact, Ready: true, Card: &card}
			response := ProjectTaskCatalog(&cfg, []DeploymentStatus{status})
			if len(response.Bindings) != 1 || response.Bindings[0].Model != tc.want || response.Bindings[0].Deployment != "primary" || !response.Bindings[0].Ready {
				t.Fatalf("binding display/identity mismatch: %+v", response.Bindings)
			}
			if len(response.Deployments) != 1 || response.Deployments[0].Model != tc.want || response.Deployments[0].Deployment != "primary" || !response.Deployments[0].Ready {
				t.Fatalf("deployment display/identity mismatch: %+v", response.Deployments)
			}
			if card.ID != "primary" || card.Repo != tc.observedRepo || response.Bindings[0].Binding.Deployment != "primary" {
				t.Fatal("display projection changed execution identity")
			}
		})
	}
}

func TestTaskCatalogDeclaredModelAndObservedModelWithoutConfig(t *testing.T) {
	cfg := config.DefaultGlobalConfig()
	response := ProjectTaskCatalog(&cfg, nil)
	if len(response.Deployments) != 1 || response.Deployments[0].Model != cfg.ModelDeployments["primary"].Artifact || response.Deployments[0].Ready {
		t.Fatalf("unloaded artifact display invented readiness: %+v", response.Deployments)
	}
	card := ModelCard{ID: "primary", Repo: "org/actual", Surfaces: []string{"decisions"}}
	response = ProjectTaskCatalog(nil, []DeploymentStatus{{Name: "primary", Model: "primary", Card: &card, Ready: true}})
	if len(response.Deployments) != 1 || response.Deployments[0].Model != "org/actual" {
		t.Fatalf("observed artifact requires authored config: %+v", response.Deployments)
	}
}
