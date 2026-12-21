package handlers

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"slices"
	"testing"

	"gopkg.in/yaml.v3"

	"github.com/vllm-project/semantic-router/dashboard/backend/recipesetup"
)

const routingGatewayAnswerer = "deepseek/deepseek-v4.1-flash"

// fakeRoutingGateway is a source like a vLLM-SR gateway with unserved_models:
// route. It lists its own vllm-sr/auto and a decision model, and answers any
// other name as vllm-sr/auto, whose answers name the model that answered.
func fakeRoutingGateway(t *testing.T) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer "+recipeSetupTestKey {
			http.Error(w, `{"error":"unauthorized"}`, http.StatusUnauthorized)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/v1/models":
			_, _ = io.WriteString(w, `{"data":[{"id":"vllm-sr/auto"},{"id":"vllm-sr/d3-mini"}]}`)
		case "/v1/chat/completions":
			var body map[string]any
			_ = json.NewDecoder(r.Body).Decode(&body)
			answerer, _ := body["model"].(string)
			if answerer != "vllm-sr/d3-mini" {
				answerer = routingGatewayAnswerer
				w.Header().Set("X-Vsr-Selected-Model", answerer)
			}
			if _, tools := body["tools"]; tools {
				_, _ = io.WriteString(w, `{"model":"`+answerer+`","choices":[{"message":{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_time","arguments":"{}"}}]},"finish_reason":"tool_calls"}]}`)
				return
			}
			_, _ = io.WriteString(w, `{"model":"`+answerer+`","choices":[{"message":{"role":"assistant","content":"OK"},"finish_reason":"stop"}]}`)
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(server.Close)
	return server
}

func slotReadiness(t *testing.T, view RecipeSetupView, slot string) recipesetup.PositionReadiness {
	t.Helper()
	for _, group := range view.Readiness.Groups {
		for _, position := range group.Positions {
			if position.Slot == slot {
				return position
			}
		}
	}
	t.Fatalf("slot %s missing from readiness", slot)
	return recipesetup.PositionReadiness{}
}

// The USER's preview: a gateway that lists only its own models and answers
// every other name, then a backend model named vllm-sr/auto.
func TestAGatewayThatAnswersEveryNameServesOnlyWhatItLists(t *testing.T) {
	fixture := newRecipeSetupFixture(t)
	source := fakeRoutingGateway(t)
	recorder := fixture.call(fixture.service.SaveConnection, http.MethodPost, "/api/setup/recipe/connections", RecipeSetupConnectionRequest{
		Name: "Gateway", Provider: "openai-compatible", BaseURL: source.URL + "/v1", APIKey: recipeSetupTestKey,
	})
	var saved RecipeSetupConnectionResponse
	if recorder.Code != http.StatusOK || json.Unmarshal(recorder.Body.Bytes(), &saved) != nil {
		t.Fatalf("status = %d, body = %s", recorder.Code, recorder.Body.String())
	}
	if len(saved.AutoBound) != 0 || len(saved.Bindings) != 0 {
		t.Fatalf("auto_bound = %v, bindings = %v; want nothing bound, since it lists no recommendation", saved.AutoBound, saved.Bindings)
	}
	connection := saved.Connections[0]
	if !slices.Equal(connection.Models, []string{"vllm-sr/auto", "vllm-sr/d3-mini"}) ||
		!slices.Equal(connection.DecisionModels, []string{"vllm-sr/d3-mini"}) || len(connection.Recommended) != 0 ||
		!slices.Contains(connection.NotListed, "vendor/general") {
		t.Fatalf("connection = %+v, want its two models listed, the decision model marked, no recommendation served", connection)
	}
	if availability := saved.Recommendations["general.0"]; availability.Listing != recipesetup.ListingNotListed {
		t.Fatalf("general.0's recommendation = %+v, want not_listed", availability)
	}
	suggestions := saved.Suggestions["fast"]
	if len(suggestions) != 1 || suggestions[0].Model != "vllm-sr/auto" || suggestions[0].Fit != suggestionUnknown {
		t.Fatalf("fast's suggestions = %+v, want only vllm-sr/auto, its fit for the test call to tell", suggestions)
	}

	// A recommendation bound by hand: the gateway answers it with its own
	// model, so it isn't live.
	decodeView(t, fixture.call(fixture.service.Bind, http.MethodPost, "/api/setup/recipe/bind", RecipeSetupBindRequest{
		Slot: "fast.0", Connection: "gateway", Model: "small", Facts: &recipesetup.ModelFacts{ContextWindowSize: 131072},
	}))
	view := decodeView(t, fixture.call(fixture.service.Test, http.MethodPost, "/api/setup/recipe/test", RecipeSetupTestRequest{Slots: []string{"fast.0"}}))
	if view.Tests[0].ReplyModel != routingGatewayAnswerer || view.Tests[0].SelectedModel != routingGatewayAnswerer {
		t.Fatalf("test = %+v, want the answering model kept", view.Tests[0])
	}
	if position := slotReadiness(t, view, "fast.0"); position.State != recipesetup.PositionNotOnSource ||
		position.AnsweredBy != routingGatewayAnswerer {
		t.Fatalf("fast.0 = %+v, want not_on_source, answered by the gateway's model", position)
	}

	// Both replaced at once with the model it lists, vllm-sr/auto: live, and the
	// recipe is published under its own name only.
	facts := &recipesetup.ModelFacts{ContextWindowSize: 131072, Capabilities: []string{"chat", "tools"}}
	view = decodeView(t, fixture.call(fixture.service.Bind, http.MethodPost, "/api/setup/recipe/bind", RecipeSetupBindRequest{
		Slots: []string{"fast.0", "general.0"}, Connection: "gateway", Model: "vllm-sr/auto", Facts: facts,
	}))
	for _, slot := range []string{"fast.0", "general.0"} {
		if binding := view.Bindings[slot]; binding.Model != "vllm-sr/auto" || binding.Facts.ContextWindowSize != 131072 {
			t.Fatalf("%s = %+v, want vllm-sr/auto with the facts given", slot, binding)
		}
	}
	view = decodeView(t, fixture.call(fixture.service.Test, http.MethodPost, "/api/setup/recipe/test", RecipeSetupTestRequest{}))
	if position := slotReadiness(t, view, "fast.0"); position.State != recipesetup.PositionLive || position.AnsweredBy != routingGatewayAnswerer {
		t.Fatalf("fast.0 = %+v, want live, saying who answered", position)
	}
	if !view.Readiness.CanActivate || !slices.Equal(view.Readiness.Published, []string{"vllm-sr/coding"}) ||
		len(view.Readiness.NameClashes) != 1 || view.Readiness.NameClashes[0].Name != "vllm-sr/auto" {
		t.Fatalf("readiness = %+v, want activatable, published as vllm-sr/coding, vllm-sr/auto noted", view.Readiness)
	}

	activated := fixture.call(fixture.service.Activate, http.MethodPost, "/api/setup/recipe/activate", nil)
	if activated.Code != http.StatusOK {
		t.Fatalf("activate status = %d, body = %s", activated.Code, activated.Body.String())
	}
	var response RecipeSetupActivateResponse
	if err := json.Unmarshal(activated.Body.Bytes(), &response); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(response.Connect.ModelNames, []string{"vllm-sr/coding"}) {
		t.Fatalf("connect names = %v, want vllm-sr/coding only", response.Connect.ModelNames)
	}
	composed := fixture.runner.composed[len(fixture.runner.composed)-1]
	for _, model := range composed.Groups["fast"] {
		if model.Name != "gateway/vllm-sr/auto" || model.ProviderModelID != "vllm-sr/auto" {
			t.Fatalf("composed fast model = %+v, want named by its source and reached as vllm-sr/auto", model)
		}
	}
	written, err := os.ReadFile(fixture.configPath)
	if err != nil {
		t.Fatal(err)
	}
	var config struct {
		Entrypoints []struct {
			ModelNames []string `yaml:"model_names"`
		} `yaml:"entrypoints"`
	}
	if err := yaml.Unmarshal(written, &config); err != nil || len(config.Entrypoints) != 1 ||
		!slices.Equal(config.Entrypoints[0].ModelNames, []string{"vllm-sr/coding"}) {
		t.Fatalf("saved entrypoints = %+v (%v), want vllm-sr/coding only:\n%s", config.Entrypoints, err, written)
	}
}
