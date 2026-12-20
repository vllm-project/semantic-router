package handlers

import (
	"encoding/json"
	"net/http"
	"strings"
	"unicode/utf8"

	"github.com/vllm-project/semantic-router/dashboard/backend/recipesetup"
)

const maxRecipeSetupPromptRunes = 8000

// RecipeSetupPreviewRequest is a prompt, or a conversation, to route.
type RecipeSetupPreviewRequest struct {
	Prompt   string            `json:"prompt,omitempty"`
	Messages []json.RawMessage `json:"messages,omitempty"`
}

// RecipeSetupPreviewResponse is where the Router would send the prompt, and
// why, with no model called: the decision, its steps as the setup binds them,
// and the signals that matched.
type RecipeSetupPreviewResponse struct {
	Decision    string                         `json:"decision,omitempty"`
	Description string                         `json:"description,omitempty"`
	Kind        recipesetup.DecisionKind       `json:"kind,omitempty"`
	Steps       []recipesetup.Step             `json:"steps,omitempty"`
	State       *recipesetup.DecisionReadiness `json:"state,omitempty"`
	Signals     []MatchedSignal                `json:"signals"`
	// Why are the chosen decision's conditions, as the Router evaluated them.
	Why         []string `json:"why,omitempty"`
	Recommended []string `json:"recommended_models,omitempty"`
	Fallback    bool     `json:"fallback,omitempty"`
	LatencyMS   int64    `json:"latency_ms,omitempty"`
	Error       string   `json:"error,omitempty"`
}

// Preview answers POST /api/setup/recipe/preview from the Router's routing
// preview, which reads the request with the decision model and calls no
// backend.
func (s *RecipeSetupService) Preview(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusMethodNotAllowed, "method_not_allowed", "Only POST is supported."))
		return
	}
	selection, err := s.selection()
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	var request RecipeSetupPreviewRequest
	if err := decodeRecipeSetupRequest(w, r, &request); err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	prompt := strings.TrimSpace(request.Prompt)
	if (prompt == "" && len(request.Messages) == 0) || utf8.RuneCountInString(prompt) > maxRecipeSetupPromptRunes {
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusBadRequest, "invalid_prompt",
			"Send a prompt of at most 8,000 characters, or a conversation's messages."))
		return
	}
	if s.routerAPIURL == "" {
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusServiceUnavailable, "router_unavailable", "The Router API is not configured."))
		return
	}
	draft, err := s.store.Load()
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	doc, err := s.document(r.Context(), selection, styleOf(selection, &draft))
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	model := doc.Recipe.Entrypoint
	result := callRouterAPI(r.Context(), TestQueryRequest{
		Query: prompt, Messages: request.Messages, Mode: TestQueryModeDryRun, Model: model,
	}, s.routerAPIURL, s.configPath, s.credentials...)
	if r.Context().Err() != nil {
		return
	}

	response := RecipeSetupPreviewResponse{
		Decision:    result.MatchedDecision,
		Signals:     result.MatchedSignals,
		Recommended: result.RecommendedModels,
		Fallback:    result.IsFallbackDecision,
		LatencyMS:   result.RoutingLatency,
		Error:       firstNonEmpty(result.DecisionError, result.Warning),
	}
	if response.Signals == nil {
		response.Signals = []MatchedSignal{}
	}
	for _, rule := range result.EvaluatedRules {
		if rule.DecisionName == response.Decision {
			response.Why = rule.Conditions
			if len(response.Why) == 0 {
				response.Why = []string{"no condition: the decision matches by default"}
			}
		}
	}
	if result.HTTPStatus >= http.StatusBadRequest && response.Error == "" {
		response.Error = "The Router could not preview this prompt; it may still be loading its decision model."
	}
	readiness := recipesetup.Evaluate(doc, &draft, draft.Recipes[selection.Recipe])
	for _, decision := range doc.Decisions {
		if decision.Name != response.Decision {
			continue
		}
		response.Description = decision.Description
		response.Kind = decision.Kind
		response.Steps = decision.Steps
		for i := range readiness.Decisions {
			if readiness.Decisions[i].Name == decision.Name {
				state := readiness.Decisions[i]
				response.State = &state
			}
		}
	}
	writeRecipeSetupJSON(w, http.StatusOK, response)
}

func firstNonEmpty(values ...string) string {
	for _, value := range values {
		if strings.TrimSpace(value) != "" {
			return value
		}
	}
	return ""
}
