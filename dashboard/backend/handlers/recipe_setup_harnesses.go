package handlers

import (
	"context"
	"encoding/json"
	"log"
	"net/http"

	"github.com/vllm-project/semantic-router/dashboard/backend/recipesetup"
)

// RecipeSetupHarnesses is every harness `vllm-sr connect` sets up, as a
// recipe's setup document lists them.
type RecipeSetupHarnesses struct {
	Harnesses []recipesetup.Harness `json:"harnesses"`
}

// Harnesses answers GET /api/setup/harnesses: the harnesses of the installed
// vllm-sr package, with or without a recipe being set up, for the pages that
// connect an agent outside the setup.
func (s *RecipeSetupService) Harnesses(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusMethodNotAllowed, "method_not_allowed", "Only GET is supported."))
		return
	}
	harnesses, err := s.harnessList(r.Context())
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	writeRecipeSetupJSON(w, http.StatusOK, RecipeSetupHarnesses{Harnesses: harnesses})
}

// harnessList asks the packaged CLI once; the package does not change while
// the Dashboard runs.
func (s *RecipeSetupService) harnessList(ctx context.Context) ([]recipesetup.Harness, error) {
	s.documentsMu.Lock()
	cached := s.harnesses
	s.documentsMu.Unlock()
	if cached != nil {
		return cached, nil
	}
	output, err := s.runner.Harnesses(ctx)
	if err != nil {
		log.Printf("Harness list unavailable: %v", err)
		return nil, recipeSetupFailure(http.StatusServiceUnavailable, "recipe_unavailable",
			"The harnesses could not be read from the installed vllm-sr package.")
	}
	var listed RecipeSetupHarnesses
	if err := json.Unmarshal(output, &listed); err != nil || listed.Harnesses == nil {
		return nil, recipeSetupFailure(http.StatusBadGateway, "recipe_contract_invalid",
			"The installed vllm-sr package listed its harnesses in an unknown form.")
	}
	s.documentsMu.Lock()
	defer s.documentsMu.Unlock()
	s.harnesses = listed.Harnesses
	return listed.Harnesses, nil
}
