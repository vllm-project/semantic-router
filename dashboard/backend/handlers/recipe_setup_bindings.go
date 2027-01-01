package handlers

import (
	"context"
	"fmt"
	"net/http"
	"slices"
	"strings"
	"sync"
	"unicode"

	dashboardauth "github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/recipesetup"
	modelcatalog "github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
)

const (
	maxBoundModelIDBytes = 256
	maxBindSlots         = 64
	recipeSetupTestLanes = 4
)

// RecipeSetupBindRequest puts a model of a connection in a slot, or in each of
// Slots at once. Facts are for a model the catalog doesn't know: its context
// window above all, which the Router needs to choose it.
type RecipeSetupBindRequest struct {
	Slot       string                  `json:"slot,omitempty"`
	Slots      []string                `json:"slots,omitempty"`
	Connection string                  `json:"connection"`
	Model      string                  `json:"model"`
	APIFormat  string                  `json:"api_format,omitempty"`
	Facts      *recipesetup.ModelFacts `json:"facts,omitempty"`
}

// RecipeSetupSlotRequest names one slot.
type RecipeSetupSlotRequest struct {
	Slot string `json:"slot"`
}

// RecipeSetupTestRequest tests the models of these slots, or of every bound
// slot when it names none.
type RecipeSetupTestRequest struct {
	Slots []string `json:"slots,omitempty"`
}

// Bind answers POST /api/setup/recipe/bind.
func (s *RecipeSetupService) Bind(w http.ResponseWriter, r *http.Request) {
	selection, ok := s.beginMutation(w, r)
	if !ok {
		return
	}
	var request RecipeSetupBindRequest
	if err := decodeRecipeSetupRequest(w, r, &request); err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	registry, err := s.catalog()
	if err != nil {
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusServiceUnavailable, "catalog_unavailable", "The built-in provider catalog is unavailable."))
		return
	}
	draft, err := s.store.Update(func(d *recipesetup.Draft) error {
		doc, docErr := s.document(r.Context(), selection, styleOf(selection, d))
		if docErr != nil {
			return docErr
		}
		slots, slotErr := requestedSlots(doc, request)
		if slotErr != nil {
			return slotErr
		}
		connection, found := d.Connection(request.Connection)
		if !found {
			return recipeSetupFailure(http.StatusNotFound, "unknown_connection", fmt.Sprintf("There is no connection %q.", request.Connection))
		}
		binding, bindErr := resolveBinding(registry, *connection, request)
		if bindErr != nil {
			return bindErr
		}
		for _, slot := range slots {
			d.Recipe(selection.Recipe).Bindings[slot] = binding
		}
		return nil
	})
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	s.respond(w, r, selection, draft)
}

// Unbind answers POST /api/setup/recipe/unbind: the slot is back to its
// recommendation, unbound.
func (s *RecipeSetupService) Unbind(w http.ResponseWriter, r *http.Request) {
	selection, ok := s.beginMutation(w, r)
	if !ok {
		return
	}
	var request RecipeSetupSlotRequest
	if err := decodeRecipeSetupRequest(w, r, &request); err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	draft, err := s.store.Update(func(d *recipesetup.Draft) error {
		slot, parseErr := recipesetup.ParseSlot(request.Slot)
		if parseErr != nil {
			return recipeSetupFailure(http.StatusBadRequest, "invalid_slot", parseErr.Error())
		}
		delete(d.Recipe(selection.Recipe).Bindings, slot.String())
		return nil
	})
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	s.respond(w, r, selection, draft)
}

// Test answers POST /api/setup/recipe/test with the view once every test call
// finished.
func (s *RecipeSetupService) Test(w http.ResponseWriter, r *http.Request) {
	selection, ok := s.beginMutation(w, r)
	if !ok {
		return
	}
	var request RecipeSetupTestRequest
	if err := decodeRecipeSetupRequest(w, r, &request); err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	if dashboardauth.RejectRevokedMutation(w, r) {
		return
	}
	draft, err := s.testBound(r.Context(), selection, request.Slots)
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	s.respond(w, r, selection, draft)
}

// requestedSlots checks every slot a bind request names, Slot and Slots, before
// any is bound, and returns each once in <group>.<n> form.
func requestedSlots(doc *recipesetup.Document, request RecipeSetupBindRequest) ([]string, error) {
	raw := request.Slots
	if request.Slot != "" {
		raw = append([]string{request.Slot}, raw...)
	}
	if len(raw) == 0 {
		return nil, recipeSetupFailure(http.StatusBadRequest, "invalid_slot", "Name the slot to bind.")
	}
	if len(raw) > maxBindSlots {
		return nil, recipeSetupFailure(http.StatusBadRequest, "invalid_slot", fmt.Sprintf("Bind at most %d slots at once.", maxBindSlots))
	}
	slots := make([]string, 0, len(raw))
	for _, candidate := range raw {
		slot, err := documentSlot(doc, candidate)
		if err != nil {
			return nil, err
		}
		if !slices.Contains(slots, slot) {
			slots = append(slots, slot)
		}
	}
	return slots, nil
}

// documentSlot checks that a slot is a position of the document's groups and
// returns its id in <group>.<n> form.
func documentSlot(doc *recipesetup.Document, raw string) (string, error) {
	slot, err := recipesetup.ParseSlot(raw)
	if err != nil {
		return "", recipeSetupFailure(http.StatusBadRequest, "invalid_slot", err.Error())
	}
	group, ok := doc.Group(slot.Group)
	if !ok || slot.Index >= len(group.Positions) {
		return "", recipeSetupFailure(http.StatusBadRequest, "invalid_slot", fmt.Sprintf("The recipe has no slot %q.", raw))
	}
	return slot.String(), nil
}

// resolveBinding fills a binding's API format, catalog card and facts: the
// card's facts when the model is one, else the source's listed context window
// and the facts the request gives.
func resolveBinding(registry *modelcatalog.Registry, connection recipesetup.Connection, request RecipeSetupBindRequest) (recipesetup.Binding, error) {
	model := strings.TrimSpace(request.Model)
	if model == "" || len(model) > maxBoundModelIDBytes || strings.ContainsFunc(model, unicode.IsControl) {
		return recipesetup.Binding{}, recipeSetupFailure(http.StatusBadRequest, "invalid_binding", "Name the model as the source's API knows it.")
	}
	provider, ok := registry.Provider(connection.Provider)
	if !ok {
		return recipesetup.Binding{}, recipeSetupFailure(http.StatusBadRequest, "invalid_binding", fmt.Sprintf("The catalog has no provider %q.", connection.Provider))
	}
	binding := recipesetup.Binding{Connection: connection.ID, Model: model}
	protocols := provider.Protocols
	for _, served := range provider.Models {
		if served.ID == model {
			binding.Catalog = served.Catalog
			protocols = served.Protocols
			break
		}
	}
	if binding.Catalog == "" {
		if _, carded := registry.Model(model); carded {
			binding.Catalog = model
		}
	}
	binding.APIFormat = strings.TrimSpace(request.APIFormat)
	if binding.APIFormat == "" {
		binding.APIFormat = preferredAPIFormat(protocols, apiFormatOfProtocol(provider.DefaultProtocol))
	}
	if !recipesetup.IsChatFormat(binding.APIFormat) || !slices.Contains(protocols, recipeSetupProtocols[binding.APIFormat]) {
		return recipesetup.Binding{}, recipeSetupFailure(http.StatusBadRequest, "invalid_binding",
			fmt.Sprintf("%s does not serve %s over the %s API.", provider.DisplayName, model, binding.APIFormat))
	}
	if binding.Catalog != "" {
		binding.Facts = cardFacts(registry, binding.Catalog)
		binding.FactsFrom = "catalog"
		return binding, nil
	}
	if window := connection.ModelContext[model]; window > 0 {
		binding.Facts.ContextWindowSize = window
		binding.FactsFrom = "server"
	}
	if request.Facts != nil {
		if request.Facts.ContextWindowSize > 0 {
			binding.Facts.ContextWindowSize = request.Facts.ContextWindowSize
		}
		binding.Facts.MaxOutputTokens = request.Facts.MaxOutputTokens
		binding.Facts.DisplayName = strings.TrimSpace(request.Facts.DisplayName)
		binding.Facts.Capabilities = request.Facts.Capabilities
		binding.Facts.Modalities = request.Facts.Modalities
		binding.FactsFrom = "user"
	}
	return binding, nil
}

// testTarget is one model to test, and what the slots it fills need.
type testTarget struct {
	connection recipesetup.Connection
	binding    recipesetup.Binding
	needs      recipesetup.Needs
}

// testBound makes the test calls of the bound models in slots (all when
// empty), several at once, and records their results.
func (s *RecipeSetupService) testBound(ctx context.Context, selection recipesetup.Selection, slots []string) (recipesetup.Draft, error) {
	registry, err := s.catalog()
	if err != nil {
		return recipesetup.Draft{}, recipeSetupFailure(http.StatusServiceUnavailable, "catalog_unavailable", "The built-in provider catalog is unavailable.")
	}
	draft, err := s.store.Load()
	if err != nil {
		return recipesetup.Draft{}, err
	}
	doc, err := s.document(ctx, selection, styleOf(selection, &draft))
	if err != nil {
		return recipesetup.Draft{}, err
	}
	targets, err := testTargets(doc, &draft, draft.Recipes[selection.Recipe], slots)
	if err != nil {
		return recipesetup.Draft{}, err
	}
	results := make([]recipesetup.TestResult, len(targets))
	lanes := make(chan struct{}, recipeSetupTestLanes)
	var wait sync.WaitGroup
	for i, target := range targets {
		wait.Add(1)
		go func() {
			defer wait.Done()
			lanes <- struct{}{}
			defer func() { <-lanes }()
			results[i] = s.testOne(ctx, registry, target)
		}()
	}
	wait.Wait()
	return s.store.Update(func(d *recipesetup.Draft) error {
		for _, result := range results {
			d.RecordTest(result)
		}
		return nil
	})
}

// testTargets lists each distinct bound model once, with the union of what
// the groups it fills need.
func testTargets(doc *recipesetup.Document, draft *recipesetup.Draft, recipe *recipesetup.RecipeDraft, slots []string) ([]testTarget, error) {
	if recipe == nil {
		return nil, nil
	}
	wanted := map[string]bool{}
	for _, raw := range slots {
		slot, err := documentSlot(doc, raw)
		if err != nil {
			return nil, err
		}
		wanted[slot] = true
	}
	byModel := map[string]int{}
	var targets []testTarget
	for slotID, binding := range recipe.Bindings {
		if len(wanted) > 0 && !wanted[slotID] {
			continue
		}
		slot, err := recipesetup.ParseSlot(slotID)
		if err != nil {
			continue
		}
		group, ok := doc.Group(slot.Group)
		if !ok {
			continue
		}
		connection, ok := draft.Connection(binding.Connection)
		if !ok {
			continue
		}
		key := recipesetup.ModelKey(binding)
		if index, seen := byModel[key]; seen {
			targets[index].needs = targets[index].needs.Union(group.Needs)
			continue
		}
		byModel[key] = len(targets)
		targets = append(targets, testTarget{connection: *connection, binding: binding, needs: group.Needs})
	}
	// A model bound in another slot too keeps the needs of that slot.
	if len(wanted) > 0 {
		for slotID, binding := range recipe.Bindings {
			index, seen := byModel[recipesetup.ModelKey(binding)]
			if !seen || wanted[slotID] {
				continue
			}
			if slot, err := recipesetup.ParseSlot(slotID); err == nil {
				if group, ok := doc.Group(slot.Group); ok {
					targets[index].needs = targets[index].needs.Union(group.Needs)
				}
			}
		}
	}
	return targets, nil
}

// testOne makes one model's test calls; a problem before the first call is a
// failed reply, said for a person.
func (s *RecipeSetupService) testOne(ctx context.Context, registry *modelcatalog.Registry, target testTarget) recipesetup.TestResult {
	result := recipesetup.TestResult{
		Connection: target.connection.ID, Model: target.binding.Model, APIFormat: target.binding.APIFormat,
		At: s.timestamp(),
	}
	key, err := s.readConnectionKey(target.connection)
	if err != nil {
		result.Reply = recipesetup.ProbeOutcome{Code: "key_unavailable", Message: err.Error()}
		return result
	}
	verification, policy, err := recipeSetupTarget(registry, target.connection, target.binding.Model, target.binding.APIFormat, key)
	if err != nil {
		result.Reply = recipesetup.ProbeOutcome{Code: "backend_invalid", Message: err.Error()}
		return result
	}
	outcome := runRecipeSetupProbes(ctx, s.verifier, verification, policy, target.needs)
	outcome.Connection, outcome.Model, outcome.APIFormat, outcome.At = result.Connection, result.Model, result.APIFormat, result.At
	return outcome
}
