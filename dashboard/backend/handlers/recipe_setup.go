package handlers

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/vllm-project/semantic-router/dashboard/backend/recipesetup"
	"github.com/vllm-project/semantic-router/dashboard/backend/routerauth"
	"github.com/vllm-project/semantic-router/dashboard/backend/setupmode"
	modelcatalog "github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/k8s/configwriter"
)

const (
	maxRecipeSetupRequestBytes = 64 << 10
	recipeSetupDocumentCache   = 8
)

// RecipeSetupService serves the Dashboard's setup of a recipe that `vllm-sr
// serve --recipe` started: the document of what to bind, the user's
// connections and bindings, test calls, the routing preview and activation.
type RecipeSetupService struct {
	configPath   string
	configDir    string
	readonly     bool
	resolver     *setupmode.Resolver
	runner       RecipeSetupRunner
	store        *recipesetup.Store
	keyStore     func() (routerconfig.KeyStore, error)
	catalog      func() (*modelcatalog.Registry, error)
	verifier     *modelVerificationService
	discovery    http.Client
	routerAPIURL string
	credentials  []routerauth.CredentialProvider
	now          func() time.Time

	documentsMu sync.Mutex
	documents   map[string]*recipesetup.Document
	order       []string
	harnesses   []recipesetup.Harness
}

// NewRecipeSetupService wires the service to the Dashboard's config, its
// packaged CLI and the Router API the routing preview asks.
func NewRecipeSetupService(
	configPath, configDir string,
	readonly bool,
	resolver *setupmode.Resolver,
	runner RecipeSetupRunner,
	routerAPIURL string,
	credentials ...routerauth.CredentialProvider,
) *RecipeSetupService {
	return &RecipeSetupService{
		configPath: configPath,
		configDir:  configDir,
		readonly:   readonly,
		resolver:   resolver,
		runner:     runner,
		store:      recipesetup.NewStore(configDir),
		keyStore: func() (routerconfig.KeyStore, error) {
			return configwriter.KeyStore(configPath, routerconfig.ProviderKeyDir, resolvedConfigMapWriter)
		},
		catalog:      modelcatalog.BuiltIn,
		verifier:     newRecipeSetupVerificationService(nil),
		discovery:    secureModelDiscoveryClient(nil),
		routerAPIURL: routerAPIURL,
		credentials:  credentials,
		now:          time.Now,
		documents:    map[string]*recipesetup.Document{},
	}
}

// RecipeSetupView is what every recipe setup endpoint answers: the recipe's
// document, the user's connections and bindings, and the rule applied to them.
type RecipeSetupView struct {
	Selection   recipesetup.Selection          `json:"selection"`
	Style       string                         `json:"style"`
	Document    *recipesetup.Document          `json:"document"`
	Connections []RecipeSetupConnectionView    `json:"connections"`
	Bindings    map[string]recipesetup.Binding `json:"bindings"`
	Tests       []recipesetup.TestResult       `json:"tests"`
	Readiness   recipesetup.Readiness          `json:"readiness"`
	// Recommendations says, by slot, where its recommended model is listed;
	// Suggestions offers each group the listed models that can replace it.
	Recommendations map[string]RecommendationAvailability `json:"recommendations"`
	Suggestions     map[string][]ModelSuggestion          `json:"suggestions"`
}

// RecipeSetupConnectionView is a connection as the browser sees it: never its
// key, only whether it has one.
type RecipeSetupConnectionView struct {
	ID            string         `json:"id"`
	Name          string         `json:"name"`
	Provider      string         `json:"provider"`
	ProviderName  string         `json:"provider_name"`
	BaseURL       string         `json:"base_url"`
	HasCredential bool           `json:"has_credential"`
	Models        []string       `json:"models,omitempty"`
	ModelContext  map[string]int `json:"model_context,omitempty"`
	ListedAt      string         `json:"listed_at,omitempty"`
	ListError     string         `json:"list_error,omitempty"`
	// Recommended are the listed models the style recommends, NotListed the
	// recommended models it doesn't list, DecisionModels the listed System
	// One models, which can't answer a chat request.
	Recommended    []ListedRecommendation `json:"recommended,omitempty"`
	NotListed      []string               `json:"not_listed,omitempty"`
	DecisionModels []string               `json:"decision_models,omitempty"`
}

// RecipeSetupErrorResponse is the body of every recipe setup error.
type RecipeSetupErrorResponse struct {
	Error   string `json:"error"`
	Message string `json:"message"`
}

// RecipeSetupActivationRefusal is activation's answer when a decision has no
// live model: the readiness says which.
type RecipeSetupActivationRefusal struct {
	Error     string                `json:"error"`
	Message   string                `json:"message"`
	Readiness recipesetup.Readiness `json:"readiness"`
}

type recipeSetupError struct {
	status    int
	code      string
	message   string
	readiness *recipesetup.Readiness
}

func (e *recipeSetupError) Error() string { return e.message }

func recipeSetupFailure(status int, code, message string) *recipeSetupError {
	return &recipeSetupError{status: status, code: code, message: message}
}

func writeRecipeSetupError(w http.ResponseWriter, err error) {
	var failure *recipeSetupError
	if !errors.As(err, &failure) {
		log.Printf("Recipe setup failed: %v", err)
		failure = recipeSetupFailure(http.StatusInternalServerError, "recipe_setup_failed", "The recipe setup could not complete this request.")
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(failure.status)
	if failure.readiness != nil {
		_ = json.NewEncoder(w).Encode(RecipeSetupActivationRefusal{Error: failure.code, Message: failure.message, Readiness: *failure.readiness})
		return
	}
	_ = json.NewEncoder(w).Encode(RecipeSetupErrorResponse{Error: failure.code, Message: failure.message})
}

func writeRecipeSetupJSON(w http.ResponseWriter, status int, value any) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("Cache-Control", "no-store")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(value); err != nil {
		log.Printf("Recipe setup response could not be encoded: %v", err)
	}
}

// decodeRecipeSetupRequest reads one bounded JSON object with known fields.
func decodeRecipeSetupRequest(w http.ResponseWriter, r *http.Request, target any) error {
	r.Body = http.MaxBytesReader(w, r.Body, maxRecipeSetupRequestBytes)
	decoder := json.NewDecoder(r.Body)
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(target); err != nil {
		return recipeSetupFailure(http.StatusBadRequest, "invalid_request", "Send one JSON object with the documented fields.")
	}
	if err := decoder.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return recipeSetupFailure(http.StatusBadRequest, "invalid_request", "Send one JSON object.")
	}
	return nil
}

func (s *RecipeSetupService) timestamp() string {
	return s.now().UTC().Format(time.RFC3339)
}

// selection is the recipe being set up, or an error when none is.
func (s *RecipeSetupService) selection() (recipesetup.Selection, error) {
	resolution := s.resolver.Resolve()
	if !resolution.Active || resolution.Source != setupmode.SourceRecipe || resolution.Recipe == nil {
		return recipesetup.Selection{}, recipeSetupFailure(http.StatusConflict, "no_recipe_setup",
			"No recipe is being set up. Start one with `vllm-sr serve --recipe <id|link>`.")
	}
	return *resolution.Recipe, nil
}

func (s *RecipeSetupService) requireWritable() error {
	if s.readonly {
		return recipeSetupFailure(http.StatusForbidden, "readonly_mode", "Dashboard is in read-only mode. Recipe setup is disabled.")
	}
	return nil
}

// document returns the setup document of a selection in a style, from the
// packaged CLI, kept while the selection and the style stay the same.
func (s *RecipeSetupService) document(ctx context.Context, selection recipesetup.Selection, style string) (*recipesetup.Document, error) {
	keyBytes, _ := json.Marshal(struct {
		Selection recipesetup.Selection
		Style     string
	}{selection, style})
	key := string(keyBytes)
	s.documentsMu.Lock()
	if cached, ok := s.documents[key]; ok {
		s.documentsMu.Unlock()
		return cached, nil
	}
	s.documentsMu.Unlock()

	output, err := s.runner.Describe(ctx, selection, style)
	var rejection *RecipeSetupRejection
	if errors.As(err, &rejection) {
		return nil, recipeSetupFailure(http.StatusBadRequest, "recipe_rejected", rejection.Message)
	}
	if err != nil {
		log.Printf("Recipe setup document unavailable: %v", err)
		return nil, recipeSetupFailure(http.StatusServiceUnavailable, "recipe_unavailable",
			"The recipe could not be read from the installed vllm-sr package.")
	}
	var doc recipesetup.Document
	if err := json.Unmarshal(output, &doc); err != nil {
		return nil, recipeSetupFailure(http.StatusBadGateway, "recipe_contract_invalid", "The installed vllm-sr package described the recipe in an unknown form.")
	}
	if err := doc.Validate(); err != nil {
		return nil, recipeSetupFailure(http.StatusBadGateway, "recipe_contract_invalid", fmt.Sprintf("The recipe's setup document is invalid: %v", err))
	}

	s.documentsMu.Lock()
	defer s.documentsMu.Unlock()
	if _, ok := s.documents[key]; !ok {
		s.documents[key] = &doc
		s.order = append(s.order, key)
		if len(s.order) > recipeSetupDocumentCache {
			delete(s.documents, s.order[0])
			s.order = s.order[1:]
		}
	}
	return &doc, nil
}

// styleOf is the style a recipe's draft chose, else the selection's.
func styleOf(selection recipesetup.Selection, draft *recipesetup.Draft) string {
	if recipe, ok := draft.Recipes[selection.Recipe]; ok && recipe.Style != "" {
		return recipe.Style
	}
	return selection.Style
}

// view assembles the response every endpoint returns.
func (s *RecipeSetupService) view(ctx context.Context, selection recipesetup.Selection, draft recipesetup.Draft) (RecipeSetupView, error) {
	style := styleOf(selection, &draft)
	doc, err := s.document(ctx, selection, style)
	if err != nil {
		return RecipeSetupView{}, err
	}
	recipe := draft.Recipes[selection.Recipe]
	bindings := map[string]recipesetup.Binding{}
	if recipe != nil {
		for slot, binding := range recipe.Bindings {
			bindings[slot] = binding
		}
	}
	registry, _ := s.catalog()
	availability := availabilityOf(registry, doc, &draft)
	connections := make([]RecipeSetupConnectionView, 0, len(draft.Connections))
	for _, connection := range draft.Connections {
		providerName := connection.Provider
		if registry != nil {
			if provider, ok := registry.Provider(connection.Provider); ok {
				providerName = provider.DisplayName
			}
		}
		connections = append(connections, RecipeSetupConnectionView{
			ID: connection.ID, Name: connection.Name, Provider: connection.Provider, ProviderName: providerName,
			BaseURL: connection.BaseURL, HasCredential: connection.HasCredential(),
			Models: connection.Models, ModelContext: connection.ModelContext,
			ListedAt: connection.ListedAt, ListError: connection.ListError,
			Recommended:    availability.recommended[connection.ID],
			NotListed:      availability.notListed[connection.ID],
			DecisionModels: availability.decisionModels[connection.ID],
		})
	}
	tests := draft.Tests
	if tests == nil {
		tests = []recipesetup.TestResult{}
	}
	return RecipeSetupView{
		Selection:       selection,
		Style:           style,
		Document:        doc,
		Connections:     connections,
		Bindings:        bindings,
		Tests:           tests,
		Readiness:       recipesetup.Evaluate(doc, &draft, recipe),
		Recommendations: availability.recommendations,
		Suggestions:     availability.suggestions,
	}, nil
}

// respond writes the view of the current draft.
func (s *RecipeSetupService) respond(w http.ResponseWriter, r *http.Request, selection recipesetup.Selection, draft recipesetup.Draft) {
	view, err := s.view(r.Context(), selection, draft)
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	writeRecipeSetupJSON(w, http.StatusOK, view)
}

// View answers GET /api/setup/recipe.
func (s *RecipeSetupService) View(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusMethodNotAllowed, "method_not_allowed", "Only GET is supported."))
		return
	}
	selection, err := s.selection()
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	draft, err := s.store.Load()
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	s.respond(w, r, selection, draft)
}

// RecipeSetupStyleRequest switches the recommendation style.
type RecipeSetupStyleRequest struct {
	Style string `json:"style"`
}

// SetStyle answers POST /api/setup/recipe/style: the new style's
// recommendations fill the positions still unbound; bindings stay.
func (s *RecipeSetupService) SetStyle(w http.ResponseWriter, r *http.Request) {
	selection, ok := s.beginMutation(w, r)
	if !ok {
		return
	}
	var request RecipeSetupStyleRequest
	if err := decodeRecipeSetupRequest(w, r, &request); err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	style := strings.TrimSpace(request.Style)
	known := false
	if doc, err := s.document(r.Context(), selection, selection.Style); err == nil {
		for _, candidate := range doc.Styles {
			known = known || candidate.ID == style
		}
	} else {
		writeRecipeSetupError(w, err)
		return
	}
	if !known {
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusBadRequest, "unknown_style", fmt.Sprintf("The recipe has no style %q.", style)))
		return
	}
	draft, err := s.store.Update(func(d *recipesetup.Draft) error {
		d.Recipe(selection.Recipe).Style = style
		return nil
	})
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	s.respond(w, r, selection, draft)
}

// beginMutation checks the method, read-only mode and the setup state shared
// by every recipe setup mutation.
func (s *RecipeSetupService) beginMutation(w http.ResponseWriter, r *http.Request) (recipesetup.Selection, bool) {
	if r.Method != http.MethodPost {
		w.Header().Set("Allow", http.MethodPost)
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusMethodNotAllowed, "method_not_allowed", "Only POST is supported."))
		return recipesetup.Selection{}, false
	}
	if err := s.requireWritable(); err != nil {
		writeRecipeSetupError(w, err)
		return recipesetup.Selection{}, false
	}
	selection, err := s.selection()
	if err != nil {
		writeRecipeSetupError(w, err)
		return recipesetup.Selection{}, false
	}
	return selection, true
}
