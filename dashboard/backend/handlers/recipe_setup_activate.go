package handlers

import (
	"errors"
	"fmt"
	"log"
	"net/http"
	"os"
	"slices"
	"strings"

	"gopkg.in/yaml.v3"

	"github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/configprojection"
	"github.com/vllm-project/semantic-router/dashboard/backend/recipesetup"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

// RecipeSetupActivateResponse says how the activation went, the rule's final
// verdict, and how clients connect.
type RecipeSetupActivateResponse struct {
	Status    string                       `json:"status"`
	Message   string                       `json:"message,omitempty"`
	Warnings  []routerconfig.ConfigWarning `json:"warnings,omitempty"`
	Readiness recipesetup.Readiness        `json:"readiness"`
	Connect   RecipeSetupConnectInfo       `json:"connect"`
}

// RecipeSetupConnectInfo is what a client needs to reach the active recipe.
type RecipeSetupConnectInfo struct {
	Recipe            string                `json:"recipe"`
	Title             string                `json:"title"`
	ModelNames        []string              `json:"model_names"`
	ListenerPort      int                   `json:"listener_port,omitempty"`
	PublicBaseURL     string                `json:"public_base_url,omitempty"`
	PublicRequiresKey bool                  `json:"public_requires_key,omitempty"`
	Harnesses         []recipesetup.Harness `json:"harnesses"`
}

// Activate answers POST /api/setup/recipe/activate: retest every bound model,
// apply the rule, compose the recipe with its live models, save it as any
// config save does (keys as references, hot reload), and end the setup.
func (s *RecipeSetupService) Activate(w http.ResponseWriter, r *http.Request) {
	selection, ok := s.beginMutation(w, r)
	if !ok {
		return
	}
	if auth.RejectRevokedMutation(w, r) {
		return
	}
	draft, err := s.testBound(r.Context(), selection, nil)
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	style := styleOf(selection, &draft)
	doc, err := s.document(r.Context(), selection, style)
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	readiness := recipesetup.Evaluate(doc, &draft, draft.Recipes[selection.Recipe])
	if !readiness.CanActivate {
		message := fmt.Sprintf(
			"%d of %d decisions have a live model; every decision that calls a model needs one before activation.",
			readiness.Ready, readiness.Total)
		if readiness.Ready == readiness.Total && readiness.Blocker != "" {
			message = readiness.Blocker
		}
		failure := recipeSetupFailure(http.StatusConflict, "decisions_not_ready", message)
		failure.readiness = &readiness
		writeRecipeSetupError(w, failure)
		return
	}

	request := composeRequest(selection, style, readiness, &draft)
	request.ConfigPath = s.configPath
	yamlData, err := s.runner.Compose(r.Context(), request)
	var rejection *RecipeSetupRejection
	if errors.As(err, &rejection) {
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusBadRequest, "recipe_rejected", rejection.Message))
		return
	}
	if err != nil {
		log.Printf("Recipe setup composition failed: %v", err)
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusServiceUnavailable, "recipe_unavailable",
			"The recipe could not be composed by the installed vllm-sr package."))
		return
	}

	pending, warnings, ok := s.saveActivated(w, r, yamlData)
	if !ok {
		return
	}
	if err := recipesetup.RemoveMarker(s.configPath); err != nil {
		log.Printf("Recipe setup marker could not be removed: %v", err)
	}
	s.resolver.Invalidate()
	if _, err := s.store.Update(func(d *recipesetup.Draft) error {
		activated := selection
		activated.Style = style
		d.Activated = &activated
		return nil
	}); err != nil {
		log.Printf("Recipe setup could not record its activation: %v", err)
	}

	status, message := "success", fmt.Sprintf("%s is active: %d decisions route to live models.", doc.Recipe.Title, readiness.Ready)
	if pending.status != "" {
		status, message = pending.status, pending.message
	}
	writeRecipeSetupJSON(w, http.StatusOK, RecipeSetupActivateResponse{
		Status: status, Message: message, Warnings: warnings, Readiness: readiness, Connect: s.connectInfo(doc, s.publishedNames(doc)),
	})
}

// publishedNames are the names the active config publishes the recipe under:
// its entrypoints for the recipe, which leave out a name a model takes.
func (s *RecipeSetupService) publishedNames(doc *recipesetup.Document) []string {
	data, err := os.ReadFile(s.configPath)
	if err != nil {
		return nil
	}
	var config struct {
		Entrypoints []struct {
			ModelNames []string `yaml:"model_names"`
			Recipe     string   `yaml:"recipe"`
		} `yaml:"entrypoints"`
	}
	if yaml.Unmarshal(data, &config) != nil {
		return nil
	}
	var names []string
	for _, entrypoint := range config.Entrypoints {
		if entrypoint.Recipe == doc.Recipe.ID {
			names = append(names, entrypoint.ModelNames...)
		}
	}
	return names
}

// saveActivated writes the composed config as the config editor's save does:
// under the runtime config lock, validated, backed up, keys as references,
// then applied to the running Router.
func (s *RecipeSetupService) saveActivated(w http.ResponseWriter, r *http.Request, yamlData []byte) (pendingApply, []routerconfig.ConfigWarning, bool) {
	release, lockErr := beginOrdinaryRuntimeConfigMutation(s.configDir)
	if lockErr != nil {
		writeRuntimeConfigMutationError(w, lockErr)
		return pendingApply{}, nil, false
	}
	defer release()
	if _, err := s.selection(); err != nil {
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusConflict, "no_recipe_setup", "The setup ended while this activation waited; reload the Dashboard."))
		return pendingApply{}, nil, false
	}
	existing, err := readPersistedDashboardConfig(s.configPath)
	if err != nil {
		writeRecipeSetupError(w, err)
		return pendingApply{}, nil, false
	}
	parsed, err := routerconfig.ParseYAMLBytes(yamlData)
	if err != nil {
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusBadRequest, "config_invalid", fmt.Sprintf("The composed config failed validation: %v", err)))
		return pendingApply{}, nil, false
	}
	warnings := savedConfigWarnings(existing, parsed)
	if rejectKeyReferenceRedirect(w, r, existing, yamlData) {
		return pendingApply{}, nil, false
	}
	if backupErr := backupCurrentConfig(s.configPath, s.configDir); backupErr != nil {
		log.Printf("Recipe activation aborted, config backup failed: %v", backupErr)
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusInternalServerError, "backup_failed",
			"Activation aborted: the current config could not be backed up."))
		return pendingApply{}, nil, false
	}
	saved, kept, err := persistConfig(s.configPath, yamlData)
	if err != nil {
		writeConfigPersistenceError(w, err)
		return pendingApply{}, nil, false
	}
	warnings = append(warnings, kept...)
	pending, err := applyWrittenConfig(s.configPath, s.configDir, existing, true)
	if err != nil {
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusInternalServerError, "apply_failed",
			formatRuntimeApplyError("The recipe was saved but the Router could not apply it", err)))
		return pendingApply{}, nil, false
	}
	refreshConfigProjection(configprojection.RefreshInput{
		Version:   newActivationVersion(),
		Source:    configprojection.SourceManual,
		YAMLBytes: saved,
	})
	return pending, warnings, true
}

// composeRequest lists each group's live models in order: what the composer
// binds the recipe's slots to. A model's facts include what its test calls
// showed, so the Router's candidate filter sees tools and image input.
func composeRequest(selection recipesetup.Selection, style string, readiness recipesetup.Readiness, draft *recipesetup.Draft) RecipeSetupComposeRequest {
	names := recipesetup.ConfigModelNames(recipesetup.LiveBindings(readiness))
	request := RecipeSetupComposeRequest{Selection: selection, Style: style, Groups: map[string][]RecipeSetupBoundModel{}}
	for _, group := range readiness.Groups {
		models := []RecipeSetupBoundModel{}
		for _, position := range group.Positions {
			if position.State != recipesetup.PositionLive || position.Binding == nil {
				continue
			}
			binding := *position.Binding
			connection, ok := draft.Connection(binding.Connection)
			if !ok {
				continue
			}
			test, _ := draft.Test(binding.Connection, binding.Model, binding.APIFormat)
			models = append(models, RecipeSetupBoundModel{
				Name:            names[recipesetup.ModelKey(binding)],
				Catalog:         binding.Catalog,
				ProviderModelID: binding.Model,
				APIFormat:       binding.APIFormat,
				Facts:           testedFacts(binding.Facts, test),
				Provider:        connection.Provider,
				BaseURL:         connection.BaseURL,
				APIKeyFile:      connection.KeyFile,
			})
		}
		request.Groups[group.ID] = models
	}
	return request
}

// testedFacts adds what a model's test calls showed to its facts: a tool call
// declares tools, a read image declares image input.
func testedFacts(facts recipesetup.ModelFacts, test recipesetup.TestResult) recipesetup.ModelFacts {
	facts.Capabilities = append([]string(nil), facts.Capabilities...)
	if !slices.Contains(facts.Capabilities, "chat") {
		facts.Capabilities = append([]string{"chat"}, facts.Capabilities...)
	}
	if test.Tools != nil && test.Tools.OK && !slices.Contains(facts.Capabilities, "tools") {
		facts.Capabilities = append(facts.Capabilities, "tools")
	}
	if test.Image != nil && test.Image.OK {
		if !slices.Contains(facts.Capabilities, "vision") {
			facts.Capabilities = append(facts.Capabilities, "vision")
		}
		modalities := recipesetup.Modalities{Input: []string{"text"}, Output: []string{"text"}}
		if facts.Modalities != nil {
			modalities = *facts.Modalities
		}
		if !slices.Contains(modalities.Input, "image") {
			modalities.Input = append(append([]string(nil), modalities.Input...), "image")
		}
		facts.Modalities = &modalities
	}
	return facts
}

// Connect answers GET /api/setup/recipe/connect: during the setup, and after
// it from the recipe the last activation served.
func (s *RecipeSetupService) Connect(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusMethodNotAllowed, "method_not_allowed", "Only GET is supported."))
		return
	}
	selection, err := s.selection()
	activated := err != nil
	if activated {
		draft, loadErr := s.store.Load()
		if loadErr != nil || draft.Activated == nil {
			writeRecipeSetupError(w, err)
			return
		}
		selection = *draft.Activated
	}
	doc, err := s.document(r.Context(), selection, selection.Style)
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	var published []string
	if activated {
		published = s.publishedNames(doc)
	}
	writeRecipeSetupJSON(w, http.StatusOK, s.connectInfo(doc, published))
}

// connectInfo is how clients reach the recipe, under the names it is
// published under; none given, the recipe's own.
func (s *RecipeSetupService) connectInfo(doc *recipesetup.Document, published []string) RecipeSetupConnectInfo {
	public := publicEndpointFromEnv()
	names := published
	if len(names) == 0 {
		names = doc.Recipe.ModelNames
	}
	if len(names) == 0 && doc.Recipe.Entrypoint != "" {
		names = []string{doc.Recipe.Entrypoint}
	}
	harnesses := doc.Harnesses
	if harnesses == nil {
		harnesses = []recipesetup.Harness{}
	}
	return RecipeSetupConnectInfo{
		Recipe:            doc.Recipe.ID,
		Title:             doc.Recipe.Title,
		ModelNames:        names,
		ListenerPort:      listenerPortFromListenersBlock(s.configPath),
		PublicBaseURL:     strings.TrimRight(public.baseURL, "/"),
		PublicRequiresKey: public.requiresKey,
		Harnesses:         harnesses,
	}
}
