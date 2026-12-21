package handlers

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"unicode"

	dashboardauth "github.com/vllm-project/semantic-router/dashboard/backend/auth"
	"github.com/vllm-project/semantic-router/dashboard/backend/recipesetup"
	modelcatalog "github.com/vllm-project/semantic-router/src/semantic-router/pkg/catalog"
	routerconfig "github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

const (
	maxConnectionNameRunes = 64
	maxConnectionKeyBytes  = 8 << 10
)

// RecipeSetupConnectionRequest adds a connection, or edits the one ID names.
// An edit without APIKey keeps the stored key unless ClearKey is set.
type RecipeSetupConnectionRequest struct {
	ID       string `json:"id,omitempty"`
	Name     string `json:"name"`
	Provider string `json:"provider"`
	BaseURL  string `json:"base_url,omitempty"`
	APIKey   string `json:"api_key,omitempty"` //nolint:gosec // G117: the key is stored in the key store and never echoed
	ClearKey bool   `json:"clear_key,omitempty"`
}

// RecipeSetupConnectionIDRequest names one connection.
type RecipeSetupConnectionIDRequest struct {
	ID string `json:"id"`
}

// RecipeSetupConnectionResponse is the view after a connection was saved,
// with the slots it bound by itself so the browser can test them.
type RecipeSetupConnectionResponse struct {
	RecipeSetupView
	Connection string   `json:"connection"`
	AutoBound  []string `json:"auto_bound,omitempty"`
}

// SaveConnection answers POST /api/setup/recipe/connections.
func (s *RecipeSetupService) SaveConnection(w http.ResponseWriter, r *http.Request) {
	selection, ok := s.beginMutation(w, r)
	if !ok {
		return
	}
	var request RecipeSetupConnectionRequest
	if err := decodeRecipeSetupRequest(w, r, &request); err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	registry, err := s.catalog()
	if err != nil {
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusServiceUnavailable, "catalog_unavailable", "The built-in provider catalog is unavailable."))
		return
	}
	provider, baseURL, err := validateRecipeSetupConnection(registry, request)
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	keyFile := ""
	if key := strings.TrimSpace(request.APIKey); key != "" {
		if keyFile, err = s.storeKey(key); err != nil {
			writeRecipeSetupError(w, err)
			return
		}
	}
	if dashboardauth.RejectRevokedMutation(w, r) {
		return
	}

	draft, err := s.store.Load()
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	connection := recipesetup.Connection{Name: strings.TrimSpace(request.Name), Provider: provider.ID, BaseURL: baseURL, KeyFile: keyFile}
	if request.ID != "" {
		existing, found := draft.Connection(request.ID)
		if !found {
			writeRecipeSetupError(w, recipeSetupFailure(http.StatusNotFound, "unknown_connection", fmt.Sprintf("There is no connection %q.", request.ID)))
			return
		}
		connection.ID = existing.ID
		if keyFile == "" && !request.ClearKey && existing.KeyFile != "" {
			// A stored key goes only where it went: one who can't read it
			// can't point it at another address.
			if (existing.Provider != connection.Provider || existing.BaseURL != connection.BaseURL) && !callerCanViewConfigSecrets(r) {
				writeRecipeSetupError(w, recipeSetupFailure(http.StatusForbidden, "key_destination_changed",
					"Enter the key again to send it to a new address or provider."))
				return
			}
			connection.KeyFile = existing.KeyFile
		}
	}
	// Listing models reads the network, so it runs outside the draft's lock.
	s.listModels(r.Context(), registry, provider, connection).apply(&connection, s.timestamp())

	var autoBound []string
	draft, err = s.store.Update(func(d *recipesetup.Draft) error {
		if connection.ID == "" {
			connection.ID = d.NewConnectionID(connection.Name)
			d.Connections = append(d.Connections, connection)
		} else if existing, found := d.Connection(connection.ID); found {
			*existing = connection
		}
		doc, docErr := s.document(r.Context(), selection, styleOf(selection, d))
		if docErr != nil {
			return docErr
		}
		autoBound = autoBindConnection(registry, doc, d.Recipe(selection.Recipe), connection)
		return nil
	})
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	view, err := s.view(r.Context(), selection, draft)
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	writeRecipeSetupJSON(w, http.StatusOK, RecipeSetupConnectionResponse{RecipeSetupView: view, Connection: connection.ID, AutoBound: autoBound})
}

// RemoveConnection answers POST /api/setup/recipe/connections/remove. Its
// key file stays: the active config of an earlier setup may still read it.
func (s *RecipeSetupService) RemoveConnection(w http.ResponseWriter, r *http.Request) {
	selection, ok := s.beginMutation(w, r)
	if !ok {
		return
	}
	var request RecipeSetupConnectionIDRequest
	if err := decodeRecipeSetupRequest(w, r, &request); err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	draft, err := s.store.Update(func(d *recipesetup.Draft) error {
		if _, removed := d.RemoveConnection(request.ID); !removed {
			return recipeSetupFailure(http.StatusNotFound, "unknown_connection", fmt.Sprintf("There is no connection %q.", request.ID))
		}
		return nil
	})
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	s.respond(w, r, selection, draft)
}

// RefreshConnectionModels answers POST /api/setup/recipe/connections/models.
func (s *RecipeSetupService) RefreshConnectionModels(w http.ResponseWriter, r *http.Request) {
	selection, ok := s.beginMutation(w, r)
	if !ok {
		return
	}
	var request RecipeSetupConnectionIDRequest
	if err := decodeRecipeSetupRequest(w, r, &request); err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	registry, err := s.catalog()
	if err != nil {
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusServiceUnavailable, "catalog_unavailable", "The built-in provider catalog is unavailable."))
		return
	}
	current, err := s.store.Load()
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	connection, found := current.Connection(request.ID)
	if !found {
		writeRecipeSetupError(w, recipeSetupFailure(http.StatusNotFound, "unknown_connection", fmt.Sprintf("There is no connection %q.", request.ID)))
		return
	}
	provider, _ := registry.Provider(connection.Provider)
	if dashboardauth.RejectRevokedMutation(w, r) {
		return
	}
	listing := s.listModels(r.Context(), registry, provider, *connection)
	draft, err := s.store.Update(func(d *recipesetup.Draft) error {
		if stored, ok := d.Connection(request.ID); ok {
			listing.apply(stored, s.timestamp())
		}
		return nil
	})
	if err != nil {
		writeRecipeSetupError(w, err)
		return
	}
	s.respond(w, r, selection, draft)
}

// validateRecipeSetupConnection checks a connection against its provider's
// catalog entry and the discovery network policy, and returns its base URL.
func validateRecipeSetupConnection(registry *modelcatalog.Registry, request RecipeSetupConnectionRequest) (modelcatalog.ProviderDefinition, string, error) {
	name := strings.TrimSpace(request.Name)
	if name == "" || len([]rune(name)) > maxConnectionNameRunes || strings.ContainsFunc(name, unicode.IsControl) {
		return modelcatalog.ProviderDefinition{}, "", recipeSetupFailure(http.StatusBadRequest, "invalid_connection",
			fmt.Sprintf("Name the connection in 1 to %d characters.", maxConnectionNameRunes))
	}
	if len(request.APIKey) > maxConnectionKeyBytes || strings.ContainsFunc(request.APIKey, unicode.IsControl) {
		return modelcatalog.ProviderDefinition{}, "", recipeSetupFailure(http.StatusBadRequest, "invalid_connection", "The key is too long or holds control characters.")
	}
	provider, ok := registry.Provider(strings.TrimSpace(request.Provider))
	if !ok {
		return modelcatalog.ProviderDefinition{}, "", recipeSetupFailure(http.StatusBadRequest, "invalid_connection", "Choose a provider the Router supports.")
	}
	if !providerServesChat(provider) {
		return modelcatalog.ProviderDefinition{}, "", recipeSetupFailure(http.StatusBadRequest, "invalid_connection",
			fmt.Sprintf("%s does not serve a Chat API, so it can't answer a recipe's decisions.", provider.DisplayName))
	}
	raw := strings.TrimSpace(request.BaseURL)
	if raw == "" {
		raw = provider.DefaultBaseURL
	}
	if raw == "" {
		return modelcatalog.ProviderDefinition{}, "", recipeSetupFailure(http.StatusBadRequest, "invalid_connection",
			fmt.Sprintf("%s needs its base URL, as the Router's container reaches it.", provider.DisplayName))
	}
	if !strings.Contains(raw, "://") {
		raw = "http://" + raw
	}
	parsed, err := url.Parse(raw)
	if err != nil || parsed.Host == "" || (parsed.Scheme != "http" && parsed.Scheme != "https") {
		return modelcatalog.ProviderDefinition{}, "", recipeSetupFailure(http.StatusBadRequest, "invalid_connection", "Enter a complete HTTP or HTTPS base URL.")
	}
	if parsed.User != nil || parsed.RawQuery != "" || parsed.Fragment != "" {
		return modelcatalog.ProviderDefinition{}, "", recipeSetupFailure(http.StatusBadRequest, "invalid_connection",
			"The base URL cannot hold credentials, a query or a fragment; the key has its own field.")
	}
	if _, err := modelDiscoveryNetworkPolicyForProvider(parsed, provider); err != nil {
		message := err.Error()
		if provider.Category == "model_api" {
			message = fmt.Sprintf("%s is reached at its own address (%s). For a gateway or proxy, choose OpenAI Compatible or Anthropic Compatible.", provider.DisplayName, provider.DefaultBaseURL)
		}
		return modelcatalog.ProviderDefinition{}, "", recipeSetupFailure(http.StatusBadRequest, "invalid_connection", message)
	}
	parsed.Path = strings.TrimRight(parsed.Path, "/")
	return provider, parsed.String(), nil
}

// providerServesChat reports a provider that serves at least one Chat API.
func providerServesChat(provider modelcatalog.ProviderDefinition) bool {
	for _, protocol := range provider.Protocols {
		if apiFormatOfProtocol(protocol) != "" {
			return true
		}
	}
	return false
}

// storeKey moves a key into the instance's key store and returns its file.
func (s *RecipeSetupService) storeKey(key string) (string, error) {
	store, err := s.keyStore()
	if err != nil {
		return "", recipeSetupFailure(http.StatusInternalServerError, "key_store_unavailable", "The instance's key store is unavailable.")
	}
	ref, _, err := store.Ref(key, true)
	if err != nil || ref.File == "" {
		return "", recipeSetupFailure(http.StatusInternalServerError, "key_store_unavailable",
			"This deployment has no key store the setup can write; set the key up in the config file instead.")
	}
	return ref.File, nil
}

// readConnectionKey reads a connection's key from its file in the key store.
func (s *RecipeSetupService) readConnectionKey(connection recipesetup.Connection) (string, error) {
	if connection.KeyFile == "" {
		return "", nil
	}
	keyDir := filepath.Join(filepath.Dir(s.configPath), routerconfig.ProviderKeyDir)
	relative, err := filepath.Rel(keyDir, filepath.Clean(connection.KeyFile))
	if err != nil || relative == ".." || strings.HasPrefix(relative, ".."+string(filepath.Separator)) {
		return "", errors.New("the connection's key is outside the instance's key store")
	}
	data, err := os.ReadFile(connection.KeyFile)
	if err != nil {
		return "", errors.New("the connection's key could not be read")
	}
	return strings.TrimSpace(string(data)), nil
}

// modelListing is what a source says about its models.
type modelListing struct {
	models  []string
	context map[string]int
	problem string
}

// listModels asks the source for its models, with its stored key; a problem
// is said for a person and kept on the connection.
func (s *RecipeSetupService) listModels(ctx context.Context, registry *modelcatalog.Registry, provider modelcatalog.ProviderDefinition, connection recipesetup.Connection) modelListing {
	target, err := modelInventoryTarget(connection.BaseURL, registry, provider)
	if err != nil {
		return modelListing{problem: "This source does not list its models; enter a model's ID when you bind it."}
	}
	key, err := s.readConnectionKey(connection)
	if err != nil {
		return modelListing{problem: err.Error()}
	}
	request, err := http.NewRequestWithContext(withModelDiscoveryNetworkPolicy(ctx, target.policy), http.MethodGet, target.url, nil)
	if err != nil {
		return modelListing{problem: "The base URL is invalid."}
	}
	request.Header.Set("Accept", "application/json")
	applyModelDiscoveryHeaders(request, provider, key)
	response, err := s.discovery.Do(request)
	if err != nil {
		return modelListing{problem: "The source could not be reached from the Dashboard."}
	}
	defer response.Body.Close()
	body, err := io.ReadAll(io.LimitReader(response.Body, maxModelDiscoveryResponseSize+1))
	if err != nil || len(body) > maxModelDiscoveryResponseSize {
		return modelListing{problem: "The source returned an unreadable model list."}
	}
	if response.StatusCode < http.StatusOK || response.StatusCode >= http.StatusMultipleChoices {
		return modelListing{problem: fmt.Sprintf("The source refused to list its models (HTTP %d); check the key.", response.StatusCode)}
	}
	models, err := decodeProviderModelIDs(body)
	if err != nil {
		return modelListing{problem: err.Error()}
	}
	return modelListing{models: models, context: listedContextWindows(body)}
}

// listedContextWindows reads each model's context window where an
// OpenAI-shaped list says it: vLLM's max_model_len, OpenRouter's
// context_length, or context_window.
func listedContextWindows(body []byte) map[string]int {
	var payload struct {
		Data []struct {
			ID            string `json:"id"`
			MaxModelLen   int    `json:"max_model_len"`
			ContextLength int    `json:"context_length"`
			ContextWindow int    `json:"context_window"`
		} `json:"data"`
	}
	if json.Unmarshal(body, &payload) != nil {
		return nil
	}
	windows := map[string]int{}
	for _, item := range payload.Data {
		window := max(item.MaxModelLen, item.ContextLength, item.ContextWindow)
		if id := strings.TrimSpace(item.ID); id != "" && window > 0 {
			windows[id] = window
		}
	}
	if len(windows) == 0 {
		return nil
	}
	return windows
}

func (listing modelListing) apply(connection *recipesetup.Connection, listedAt string) {
	connection.Models, connection.ModelContext, connection.ListError = listing.models, listing.context, listing.problem
	connection.ListedAt = ""
	if len(listing.models) > 0 {
		connection.ListedAt = listedAt
	}
}

// autoBindConnection binds each unbound position whose recommendation the
// connection lists, under the provider catalog's id for it or its own. A
// source that lists no models binds nothing: what a provider can serve isn't
// what this source serves. It never moves a bound slot, and returns the
// slots it bound.
func autoBindConnection(
	registry *modelcatalog.Registry,
	doc *recipesetup.Document,
	recipe *recipesetup.RecipeDraft,
	connection recipesetup.Connection,
) []string {
	provider, ok := registry.Provider(connection.Provider)
	if !ok || len(connection.Models) == 0 {
		return nil
	}
	var bound []string
	for _, group := range doc.Groups {
		for index, recommendation := range group.Positions {
			slot := recipesetup.Slot{Group: group.ID, Index: index}.String()
			if _, taken := recipe.Bindings[slot]; taken || recommendation.Model == "" {
				continue
			}
			binding, served := servedRecommendation(registry, provider, connection.Models, recommendation)
			if !served {
				continue
			}
			if binding.FactsFrom == "" {
				if window := connection.ModelContext[binding.Model]; window > 0 {
					binding.Facts.ContextWindowSize = window
					binding.FactsFrom = "server"
				}
			}
			binding.Connection = connection.ID
			recipe.Bindings[slot] = binding
			bound = append(bound, slot)
		}
	}
	sort.Strings(bound)
	return bound
}

// servedRecommendation is the binding of a recommended model at a source
// whose model list has it.
func servedRecommendation(
	registry *modelcatalog.Registry,
	provider modelcatalog.ProviderDefinition,
	models []string,
	recommendation recipesetup.Recommendation,
) (recipesetup.Binding, bool) {
	listed, served, ok := listedRecommendation(provider, models, recommendation.Model)
	if !ok {
		return recipesetup.Binding{}, false
	}
	if served != nil {
		format := preferredAPIFormat(served.Protocols, recommendation.Protocol)
		if format == "" {
			return recipesetup.Binding{}, false
		}
		return recipesetup.Binding{
			Model: listed, Catalog: served.Catalog, APIFormat: format,
			Facts: cardFacts(registry, served.Catalog), FactsFrom: "catalog",
		}, true
	}
	format := apiFormatOfProtocol(provider.DefaultProtocol)
	if format == "" {
		return recipesetup.Binding{}, false
	}
	binding := recipesetup.Binding{Model: listed, APIFormat: format}
	if _, carded := registry.Model(recommendation.Model); carded {
		binding.Catalog = recommendation.Model
		binding.Facts = cardFacts(registry, recommendation.Model)
		binding.FactsFrom = "catalog"
	}
	return binding, true
}

// listedRecommendation finds a recommended catalog model in a source's model
// list: under the id the provider's catalog serves it as (Anthropic lists
// anthropic/claude-sonnet-5.5 as claude-sonnet-5-5), or under its own.
func listedRecommendation(
	provider modelcatalog.ProviderDefinition,
	models []string,
	model string,
) (string, *modelcatalog.CatalogModelBinding, bool) {
	if model == "" || len(models) == 0 {
		return "", nil, false
	}
	for index := range provider.Models {
		served := &provider.Models[index]
		if served.Catalog != model {
			continue
		}
		if listed, ok := recipesetup.ListedAs(models, served.ID); ok {
			return listed, served, true
		}
	}
	if listed, ok := recipesetup.ListedAs(models, model); ok {
		return listed, nil, true
	}
	return "", nil, false
}

// preferredAPIFormat is the style's protocol when the provider serves the
// model over it, else the provider's first Chat API for the model.
func preferredAPIFormat(protocols []string, styleProtocol string) string {
	want := map[string]string{"messages": "messages", "chat": "chat_completions", "responses": "responses", "chat_completions": "chat_completions"}[styleProtocol]
	first := ""
	for _, protocol := range protocols {
		format := apiFormatOfProtocol(protocol)
		if format == "" {
			continue
		}
		if format == want {
			return format
		}
		if first == "" {
			first = format
		}
	}
	return first
}

// cardFacts are the facts of a catalog card, as a config entry declares them.
func cardFacts(registry *modelcatalog.Registry, id string) recipesetup.ModelFacts {
	card, ok := registry.Model(id)
	if !ok {
		return recipesetup.ModelFacts{}
	}
	facts := recipesetup.ModelFacts{
		DisplayName:       card.DisplayName,
		ContextWindowSize: card.Limits.ContextWindowSize,
		MaxOutputTokens:   card.Limits.MaxOutputTokens,
		Capabilities:      append([]string(nil), card.Capabilities...),
	}
	if len(card.Modalities.Input) > 0 || len(card.Modalities.Output) > 0 {
		facts.Modalities = &recipesetup.Modalities{Input: append([]string(nil), card.Modalities.Input...), Output: append([]string(nil), card.Modalities.Output...)}
	}
	return facts
}
