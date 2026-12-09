// Package publicmodels builds the OpenAI-compatible model catalog exposed by
// the router. It keeps request-facing routing metadata independent from model
// names, descriptions, and provider branding.
package publicmodels

import (
	"slices"
	"sort"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/clientauth"
	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/config"
)

const (
	routerOwner           = "vllm-semantic-router"
	upstreamEndpointOwner = "upstream-endpoint"
)

// ResolutionKind describes the stable request-handling boundary exposed to
// clients. Internal routing and orchestration modes intentionally remain out
// of this contract so they can evolve without requiring client changes.
type ResolutionKind string

const (
	ResolutionVirtual     ResolutionKind = "virtual"
	ResolutionPassthrough ResolutionKind = "passthrough"
)

// RoutingMetadata describes the public behavior clients need for model
// discovery. Display metadata and internal execution modes are not control
// signals.
type RoutingMetadata struct {
	API        config.InferenceAPI     `json:"api"`
	Source     config.EntrypointSource `json:"source,omitempty"`
	Resolution ResolutionKind          `json:"resolution"`
	Selectable bool                    `json:"selectable"`
	// Delegates holds memory, review or both for an entrypoint other ones send
	// their memory calls or approval reviews to. Such an entrypoint is not
	// offered for chat, unless it is the default entrypoint.
	Delegates    []string          `json:"delegates,omitempty"`
	DefaultRoute bool              `json:"default_route,omitempty"`
	Recipe       config.RecipeName `json:"recipe,omitempty"`
}

// OpenAIModel represents a single model in the OpenAI /v1/models response.
type OpenAIModel struct {
	ID          string          `json:"id"`
	Object      string          `json:"object"`
	Created     int64           `json:"created"`
	OwnedBy     string          `json:"owned_by"`
	Description string          `json:"description,omitempty"`
	LogoURL     string          `json:"logo_url,omitempty"`
	Routing     RoutingMetadata `json:"routing"`
}

// OpenAIModelList is the container for the models list response.
type OpenAIModelList struct {
	Object string        `json:"object"`
	Data   []OpenAIModel `json:"data"`
}

// NewOpenAIModelList builds the public model catalog from the effective router
// configuration. The source determines only its stable public behavior.
func NewOpenAIModelList(cfg *config.RouterConfig, created int64) OpenAIModelList {
	return buildOpenAIModelList(cfg, created, nil)
}

// NewClientOpenAIModelList lists the models the caller can use. A change in
// admission during a reload hides the affected name until the next request.
func NewClientOpenAIModelList(cfg *config.RouterConfig, created int64, served, active *clientauth.Policy, authorization string) OpenAIModelList {
	return buildOpenAIModelList(cfg, created, func(id string, api config.InferenceAPI, needsPolicy bool) bool {
		// A declared policy grants visibility once the serving snapshot has compiled it.
		return (!needsPolicy || served != nil) && clientauth.Admit(served, active, api, id, authorization) == clientauth.Admitted
	})
}

func buildOpenAIModelList(cfg *config.RouterConfig, created int64, visible func(string, config.InferenceAPI, bool) bool) OpenAIModelList {
	builder := modelListBuilder{
		created: created,
		models:  []OpenAIModel{}, // An empty catalog is a JSON array, not null.
		seen:    map[string]struct{}{},
		visible: visible,
	}
	builder.appendEntrypointAliases(cfg)
	builder.appendBackendModels(cfg)

	return OpenAIModelList{
		Object: "list",
		Data:   builder.models,
	}
}

type modelListBuilder struct {
	created int64
	models  []OpenAIModel
	seen    map[string]struct{}
	visible func(id string, api config.InferenceAPI, needsPolicy bool) bool
}

func (b *modelListBuilder) appendEntrypointAliases(cfg *config.RouterConfig) {
	defaultNames := cfg.DefaultEntrypointNames()
	for _, entrypoint := range cfg.EffectiveEntrypoints(config.ChatAPI) {
		if cfg != nil && cfg.EntrypointsOnly && entrypoint.Source != config.EntrypointExplicit {
			continue
		}
		primary := entrypoint.PrimaryRecipe()
		description := "Entrypoint for the default routing recipe"
		if cfg != nil {
			description = cfg.EntrypointRecipeDescription(primary)
		}
		metadata := selectableVirtualRoute(primary, cfg.IsDefaultRecipe(primary))
		metadata.API, metadata.Source = entrypoint.API, entrypoint.Source
		if len(entrypoint.ModelNames) > 0 {
			metadata.Delegates = cfg.DelegateRoles(config.ChatAPI, entrypoint.ModelNames[0])
			// people chat on the default entrypoint whatever else it serves
			isDefault := len(defaultNames) > 0 && slices.Contains(entrypoint.ModelNames, defaultNames[0])
			metadata.Selectable = len(metadata.Delegates) == 0 || isDefault
		}
		for _, id := range entrypoint.ModelNames {
			b.append(id, routerOwner, description, metadata, entrypoint.ClientAuth != nil)
		}
	}
}

func (b *modelListBuilder) appendBackendModels(cfg *config.RouterConfig) {
	if cfg == nil || !cfg.ListBackendModels || cfg.EntrypointsOnly {
		return
	}
	// List, in a stable order, exactly the names a direct request is served
	// for, LoRA adapters included.
	names := make([]string, 0, len(cfg.ModelConfig))
	for model, params := range cfg.ModelConfig {
		names = append(names, model)
		for _, adapter := range params.LoRAs {
			names = append(names, adapter.Name)
		}
	}
	sort.Strings(names)
	for _, name := range names {
		// Embedding models and their adapters are left out, so the list is
		// the same as before the Embeddings API existed.
		if !cfg.IsSystemOneBackend(name) && cfg.GetModelAPIFormat(name) != config.APIFormatEmbeddings &&
			(cfg.RoutesModelToBackend(name) || cfg.UsesExternalGatewayDispatch(name)) {
			b.append(name, upstreamEndpointOwner, "", passthroughRoute(), false)
		}
	}
}

func (b *modelListBuilder) append(
	id string,
	owner string,
	description string,
	routing RoutingMetadata,
	needsPolicy bool,
) {
	if _, exists := b.seen[id]; id == "" || exists {
		return
	}
	b.seen[id] = struct{}{}
	// An entrypoint takes precedence over a backend with the same name, even
	// when the caller cannot see the entrypoint.
	if b.visible != nil && !b.visible(id, routing.API, needsPolicy) {
		return
	}
	b.models = append(b.models, OpenAIModel{
		ID:          id,
		Object:      "model",
		Created:     b.created,
		OwnedBy:     owner,
		Description: description,
		Routing:     routing,
	})
}

func selectableVirtualRoute(recipe config.RecipeName, defaultRoute bool) RoutingMetadata {
	return RoutingMetadata{
		Resolution:   ResolutionVirtual,
		Selectable:   true,
		DefaultRoute: defaultRoute,
		Recipe:       recipe,
	}
}

func passthroughRoute() RoutingMetadata {
	return RoutingMetadata{API: config.ChatAPI, Resolution: ResolutionPassthrough, Selectable: true}
}
