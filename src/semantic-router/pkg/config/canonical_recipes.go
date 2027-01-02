package config

import (
	"fmt"
	"strings"

	"github.com/vllm-project/semantic-router/src/semantic-router/pkg/fallback"
)

// CanonicalEntrypointTarget binds one weighted target recipe in a canonical
// entrypoint definition.
type CanonicalEntrypointTarget struct {
	Recipe string `yaml:"recipe"`
	Weight int    `yaml:"weight"`
}

// CanonicalEntrypoint maps request-facing virtual model names to a named
// recipe (or weighted target recipes) in the public v0.5 contract.
type CanonicalEntrypoint struct {
	API        InferenceAPI                `yaml:"api,omitempty" jsonschema:"enum=chat,enum=systemone"`
	ModelNames []string                    `yaml:"model_names"`
	Recipe     string                      `yaml:"recipe,omitempty"`
	Targets    []CanonicalEntrypointTarget `yaml:"targets,omitempty"`
	// ClientAuth stays out of the published schema until the Router enforces
	// it on every request path; until then normalization rejects it.
	ClientAuth *EntrypointClientAuth `yaml:"client_auth,omitempty" jsonschema:"-"`
	// Default marks the chat entrypoint of the default recipe, which serves
	// the configuration's default routing. Several recipes need exactly one.
	Default bool `yaml:"default,omitempty"`
	// ReviewModel names another entrypoint model for agent approval reviews.
	ReviewModel string `yaml:"review_model,omitempty"`
	// MemoryModel names another entrypoint model for agent memory extraction
	// and consolidation.
	MemoryModel string `yaml:"memory_model,omitempty"`
	// AllowLossyTranslation replaces global.router.allow_lossy_translation
	// for requests to this entrypoint. Unset, the global list applies; an
	// empty list accepts no loss.
	AllowLossyTranslation *[]string `yaml:"allow_lossy_translation,omitempty"`
	// ReasoningEffortPolicy replaces providers.defaults.reasoning_effort_policy
	// for requests to this entrypoint, such as when_client_unset for one whose
	// clients keep their own effort, or never for one that leaves every
	// request's reasoning as its client sent it.
	ReasoningEffortPolicy string `yaml:"reasoning_effort_policy,omitempty" jsonschema:"enum=always,enum=when_client_unset,enum=never"`
	// Protection overrides global.router.learning.protection for requests
	// to this entrypoint. Unset, the global settings apply.
	Protection *EntrypointProtection `yaml:"protection,omitempty"`
}

// CanonicalRecipe is a named routing profile: its signals, projections and
// decisions, the order it tries them in, and the model bindings and plugins
// its decisions default to. The model catalog stays shared across recipes.
type CanonicalRecipe struct {
	Name        string `yaml:"name"`
	Description string `yaml:"description,omitempty"`
	// SessionNamespace lets the versions of one recipe share the state of
	// their sessions: recipes with one value hold a session on the same
	// decision and model. Unset, a recipe keeps that state under its own name,
	// which another recipe can give here.
	SessionNamespace string `yaml:"session_namespace,omitempty"`
	// ModelBindings override global.model_catalog.bindings for this recipe.
	ModelBindings map[string]ModelBinding `yaml:"model_bindings,omitempty"`
	// Plugins override global.plugins of the same type, field by field, and a
	// decision's plugin overrides them in turn.
	Plugins               []DecisionPlugin         `yaml:"plugins,omitempty"`
	Signals               CanonicalSignals         `yaml:"signals,omitempty"`
	Projections           CanonicalProjections     `yaml:"projections,omitempty"`
	Decisions             []Decision               `yaml:"decisions,omitempty"`
	Strategy              RoutingStrategy          `yaml:"strategy,omitempty"`
	Fallback              *fallback.FallbackPolicy `yaml:"fallback,omitempty" json:"fallback,omitempty"`
	CandidateRequirements *CandidateRequirements   `yaml:"candidate_requirements,omitempty"`
	// HostedToolExecutors replaces global.router.hosted_tool_executors for
	// the recipe's decisions. Unset, the global list applies; an empty list
	// names no executor.
	HostedToolExecutors *[]string `yaml:"hosted_tool_executors,omitempty"`
	// NoReading is what an instruction the decision model gives no reading
	// does. Unset, it routes the catch-all decision it matched.
	NoReading *NoReadingPolicy `yaml:"no_reading,omitempty"`
	// OnRefusal is what the recipe's decisions do when a provider refuses
	// to answer: pass, the default, or switch_vendor. A decision's own
	// replaces it.
	OnRefusal string `yaml:"on_refusal,omitempty" jsonschema:"enum=pass,enum=switch_vendor"`
	// SessionTokenBudget caps the tokens each session may use in the recipe.
	// Unset, a session has no token limit.
	SessionTokenBudget *SessionTokenBudget `yaml:"session_token_budget,omitempty"`
}

// recipePath is the document path of a recipe.
func recipePath(name string) string {
	return fmt.Sprintf("recipes[%s]", name)
}

// applyCanonicalRecipeState validates and normalizes `recipes` and
// `entrypoints` into RouterConfig: every recipe with the effective plugins of
// its decisions, and the default recipe mirrored in the flat routing fields.
// A configuration without recipes routes with an empty default recipe.
func applyCanonicalRecipeState(cfg *RouterConfig, canonical *CanonicalConfig) error {
	if err := validateCanonicalRecipes(cfg, canonical); err != nil {
		return err
	}
	defaultRecipe, err := canonicalDefaultRecipe(canonical)
	if err != nil {
		return err
	}
	if err = validatePluginLayer("global.plugins", cfg.GlobalPlugins); err != nil {
		return err
	}

	recipes := make([]RoutingRecipe, 0, len(canonical.Recipes))
	for _, recipe := range canonical.Recipes {
		recipes = append(recipes, routingRecipeFromCanonical(cfg.RoutingDefaults, recipe))
	}
	if len(recipes) == 0 {
		recipes = append(recipes, routingRecipeFromCanonical(cfg.RoutingDefaults, CanonicalRecipe{Name: string(defaultRecipe)}))
	}
	for i := range recipes {
		if err = layerRecipePlugins(cfg.GlobalPlugins, &recipes[i]); err != nil {
			return err
		}
	}
	cfg.Recipes = recipes
	cfg.defaultRecipe = defaultRecipe
	cfg.mirrorDefaultRecipe()

	entrypoints, err := normalizeCanonicalEntrypoints(cfg, canonical, recipes)
	if err != nil {
		return err
	}
	cfg.Entrypoints = entrypoints
	cfg.SemanticCache.InUse, _ = cfg.responseCacheDemand()
	cfg.Memory.InUse = cfg.UsesMemory()
	return nil
}

func routingRecipeFromCanonical(defaults RoutingDefaults, recipe CanonicalRecipe) RoutingRecipe {
	decisions := copyDecisions(recipe.Decisions)
	ensureModelRefDefaults(decisions)
	return RoutingRecipe{
		Name:        RecipeName(recipe.Name),
		Description: recipe.Description,
		Profile: RoutingProfile{
			SessionNamespace:      RecipeName(recipe.SessionNamespace),
			ModelBindings:         cloneModelMap(recipe.ModelBindings),
			CandidateRequirements: recipe.CandidateRequirements.Clone(),
			Plugins:               copyDecisionPlugins(recipe.Plugins),
			Signals:               normalizeSignals(recipe.Signals),
			Projections:           normalizeProjections(recipe.Projections),
			Decisions:             decisions,
			Strategy:              defaults.resolveStrategy(recipe.Strategy),
			Fallback:              defaults.resolveFallback(recipe.Fallback),
			HostedToolExecutors:   cloneStringListPtr(recipe.HostedToolExecutors),
			NoReading:             recipe.NoReading.Clone(),
			OnRefusal:             recipe.OnRefusal,
			SessionTokenBudget:    recipe.SessionTokenBudget.Clone(),
		},
	}
}

// mirrorDefaultRecipe copies the default recipe's profile into the flat
// routing fields, which single-profile read sites use.
func (c *RouterConfig) mirrorDefaultRecipe() {
	profile := c.DefaultRecipe().Profile
	c.SessionNamespace = profile.SessionNamespace
	c.ModelBindings = cloneModelMap(profile.ModelBindings)
	c.CandidateRequirements = profile.CandidateRequirements.Clone()
	c.Plugins = copyDecisionPlugins(profile.Plugins)
	c.DefaultPlugins = copyDecisionPlugins(profile.DefaultPlugins)
	c.Signals = profile.Signals
	c.Projections = profile.Projections
	c.Decisions = profile.Decisions
	c.Strategy = profile.Strategy
	c.Fallback = profile.Fallback.Clone()
}

func validateCanonicalRecipes(cfg *RouterConfig, canonical *CanonicalConfig) error {
	cards, err := canonicalModelCardIndex(canonical.Providers.Models)
	if err != nil {
		return err
	}
	aliases := make(map[string]CanonicalProviderModel, len(canonical.Providers.Models))
	for _, model := range canonical.Providers.Models {
		aliases[model.Name] = model
	}
	if canonical.Global != nil {
		if err := validateHostedToolExecutors("global.router.hosted_tool_executors", canonical.Global.Router.HostedToolExecutors, aliases); err != nil {
			return err
		}
	}

	seen := make(map[RecipeName]struct{}, len(canonical.Recipes))
	for _, recipe := range canonical.Recipes {
		name := RecipeName(strings.TrimSpace(recipe.Name))
		if name == "" {
			return fmt.Errorf("recipes[].name cannot be empty")
		}
		path := recipePath(string(name))
		if name == GlobalModelScope {
			return fmt.Errorf("%s: name is reserved for shared model services", path)
		}
		if string(name) != recipe.Name {
			return fmt.Errorf("%s.name must not contain surrounding whitespace", path)
		}
		if _, exists := seen[name]; exists {
			return fmt.Errorf("%s: duplicate recipe name", path)
		}
		seen[name] = struct{}{}
		if strings.TrimSpace(recipe.SessionNamespace) != recipe.SessionNamespace {
			return fmt.Errorf("%s.session_namespace must not contain surrounding whitespace", path)
		}

		if err := recipe.CandidateRequirements.Validate(); err != nil {
			return fmt.Errorf("%s: %w", path, err)
		}
		if recipe.HostedToolExecutors != nil {
			if err := validateHostedToolExecutors(path+".hosted_tool_executors", *recipe.HostedToolExecutors, aliases); err != nil {
				return err
			}
		}
		if err := validateNoReading(path, recipe); err != nil {
			return err
		}
		if err := validateOnRefusal(path, recipe.OnRefusal); err != nil {
			return err
		}
		if err := validateSessionTokenBudget(path, recipe.SessionTokenBudget); err != nil {
			return err
		}
		if err := validatePluginLayer(path+".plugins", recipe.Plugins); err != nil {
			return err
		}
		defaults, err := layerPlugins(cfg.GlobalPlugins, recipe.Plugins)
		if err != nil {
			return fmt.Errorf("%s.plugins: %w", path, err)
		}
		if err := validateCanonicalDomainModelScores(path, recipe.Signals, aliases, cards); err != nil {
			return err
		}
		if err := validateCanonicalDecisions(path, recipe.Decisions, aliases, cards, canonicalProviderDefaults(canonical.Providers).DefaultModel, defaults); err != nil {
			return err
		}
	}
	return nil
}

// canonicalDefaultRecipe names the default recipe: the only recipe, or the
// recipe of the one entrypoint marked default when there are several.
func canonicalDefaultRecipe(canonical *CanonicalConfig) (RecipeName, error) {
	marked := -1
	for index, entrypoint := range canonical.Entrypoints {
		if !entrypoint.Default {
			continue
		}
		if entrypoint.API != "" && entrypoint.API != ChatAPI {
			return "", fmt.Errorf("entrypoints[%d].default: only a chat entrypoint can be the default", index)
		}
		if marked >= 0 {
			return "", fmt.Errorf("entrypoints[%d].default: entrypoints[%d] is already the default; mark exactly one entrypoint default", index, marked)
		}
		marked = index
	}
	switch {
	case len(canonical.Recipes) == 0 && len(canonical.Entrypoints) > 0:
		return "", fmt.Errorf("entrypoints: no recipe is declared for them to map")
	case len(canonical.Recipes) == 0:
		return DefaultRecipeName, nil
	case len(canonical.Recipes) == 1:
		return RecipeName(canonical.Recipes[0].Name), nil
	case len(canonical.Entrypoints) == 0:
		return "", fmt.Errorf("entrypoints: %d recipes need entrypoints, exactly one of them marked default: true", len(canonical.Recipes))
	case marked < 0:
		return "", fmt.Errorf("entrypoints: %d recipes need exactly one entrypoint marked default: true", len(canonical.Recipes))
	}
	if len(canonical.Entrypoints[marked].Targets) > 0 {
		return RecipeName(strings.TrimSpace(canonical.Entrypoints[marked].Targets[0].Recipe)), nil
	}
	return RecipeName(strings.TrimSpace(canonical.Entrypoints[marked].Recipe)), nil
}

func normalizeCanonicalEntrypoints(cfg *RouterConfig, canonical *CanonicalConfig, recipes []RoutingRecipe) ([]EntrypointMapping, error) {
	entrypoints := canonical.Entrypoints
	result := make([]EntrypointMapping, 0, len(entrypoints))
	claimed := make(map[InferenceAPI]map[string]struct{})
	for index, entrypoint := range entrypoints {
		api := entrypoint.API
		if api == "" {
			api = ChatAPI
		}
		if api != ChatAPI && api != SystemOneAPI {
			return nil, fmt.Errorf("entrypoints[%d].api must be chat or systemone", index)
		}
		if claimed[api] == nil {
			claimed[api] = map[string]struct{}{}
		}
		recipeName := RecipeName(strings.TrimSpace(entrypoint.Recipe))
		hasRecipe := recipeName != ""
		hasTargets := len(entrypoint.Targets) > 0
		if hasRecipe && hasTargets {
			return nil, fmt.Errorf("entrypoints[%d]: cannot specify both recipe and targets", index)
		}
		if !hasRecipe && !hasTargets {
			return nil, fmt.Errorf("entrypoints[%d].recipe cannot be empty", index)
		}
		var targets []EntrypointTarget
		if hasTargets {
			if api == SystemOneAPI {
				return nil, fmt.Errorf("entrypoints[%d].targets: only chat entrypoints support weighted targets", index)
			}
			seenTargets := make(map[RecipeName]struct{}, len(entrypoint.Targets))
			targets = make([]EntrypointTarget, 0, len(entrypoint.Targets))
			for targetIndex, target := range entrypoint.Targets {
				targetRecipe := RecipeName(strings.TrimSpace(target.Recipe))
				if targetRecipe == "" {
					return nil, fmt.Errorf("entrypoints[%d].targets[%d].recipe cannot be empty", index, targetIndex)
				}
				if findRecipe(recipes, targetRecipe) == nil {
					return nil, fmt.Errorf("entrypoints[%d].targets[%d]: unknown recipe %q", index, targetIndex, targetRecipe)
				}
				if _, dup := seenTargets[targetRecipe]; dup {
					return nil, fmt.Errorf("entrypoints[%d].targets[%d]: duplicate recipe %q", index, targetIndex, targetRecipe)
				}
				seenTargets[targetRecipe] = struct{}{}
				if target.Weight <= 0 {
					return nil, fmt.Errorf("entrypoints[%d].targets[%d].weight must be positive", index, targetIndex)
				}
				targets = append(targets, EntrypointTarget{
					Recipe: targetRecipe,
					Weight: target.Weight,
				})
			}
		} else if findRecipe(recipes, recipeName) == nil {
			return nil, fmt.Errorf("entrypoints[%d]: unknown recipe %q", index, recipeName)
		}

		names := normalizeEntrypointNames(entrypoint.ModelNames)
		if len(names) == 0 {
			return nil, fmt.Errorf("entrypoints[%d].model_names cannot be empty", index)
		}
		for _, name := range names {
			if _, exists := claimed[api][name]; exists {
				return nil, fmt.Errorf("entrypoints[%d]: model name %q is already mapped by another entrypoint", index, name)
			}
			claimed[api][name] = struct{}{}
			if meaning := entrypointNameConflict(cfg, canonical, api, name); meaning != "" {
				return nil, fmt.Errorf("entrypoints[%d]: model name %q is already %s; entrypoint names must be new virtual names", index, name, meaning)
			}
		}
		clientAuth, err := normalizeEntrypointClientAuth(index, entrypoint.ClientAuth)
		if err != nil {
			return nil, err
		}
		if err := validateReasoningEffortPolicy(fmt.Sprintf("entrypoints[%d].reasoning_effort_policy", index), entrypoint.ReasoningEffortPolicy); err != nil {
			return nil, err
		}

		result = append(result, EntrypointMapping{
			API:         entrypoint.API,
			ModelNames:  names,
			Recipe:      recipeName,
			Targets:     targets,
			ClientAuth:  clientAuth,
			Default:     entrypoint.Default,
			ReviewModel: strings.TrimSpace(entrypoint.ReviewModel),
			MemoryModel: strings.TrimSpace(entrypoint.MemoryModel),

			AllowLossyTranslation: cloneStringListPtr(entrypoint.AllowLossyTranslation),
			ReasoningEffortPolicy: entrypoint.ReasoningEffortPolicy,
			Protection:            entrypoint.Protection.Clone(),
		})
	}
	view := *cfg
	view.Entrypoints = result
	if err := view.ValidateDelegateModels(); err != nil {
		return nil, err
	}
	for _, entrypoint := range view.EffectiveEntrypoints(ChatAPI) {
		if entrypoint.Source != EntrypointBuiltin {
			continue
		}
		for _, name := range entrypoint.ModelNames {
			if meaning := configuredEntrypointNameConflict(canonical, name); meaning != "" {
				return nil, fmt.Errorf("default entrypoint %q is already %s; declare an entrypoint with default: true and other model_names", name, meaning)
			}
		}
	}
	return result, nil
}

// entrypointNameConflict reports what an entrypoint virtual name already means
// to the router, if anything. Entrypoint names must be new: reusing an existing
// routable name would silently hijack it, because requestModelActsAsAuto stops
// treating the name as an explicitly specified model.
func entrypointNameConflict(cfg *RouterConfig, canonical *CanonicalConfig, api InferenceAPI, name string) string {
	if api == SystemOneAPI {
		for _, deployment := range cfg.ModelDeployments {
			if deployment.PublicModelName() == name {
				return "a concrete System One model"
			}
		}
		for _, model := range canonical.Providers.Models {
			if model.APIFormat == APIFormatSystemOne && model.Name == name {
				return "a native provider model"
			}
		}
		return ""
	}
	return configuredEntrypointNameConflict(canonical, name)
}

func configuredEntrypointNameConflict(canonical *CanonicalConfig, name string) string {
	for _, model := range canonical.Providers.Models {
		if model.APIFormat == APIFormatSystemOne {
			continue
		}
		if model.Name == name || model.ProviderModelID == name {
			return "a configured model"
		}
		for _, externalID := range model.ExternalModelIDs {
			if externalID == name {
				return "a configured provider model alias"
			}
		}
	}
	for _, card := range canonicalModelCards(canonical.Providers.Models) {
		if routingModelHasLoRA(card, name) {
			return "a configured LoRA adapter"
		}
	}
	return ""
}

// canonicalRecipesFromRouterConfig exports every normalized recipe, with the
// plugins its decisions declare.
func canonicalRecipesFromRouterConfig(cfg *RouterConfig) []CanonicalRecipe {
	if cfg == nil {
		return nil
	}
	if len(cfg.Recipes) == 0 {
		return []CanonicalRecipe{CanonicalRecipeFromRouting(*cfg.DefaultRecipe())}
	}
	recipes := make([]CanonicalRecipe, 0, len(cfg.Recipes))
	for _, recipe := range cfg.Recipes {
		recipes = append(recipes, CanonicalRecipeFromRouting(recipe))
	}
	return recipes
}

// CanonicalRecipeFromRouting exports one normalized recipe as it is written.
func CanonicalRecipeFromRouting(recipe RoutingRecipe) CanonicalRecipe {
	decisions := copyDecisions(recipe.Profile.Decisions)
	for i := range decisions {
		decisions[i].Plugins = decisions[i].DeclaredPlugins()
		decisions[i].declaredPlugins, decisions[i].pluginsLayered = nil, false
	}
	return CanonicalRecipe{
		Name:                  string(recipe.Name),
		Description:           recipe.Description,
		SessionNamespace:      string(recipe.Profile.SessionNamespace),
		ModelBindings:         cloneModelMap(recipe.Profile.ModelBindings),
		Plugins:               copyDecisionPlugins(recipe.Profile.Plugins),
		Signals:               canonicalSignalsFromSignals(recipe.Profile.Signals),
		Projections:           canonicalProjectionsFromProjections(recipe.Profile.Projections),
		Decisions:             decisions,
		Strategy:              recipe.Profile.Strategy,
		Fallback:              recipe.Profile.Fallback.Clone(),
		CandidateRequirements: recipe.Profile.CandidateRequirements.Clone(),
		HostedToolExecutors:   cloneStringListPtr(recipe.Profile.HostedToolExecutors),
		NoReading:             recipe.Profile.NoReading.Clone(),
		OnRefusal:             recipe.Profile.OnRefusal,
		SessionTokenBudget:    recipe.Profile.SessionTokenBudget.Clone(),
	}
}

// canonicalEntrypointsFromRouterConfig exports the normalized entrypoint table.
func canonicalEntrypointsFromRouterConfig(cfg *RouterConfig) []CanonicalEntrypoint {
	if cfg == nil || len(cfg.Entrypoints) == 0 {
		return nil
	}
	entrypoints := make([]CanonicalEntrypoint, 0, len(cfg.Entrypoints))
	for _, entrypoint := range cfg.Entrypoints {
		var targets []CanonicalEntrypointTarget
		recipe := string(entrypoint.Recipe)
		if len(entrypoint.Targets) > 0 {
			recipe = ""
			targets = make([]CanonicalEntrypointTarget, 0, len(entrypoint.Targets))
			for _, target := range entrypoint.Targets {
				targets = append(targets, CanonicalEntrypointTarget{
					Recipe: string(target.Recipe),
					Weight: target.Weight,
				})
			}
		}
		entrypoints = append(entrypoints, CanonicalEntrypoint{
			API:         entrypoint.API,
			ModelNames:  append([]string(nil), entrypoint.ModelNames...),
			Recipe:      recipe,
			Targets:     targets,
			ClientAuth:  entrypoint.ClientAuth.Clone(),
			Default:     entrypoint.Default,
			ReviewModel: strings.TrimSpace(entrypoint.ReviewModel),
			MemoryModel: strings.TrimSpace(entrypoint.MemoryModel),

			AllowLossyTranslation: cloneStringListPtr(entrypoint.AllowLossyTranslation),
			ReasoningEffortPolicy: entrypoint.ReasoningEffortPolicy,
			Protection:            entrypoint.Protection.Clone(),
		})
	}
	return entrypoints
}

func findRecipe(recipes []RoutingRecipe, name RecipeName) *RoutingRecipe {
	for i := range recipes {
		if recipes[i].Name == name {
			return &recipes[i]
		}
	}
	return nil
}
